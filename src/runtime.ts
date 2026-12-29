import { Worker } from 'node:worker_threads';
import { HttpError, summary, type StoredModel, type ModelStore } from './store.js';
import type { RunningModel, Metrics, BaseResponse, ToolCall, Logprob } from './types.js';
import type { Job } from './worker.js';

export function keepAlive(value: unknown = 300) {
  let ms: number;
  if (typeof value === 'number') ms = value * 1000;
  else {
    if (typeof value !== 'string' || !/^(-?\d+(?:\.\d+)?)(ms|s|m|h)?$/.test(value))
      throw new HttpError(400, 'Invalid keep_alive');
    const unit = value.match(/[a-z]+$/)?.[0] ?? 's';
    ms = Number.parseFloat(value) * { ms: 1, s: 1000, m: 60000, h: 3600000 }[unit]!;
  }
  if (!Number.isFinite(ms) || ms > 2147483647) throw new HttpError(400, 'Invalid keep_alive');
  return ms < 0 ? Infinity : ms;
}

interface Result extends Partial<Metrics> {
  done_reason?: BaseResponse['done_reason'];
  embeddings?: number[][] | string[];
}
export interface Chunk {
  text: string;
  calls?: ToolCall[];
  logprobs?: Logprob[];
}
interface Reply {
  ready?: number;
  chunk?: Chunk;
  result?: Result;
  invalidInput?: string;
  incomplete?: string;
  error?: string;
}
export class Runtime {
  private worker?: Worker;
  private active?: RunningModel;
  private capacity = 0;
  private timer?: NodeJS.Timeout;
  private readonly waiting = new Set<() => void>();
  private busy = false;
  private pending = 0;
  private closed = false;
  constructor(
    private store: ModelStore,
    private maxBytes: number,
    private threads: number,
    private quantized: 'packed' | 'float32' = 'packed',
  ) {}
  list() {
    return this.active ? [this.active] : [];
  }
  private unload() {
    clearTimeout(this.timer);
    const worker = this.worker;
    this.active = undefined;
    this.worker = undefined;
    return worker?.terminate();
  }
  // A Set preserves FIFO order and lets a disconnected waiter leave immediately.
  // Only inference requests (with a signal) count toward the admission limit.
  private acquire(signal?: AbortSignal) {
    if (signal) {
      signal.throwIfAborted();
      if (this.closed) throw new HttpError(503, 'Server closing');
      if (this.pending >= 32) throw new HttpError(503, 'Inference queue full');
      this.pending++;
    }
    if (!this.busy) {
      this.busy = true;
      return;
    }
    return new Promise<void>((resolve, reject) => {
      if (!signal) {
        this.waiting.add(resolve);
        return;
      }
      const start = () => {
        signal.removeEventListener('abort', abort);
        resolve();
      };
      const abort = () => {
        this.waiting.delete(start);
        this.pending--;
        reject(signal.reason);
      };
      this.waiting.add(start);
      signal.addEventListener('abort', abort, { once: true });
    });
  }
  private release() {
    const next = this.waiting.values().next().value;
    if (!next) {
      this.busy = false;
      return;
    }
    this.waiting.delete(next);
    next();
  }
  // Queue removal behind any in-flight generation using the old manifest.
  async retire(model: StoredModel) {
    await this.acquire();
    try {
      if (this.active?.name === model.name && this.active.digest === model.digest) await this.unload();
    } finally {
      this.release();
    }
  }
  async close() {
    this.closed = true;
    await this.unload();
    await this.acquire();
    this.release();
  }
  async run(
    model: StoredModel,
    job: Job,
    ms: number,
    signal: AbortSignal,
    onChunk: (s: Chunk) => void,
  ): Promise<Result> {
    await this.acquire(signal);
    let unloadOnError = false;
    try {
      signal.throwIfAborted();
      if (this.closed) throw new HttpError(503, 'Server closing');
      unloadOnError = true;
      clearTimeout(this.timer);
      if (!ms && !job.prompt && !job.messages?.length && !job.input) {
        if (this.active?.name === model.name) await this.unload();
        else this.expire();
        return { done_reason: 'unload', load_duration: 0 };
      }
      const start = process.hrtime.bigint();
      if (this.active?.digest !== model.digest) await this.unload();
      signal.throwIfAborted();
      if (this.closed) throw new HttpError(503, 'Server closing');
      const previous = this.active;
      const cached = !!this.worker;
      const worker = (this.worker ??= new Worker(new URL('./worker.js', import.meta.url), {
        workerData: { path: this.store.blob(model.blob), maxBytes: this.maxBytes, threads: this.threads, quantized: this.quantized },
        execArgv: [],
      }));
      if (!cached) {
        worker.on('error', () => {});
        worker.once('exit', () => {
          if (this.worker === worker) {
            this.active = undefined;
            this.worker = undefined;
          }
        });
      }
      const result = await new Promise<Result | { incomplete: string }>((resolve, reject) => {
        let load_duration = 0;
        const cleanup = () => {
          signal.removeEventListener('abort', abort);
          worker.off('message', receive);
          worker.off('error', fail);
          worker.off('exit', exit);
        };
        const fail = (error: Error) => {
          cleanup();
          reject(new HttpError(400, error.message));
        };
        const exit = () => fail(Error('Inference worker stopped'));
        const abort = () => {
          cleanup();
          reject(signal.reason);
        };
        const startJob = (context: number) => {
          load_duration = Number(process.hrtime.bigint() - start);
          this.capacity = context;
          this.active = {
            ...summary(model),
            context_length: Math.min(context, job.options.num_ctx ?? context),
            size_vram: 0,
            expires_at: '9999-12-31T23:59:59Z',
          };
          worker.postMessage(job);
        };
        const receive = (m: Reply) => {
          if (m.ready !== undefined) startJob(m.ready);
          else if (m.invalidInput) {
            // No inference ran. Restore the original tag, context and idle deadline
            // only if this worker was already resident before the request.
            if (previous && this.worker === worker) {
              this.active = previous;
              this.expire();
              unloadOnError = false;
            }
            fail(Error(m.invalidInput));
          } else if (m.incomplete) {
            cleanup();
            resolve({ incomplete: m.incomplete });
          } else if (m.error) fail(Error(m.error));
          else if (m.chunk !== undefined) onChunk(m.chunk);
          else if (m.result) {
            cleanup();
            resolve({ ...m.result, load_duration });
          }
        };
        worker.on('message', receive);
        worker.once('error', fail);
        worker.once('exit', exit);
        signal.addEventListener('abort', abort, { once: true });
        if (cached) startJob(this.capacity);
      });
      if (!ms) await this.unload();
      else if (this.active && Number.isFinite(ms)) {
        this.active.expires_at = new Date(Date.now() + ms).toISOString();
        this.expire();
      }
      // The decoder reached its budget normally. Apply keep_alive before
      // reporting the incomplete document so a retry can reuse the cache.
      if ('incomplete' in result) {
        unloadOnError = false;
        throw new HttpError(400, result.incomplete);
      }
      return result;
    } catch (e) {
      if (unloadOnError) await this.unload();
      throw e;
    } finally {
      this.pending--;
      this.release();
    }
  }
  private expire() {
    if (!this.active || this.active.expires_at.startsWith('9999')) return;
    const delay = Date.parse(this.active.expires_at) - Date.now();
    this.timer = setTimeout(() => void this.unload(), Math.max(0, delay)).unref();
  }
}
