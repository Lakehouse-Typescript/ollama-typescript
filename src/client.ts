import type {
  ChatRequest,
  ChatResponse,
  CreateRequest,
  EmbedRequest,
  EmbedResponse,
  GenerateRequest,
  GenerateResponse,
  ModelInfo,
  ModelRequest,
  Progress,
  RunningModel,
  ShowResponse,
} from './types.js';
export type * from './types.js';

export class OllamaError extends Error {
  constructor(
    message: string,
    readonly status: number,
  ) {
    super(message);
    this.name = 'OllamaError';
  }
}
export interface ClientConfig {
  host?: string;
  headers?: NonNullable<RequestInit['headers']>;
  fetch?: typeof fetch;
}
type Streaming<T> = T & { stream: true };
type Single<T> = T & { stream?: false };
type JSONRecord = Record<string, unknown>;

function parseRecord(line: string, status: number): JSONRecord {
  let value: JSONRecord;
  try {
    value = JSON.parse(line);
  } catch {
    throw new OllamaError('Invalid NDJSON response', status);
  }
  if (!value || typeof value !== 'object' || Array.isArray(value))
    throw new OllamaError('Invalid NDJSON response', status);
  if (value.error) throw new OllamaError(String(value.error), status);
  return value;
}

function records<T>(response: Response, progress: boolean, signal?: AbortSignal): AsyncGenerator<T> {
  const reader = response.body?.getReader();
  let closed = false;
  function close() {
    if (closed) return;
    closed = true;
    signal?.removeEventListener('abort', close);
    // Cancel settles pending reads synchronously. A transport's own cleanup
    // may take longer and must not hold up the last record or return().
    void reader?.cancel().catch(() => {});
    reader?.releaseLock();
  }
  if (signal?.aborted) close();
  else signal?.addEventListener('abort', close, { once: true });

  async function* read(): AsyncGenerator<T> {
    const decoder = new TextDecoder();
    let buffer = '';
    try {
      signal?.throwIfAborted();
      if (!reader) throw new OllamaError('Empty response body', response.status);
      while (true) {
        const { value, done } = await reader.read();
        signal?.throwIfAborted();
        if (closed) return;
        // Split only new text so fragmented records don't rescan the prefix.
        const lines = decoder.decode(value, { stream: !done }).split('\n');
        lines[0] = buffer + lines[0];
        buffer = done ? '' : lines.pop()!;
        for (const line of lines) {
          if (!line.trim()) continue;
          const record = parseRecord(line, response.status);
          const final = progress ? record.status === 'success' : record.done === true;
          if (final) close();
          yield record as T;
          if (final) return;
          signal?.throwIfAborted();
          if (closed) return;
        }
        if (done) throw new OllamaError('Stream ended before the final record', response.status);
      }
    } finally {
      close();
    }
  }

  // A generator queues return/throw behind next(), and never enters finally
  // if it hasn't started. Cancel the reader before delegating either operation.
  const iterator = read();
  const finish = iterator.return.bind(iterator);
  const fail = iterator.throw.bind(iterator);
  iterator.return = (value) => {
    close();
    return finish(value);
  };
  iterator.throw = (error) => {
    close();
    return fail(error);
  };
  return iterator;
}

export class Ollama {
  readonly host: string;
  private readonly request: typeof fetch;
  private readonly headers: Headers;
  constructor(config: ClientConfig = {}) {
    const host = config.host ?? 'http://127.0.0.1:11434';
    this.host = (host.includes('://') ? host : 'http://' + host).replace(/\/+$/, '');
    this.headers = new Headers(config.headers);
    this.request = config.fetch ?? globalThis.fetch.bind(globalThis);
  }
  private async send(path: string, method: string, body?: BodyInit, signal?: AbortSignal) {
    signal?.throwIfAborted();
    const headers = new Headers(this.headers);
    if (typeof body === 'string') headers.set('content-type', 'application/json');
    let response: Response;
    try {
      response = await this.request(this.host + '/api/' + path, { method, body, headers, signal });
    } catch (cause) {
      signal?.throwIfAborted();
      if (cause instanceof Error && cause.name === 'AbortError') throw cause;
      const address = URL.canParse(this.host) ? new URL(this.host).origin : 'the configured server';
      throw new Error(`Could not reach Ollama at ${address}. Start it with ollama serve or check the server address.`, { cause });
    }
    if (signal?.aborted) {
      void response.body?.cancel(signal.reason).catch(() => {});
      signal.throwIfAborted();
    }
    if (!response.ok) {
      const message = await response.text();
      let details;
      try {
        details = JSON.parse(message).error;
      } catch {}
      throw new OllamaError(details || message || response.statusText, response.status);
    }
    return response;
  }
  private async acknowledge(path: string, method: string, body?: BodyInit, signal?: AbortSignal) {
    const response = await this.send(path, method, body, signal);
    void response.body?.cancel().catch(() => {});
  }
  private async json<T>(
    path: string,
    req?: { signal?: AbortSignal } & object,
    method = req ? 'POST' : 'GET',
  ): Promise<T> {
    const { signal, ...body } = req ?? {};
    const response = await this.send(path, method, req && method !== 'GET' ? JSON.stringify(body) : undefined, signal);
    return (await response.json()) as T;
  }
  private async stream<T>(
    path: string,
    req: { stream?: boolean; signal?: AbortSignal },
    progress = false,
  ) {
    const { signal, stream = false, ...body } = req;
    const res = await this.send(path, 'POST', JSON.stringify({ ...body, stream }), signal);
    return stream ? records<T>(res, progress, signal) : ((await res.json()) as T);
  }
  version(options: { signal?: AbortSignal } = {}) {
    return this.json<{ version: string }>('version', options, 'GET');
  }
  list(options: { signal?: AbortSignal } = {}) {
    return this.json<{ models: ModelInfo[] }>('tags', options, 'GET');
  }
  ps(options: { signal?: AbortSignal } = {}) {
    return this.json<{ models: RunningModel[] }>('ps', options, 'GET');
  }
  show(req: ModelRequest & { verbose?: boolean }) {
    return this.json<ShowResponse>('show', req);
  }
  embed(req: EmbedRequest) {
    return this.json<EmbedResponse>('embed', req);
  }
  embeddings(req: Omit<GenerateRequest, 'stream'>) {
    return this.json<{ embedding: number[] }>('embeddings', req);
  }
  async copy(req: { source: string; destination: string; signal?: AbortSignal }) {
    const { signal, ...body } = req;
    await this.acknowledge('copy', 'POST', JSON.stringify(body), signal);
  }
  async delete(req: ModelRequest) {
    await this.acknowledge('delete', 'DELETE', JSON.stringify({ model: req.model }), req.signal);
  }
  async hasBlob(digest: string, signal?: AbortSignal) {
    try {
      await this.acknowledge(
        'blobs/' + encodeURIComponent(digest).replace('%3A', ':'),
        'HEAD',
        undefined,
        signal,
      );
      return true;
    } catch (e) {
      if (e instanceof OllamaError && e.status === 404) return false;
      throw e;
    }
  }
  async createBlob(digest: string, data: Blob, signal?: AbortSignal) {
    await this.acknowledge('blobs/' + encodeURIComponent(digest).replace('%3A', ':'), 'POST', data, signal);
  }
  generate(req: Streaming<GenerateRequest>): Promise<AsyncGenerator<GenerateResponse>>;
  generate(req: Single<GenerateRequest>): Promise<GenerateResponse>;
  generate(req: GenerateRequest): Promise<GenerateResponse | AsyncGenerator<GenerateResponse>>;
  generate(req: GenerateRequest) {
    return this.stream<GenerateResponse>('generate', req);
  }
  chat(req: Streaming<ChatRequest>): Promise<AsyncGenerator<ChatResponse>>;
  chat(req: Single<ChatRequest>): Promise<ChatResponse>;
  chat(req: ChatRequest): Promise<ChatResponse | AsyncGenerator<ChatResponse>>;
  chat(req: ChatRequest) {
    return this.stream<ChatResponse>('chat', req);
  }
  pull(req: Streaming<ModelRequest>): Promise<AsyncGenerator<Progress>>;
  pull(req: Single<ModelRequest>): Promise<Progress>;
  pull(req: ModelRequest & { stream?: boolean }): Promise<Progress | AsyncGenerator<Progress>>;
  pull(req: ModelRequest & { stream?: boolean }) {
    return this.stream<Progress>('pull', req, true);
  }
  create(req: Streaming<CreateRequest>): Promise<AsyncGenerator<Progress>>;
  create(req: Single<CreateRequest>): Promise<Progress>;
  create(req: CreateRequest): Promise<Progress | AsyncGenerator<Progress>>;
  create(req: CreateRequest) {
    return this.stream<Progress>('create', req, true);
  }
}
export default new Ollama();
