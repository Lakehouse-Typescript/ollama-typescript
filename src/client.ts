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
  headers?: HeadersInit;
  fetch?: typeof fetch;
}
type Streaming<T> = T & { stream: true };
type Single<T> = T & { stream?: false };
type JSONRecord = Record<string, unknown>;

async function* records<T>(response: Response, progress: boolean): AsyncGenerator<T> {
  if (!response.body) throw new OllamaError('Empty response body', response.status);
  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = '';
  try {
    while (true) {
      const res = await reader.read();
      buffer += res.value ?? '';
      const lines = buffer.split('\n');
      buffer = res.done ? '' : lines.pop()!;
      for (const line of lines) {
        if (!line.trim()) continue;
        let value: JSONRecord;
        try {
          value = JSON.parse(line);
        } catch {
          throw new OllamaError('Invalid NDJSON response', response.status);
        }
        if (!value || typeof value !== 'object' || Array.isArray(value))
          throw new OllamaError('Invalid NDJSON response', response.status);
        if (value.error) throw new OllamaError(String(value.error), response.status);
        yield value as T;
        if (progress ? value.status === 'success' : value.done === true) return;
      }
      if (res.done) throw new OllamaError('Stream ended before the final record', response.status);
    }
  } finally {
    await reader.cancel().catch(() => {});
    reader.releaseLock();
  }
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
    const headers = new Headers(this.headers);
    if (typeof body === 'string') headers.set('content-type', 'application/json');
    const response = await this.request(this.host + '/api/' + path, { method, body, headers, signal });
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
  private async json<T>(
    path: string,
    req?: { signal?: AbortSignal } & object,
    method = req ? 'POST' : 'GET',
  ): Promise<T> {
    const { signal, ...body } = req ?? {};
    const response = await this.send(path, method, req ? JSON.stringify(body) : undefined, signal);
    return (await response.json()) as T;
  }
  private async stream<T>(
    path: string,
    req: { stream?: boolean; signal?: AbortSignal },
    progress = false,
  ) {
    const { signal, stream = false, ...body } = req;
    const res = await this.send(path, 'POST', JSON.stringify({ ...body, stream }), signal);
    return stream ? records<T>(res, progress) : ((await res.json()) as T);
  }
  version() {
    return this.json<{ version: string }>('version');
  }
  list() {
    return this.json<{ models: ModelInfo[] }>('tags');
  }
  ps() {
    return this.json<{ models: RunningModel[] }>('ps');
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
    await this.send('copy', 'POST', JSON.stringify(body), signal);
  }
  async delete(req: ModelRequest) {
    await this.send('delete', 'DELETE', JSON.stringify({ model: req.model }), req.signal);
  }
  async hasBlob(digest: string, signal?: AbortSignal) {
    try {
      await this.send(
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
    await this.send('blobs/' + encodeURIComponent(digest).replace('%3A', ':'), 'POST', data, signal);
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
