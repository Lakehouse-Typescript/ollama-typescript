import { availableParallelism } from 'node:os';
import { createServer, type IncomingMessage, type ServerResponse } from 'node:http';
import { randomUUID } from 'node:crypto';
import { once } from 'node:events';
import pkg from '../package.json' with { type: 'json' };
import { validateThreads } from './engine/parallel.js';
import { HttpError, ModelStore, modelName, type StoredModel } from './store.js';
import { Runtime, keepAlive } from './runtime.js';
import { validateOptions } from './engine/index.js';
import type { Job } from './worker.js';
import type { Options, Progress, JsonSchema, Logprob, ToolCall } from './types.js';
import { parseMessages, planTools } from './tools.js';
import { JsonConstraint } from './engine/grammar.js';

export interface ServerOptions {
  host?: string;
  port?: number;
  store?: ModelStore;
  maxWeightBytes?: number;
  threads?: number;
  quantized?: 'packed' | 'float32';
}
type Body = Record<string, unknown>;
function bad(message: string): never {
  throw new HttpError(400, message);
}
function object(v: unknown): Body {
  if (!v || typeof v !== 'object' || Array.isArray(v)) bad('Expected JSON object');
  return v as Body;
}
function string(v: unknown, key: string): string {
  if (typeof v !== 'string') bad('Expected string for ' + key);
  return v;
}
function bool(v: unknown, fallback: boolean) {
  if (v === undefined) return fallback;
  if (typeof v !== 'boolean') bad('Expected boolean');
  return v;
}
function embeddingInputs(input: unknown, open: boolean): string[] | number[][] {
  if (open && Array.isArray(input)) {
    if (!input.length) bad('Expected at least one embedding input');
    if (typeof input[0] === 'number' || Array.isArray(input[0])) {
      const sequences = typeof input[0] === 'number' ? [input] : input;
      if (!sequences.every((ids) => Array.isArray(ids) && ids.length && ids.every(Number.isSafeInteger)))
        bad('Expected nonempty lists of token IDs');
      return sequences;
    }
  }
  if (!Array.isArray(input)) return [string(input, 'input')];
  if (input.every((v) => typeof v === 'string')) return input;
  bad('Expected string for input');
}
// A batch contains either strings or exact integer sequences. Keep one
// worker input per distinct prompt while retaining every response index.
function groupInputs(job: Job, inputs: string[] | number[][]) {
  if (inputs.length > 1024) bad('At most 1024 inputs per request');
  if (
    inputs.length < 2 ||
    (typeof inputs[0] === 'string' && new Set<string | number[]>(inputs).size === inputs.length)
  ) {
    job.input = inputs;
    return;
  }
  const seen = new Map<string, number>();
  const unique: (string | number[])[] = [];
  const order: number[] = [];
  const counts: number[] = [];
  for (const item of inputs) {
    const key = typeof item === 'string' ? item : item.join(',');
    let index = seen.get(key);
    if (index === undefined) {
      index = unique.length;
      seen.set(key, index);
      unique.push(item);
      counts.push(0);
    }
    order.push(index);
    counts[index]++;
  }
  job.input = unique;
  if (unique.length < inputs.length) {
    job.inputCounts = counts;
    return order;
  }
}
function options(v: unknown): Options {
  const o = object(v === undefined ? {} : v);
  validateOptions(o);
  return o;
}
function generationControls(job: Job, body: Body, open: boolean, chat: boolean) {
  if (
    body.tools !== undefined ||
    body.tool_choice !== undefined ||
    body.parallel_tool_calls !== undefined
  ) {
    if (!chat) bad('Tools require chat');
    job.plan = planTools(body.tools ?? [], body.tool_choice, bool(body.parallel_tool_calls, true));
  }
  if (body.format !== undefined && body.format !== null && body.format !== '') {
    if (open) bad('Use response_format for this endpoint');
    job.format = body.format === 'json' ? 'json' : (object(body.format) as JsonSchema);
  }
  if (body.response_format != null) {
    if (!open) bad('Use format for this endpoint');
    const f = object(body.response_format);
    if (f.type === 'json_object') job.format = { type: 'object' };
    else if (f.type === 'json_schema') job.format = object(object(f.json_schema).schema) as JsonSchema;
    else if (f.type !== 'text') bad('Unknown response_format');
  }
  if (open && !chat && body.logprobs != null) {
    if (typeof body.logprobs !== 'number') bad('Expected a logprobs count');
    job.logprobs = true;
    job.top_logprobs = body.logprobs;
  } else {
    job.logprobs = bool(body.logprobs ?? undefined, false);
    if (body.top_logprobs != null) job.top_logprobs = body.top_logprobs as number;
  }
  const k = job.top_logprobs;
  if (k !== undefined && (!job.logprobs || !Number.isInteger(k) || k < 0 || k > 20))
    bad('top_logprobs requires logprobs and an integer from 0 to 20');
  if (job.plan) {
    if (job.format || job.logprobs)
      bad('Use tool calling separately from response formats and logprobs');
    job.format = job.plan.schema;
  }
  if (job.format) new JsonConstraint(job.format);
}
function openCalls(calls: ToolCall[], stream: boolean) {
  return calls.map(({ function: fn }, index) => ({
    ...(stream ? { index } : {}),
    type: 'function',
    id: 'call_' + randomUUID(),
    function: { name: fn.name, arguments: JSON.stringify(fn.arguments) },
  }));
}
function openScores(chat: boolean, rows: Logprob[], textOffset: (row: Logprob) => number) {
  if (chat)
    return { logprobs: { content: rows.map((r) => ({ ...r, top_logprobs: r.top_logprobs ?? [] })) } };
  return {
    logprobs: {
      tokens: rows.map((r) => r.token),
      token_logprobs: rows.map((r) => r.logprob),
      top_logprobs: rows.map((r) =>
        Object.fromEntries((r.top_logprobs ?? []).map((t) => [t.token, t.logprob])),
      ),
      text_offset: rows.map(textOffset),
    },
  };
}
async function read(req: IncomingMessage) {
  let bytes = 0;
  const chunks: Buffer[] = [];
  for await (const chunk of req) {
    bytes += chunk.length;
    if (bytes > 4 * 1024 ** 2) throw new HttpError(413, 'Request body too large');
    chunks.push(chunk);
  }
  try {
    return object(JSON.parse(Buffer.concat(chunks).toString('utf8')));
  } catch {
    bad('Expected a JSON object');
  }
}
function json(res: ServerResponse, value: unknown, status = 200) {
  res.writeHead(status, { 'content-type': 'application/json; charset=utf-8' });
  res.end(JSON.stringify(value));
}
function openModel(m: { name: string; modified_at: string }) {
  return {
    id: m.name,
    object: 'model',
    created: Math.floor(Date.parse(m.modified_at) / 1000),
    owned_by: 'library',
  };
}

async function inference(
  path: string,
  body: Body,
  model: StoredModel,
  runtime: Runtime,
  res: ServerResponse,
  signal: AbortSignal,
) {
  const started = process.hrtime.bigint();
  const open = path.startsWith('/v1/'),
    chat = path === '/api/chat' || path === '/v1/chat/completions';
  const legacy = path === '/api/embeddings',
    embed = legacy || path === '/api/embed' || path === '/v1/embeddings';
  const stream = !embed && bool(body.stream, !open);
  for (const key of ['images', 'suffix', 'template', 'context', 'think']) {
    if (body[key] !== undefined && body[key] !== false && body[key] !== null && body[key] !== '')
      bad('Unsupported field ' + key);
  }
  const opts = { ...model.parameters, ...options(body.options) };
  if (open) {
    if (body.n !== undefined && body.n !== 1) bad('Expected n = 1');
    for (const k of ['temperature', 'top_p', 'seed', 'frequency_penalty', 'presence_penalty']) {
      if (body[k] !== undefined) Object.assign(opts, { [k]: body[k] });
    }
    if (body.max_tokens !== undefined || body.max_completion_tokens !== undefined)
      opts.num_predict = (body.max_completion_tokens ?? body.max_tokens) as number;
    if (body.stop != null)
      opts.stop = typeof body.stop === 'string' ? [body.stop] : (body.stop as string[]);
    validateOptions(opts);
  }
  const job: Job = {
    options: opts,
    system: body.system === undefined ? model.system : string(body.system, 'system'),
  };
  if (!embed) generationControls(job, body, open, chat);
  else if (
    ['format', 'response_format', 'tools', 'tool_choice', 'logprobs', 'top_logprobs'].some(
      (k) => body[k] != null,
    )
  )
    bad('Generation controls require chat or generate');
  let order: number[] | undefined;
  if (embed) {
    const input = legacy ? body.prompt : body.input;
    const inputs = path === '/api/embed' && input === '' ? [] : embeddingInputs(input, open);
    order = groupInputs(job, inputs);
    job.truncate = bool(body.truncate, !Array.isArray(inputs[0]));
    if (body.dimensions !== undefined) job.dimensions = body.dimensions as number;
    if (
      open &&
      body.encoding_format !== undefined &&
      body.encoding_format !== 'float' &&
      body.encoding_format !== 'base64'
    )
      bad('Invalid encoding_format');
    if (open && body.encoding_format === 'base64') job.base64 = true;
  } else if (chat) job.messages = parseMessages(body.messages);
  else {
    job.prompt = string(body.prompt ?? '', 'prompt');
    job.raw = bool(body.raw, open);
    if (job.raw && body.system !== undefined) bad('Raw prompts include their own system text');
  }
  const id = (chat ? 'chatcmpl-' : 'cmpl-') + randomUUID();
  const created = Math.floor(Date.now() / 1000);
  const name = String(body.model ?? body.name);
  const base = () => ({ model: name, created_at: new Date().toISOString() });
  const output = (text: string, calls?: ToolCall[], scores?: Logprob[]) => ({
    ...(chat
      ? { message: { role: 'assistant', content: text, ...(calls ? { tool_calls: calls } : {}) } }
      : { response: text }),
    ...(scores ? { logprobs: scores } : {}),
  });
  const completion = {
    id,
    created,
    model: name,
    object: chat ? (stream ? 'chat.completion.chunk' : 'chat.completion') : 'text_completion',
  };
  function send(value: unknown) {
    if (res.destroyed) return;
    if (!res.headersSent)
      res.writeHead(200, {
        'content-type': open ? 'text/event-stream' : 'application/x-ndjson',
        'cache-control': 'no-cache',
      });
    res.write((open ? 'data: ' : '') + JSON.stringify(value) + (open ? '\n\n' : '\n'));
  }
  let text = '',
    first = true,
    offset = 0;
  // A character may span tokens and SSE events. Count it only when its
  // last byte arrives, so every fragment points at the same code point.
  let decoder: TextDecoder | undefined;
  function textOffset(row: Logprob) {
    const at = offset;
    decoder ??= new TextDecoder();
    offset += Array.from(decoder.decode(Uint8Array.from(row.bytes), { stream: true })).length;
    return at;
  }
  let calls: ToolCall[] | undefined;
  const scores: Logprob[] = [];
  const result = await runtime.run(model, job, keepAlive(body.keep_alive), signal, (chunk) => {
    if (chunk.calls) calls = chunk.calls;
    if (!stream) {
      text += chunk.text;
      if (chunk.logprobs) scores.push(...chunk.logprobs);
    } else if (open) {
      const part = chat
        ? {
            delta: {
              ...(first ? { role: 'assistant' } : {}),
              ...(chunk.calls ? { tool_calls: openCalls(chunk.calls, true) } : { content: chunk.text }),
            },
          }
        : { text: chunk.text };
      const prob = chunk.logprobs ? openScores(chat, chunk.logprobs, textOffset) : {};
      send({ ...completion, choices: [{ index: 0, ...part, ...prob, finish_reason: null }] });
      first = false;
    } else send({ ...base(), ...output(chunk.text, chunk.calls, chunk.logprobs), done: false });
  });
  signal.throwIfAborted();
  const total_duration = Number(process.hrtime.bigint() - started);
  const prompt_tokens = result.prompt_eval_count ?? 0,
    completion_tokens = result.eval_count ?? 0;
  const usage = { prompt_tokens, completion_tokens, total_tokens: prompt_tokens + completion_tokens };
  if (embed) {
    const unique = result.embeddings!;
    const embeddings = order ? order.map((index) => unique[index]) : unique;
    if (legacy) return json(res, { embedding: embeddings[0] });
    if (open)
      return json(res, {
        object: 'list',
        model: name,
        data: embeddings.map((embedding, index) => ({ index, object: 'embedding', embedding })),
        usage: { prompt_tokens, total_tokens: prompt_tokens },
      });
    return json(res, { model: name, ...result, embeddings, total_duration });
  }
  if (open) {
    const finish_reason = calls ? 'tool_calls' : result.done_reason === 'length' ? 'length' : 'stop';
    const part = chat
      ? stream
        ? { delta: first ? { role: 'assistant', content: '' } : {} }
        : {
            message: {
              role: 'assistant',
              content: calls ? null : text,
              ...(calls ? { tool_calls: openCalls(calls, false) } : {}),
            },
          }
      : { text };
    const last = {
      ...completion,
      choices: [
        {
          index: 0,
          ...part,
          ...(!stream && job.logprobs ? openScores(chat, scores, textOffset) : {}),
          finish_reason,
        },
      ],
    };
    if (!stream) return json(res, { ...last, usage });
    send(last);
    if ((body.stream_options as Body)?.include_usage) send({ ...completion, choices: [], usage });
    res.end('data: [DONE]\n\n');
  } else {
    const last = {
      ...base(),
      ...output(text, stream ? undefined : calls, !stream && job.logprobs ? scores : undefined),
      done: true,
      ...result,
      total_duration,
    };
    if (!stream) return json(res, last);
    send(last);
    res.end();
  }
}

export async function startServer(config: ServerOptions = {}) {
  const store = config.store ?? new ModelStore();
  const threads = validateThreads(config.threads ?? Math.min(4, availableParallelism()));
  if (config.quantized !== undefined && !['packed', 'float32'].includes(config.quantized))
    throw Error('Expected quantized storage to be packed or float32');
  const runtime = new Runtime(store, config.maxWeightBytes ?? 4 * 1024 ** 3, threads, config.quantized);
  const controllers = new Set<AbortController>();
  async function route(req: IncomingMessage, res: ServerResponse, signal: AbortSignal) {
    const path = req.url!.split('?')[0],
      method = req.method;
    const origin = req.headers.origin;
    if (origin) {
      let host;
      try {
        host = new URL(origin).hostname;
      } catch {}
      if (!['localhost', '127.0.0.1', '[::1]'].includes(host ?? ''))
        throw new HttpError(403, 'Local origins only');
      res.setHeader('access-control-allow-origin', origin);
      res.setHeader('vary', 'Origin');
    }
    if (method === 'OPTIONS') {
      res.writeHead(204, {
        'access-control-allow-methods': 'GET, POST, DELETE, HEAD',
        'access-control-allow-headers': 'Content-Type, Authorization',
      });
      res.end();
      return;
    }
    if ((method === 'GET' || method === 'HEAD') && path === '/') {
      res.end('Ollama is running');
      return;
    }
    if (method === 'GET') {
      if (path === '/api/version') return json(res, { version: pkg.version });
      if (path === '/api/tags') return json(res, { models: await store.list() });
      if (path === '/api/ps') return json(res, { models: runtime.list() });
      if (path === '/v1/models')
        return json(res, { object: 'list', data: (await store.list()).map(openModel) });
      if (path.startsWith('/v1/models/'))
        return json(res, openModel(await store.get(decodeURIComponent(path.slice(11)))));
    }
    if (path.startsWith('/api/blobs/')) {
      const hash = path.slice(11);
      if (method === 'HEAD') {
        res.writeHead((await store.has(hash)) ? 200 : 404);
        res.end();
        return;
      }
      if (method === 'POST') {
        await store.put(req, hash, signal);
        res.writeHead(201);
        res.end();
        return;
      }
    }
    if (path === '/api/delete' && method === 'DELETE') {
      const body = await read(req);
      const removed = await store.get(string(body.model ?? body.name, 'model'));
      await store.delete(removed.name);
      await runtime.retire(removed);
      res.end();
      return;
    }
    if (method !== 'POST') throw new HttpError(404, 'Unknown endpoint');
    const body = await read(req);
    if (path === '/api/copy') {
      await store.copy(string(body.source, 'source'), string(body.destination, 'destination'));
      res.end();
      return;
    }
    const name = modelName(string(body.model ?? body.name, 'model'));
    if (path === '/api/show') return json(res, await store.show(name, bool(body.verbose, false)));
    if (path === '/api/pull' || path === '/api/create') {
      const stream = bool(body.stream, true);
      const update = (event: Progress) => {
        if (!stream || res.destroyed) return;
        if (!res.headersSent) res.writeHead(200, { 'content-type': 'application/x-ndjson' });
        res.write(JSON.stringify(event) + '\n');
      };
      if (path === '/api/pull') await store.pull(name, update, signal);
      else {
        if (body.quantize || body.template || body.adapters || body.messages)
          bad('Expected GGUF files or an existing model with system and parameters');
        if ((body.from === undefined) === (body.files === undefined))
          bad('Choose exactly one of from or files');
        const parent = body.from === undefined ? undefined : await store.get(string(body.from, 'from'));
        const files = parent ? [parent.blob] : Object.values(object(body.files));
        if (files.length !== 1) bad('Expected one GGUF file');
        const system = body.system === undefined ? parent?.system : string(body.system, 'system');
        await store.create(
          name,
          string(files[0], 'digest'),
          {
            system,
            parameters: { ...parent?.parameters, ...options(body.parameters) },
            template: parent?.template,
            license: parent?.license,
          },
          parent?.name,
        );
        update({ status: 'success' });
      }
      if (stream) res.end();
      else json(res, { status: 'success' });
      return;
    }
    if (
      [
        '/api/generate',
        '/api/chat',
        '/api/embed',
        '/api/embeddings',
        '/v1/chat/completions',
        '/v1/completions',
        '/v1/embeddings',
      ].includes(path)
    )
      return inference(path, body, await store.get(name), runtime, res, signal);
    throw new HttpError(404, 'Unknown endpoint');
  }
  const server = createServer((req, res) => {
    const controller = new AbortController();
    controllers.add(controller);
    res.once('close', () => {
      if (!res.writableFinished) controller.abort();
    });
    route(req, res, controller.signal)
      .catch((e) => {
        if (res.destroyed || res.writableEnded) return;
        const open = req.url?.startsWith('/v1/');
        const status = e instanceof HttpError ? e.status : e.code ? 500 : 400;
        const message = status === 500 ? 'Internal server error' : e.message;
        const value = { error: open ? { message, type: 'invalid_request_error' } : message };
        if (res.headersSent)
          res.end((open ? 'data: ' : '') + JSON.stringify(value) + (open ? '\n\n' : '\n'));
        else json(res, value, status);
      })
      .finally(() => controllers.delete(controller));
  });
  const host = config.host ?? '127.0.0.1';
  server.listen(config.port ?? 11434, host);
  await once(server, 'listening');
  const address = server.address();
  if (!address || typeof address === 'string') throw Error('Expected TCP address');
  let closing: Promise<void> | undefined;
  function close() {
    return (closing ??= (async () => {
      for (const controller of controllers) controller.abort();
      const stopped = new Promise<void>((resolve) => server.close(() => resolve()));
      server.closeAllConnections();
      await Promise.all([stopped, runtime.close()]);
    })());
  }
  return {
    url: 'http://' + (host.includes(':') ? '[' + host + ']' : host) + ':' + address.port,
    close,
    [Symbol.asyncDispose]: close,
  };
}
