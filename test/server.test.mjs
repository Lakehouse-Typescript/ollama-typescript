import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { createServer } from 'node:http';
import { once } from 'node:events';
import { setTimeout as delay } from 'node:timers/promises';
import { execFile } from 'node:child_process';
import { promisify } from 'node:util';
import { writeFile, readdir } from 'node:fs/promises';
import { join } from 'node:path';
import pkg from '../package.json' with { type: 'json' };
import { Ollama, OllamaError, ModelStore } from '../dist/index.js';
import { fixture, setup } from './fixture.mjs';

const model = 'tiny',
  options = { temperature: 0, num_predict: 4 };
const req = { model, prompt: 'hello', options };
const digest = (b) => 'sha256:' + createHash('sha256').update(b).digest('hex');

test('model lifecycle through the typed client', async (t) => {
  const { client } = await setup(t);
  assert.equal((await client.version()).version, pkg.version);
  const { models } = await client.list();
  assert.equal(models[0].name, 'tiny:latest');
  const info = await client.show({ model });
  assert.deepEqual(info.model_info['tokenizer.ggml.tokens'], []);
  assert.equal(
    (await client.show({ model, verbose: true })).model_info['tokenizer.ggml.tokens'].length,
    258,
  );
  await client.copy({ source: model, destination: 'Test/other:1' });
  await client.delete({ model });
  await assert.rejects(client.show({ model }), (e) => e instanceof OllamaError && e.status === 404);
  await client.create({ model, from: 'test/other:1', system: 'hi', parameters: options });
  assert.equal((await client.show({ model })).system, 'hi');
  assert.equal((await client.generate({ model, prompt: 'x' })).response, 'aaaa');
  assert.equal((await client.ps()).models.length, 1);
  assert.equal((await client.generate({ model, keep_alive: 0 })).done_reason, 'unload');
  assert.deepEqual((await client.ps()).models, []);
});
test('verified blob upload, rejected mismatches and atomic tag creation', async (t) => {
  const { client, dir } = await setup(t);
  const data = fixture('qwen2'),
    hash = digest(data);
  assert.equal(await client.hasBlob(hash), false);
  await assert.rejects(client.createBlob(hash, new Blob(['bad'])), /checksum/);
  assert.equal(await client.hasBlob(hash), false);
  await client.createBlob(hash, new Blob([data]));
  assert.equal(await client.hasBlob(hash), true);
  const results = await Array.fromAsync(
    await client.create({ model, files: { 'file.gguf': hash }, stream: true }),
  );
  assert.equal(results.at(-1).status, 'success');
  assert.equal((await client.show({ model })).details.family, 'qwen2');
  assert.ok((await readdir(join(dir, 'blobs'))).every((e) => e.startsWith('sha256-')));
});
test('chat, generate, worker reuse, concurrency and idle expiry', async (t) => {
  const { client } = await setup(t);
  const stream = await client.chat({
    model,
    stream: true,
    messages: [{ role: 'user', content: 'Hi' }],
    options,
  });
  const chunks = await Array.fromAsync(stream);
  assert.equal(chunks.length, 5);
  assert.equal(chunks.at(-1).done_reason, 'length');
  assert.equal(chunks.map((x) => x.message.content).join(''), 'aaaa');
  const results = await Promise.all(
    [1, 2, 3].map((n) => client.generate({ ...req, options: { ...options, num_predict: n } })),
  );
  assert.deepEqual(
    results.map((x) => x.response),
    ['a', 'aa', 'aaa'],
  );
  assert.equal((await client.generate({ ...req, keep_alive: '10ms' })).eval_count, 4);
  await delay(50);
  assert.deepEqual((await client.ps()).models, []);
});
test('batch embeddings, dimensions and truncation', async (t) => {
  const { client } = await setup(t);
  for (const input of ['', []]) assert.deepEqual((await client.embed({ model, input })).embeddings, []);
  assert.deepEqual((await client.embed({ model, input: [''] })).embeddings, [[]]);
  const r = await client.embed({ model, input: ['abc', 'def'], dimensions: 2 });
  assert.equal(r.prompt_eval_count, 6);
  assert.equal(r.embeddings.length, 2);
  assert.equal(r.embeddings[0].length, 2);
  assert.ok(Math.abs(Math.hypot(...r.embeddings[0]) - 1) < 1e-6);
  await assert.rejects(client.embed({ model, input: 'a'.repeat(150), truncate: false }), /context/);
  assert.equal((await client.embeddings({ model, prompt: 'hi' })).embedding.length, 4);
});
test('rejected embeddings preserve the resident model, context and expiry', async (t) => {
  const { client, post, store } = await setup(t);
  const blob = t.mock.method(store, 'blob');
  await client.copy({ source: model, destination: 'alias' });
  await client.generate({ model, keep_alive: -1, options: { num_ctx: 16 } });
  const resident = await client.ps();
  const response = await post('/v1/embeddings', { model: 'alias', input: 'abc', dimensions: 5 });
  assert.equal(response.status, 400);
  assert.equal((await response.json()).error.message, 'Invalid embedding dimensions');
  assert.deepEqual(await client.ps(), resident);

  await assert.rejects(
    client.embed({ model, input: ['ok', 'too long'], options: { num_ctx: 4 }, truncate: false }),
    { status: 400, message: 'Input exceeds the context length' },
  );
  assert.deepEqual(await client.ps(), resident);
  assert.equal((await client.generate(req)).response, 'aaaa');
  assert.equal(blob.mock.callCount(), 1);
});

test('a rejected cold embedding leaves no resident worker', async (t) => {
  const { client } = await setup(t);
  await assert.rejects(client.embed({ model, input: 'hi', dimensions: 5 }), { status: 400 });
  assert.deepEqual((await client.ps()).models, []);
});
test('incomplete JSON keeps the worker available for a retry unless explicitly unloaded', async (t) => {
  const { client, store } = await setup(t);
  const blob = t.mock.method(store, 'blob');
  await client.generate({ model, keep_alive: -1 });
  const short = { ...req, format: { const: 'Paris' }, options: { num_predict: 1 }, keep_alive: -1 };
  await assert.rejects(client.generate(short), { status: 400, message: /incomplete/ });
  assert.equal((await client.ps()).models[0]?.expires_at, '9999-12-31T23:59:59Z');
  const stream = await client.generate({ ...short, stream: true });
  await assert.rejects(Array.fromAsync(stream), /incomplete/);
  const retry = await client.generate({ ...short, options: { num_predict: 12 } });
  assert.equal(JSON.parse(retry.response), 'Paris');
  assert.equal(blob.mock.callCount(), 1);
  await assert.rejects(client.generate({ ...short, keep_alive: 0 }), /incomplete/);
  assert.deepEqual((await client.ps()).models, []);
});

test('OpenAI-compatible completions, SSE, embeddings and models', async (t) => {
  const { server, post } = await setup(t);
  const get = async (path) => (await fetch(server.url + path)).json();
  assert.equal((await get('/v1/models')).data[0].id, 'tiny:latest');
  assert.equal((await get('/v1/models/tiny')).id, 'tiny:latest');
  const r = await (
    await post('/v1/completions', { model, prompt: 'hello', temperature: 0, max_tokens: 3 })
  ).json();
  assert.equal(r.choices[0].text, 'aaa');
  assert.equal(r.usage.total_tokens, 8);
  const chat = await post('/v1/chat/completions', {
    model,
    messages: [{ role: 'user', content: 'hi' }],
    max_tokens: 2,
    temperature: 0,
    stream: true,
    stream_options: { include_usage: true },
  });
  const lines = (await chat.text()).trim().split('\n\n');
  assert.equal(lines.pop(), 'data: [DONE]');
  const data = lines.map((x) => JSON.parse(x.slice(6)));
  assert.equal(data[0].choices[0].delta.role, 'assistant');
  assert.equal(data.at(-1).usage.completion_tokens, 2);
  const embedding = await (
    await post('/v1/embeddings', { model, input: 'abc', encoding_format: 'base64' })
  ).json();
  assert.equal(Buffer.from(embedding.data[0].embedding, 'base64').length, 16);
});
test('validation rejects malformed requests and preserves the server', async (t) => {
  const { client, post, server } = await setup(t);
  for (const bad of ['..', 'a:../b', '../x', 'a//b', 'a:b:c', '', '/etc/passwd'])
    await assert.rejects(client.show({ model: bad }), (e) => e.status === 400);
  for (const body of [
    { ...req, stream: 'yes' },
    { ...req, options: { temperature: null } },
    { ...req, images: ['data'] },
    { ...req, format: 'yaml' },
    null,
    [],
  ])
    assert.equal((await post('/api/generate', body)).status, 400);
  assert.equal(
    (await post('/api/chat', { model, messages: [{ role: 'tool', content: '' }] })).status,
    400,
  );
  assert.equal(
    (await fetch(server.url + '/', { headers: { Origin: 'https://example.org' } })).status,
    403,
  );
  assert.equal((await fetch(server.url + '/api/chat', { method: 'POST', body: '{' })).status, 400);
  assert.equal((await client.generate(req)).response, 'aaaa');
});
test('memory limit reports a worker error and keeps management available', async (t) => {
  const { client } = await setup(t, { maxWeightBytes: 10 });
  await assert.rejects(client.generate(req), /memory limit/);
  assert.equal((await client.list()).models.length, 1);
});
test('NDJSON handles split Unicode and final lines without a newline', async () => {
  const raw = new TextEncoder().encode('{"response":"🐣","done":false}\n{"response":"","done":true}');
  const client = new Ollama({
    fetch: async () =>
      new Response(
        new ReadableStream({
          start(c) {
            for (const b of raw) c.enqueue(Uint8Array.of(b));
            c.close();
          },
        }),
      ),
  });
  const chunks = await Array.fromAsync(await client.generate({ ...req, stream: true }));
  assert.equal(chunks[0].response, '🐣');
  assert.equal(chunks[1].done, true);
});
test('NDJSON propagates errors, invalid frames and premature EOF', async () => {
  for (const [s, re] of [
    ['{"error":"oops"}', /oops/],
    ['{}\n', /ended/],
    ['nope', /Invalid NDJSON/],
  ]) {
    const client = new Ollama({ fetch: async () => new Response(s) });
    await assert.rejects(Array.fromAsync(await client.generate({ ...req, stream: true })), re);
  }
});
test('exiting the stream cancels its reader', async () => {
  let cancelled = false;
  const client = new Ollama({
    fetch: async () =>
      new Response(
        new ReadableStream({
          start(c) {
            c.enqueue(Buffer.from('{"response":"a","done":false}\n'));
          },
          cancel() {
            cancelled = true;
          },
        }),
      ),
  });
  for await (const c of await client.generate({ ...req, stream: true })) {
    assert.equal(c.response, 'a');
    break;
  }
  await delay(0);
  assert.ok(cancelled);
});
test('registry pull checks hashes, reuses blobs and survives interrupted transfers', async (t) => {
  const { dir } = await setup(t);
  let requests = 0,
    corrupt = false;
  const data = fixture('qwen2'),
    hash = digest(data);
  const registry = createServer((req, res) => {
    if (req.url.endsWith('/manifests/latest'))
      return res.end(
        JSON.stringify({
          layers: [{ mediaType: 'application/vnd.ollama.image.model', digest: hash, size: data.length }],
        }),
      );
    if (req.url.endsWith('/blobs/' + hash)) {
      requests++;
      return res.end(corrupt ? data.subarray(0, 3) : data);
    }
    res.writeHead(404);
    res.end();
  });
  registry.listen(0, '127.0.0.1');
  await once(registry, 'listening');
  t.after(() => registry.close());
  const store = new ModelStore(dir, 'http://127.0.0.1:' + registry.address().port);
  corrupt = true;
  await assert.rejects(store.pull('tiny'), /checksum/);
  assert.equal((await store.get('tiny')).details.family, 'llama');
  corrupt = false;
  const events = [];
  await store.pull('tiny', (e) => events.push(e));
  await store.pull('tiny');
  assert.equal(requests, 2);
  assert.equal(events.at(-1).status, 'success');
  assert.equal((await store.get('tiny')).details.family, 'qwen2');
});
test('CLI imports a local GGUF, runs, copies and deletes it', async (t) => {
  const { dir, server } = await setup(t);
  const cli = async (...args) =>
    (await promisify(execFile)(process.execPath, ['dist/cli.js', '--host', server.url, ...args])).stdout;
  assert.equal((await cli('--version')).trim(), pkg.version);
  const path = join(dir, 'Modelfile');
  await writeFile(
    path,
    'FROM ./tiny.gguf\nSYSTEM "hello"\nPARAMETER temperature 0\nPARAMETER num_predict 2',
  );
  assert.match(await cli('create', 'local', '-f', path), /Created/);
  assert.equal(await cli('run', 'local', 'test'), 'aa\n');
  await cli('cp', 'local', 'backup');
  await cli('rm', 'local');
  assert.match(await cli('list'), /backup:latest/);
  assert.equal(JSON.parse(await cli('embed', 'tiny', 'hi')).length, 4);
});
test('request cancellation and repeated close leave no active worker', async (t) => {
  const { client, server } = await setup(t);
  const controller = new AbortController();
  const pending = client.generate({ ...req, signal: controller.signal });
  controller.abort();
  await assert.rejects(pending, { name: 'AbortError' });
  assert.equal((await client.generate(req)).response, 'aaaa');
  await Promise.all([server.close(), server.close()]);
});
test('signal cancels an active stream and releases the queue', async (t) => {
  const { client } = await setup(t);
  const controller = new AbortController();
  const stream = await client.generate({
    ...req,
    signal: controller.signal,
    raw: true,
    stream: true,
    options: { ...options, num_predict: 100 },
  });
  assert.equal((await stream.next()).value.response, 'a');
  controller.abort();
  await stream.return();
  assert.equal((await client.generate(req)).response, 'aaaa');
});
test('model load, active context and expiry are request scoped', async (t) => {
  const { client } = await setup(t);
  assert.equal(
    (await client.generate({ model, keep_alive: -1, options: { num_ctx: 16 } })).done_reason,
    'load',
  );
  assert.equal((await client.ps()).models[0].context_length, 16);
  await client.generate({ ...req, keep_alive: -1 });
  assert.equal((await client.ps()).models[0].context_length, 128);
  assert.equal((await client.generate({ ...req, keep_alive: 0 })).response, 'aaaa');
  assert.equal((await client.ps()).models.length, 0);
});
test('removing a resident tag retires only that tag and keeps its copies usable', async (t) => {
  const { client } = await setup(t);
  await client.copy({ source: model, destination: 'copy' });
  await client.generate({ model, keep_alive: -1 });
  await client.delete({ model: 'copy' });
  assert.equal((await client.ps()).models.length, 1);
  await client.copy({ source: model, destination: 'copy' });
  await client.delete({ model });
  assert.deepEqual((await client.ps()).models, []);
  assert.equal((await client.generate({ ...req, model: 'copy' })).response, 'aaaa');
});

test('explicit model directory takes priority over TS and upstream environment variables', () => {
  const saved = { ...process.env };
  try {
    delete process.env.OLLAMA_TS_MODELS;
    process.env.OLLAMA_MODELS = 'upstream';
    assert.equal(new ModelStore().root, 'upstream');
    process.env.OLLAMA_TS_MODELS = 'custom';
    assert.equal(new ModelStore().root, 'custom');
    assert.equal(new ModelStore('explicit').root, 'explicit');
  } finally {
    for (const key of ['OLLAMA_TS_MODELS', 'OLLAMA_MODELS']) {
      if (saved[key] === undefined) delete process.env[key];
      else process.env[key] = saved[key];
    }
  }
});
