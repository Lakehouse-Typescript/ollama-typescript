import assert from 'node:assert/strict';
import { execFile } from 'node:child_process';
import { createHash } from 'node:crypto';
import http from 'node:http';
import { syncBuiltinESMExports } from 'node:module';
import { test } from 'node:test';
import { setTimeout as delay } from 'node:timers/promises';
import { promisify } from 'node:util';
import { setup } from './fixture.mjs';

test('interactive CLI preserves proxy paths and queues pasted prompts', async () => {
  const preload = `
    import { Readable } from 'node:stream';
    const input = Readable.from(['first\\nsecond\\n/bye\\n']);
    Object.defineProperty(process, 'stdin', { value: Object.assign(input, { isTTY: true }) });
    globalThis.fetch = async (url, init) => {
      console.error(String(url));
      if (String(url).endsWith('/show')) return Response.json({});
      const content = JSON.parse(init.body).messages.at(-1).content;
      return Response.json({ message: { role: 'assistant', content }, done: true });
    };
  `;
  const { stdout, stderr } = await promisify(execFile)(process.execPath, [
    '--import', 'data:text/javascript,' + encodeURIComponent(preload),
    'dist/cli.js', 'run', 'tiny', '--host', 'https://example.org/ollama',
  ], { timeout: 5000 });
  assert.match(stdout, /first[\s\S]*second/);
  assert.deepEqual(stderr.trim().split('\n'), ['show', 'chat', 'chat'].map(
    endpoint => 'https://example.org/ollama/api/' + endpoint));
});

test('active blob uploads may outlast the HTTP request deadline', async (t) => {
  // Compress the default five-minute deadline to exercise a slow transfer locally.
  const original = http.createServer;
  const mock = t.mock.method(http, 'createServer', (...args) => {
    const listener = args.at(-1);
    const options = args.length === 1 ? {} : args[0];
    const server = original({ ...options, connectionsCheckingInterval: 10 }, listener);
    if (server.requestTimeout === 300_000) server.requestTimeout = 100;
    server.headersTimeout = 80;
    return server;
  });
  syncBuiltinESMExports();
  const { server } = await setup(t);
  mock.mock.restore();
  syncBuiltinESMExports();
  const bytes = Buffer.alloc(10, 65);
  const digest = createHash('sha256').update(bytes).digest('hex');
  async function* upload() {
    for (const byte of bytes) {
      yield Uint8Array.of(byte);
      await delay(35);
    }
  }
  const res = await fetch(server.url + '/api/blobs/sha256:' + digest, {
    method: 'POST', body: upload(), duplex: 'half',
  });
  assert.equal(res.status, 201);
});
