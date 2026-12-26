import assert from 'node:assert/strict';
import { once } from 'node:events';
import { createServer } from 'node:http';
import { test } from 'node:test';
import { Ollama } from '../dist/client.js';

const request = { model: 'tiny', stream: true };

function openResponse(data = '', cancel = () => {}) {
  const response = new Response(
    new ReadableStream({
      start(controller) {
        if (data) controller.enqueue(Buffer.from(data));
      },
      cancel,
    }),
  );
  return { client: new Ollama({ fetch: async () => response }), body: response.body };
}

test('return and throw cancel an unread response exactly once', async () => {
  for (const method of ['return', 'throw']) {
    let cancellations = 0;
    const { client, body } = openResponse('', () => cancellations++);
    const stream = await client.generate(request);
    if (method === 'return') assert.deepEqual(await stream.return(42), { done: true, value: 42 });
    else await assert.rejects(stream.throw(Error('stop')), /stop/);
    await stream.return();
    assert.equal(cancellations, 1);
    assert.equal(body.locked, false);
  }
});

test('return interrupts stalled HTTP reads and disconnects the client', { timeout: 5000 }, async (t) => {
  const disconnected = Promise.withResolvers();
  const server = createServer((req, res) => {
    req.resume();
    res.on('close', disconnected.resolve);
    res.write('{"response":"hello","done":false}\n');
  });
  server.listen(0, '127.0.0.1');
  await once(server, 'listening');
  t.after(() => {
    server.close();
    server.closeAllConnections();
  });
  const client = new Ollama({ host: 'http://127.0.0.1:' + server.address().port });
  const stream = await client.generate(request);
  assert.equal((await stream.next()).value.response, 'hello');
  const pending = [stream.next(), stream.next(), stream.return()];
  for (const result of await Promise.all(pending)) assert.equal(result.done, true);
  await disconnected.promise;
});

test('terminal records release the body before the caller asks for another record', async () => {
  for (const method of ['generate', 'chat', 'pull', 'create']) {
    const final = ['pull', 'create'].includes(method) ? { status: 'success' } : { done: true };
    const { client, body } = openResponse(JSON.stringify(final) + '\n{"error":"late"}\n');
    const stream = await client[method](request);
    assert.deepEqual(await stream.next(), { done: false, value: final });
    assert.equal(body.locked, false, method);
    assert.equal((await stream.next()).done, true);
  }
});

test('abort discards buffered records and preserves the signal reason', async () => {
  const controller = new AbortController();
  const { client, body } = openResponse('{"done":false}\n{"done":true}\n');
  const stream = await client.chat({ ...request, messages: [], signal: controller.signal });
  await stream.next();
  controller.abort(Error('cancelled chat'));
  await assert.rejects(stream.next(), (e) => e === controller.signal.reason);
  assert.equal(body.locked, false);
});

test('a stalled transport cleanup cannot delay cancellation or mask a stream error', async () => {
  for (const data of ['', '{"error":"failed"}\n']) {
    const { client, body } = openResponse(data, () => new Promise(() => {}));
    const stream = await client.pull(request);
    const pending = stream.next();
    if (data) await assert.rejects(pending, /failed/);
    else {
      await stream.return();
      assert.equal((await pending).done, true);
    }
    assert.equal(body.locked, false);
  }
});
