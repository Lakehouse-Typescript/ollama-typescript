import assert from 'node:assert/strict';
import { test } from 'node:test';
import { setup } from './fixture.mjs';

const model = 'tiny';
const rows = { 97: [1, -2, 3, 4], 98: [-1, 2, 5, 3], 0: [3, -4, 1, 2] };

test('token batches preserve indices, full dimensions and usage across embedding routes', async (t) => {
  const { post, client } = await setup(t, {}, 128, 'a', rows);
  async function read(input, extra) {
    const response = await post('/v1/embeddings', { model, input, ...extra });
    assert.equal(response.status, 200);
    return response.json();
  }

  const text = ['a', 'ab', 'a', 'b', 'ab'];
  const tokens = [[97], [97, 98], [97], [98], [97, 98]];
  const original = await read(text);
  const vectors = original.data.map((row) => row.embedding);
  assert.deepEqual(original.usage, { prompt_tokens: 7, total_tokens: 7 });
  assert.deepEqual(
    original.data.map((row) => row.index),
    [0, 1, 2, 3, 4],
  );
  assert.notDeepEqual(vectors[0], vectors[1]);
  assert.deepEqual(vectors[0], vectors[2]);
  assert.deepEqual(vectors[1], vectors[4]);
  assert.deepEqual(await read(tokens), original);
  assert.deepEqual((await read([97, 98])).data[0].embedding, vectors[1]);
  assert.deepEqual(await read(tokens, { dimensions: 4 }), original);
  assert.ok((await read([0])).data[0].embedding[0] > 0);

  const native = await client.embed({ model, input: text });
  assert.deepEqual(native.embeddings, vectors);
  assert.equal(native.prompt_eval_count, 7);
  native.embeddings[0][0] = 123;
  assert.deepEqual(native.embeddings[2], vectors[2]);

  const reduced = await read(tokens, { dimensions: 3 });
  const encoded = await read(tokens, { dimensions: 3, encoding_format: 'base64' });
  for (const [i, row] of encoded.data.entries()) {
    const vector = reduced.data[i].embedding;
    assert.equal(row.index, i);
    assert.ok(Math.abs(Math.hypot(...vector) - 1) < 1e-6);
    const bytes = Buffer.from(row.embedding, 'base64');
    assert.equal(bytes.length, 12);
    assert.deepEqual(
      vector.map(Math.fround),
      [0, 4, 8].map((offset) => bytes.readFloatLE(offset)),
    );
  }
});

test('token context and vocabulary checks preserve a warm model and the native text API', async (t) => {
  const { post, client } = await setup(t, {}, 128, 'a', rows);
  const read = (input, extra) => post('/v1/embeddings', { model, input, ...extra });
  const ids = [97, 98, 97];
  const expected = await (await read([97, 98])).json();
  const resident = await client.ps();
  for (const input of [[], [[]], [97, 'a'], [[97], 'b'], ['a', [98]], [[1.5]], [[97], [-1]], [258], [[true]]])
    assert.equal((await read(input)).status, 400);
  assert.equal((await read(ids, { encoding_format: ['base64'] })).status, 400);
  assert.equal((await read(Array(1025).fill([97]))).status, 400);
  assert.equal((await read(ids, { options: { num_ctx: 2 } })).status, 400);
  assert.equal((await read([97, 98, 258], { options: { num_ctx: 2 }, truncate: true })).status, 400);
  assert.equal((await post('/api/embed', { model, input: ids })).status, 400);
  assert.deepEqual(await client.ps(), resident);

  const result = await (await read([ids, ids], { options: { num_ctx: 2 }, truncate: true })).json();
  assert.equal(result.usage.total_tokens, 4);
  assert.deepEqual(
    result.data.map((r) => r.embedding),
    [expected.data[0].embedding, expected.data[0].embedding],
  );
});
