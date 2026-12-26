import assert from 'node:assert/strict';
import { test } from 'node:test';
import { startServer, loadModel } from '../dist/index.js';
import { projectBatch } from '../dist/engine/math.js';
import { createProjector } from '../dist/engine/parallel.js';
import { decode } from '../dist/engine/weights.js';

function shared(length) {
  const data = new Float32Array(new SharedArrayBuffer(length * 4));
  for (let i = 0; i < length; i++) data[i] = Math.sin(i * 0.01);
  return data;
}

test('shared projections preserve row order, bias, tails and previous results', (t) => {
  const w = shared(513 * 577),
    bias = shared(577);
  const other = shared(577 * 513);
  const pool = createProjector([w, bias, other], 4);
  t.after(() => pool.close());
  const saved = [];
  for (const batch of [16, 7, 1, 2, 9, 4, 3, 1]) {
    const xs = Array.from({ length: batch }, (_, i) =>
      Float32Array.from({ length: 513 }, (_, j) => Math.cos(i + j)),
    );
    const result = pool.project(w, xs, bias);
    const reference = projectBatch(w, xs, bias);
    saved.push([result, reference]);
    assert.deepEqual(pool.project(other, result), projectBatch(other, reference));
  }
  for (const [actual, expected] of saved) assert.deepEqual(actual, expected);
  pool.close();
  pool.close();
  assert.deepEqual(pool.project(w, [shared(513)]), projectBatch(w, [shared(513)]));
});

test('dense weights decode unaligned input into private or shared buffers', () => {
  for (const [type, hex] of [
    [1, '003c00c00100007c017c'],
    [0, '0000803f000000c000000080'],
  ]) {
    const bytes = Buffer.from('ff' + hex, 'hex').subarray(1);
    const data = decode(bytes, type, true);
    assert.ok(data.buffer instanceof SharedArrayBuffer);
    assert.deepEqual(data, decode(bytes, type));
    assert.deepEqual([...data], type === 1 ? [1, -2, 2 ** -24, Infinity, NaN] : [1, -2, -0]);
  }
});

test('thread limits are validated before loading weights or listening', async () => {
  for (const threads of [-1, 0, 2.2, NaN, Infinity, 33]) {
    assert.throws(() => loadModel('unused', undefined, threads), /threads/);
    await assert.rejects(startServer({ port: 0, threads }), /threads/);
  }
});

test('long encoder batches split on four-token boundaries in either direction', (t) => {
  const w = shared(65 * 4097);
  const pool = createProjector([w], 3);
  t.after(() => pool.close());
  for (const width of [65, 4097]) {
    const inputs = Array.from({ length: 67 }, (_, i) =>
      Float32Array.from({ length: width }, (_, j) => Math.cos(i + j)),
    );
    assert.deepEqual(pool.project(w, inputs), projectBatch(w, inputs));
  }
});

test('mixed projection batches retain each input’s tail reduction order', (t) => {
  const w = shared(513 * 577);
  const pool = createProjector([w], 4);
  t.after(() => pool.close());
  const inputs = Array.from({ length: 29 }, (_, i) =>
    Float32Array.from({ length: 513 }, (_, j) => Math.cos(i + j)),
  );
  for (const lengths of [[3, 7, 4, 6, 9], [1, 13, 8, 7], [29]]) {
    const tails = new Uint8Array(inputs.length);
    let first = 0;
    const expected = lengths.flatMap((len) => {
      const start = first;
      first += len;
      tails.fill(1, first - (len % 4), first);
      return projectBatch(w, inputs.slice(start, first));
    });
    assert.deepEqual(pool.project(w, inputs, undefined, tails), expected);
    assert.deepEqual(pool.project(w, inputs), projectBatch(w, inputs));
  }
});

test('paired-row decode preserves float32 results across worker tiles and sparse rows', async (t) => {
  const { selectedLogits } = await import('../dist/engine/math.js');
  const columns = 896,
    rows = 259;
  const w = shared(columns * rows),
    bias = shared(rows);
  const pool = createProjector([w, bias], 4);
  t.after(() => pool.close());
  const x = Float32Array.from({ length: columns }, (_, j) => Math.cos(j / 13));
  const [scores] = pool.project(w, [x], bias);
  const sparse = selectedLogits(w, x, [0, 3, 4, 63, 128, 257, 258]);
  for (let i = 0; i < rows; i++) {
    const lanes = [0, 0, 0, 0];
    for (let j = 0; j < columns; j++) lanes[j % 4] += x[j] * w[i * columns + j];
    const sum = lanes[0] + lanes[1] + lanes[2] + lanes[3];
    assert.equal(scores[i], Math.fround(sum + bias[i]));
    assert.equal(sparse[i], [0, 3, 4, 63, 128, 257, 258].includes(i) ? Math.fround(sum) : -Infinity);
  }
});

test('nonadjacent tail tokens keep four-lane sums across worker tiles', (t) => {
  const width = 512,
    rows = 517;
  const w = shared(width * rows),
    bias = shared(rows);
  w.fill(0);
  // Sequential sums lose the small term. The four-lane tail cancels
  // the two large terms first, then adds the small one.
  for (let i = 0; i < rows; i++) w.set([2 ** 60, 1, 0, 0, -(2 ** 60)], i * width);
  const pool = createProjector([w, bias], 4);
  t.after(() => pool.close());
  const xs = Array.from({ length: 15 }, (_, i) => new Float32Array(width).fill(i + 1));
  const tails = new Uint8Array(xs.length);
  for (const index of [4, 9, 14]) tails[index] = 1;
  const expected = xs.map((_, i) => bias.map((v) => v + (tails[i] ? i + 1 : 0)));
  assert.deepEqual(projectBatch(w, xs, bias, tails), expected);
  assert.deepEqual(pool.project(w, xs, bias, tails), expected);
});
