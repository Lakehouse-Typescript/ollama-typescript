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
