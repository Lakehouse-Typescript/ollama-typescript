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

test('packed mixed-format GGML projections match dense scoring across worker and tile boundaries', async (t) => {
  const { readFileSync } = await import('node:fs');
  const { selectedLogits } = await import('../dist/engine/math.js');
  const { rowOf, layouts } = await import('../dist/engine/weights.js');
  const vectors = JSON.parse(readFileSync(new URL('./quant-vectors.json', import.meta.url)));
  const cols = 256;
  const parts = [], values = [];
  for (const [key, [hex]] of Object.entries(vectors)) {
    const type = Number(key);
    const [block, stride] = layouts.get(type);
    if (block === 1) continue;
    const length = cols * 71;
    const data = Buffer.alloc(length / block * stride).fill(Buffer.from(hex, 'hex'));
    const bytes = new Uint8Array(new SharedArrayBuffer(data.length));
    bytes.set(data);
    parts.push({ data: bytes, type, length });
    values.push(decode(data, type));
  }
  parts.splice(1, 0, shared(cols * 5));
  values.splice(1, 0, parts[1]);
  const length = parts.reduce((sum, v) => sum + v.length, 0);
  const w = { parts, length }, dense = new Float32Array(length);
  let at = 0;
  for (const v of values) {
    dense.set(v, at);
    at += v.length;
  }
  const bias = shared(length / cols);
  const pool = createProjector([w, bias], 4);
  t.after(() => pool.close());
  for (const count of [1, 2, 4, 7]) {
    const xs = Array.from({ length: count }, () => shared(cols));
    const reference = projectBatch(dense, xs, bias);
    assert.deepEqual(projectBatch(w, xs, bias), reference);
    assert.deepEqual(pool.project(w, xs, bias), reference);
  }
  const ids = [0, 70, 71, 75, 76, 255, 256, length / cols - 1];
  for (const id of ids) assert.deepEqual(rowOf(w, id, cols), dense.slice(id * cols, (id + 1) * cols));
  assert.deepEqual(selectedLogits(w, shared(cols), ids), selectedLogits(dense, shared(cols), ids));
});

test('packed load checks actual storage before allocating and preserves dense mode', async (t) => {
  const { writeFileSync } = await import('node:fs');
  const { setup } = await import('./fixture.mjs');
  const { loadWeights } = await import('../dist/engine/gguf.js');
  const { file } = await setup(t);
  const data = Buffer.alloc(96 + 68);
  data.write('GGUF');
  data.writeUInt32LE(3, 4);
  data.writeBigUInt64LE(1n, 8);
  data.writeBigUInt64LE(1n, 24);
  data.write('w', 32);
  data.writeUInt32LE(2, 33);
  data.writeBigUInt64LE(32n, 37);
  data.writeBigUInt64LE(2n, 45);
  data.writeUInt32LE(8, 53);
  // The 65-byte header is aligned to the next 32-byte boundary.
  for (const pos of [96, 130]) {
    data.writeUInt16LE(0x3c00, pos);
    data.fill(3, pos + 2, pos + 34);
  }
  writeFileSync(file, data);
  const packed = loadWeights(file, 68, true, undefined, true);
  const w = packed.matrix('w', 32, 2);
  assert.equal(packed.weightBytes, 68);
  assert.ok(w.parts[0].data.buffer instanceof SharedArrayBuffer);
  assert.deepEqual([...projectBatch(w, [new Float32Array(32).fill(1)])[0]], [96, 96]);
  assert.throws(() => loadWeights(file, 67, true, undefined, true), /weight memory limit/);
  assert.throws(() => loadWeights(file, 68), /weight memory limit/);
  assert.equal(loadWeights(file, 256).weightBytes, 256);
  assert.throws(() => loadModel(file, undefined, 1, { quantized: 'bad' }), /packed or float32/);
  await assert.rejects(startServer({ port: 0, quantized: 'bad' }), /packed or float32/);
});
