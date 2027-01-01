import assert from 'node:assert/strict';
import { readFileSync, writeFileSync } from 'node:fs';
import { test } from 'node:test';
import { generate, generateParts, inspectGGUF, loadModel } from '../dist/index.js';
import { loadWeights } from '../dist/engine/gguf.js';
import { attention, projectRows } from '../dist/engine/math.js';
import { decode } from '../dist/engine/weights.js';
import { setup } from './fixture.mjs';

// Give the fixture nonzero projections so even a single stale attention row
// changes the next-token distribution.
async function contextualModel(t) {
  const { file } = await setup(t);
  const data = readFileSync(file);
  for (const tensor of inspectGGUF(file).tensors.values()) {
    if (tensor.name.includes('norm')) continue;
    for (let i = 0; i < tensor.bytes; i += 4)
      data.writeFloatLE(Math.sin((tensor.offset + i) * 0.71) / 3, tensor.offset + i);
  }
  writeFileSync(file, data);
  return () => loadModel(file);
}

test('interleaved generators retain their own token history and scores', async (t) => {
  const fresh = await contextualModel(t);
  const model = fresh();
  const options = { temperature: 0, num_predict: 8 };
  const parts = (m, prompt, check) => generateParts(m, prompt, options, { logprobs: true }, check);
  for (const prompts of [['alpha', 'beta'], ['beta', 'alpha']]) {
    const expected = prompts.map((p) => [...parts(fresh(), p)]);
    const streams = prompts.map((p) => parts(model, p));
    const actual = [[], []];
    for (let i = 0; i < Math.max(...expected.map((x) => x.length)); i++) {
      for (const [j, stream] of streams.entries()) {
        const step = stream.next();
        if (!step.done) actual[j].push(step.value);
      }
    }
    assert.deepEqual(actual, expected);
    for (const stream of streams) assert.equal(stream.next().done, true);
  }
  const expected = [...parts(fresh(), 'alpha')];
  assert.ok(expected.length > 1);
  const survivor = parts(model, 'alpha');
  assert.deepEqual(survivor.next().value, expected[0]);
  const early = generate(model, 'beta', options);
  early.next();
  early.return();
  let cancel = false;
  const aborted = parts(model, 'beta', () => { if (cancel) throw Error('cancelled'); });
  aborted.next();
  cancel = true;
  assert.throws(() => aborted.next(), /cancelled/);
  model.embed([2, 4, 6]);
  assert.deepEqual([...survivor], expected.slice(1));
  assert.deepEqual([...parts(model, 'alpha')], expected);
});

test('retries copy raw scores and resume at the first changed token', async (t) => {
  const fresh = await contextualModel(t);
  const m = fresh(),
    ids = [10, 11, 12, 13, 14];
  const prompt = m.logits(ids);
  const first = m.next(25);
  const second = m.next(26);
  m.next(27);
  const expected = [prompt.slice(), first.slice(), second.slice()];
  for (const scores of [prompt, first, second]) scores.fill(-Infinity);
  const cancel = () => {
    throw Error('cancelled');
  };
  assert.throws(() => m.logits(ids, cancel), /cancelled/);
  assert.deepEqual(m.logits(ids), expected[0]);
  assert.throws(() => m.next(25, cancel), /cancelled/);
  assert.deepEqual(m.next(25), expected[1]);
  assert.deepEqual(m.next(26), expected[2]);
  for (const branch of [
    [25, 31, 27],
    [40, 41, 42],
    [25, 26, 27],
  ]) {
    const ref = fresh();
    assert.deepEqual(m.logits(ids), ref.logits(ids));
    for (const id of branch) assert.deepEqual(m.next(id), ref.next(id));
  }
  m.logits(ids);
  const changed = [...ids.slice(0, -1), 33];
  const ref = fresh();
  ref.logits(ids);
  assert.deepEqual(m.logits(changed), ref.logits(changed));
  assert.deepEqual(m.next(10), ref.next(10));
});

test('decoding beyond the retry window and resuming an embedding use the active context', async (t) => {
  const fresh = await contextualModel(t);
  const m = fresh();
  const prompt = [2, 4, 6];
  for (let trial = 0; trial < 2; trial++) {
    const ref = fresh();
    assert.deepEqual(m.logits(prompt), ref.logits(prompt));
    for (let i = 0; i < 75; i++) assert.deepEqual(m.next(i), ref.next(i));
  }
  const ref = fresh();
  const ids = [1, 2, 3];
  const original = ref.embed(ids);
  const value = m.embed(ids);
  value.fill(0);
  ids[0] = 99;
  m.next(9);
  assert.deepEqual(m.embed([1, 2, 3]), original);
  assert.deepEqual(m.next(13), ref.next(13));
  assert.throws(() => m.logits([]), /length/);
  assert.throws(() => m.next(300), /token/);
});

test('prompt chunks retain all final-layer keys and values for later tokens', async (t) => {
  const fresh = await contextualModel(t);
  for (const length of [15, 16, 17, 18, 19, 20, 32, 35]) {
    const ids = Array.from({ length }, (_, i) => i + 1);
    const batch = fresh(),
      single = fresh();
    // The fixture has width four, so all projection paths sum in the same order.
    let scores = single.logits([ids[0]]);
    for (const id of ids.slice(1)) scores = single.next(id);
    assert.deepEqual(batch.logits(ids), scores);
    const scoresAfter = single.next(90);
    assert.deepEqual(batch.next(90), scoresAfter);
    const embedded = fresh();
    embedded.embed(ids);
    assert.deepEqual(embedded.next(90), scoresAfter);
  }
});

test('paired rows preserve arithmetic order and only write the requested range', () => {
  for (const width of [1, 3, 4, 7, 16, 33]) {
    const w = Float32Array.from({ length: 9 * width }, (_, i) => Math.sin(i));
    const xs = Array.from({ length: 7 }, (_, j) =>
      Float32Array.from({ length: width }, (_, i) => Math.cos(i + j)),
    );
    const bias = Float32Array.from({ length: 9 }, (_, i) => i / 7);
    const out = xs.map(() => new Float32Array(9).fill(99));
    projectRows(w, xs, bias, out, 1, 8);
    for (const [t, x] of xs.entries()) {
      const expected = new Float32Array(9).fill(99);
      for (let i = 1; i < 8; i++) {
        const sums = [0, 0, 0, 0];
        for (let j = 0; j < width; j++) {
          const lane = t < 4 || j >= width - (width % 4) ? 0 : j % 4;
          sums[lane] += w[i * width + j] * x[j];
        }
        expected[i] = sums[0] + sums[1] + sums[2] + sums[3] + bias[i];
      }
      assert.deepEqual(out[t], expected);
    }
  }
});

test('multi-chunk GGUF loading respects quantization blocks and destination offsets', async (t) => {
  const { file } = await setup(t);
  for (const [type, stride, block] of [
    [8, 34, 32],
    [30, 2, 1],
  ]) {
    const count = Math.floor(1024 ** 2 / stride) + 3;
    const data = Buffer.alloc(64 + count * stride);
    data.write('GGUF');
    data.writeUInt32LE(3, 4);
    data.writeBigUInt64LE(1n, 8);
    data.writeBigUInt64LE(1n, 24);
    data.write('w', 32);
    data.writeUInt32LE(1, 33);
    data.writeBigUInt64LE(BigInt(count * block), 37);
    data.writeUInt32LE(type, 45);
    for (let i = 64; i < data.length; i += stride) {
      data.writeUInt16LE(type === 8 ? 0x3c00 : 0x3f80 + (i % 17), i);
      if (type === 8) data.fill(i % 113, i + 2, i + stride);
    }
    writeFileSync(file, data);
    const expected = decode(data.subarray(64), type);
    const actual = loadWeights(file, expected.byteLength, true).get('w', expected.length);
    assert.ok(actual.buffer instanceof SharedArrayBuffer);
    assert.deepEqual(actual, expected);
  }
  assert.throws(() => decode(Buffer.alloc(2), 1, new Float32Array(2)), /destination/);
});

test('grouped attention preserves softmax and float32 accumulation across partial groups', () => {
  for (const width of [2, 6, 32, 64]) {
    const make = (size, offset) =>
      Float32Array.from({ length: size }, (_, i) => Math.sin(i * 0.7 + offset));
    const q = make(width * 4, 5);
    for (const count of [1, 3, 4, 7, 13, 129]) {
      const keys = Array.from({ length: count }, (_, i) => make(width * 2, i));
      const values = Array.from({ length: count }, (_, i) => make(width * 2, i * 2));
      const expected = new Float32Array(q.length);
      for (let head = 0; head < 4; head++) {
        const offset = Math.floor(head / 2) * width;
        const weights = Float32Array.from(keys, (key) => {
          let dot = 0;
          for (let j = 0; j < width; j++) dot += q[head * width + j] * key[offset + j];
          return dot * (1 / Math.sqrt(width));
        });
        const max = Math.max(...weights);
        let total = 0;
        for (let i = 0; i < count; i++) total += weights[i] = Math.exp(weights[i] - max);
        for (let i = 0; i < count; i++)
          for (let j = 0; j < width; j++)
            expected[head * width + j] += (weights[i] / total) * values[i][offset + j];
      }
      assert.deepEqual(attention(q, keys, values, width), expected);
    }
  }
});

test('filtered projections replay with new schemas or full probabilities', async (t) => {
  const fresh = await contextualModel(t);
  const model = fresh(),
    reference = fresh();
  const ids = [3, 4, 5, 6];
  const full = reference.logits(ids),
    next = reference.next(17);
  for (const subset of [[1, 4, 5], [7, 8], undefined, [2], []]) {
    const expected = (scores) =>
      subset ? scores.map((v, i) => (subset.includes(i) ? v : -Infinity)) : scores;
    assert.deepEqual(model.logits(ids, undefined, subset), expected(full));
    assert.deepEqual(model.next(17, undefined, subset), expected(next));
  }
  const options = { temperature: 0.7, seed: 123, num_predict: 32 };
  const run = (m, format, logprobs) =>
    Array.from(generateParts(m, 'hi', options, { format, logprobs, top_logprobs: logprobs ? 3 : 0 }));
  for (const format of [{ const: 'x' }, { enum: ['a', 'b'] }, { const: 'café 🦊' }, { const: 12 }]) {
    const parts = run(model, format, false);
    const scored = run(model, format, true);
    assert.deepEqual(scored, run(fresh(), format, true));
    assert.equal(parts.map((x) => x.text).join(''), scored.map((x) => x.text).join(''));
  }
});

test('packed projections follow logical order and use one allocation per group', async (t) => {
  const { file } = await setup(t);
  const { tensors, parameters } = inspectGGUF(file);
  const data = readFileSync(file);
  // Interleave unrelated weights on disk and request a different row order.
  const names = ['blk.0.ffn_gate.weight', 'blk.0.attn_q.weight', 'blk.0.ffn_down.weight'];
  for (const [i, name] of names.entries()) {
    const { offset, bytes } = tensors.get(name);
    for (let j = 0; j < bytes; j += 4) data.writeFloatLE(100 * i + j, offset + j);
  }
  writeFileSync(file, data);
  for (const shared of [false, true]) {
    const layout = () => [names];
    const packed = loadWeights(file, parameters * 4, shared, layout);
    const matrix = packed.packed.get(names[0]);
    assert.equal(matrix.buffer instanceof SharedArrayBuffer, shared);
    assert.equal(matrix.length, 48);
    for (const [i, name] of names.entries()) {
      const part = packed.get(name, 4, 4);
      assert.equal(part.buffer, matrix.buffer);
      assert.equal(part.byteOffset, i * 16 * 4);
      assert.deepEqual(
        [...part],
        Array.from({ length: 16 }, (_, j) => 100 * i + 4 * j),
      );
    }
    assert.throws(() => loadWeights(file, parameters * 4 - 1, shared, layout), /weight memory limit/);
    assert.throws(() => loadWeights(file, parameters * 4, shared, () => [['missing']]), /Missing/);
  }
});
