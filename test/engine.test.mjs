import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync, writeFileSync } from 'node:fs';
import { createHash } from 'node:crypto';
import { fixture, setup } from './fixture.mjs';
import { decode } from '../dist/engine/weights.js';
import {
  StopBuffer,
  sample,
  generate,
  generateParts,
  loadModel,
  inspectGGUF,
  validateOptions,
} from '../dist/engine/index.js';
import { parseModelfile } from '../dist/index.js';
import { keepAlive } from '../dist/runtime.js';

// Four blocks per type, independently decoded with gguf 0.19.0.
const vectors = JSON.parse(readFileSync(new URL('./quant-vectors.json', import.meta.url)));
for (const [type, [hex, digest]] of Object.entries(vectors)) {
  test('GGML decoder ' + type, () => {
    const data = decode(Buffer.from(hex, 'hex'), Number(type));
    assert.equal(createHash('sha256').update(data).digest('hex'), digest);
  });
}
test('F16 handles normal, subnormal and special values', () => {
  const f = decode(Buffer.from('003c00c00100007c017c', 'hex'), 1);
  assert.deepEqual([...f], [1, -2, 2 ** -24, Infinity, NaN]);
  assert.throws(() => decode(Buffer.alloc(2), 2));
});
test('GGUF bounds and weight limits', async (t) => {
  const { file } = await setup(t);
  assert.equal(inspectGGUF(file).tensors.size, 12);
  assert.throws(() => loadModel(file, 40), /memory limit/);
  for (const data of [Buffer.from('bad!'), fixture().subarray(0, 32), fixture().subarray(0, -33)]) {
    writeFileSync(file, data);
    assert.throws(() => inspectGGUF(file), /GGUF/);
  }
});
test('byte BPE roundtrip and generation with a reused context', async (t) => {
  const model = loadModel((await setup(t)).file);
  const s = 'héllo 🐣 こんにちは\n<|im_start|>';
  const ids = model.tokenizer.encode(s);
  assert.equal(ids.at(-1), 256);
  assert.equal(Buffer.concat(ids.map((id) => model.tokenizer.bytes(id))).toString(), s);
  assert.equal([...generate(model, 'hello', { temperature: 0, num_predict: 5 })].join(''), 'aaaaa');
  assert.equal([...generate(model, 'he', { temperature: 0, stop: ['aa'] })].join(''), '');
  const opts = { seed: 12, num_predict: 8, temperature: 1.3 };
  assert.deepEqual([...generate(model, 'same', opts)], [...generate(model, 'same', opts)]);
});
test('stop sequences span tokens and flush partial matches', () => {
  const b = new StopBuffer(['abc', 'bx', 'xx']);
  assert.deepEqual(b.push('123ab'), { text: '123', done: false });
  assert.deepEqual(b.push('cdef'), { text: '', done: true });
  assert.deepEqual(b.push('x'), { text: '', done: false });
  assert.equal(b.flush(), 'x');
});
test('stop matching keeps overlapping prefixes and chooses the earliest start within a piece', () => {
  const b = new StopBuffer(['bc', 'ababcd', '🐣end']);
  assert.deepEqual(b.push('hiababab'), { text: 'hiab', done: false });
  assert.deepEqual(b.push('cd!'), { text: '', done: true });
  assert.deepEqual(b.push('x🐣en'), { text: 'x', done: false });
  assert.deepEqual(b.push('dmore'), { text: '', done: true });
  assert.deepEqual(b.push('aba'), { text: '', done: false });
  assert.equal(b.flush(), 'aba');
  assert.deepEqual(b.push('bcd'), { text: '', done: true });
  assert.equal(b.flush(), '');
});
test('long stop prefixes survive repeated mismatches and empty decoded pieces', () => {
  const prefix = 'a'.repeat(4095);
  const b = new StopBuffer([prefix + 'b', prefix + 'c']);
  assert.deepEqual(b.push(prefix), { text: '', done: false });
  assert.deepEqual(b.push(''), { text: '', done: false });
  for (let i = 0; i < 32; i++) assert.deepEqual(b.push('a'), { text: 'a', done: false });
  assert.deepEqual(b.push('c!'), { text: '', done: true });
});
test('incomplete UTF-8 at the end of a token respects stop boundaries', () => {
  const model = {
    maxContext: 8,
    tokenizer: {
      encode: () => [0],
      end: new Set([1]),
      tokenBytes: () => Uint8Array.of(65, 33, 0xe2),
    },
    logits: () => Float32Array.of(1),
    next: () => Float32Array.of(0, 1),
  };
  for (const [stop, expected, reason] of [
    ['!', 'A', 'stop'],
    ['!�', 'A', 'stop'],
    ['�', 'A!', 'stop'],
    ['!x', 'A!�', 'length'],
    [undefined, 'A!�', 'length'],
  ]) {
    const options = { num_predict: 1, temperature: 0, stop: stop ? [stop] : [] };
    const stream = generateParts(model, 'prompt', options);
    let text = '';
    let item = stream.next();
    while (!item.done) {
      text += item.value.text;
      item = stream.next();
    }
    assert.equal(text, expected);
    assert.equal(item.value.done_reason, reason);
    assert.equal(item.value.eval_count, 1);
    // An end token should flush pending bytes just like the token limit.
    const eos = generate(model, 'prompt', { ...options, num_predict: 2 });
    assert.equal([...eos].join(''), expected);
  }
});
test('sampler penalties, top-p and validation', () => {
  assert.equal(
    sample(Float32Array.of(2, 3), [1], { repeat_penalty: 2, temperature: 0 }, Math.random),
    0,
  );
  assert.equal(
    sample(Float32Array.of(3, 4), [], { top_p: 0.1 }, () => 0.99),
    1,
  );
  for (const opts of [
    { temperature: -1 },
    { top_k: 2.5 },
    { stop: [''] },
    { seed: '1' },
    { fake: true },
  ])
    assert.throws(() => validateOptions(opts));
  assert.equal(keepAlive('1.5m'), 90000);
  assert.equal(keepAlive(-1), Infinity);
  assert.throws(() => keepAlive('1year'));
});
test('Modelfile parses multiline system messages and repeated stops', () => {
  assert.deepEqual(
    parseModelfile(
      '# hello\nFROM "a b.gguf"\nSYSTEM """one\ntwo"""\nPARAMETER stop "a"\nPARAMETER stop b\nPARAMETER temperature 0',
    ),
    { from: 'a b.gguf', system: 'one\ntwo', parameters: { temperature: 0, stop: ['a', 'b'] } },
  );
  for (const source of ['', 'SYSTEM """broken', 'FROM x\nPARAMETER unknown 1', 'FROM a\nFROM b'])
    assert.throws(() => parseModelfile(source));
});
test('batched projection matches single-token math for uneven groups', async () => {
  const { linear, projectBatch } = await import('../dist/engine/math.js');
  const w = Float32Array.from({ length: 55 }, (_, i) => Math.cos(i));
  const bias = Float32Array.of(0, 0.5, 1, -1, -0.5);
  const xs = Array.from({ length: 11 }, (_, j) =>
    Float32Array.from({ length: 11 }, (_, i) => Math.sin(i + j)),
  );
  assert.deepEqual(
    projectBatch(w, xs, bias),
    xs.map((x) => linear(w, x, bias)),
  );
});
test('top-k filtering keeps the same order as a full probability sort', () => {
  const scores = Float32Array.from({ length: 320 }, (_, i) => i % 103);
  for (const k of [2, 16, 40, 256]) {
    const order = Array.from(scores.keys())
      .sort((a, b) => scores[b] - scores[a])
      .slice(0, k);
    const probs = order.map((i) => Math.exp((scores[i] - scores[order[0]]) / 12));
    for (let j = 0; j < 100; j++) {
      let p = (probs.reduce((a, b) => a + b) * j) / 100;
      const index = probs.findIndex((v) => (p -= v) <= 0);
      assert.equal(
        sample(scores, [], { temperature: 12, top_k: k, top_p: 1 }, () => j / 100),
        order[index],
      );
    }
  }
});

test('wide and unlimited sampling match stable score order with ties and grammar filters', () => {
  // Nonzero byte offset, signed zero, subnormals, near ties and masked logits.
  const scores = new Float32Array(4100).subarray(3);
  const values = [0, -0, -1e-43, 1e-43, -1, 1, 1.0000002, -Infinity];
  for (let i = 0; i < scores.length; i++)
    scores[i] = i % 3 ? values[i % values.length] : Math.sin(0.41 * i);
  const original = scores.slice();
  const ids = Array.from(scores.keys());
  const reversed = ids.filter((i) => i % 2).reverse();
  for (const selection of [undefined, reversed, (i) => i % 3 !== 0, (i) => i < 1023]) {
    const eligible = typeof selection === 'function' ? ids.filter(selection) : selection ?? ids;
    const sorted = eligible.slice().sort((a, b) => scores[b] - scores[a]);
    for (const top_k of [257, 1024, 0, 10000]) {
      const order = sorted.slice(0, top_k || sorted.length);
      const probs = order.map((i) => Math.exp((scores[i] - scores[order[0]]) / 2));
      const total = probs.reduce((a, b) => a + b);
      for (const draw of [0, 0.01, 0.17, 0.5, 0.72, 0.91, 0.999999]) {
        let mass = total * draw;
        const index = probs.findIndex((p) => (mass -= p) <= 0);
        const opts = { temperature: 2, top_k, top_p: 1 };
        assert.equal(sample(scores, [], opts, () => draw, selection), order[index]);
      }
    }
  }
  assert.deepEqual(scores, original);
  assert.throws(() => sample(scores, [], { top_k: 0 }, Math.random, () => false), /No valid/);
});
