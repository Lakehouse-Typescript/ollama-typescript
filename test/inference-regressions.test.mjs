import assert from 'node:assert/strict';
import { test } from 'node:test';
import { writeFile, mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { Tokenizer } from '../dist/index.js';
import { loadModel } from '../dist/engine/model.js';
import { generate } from '../dist/engine/index.js';
import { fixture, setup } from './fixture.mjs';

async function tiny(t, arch, metadata, rows) {
  const dir = await mkdtemp(join(tmpdir(), 'tiny-model-'));
  t.after(() => rm(dir, { recursive: true, force: true }));
  const file = join(dir, 'tiny.gguf');
  await writeFile(file, fixture(arch, 32, 'a', rows, { metadata, attention: arch === 'llama' }));
  const model = loadModel(file);
  t.after(() => model.close());
  return model;
}

test('BERT pools each sequence independently using the declared token', async (t) => {
  const model = (pool) => tiny(t, 'bert', {
    'bert.pooling_type': pool,
    'tokenizer.ggml.model': 'bert',
    'tokenizer.ggml.cls_token_id': 256,
  }, { 65: [1, -1, 0, 0], 66: [0, 0, 1, -1] });
  const cls = await model(2);
  const last = await model(3);
  const batch = [[65, 66], [66, 65]];
  const a = cls.embed([65]), b = cls.embed([66]);
  assert.notDeepEqual(a, b);
  assert.deepEqual(cls.embedBatch(batch), [a, b]);
  assert.deepEqual(last.embedBatch(batch), [b, a]);
  await assert.rejects(model(4), /pooling/);
});

test('linear RoPE scales relative positions', async (t) => {
  const model = (factor) => tiny(t, 'llama', {
    'llama.rope.scaling.type': 'linear',
    'llama.rope.scaling.factor': factor,
  }, { 65: [1, 0, 0, 0], 66: [0, 1, 0, 0] });
  const one = await model(1), four = await model(4);
  assert.deepEqual(one.logits([65]), four.logits([65]));
  assert.notEqual(one.logits([65, 66])[97], four.logits([65, 66])[97]);
  await assert.rejects(model(0), /scaling factor/);
});

test('adjacent seeds produce diverse, reproducible first tokens', () => {
  const model = {
    maxContext: 64,
    tokenizer: { encode: () => [], end: new Set(), tokenBytes: i => Uint8Array.of(65 + i) },
    logits: () => new Float32Array(2),
  };
  const draws = () => Array.from({ length: 100 }, (_, i) =>
    [...generate(model, '', { seed: i + 1, temperature: 1, top_k: 2, top_p: 1, num_predict: 1 })].join(''));
  const tokens = draws();
  assert.deepEqual(tokens, draws());
  const count = tokens.filter(x => x === 'A').length;
  assert.ok(count >= 35 && count <= 65);
});

test('WordPiece keeps currency symbols attached and splits ASCII punctuation', () => {
  const tokenizer = new Tokenizer({
    'tokenizer.ggml.model': 'bert',
    'tokenizer.ggml.tokens': ['[CLS]', '[SEP]', '[UNK]', '▁€', '10', '▁10', '▁+', '▁a', 'a'],
    'tokenizer.ggml.cls_token_id': 0,
    'tokenizer.ggml.eos_token_id': 1,
    'tokenizer.ggml.unknown_token_id': 2,
  });
  assert.deepEqual(tokenizer.encode('€10+10'), [0, 3, 4, 6, 5, 1]);
  assert.deepEqual(tokenizer.encode('a'.repeat(101)), [0, 2, 1]);
});

test('OpenAI treats null optional generation fields as omitted', async (t) => {
  const { post } = await setup(t);
  const res = await post('/v1/chat/completions', {
    model: 'tiny', messages: [{ role: 'user', content: 'hi' }],
    temperature: null, n: null, top_p: null, stream: null, max_tokens: null, max_completion_tokens: 1,
  });
  assert.equal(res.status, 200);
  assert.equal((await res.json()).choices[0].message.content, 'a');
});
