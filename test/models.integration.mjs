import { test } from 'node:test';
import assert from 'node:assert/strict';
import { ModelStore, startServer, Ollama, loadModel } from '../dist/index.js';

// Opt-in. Pulls official model layers once into a local, ignored cache.
const store = new ModelStore(process.env.OLLAMA_TS_MODELS ?? '.local/models');
const smol = 'smollm2:135m',
  qwen = 'qwen2.5:0.5b',
  mini = 'all-minilm';
const greedy = { temperature: 0, repeat_penalty: 1, num_predict: 12 };
test('real Ollama registry models', async (t) => {
  const server = await startServer({ store, port: 0 });
  t.after(() => server.close());
  const client = new Ollama({ host: server.url });
  for (const model of [mini, smol, qwen]) {
    if (
      !(await client.list()).models.some((m) => m.name === (model === mini ? mini + ':latest' : model))
    )
      await client.pull({ model });
  }
  await t.test('All-MiniLM matches normalized reference and ranks similar phrases', async () => {
    const {
      embeddings: [v, a, b, c],
    } = await client.embed({
      model: mini,
      input: ['Hello world', 'A dog is running', 'A puppy runs', 'Database schema migration'],
    });
    assert.equal(v.length, 384);
    assert.ok(Math.abs(Math.hypot(...v) - 1) < 1e-6);
    const expected = [
      -0.034462, 0.030832, 0.006646, 0.026054, -0.039426, -0.160372, 0.066924, -0.006533, -0.047473,
      0.014754,
    ];
    expected.forEach((x, i) => assert.ok(Math.abs(v[i] - x) < 0.0002));
    const dot = (x, y) => x.reduce((sum, v, i) => sum + v * y[i], 0);
    assert.ok(dot(a, b) > dot(a, c));
    const retry = await client.embed({
      model: mini,
      input: ['A puppy runs', 'Hello world', 'A puppy runs'],
    });
    assert.deepEqual(retry.embeddings, [b, v, b]);
  });
  await t.test('SmolLM2 reproduces 12 greedy reference tokens', async () => {
    const r = await client.generate({
      model: smol,
      prompt: 'The capital of France is',
      raw: true,
      options: greedy,
    });
    assert.equal(r.response, ' Paris. Paris is the largest city in France and the capital');
    assert.equal(r.prompt_eval_count, 5);
    assert.equal(r.eval_count, 12);
    const again = await client.generate({
      model: smol,
      prompt: 'The capital of France is',
      raw: true,
      options: { ...greedy, stop: ['is the'] },
    });
    assert.equal(again.response, ' Paris. Paris ');
  });
  for (const model of [smol, qwen])
    await t.test(model + ' streams a factual ChatML completion', async () => {
      const chunks = await Array.fromAsync(
        await client.chat({
          model,
          stream: true,
          messages: [{ role: 'user', content: 'What is the capital of France?' }],
          options: { temperature: 0, num_predict: 12 },
        }),
      );
      assert.match(chunks.map((c) => c.message.content).join(''), /Paris/);
      assert.equal(chunks.at(-1).done, true);
      assert.equal((await client.ps()).models[0].name, model);
      await client.generate({ model, keep_alive: 0 });
      assert.deepEqual((await client.ps()).models, []);
    });
});

// Independent NumPy float32 evaluation of the Q4_K_M registry weights.
// Rounding can change the greedy choice when the two largest logits are close.
test('Qwen2.5 matches the float32 next-token distribution', async () => {
  if (!(await store.list()).some((item) => item.name === qwen)) await store.pull(qwen);
  const model = loadModel(store.blob((await store.get(qwen)).blob));
  const ids = model.tokenizer.encode('The capital of France is');
  assert.deepEqual(ids, [785, 6722, 315, 9625, 374]);
  const logits = model.logits(ids);
  const expected = [
    [12095, 0.21541938],
    [32671, 0.20310907],
    [30743, 0.09142715],
    [1304, 0.06492164],
    [65892, 0.03724767],
  ];
  const best = logits[expected[0][0]];
  const total = logits.reduce((sum, x) => sum + Math.exp(x - best), 0);
  for (const [id, probability] of expected) {
    assert.ok(Math.abs(Math.exp(logits[id] - best) / total - probability) < 0.0001);
  }
});

test('SmolLM2 returns schema-constrained JSON, scores, and a tool request', async (t) => {
  const model = smol;
  const server = await startServer({ port: 0, store });
  t.after(() => server.close());
  const client = new Ollama({ host: server.url });
  if (!(await client.list()).models.some((m) => m.name === model)) await client.pull({ model });
  const format = {
    type: 'object',
    properties: { capital: { enum: ['London', 'Paris', 'Berlin'] } },
    required: ['capital'],
  };
  const options = { temperature: 0, num_predict: 40 };
  const reply = await client.chat({
    model,
    format,
    options,
    messages: [{ role: 'user', content: 'Return JSON with the capital of France.' }],
    logprobs: true,
    top_logprobs: 2,
  });
  assert.deepEqual(JSON.parse(reply.message.content), { capital: 'Paris' });
  assert.equal(reply.logprobs.length, reply.eval_count);
  assert.equal(reply.logprobs[0].top_logprobs.length, 2);
  const tools = [
    {
      type: 'function',
      function: {
        name: 'weather',
        parameters: {
          type: 'object',
          properties: { city: { enum: ['Paris', 'Rome'] } },
          required: ['city'],
        },
      },
    },
  ];
  const result = await client.chat({
    model,
    tools,
    options,
    tool_choice: 'required',
    parallel_tool_calls: false,
    messages: [{ role: 'user', content: 'Get the weather for Paris.' }],
  });
  const call = result.message.tool_calls[0].function;
  assert.equal(call.name, 'weather');
  assert.ok(['Paris', 'Rome'].includes(call.arguments.city));
});

test('batch embeddings isolate uneven sequences, duplicates and chunk boundaries', async (t) => {
  if (!(await store.list()).some((item) => item.name === mini + ':latest')) await store.pull(mini);
  const path = store.blob((await store.get(mini)).blob);
  const reference = loadModel(path),
    batch = loadModel(path, undefined, 4);
  t.after(() => batch.close());
  const inputs = ['cat', 'A small puppy', 'A little dog runs', 'cat', 'A fox', 'a '.repeat(113), 'tree'];
  const ids = inputs.map((text) => reference.tokenizer.encode(text));
  const expected = ids.map((sequence) => reference.embed(sequence));
  const actual = batch.embedBatch(ids);
  assert.deepEqual(actual, expected);
  actual[0].fill(0);
  assert.deepEqual(actual[3], expected[0]);
  assert.deepEqual(batch.embedBatch(ids), expected);
  const server = await startServer({ store, port: 0 });
  t.after(() => server.close());
  const client = new Ollama({ host: server.url });
  const response = await client.embed({ model: mini, input: inputs });
  assert.deepEqual(response.embeddings, expected);
  assert.equal(
    response.prompt_eval_count,
    ids.reduce((sum, sequence) => sum + sequence.length, 0),
  );
  assert.throws(() => batch.embedBatch([[]]), /input length/);
  assert.throws(
    () =>
      batch.embedBatch([ids[0]], () => {
        throw Error('cancelled');
      }),
    /cancelled/,
  );
});
