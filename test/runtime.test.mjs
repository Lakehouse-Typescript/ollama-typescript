import assert from 'node:assert/strict';
import { getEventListeners } from 'node:events';
import { test } from 'node:test';
import { Runtime } from '../dist/runtime.js';
import { setup } from './fixture.mjs';

async function inference(t) {
  const { store } = await setup(t);
  const model = await store.get('tiny');
  const runtime = new Runtime(store, 1024 ** 2, 1);
  t.after(() => runtime.close());
  const job = { raw: true, prompt: 'x', system: '', options: { temperature: 0, num_predict: 1 } };
  const run = (signal = new AbortController().signal, onChunk = () => {}) =>
    runtime.run(model, job, Infinity, signal, onChunk);
  return { runtime, model, run };
}

test('rejected embeddings neither extend nor cancel an existing idle deadline', async (t) => {
  const { runtime, model } = await inference(t);
  t.mock.timers.enable({ apis: ['Date', 'setTimeout'], now: Date.now() });
  const run = (input, ms) =>
    runtime.run(
      model,
      { input, system: '', options: { num_ctx: 4 }, truncate: false },
      ms,
      new AbortController().signal,
      () => {},
    );
  await run(['a'], 1000);
  const resident = runtime.list();
  t.mock.timers.tick(800);
  await assert.rejects(run(['a', 'too long'], Infinity), { status: 400 });
  t.mock.timers.tick(199);
  assert.deepEqual(runtime.list(), resident);
  t.mock.timers.tick(1);
  assert.deepEqual(runtime.list(), []);
});

test('an incomplete structured reply honors the idle deadline even on a cold start', async (t) => {
  const { runtime, model } = await inference(t);
  t.mock.timers.enable({ apis: ['Date', 'setTimeout'], now: Date.now() });
  const job = {
    raw: true,
    prompt: 'x',
    system: '',
    format: { const: 'hi' },
    options: { num_predict: 1 },
  };
  await assert.rejects(runtime.run(model, job, 1000, new AbortController().signal, () => {}), {
    status: 400,
    message: /incomplete/,
  });
  t.mock.timers.tick(999);
  assert.equal(runtime.list().length, 1);
  t.mock.timers.tick(1);
  assert.deepEqual(runtime.list(), []);
});

test('other generation errors still unload the failed worker', async (t) => {
  const { runtime, model, run } = await inference(t);
  await run();
  const job = { raw: true, prompt: 'x', system: '', options: { num_ctx: 1 } };
  await assert.rejects(runtime.run(model, job, Infinity, new AbortController().signal, () => {}), {
    status: 400,
    message: /Invalid option num_ctx/,
  });
  assert.deepEqual(runtime.list(), []);
});

test('queued cancellations immediately free all 31 waiting slots', async (t) => {
  const { run } = await inference(t);
  const first = run();
  const controllers = Array.from({ length: 31 }, () => new AbortController());
  const cancelled = controllers.map(({ signal }) => assert.rejects(run(signal), { name: 'AbortError' }));
  const full = assert.rejects(run(), { status: 503 });

  // Replace every waiter in the same turn, before the worker can respond.
  for (const controller of controllers) controller.abort();
  const replacements = Array.from({ length: 31 }, () => run());
  const fullAgain = assert.rejects(run(), { status: 503 });
  await Promise.all([first, full, ...cancelled, ...replacements, fullAgain]);
  for (const { signal } of controllers) assert.equal(getEventListeners(signal, 'abort').length, 0);
});

test('cancelling a middle waiter preserves generation and retirement order', async (t) => {
  const { runtime, model, run } = await inference(t);
  const controller = new AbortController();
  const last = new AbortController();
  const reason = Error('client disconnected');
  const events = [];
  const first = run(undefined, () => events.push('first'));
  const second = run(undefined, () => events.push('second'));
  const cancelled = run(controller.signal, () => events.push('unexpected')).catch((error) => {
    assert.equal(error, reason);
    events.push('cancelled');
  });
  const retired = runtime.retire(model).then(() => events.push('retired'));
  const final = run(last.signal, () => events.push('last'));
  controller.abort(reason);
  await Promise.all([first, second, cancelled, retired, final]);
  assert.deepEqual(events, ['cancelled', 'first', 'second', 'retired', 'last']);
  assert.equal(getEventListeners(last.signal, 'abort').length, 0);
});
