import { availableParallelism } from 'node:os';
import { loadModel, ModelStore } from '../dist/index.js';

const name = process.argv[2] ?? 'smollm2:135m';
const threads = Number(process.argv[3] ?? Math.min(4, availableParallelism()));
const length = Number(process.argv[4] ?? 16);
const quantized = process.argv[5] ?? 'packed';
if (!Number.isSafeInteger(length) || length < 1) throw Error('Use a positive integer prompt length');
const store = new ModelStore(process.env.OLLAMA_TS_MODELS ?? '.local/models');
const path = store.blob((await store.get(name)).blob);
const start = performance.now();
const model = loadModel(path, undefined, threads, { quantized });
const loadMs = performance.now() - start;

function median(values) {
  return values.sort((a, b) => a - b)[Math.floor(values.length / 2)].toFixed(3);
}

try {
  const prompt = [],
    decode = [],
    retries = [];
  const width = Math.min(length, model.maxContext);
  const steps = model.bert ? 0 : Math.min(5, model.maxContext - width);
  const vocab = model.tokenizer.tokens.length;
  // Warm once. Change the first ID each round to force full prompt evaluation.
  for (let round = 0; round <= 5; round++) {
    const ids = Array.from({ length: width }, (_, i) => (999 + round + i) % vocab);
    const run = () => {
      const before = performance.now();
      if (model.bert) model.embed(ids);
      else model.logits(ids);
      const after = performance.now();
      for (let i = 0; i < steps; i++) model.next((100 + i) % vocab);
      const end = performance.now();
      return { prompt: after - before, decode: end - after, total: end - before };
    };
    const fresh = run(),
      repeated = run();
    if (round) {
      prompt.push(fresh.prompt);
      if (steps) decode.push(fresh.decode / steps);
      retries.push(repeated.total);
    }
  }
  console.log(name, '·', threads, 'requested thread(s) ·', process.version);
  console.log('Weight storage', quantized, '·', model.weightBytes, 'bytes');
  console.log('Load (ms)', loadMs.toFixed(1));
  console.log(
    'Median',
    width,
    model.bert ? 'token embedding (ms)' : 'token prompt (ms)',
    median(prompt),
  );
  if (steps) console.log('Median decode (ms/token)', median(decode));
  console.log('Median identical retry (ms)', median(retries));
  console.log('Peak process RSS (MiB)', (process.resourceUsage().maxRSS / 1024).toFixed(1));
} finally {
  model.close();
}
