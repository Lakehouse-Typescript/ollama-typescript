import { availableParallelism } from 'node:os';
import { loadModel, ModelStore } from '../dist/index.js';

const name = process.argv[2] ?? 'smollm2:135m';
const threads = Number(process.argv[3] ?? Math.min(4, availableParallelism()));
const store = new ModelStore(process.env.OLLAMA_TS_MODELS ?? '.local/models');
const path = store.blob((await store.get(name)).blob);
const start = performance.now();
const model = loadModel(path, undefined, threads);
const loadMs = performance.now() - start;

function median(values) {
  return values.sort((a, b) => a - b)[Math.floor(values.length / 2)].toFixed(1);
}

try {
  const prompt = [],
    decode = [];
  const width = Math.min(16, model.maxContext);
  const steps = model.bert ? 0 : Math.min(5, model.maxContext - width);
  const vocab = model.tokenizer.tokens.length;
  // Warm once. Change the first ID each round to force full prompt evaluation.
  for (let round = 0; round <= 5; round++) {
    const ids = Array.from({ length: width }, (_, i) => (999 + round + i) % vocab);
    const before = performance.now();
    if (model.bert) model.embed(ids);
    else model.logits(ids);
    const after = performance.now();
    for (let i = 0; i < steps; i++) model.next((100 + i) % vocab);
    const end = performance.now();
    if (round) {
      prompt.push(after - before);
      if (steps) decode.push((end - after) / steps);
    }
  }
  console.log(name, '·', threads, 'requested thread(s) ·', process.version);
  console.log('Load (ms)', loadMs.toFixed(1));
  console.log(
    'Median',
    width,
    model.bert ? 'token embedding (ms)' : 'token prompt (ms)',
    median(prompt),
  );
  if (steps) console.log('Median decode (ms/token)', median(decode));
} finally {
  model.close();
}
