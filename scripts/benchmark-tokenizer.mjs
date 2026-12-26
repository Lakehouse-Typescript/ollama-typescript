import { readFileSync } from 'node:fs';
import { inspectGGUF, ModelStore, Tokenizer } from '../dist/index.js';

const name = process.argv[2] ?? 'smollm2:135m';
const store = new ModelStore(process.env.OLLAMA_TS_MODELS ?? '.local/models');
const path = store.blob((await store.get(name)).blob);
const tokenizer = new Tokenizer(inspectGGUF(path).metadata);

// Use the same mix of merge ranks on each run.
let seed = 314159;
const word = Array.from({ length: 4096 }, () => {
  seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
  return String.fromCharCode(97 + ((seed >>> 8) % 26));
}).join('');
const inputs = {
  short: 'The capital of France is',
  repeated: 'The quick brown fox jumps over the lazy dog.\n'.repeat(160),
  code: readFileSync(new URL('../src/engine/model.ts', import.meta.url), 'utf8'),
  run: 'a'.repeat(8192),
  unbroken: word,
};

console.log(name, '·', process.version);
for (const [label, text] of Object.entries(inputs)) {
  const count = tokenizer.encode(text).length;
  const times = [];
  for (let i = 0; i < 7; i++) {
    const start = performance.now();
    tokenizer.encode(text);
    times.push(performance.now() - start);
  }
  const median = times.sort((a, b) => a - b)[3];
  console.log(label, Buffer.byteLength(text), 'bytes', count, 'tokens', median.toFixed(3), 'ms');
}
