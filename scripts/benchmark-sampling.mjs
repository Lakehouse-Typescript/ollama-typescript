import { sample } from '../dist/engine/index.js';

// Use the same synthetic distribution for every run, without loading a model.
let state = 42;
const scores = Float32Array.from({ length: 151936 }, () => {
  state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
  return (state / 4294967296) * 16 - 8;
});
const draw = () => 0.42;
console.log(process.version, '·', scores.length, 'tokens in vocabulary');
for (const top_k of [40, 256, 257, 1024, 4096, 0]) {
  const opts = { top_k };
  for (let i = 0; i < 5; i++) sample(scores, [], opts, draw);
  const times = [];
  for (let i = 0; i < 21; i++) {
    const start = performance.now();
    sample(scores, [], opts, draw);
    times.push(performance.now() - start);
  }
  const median = times.sort((a, b) => a - b)[10];
  console.log('top_k', top_k, '·', median.toFixed(3), 'ms per draw');
}
