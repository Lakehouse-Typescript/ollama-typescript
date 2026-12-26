import { JsonConstraint } from '../dist/engine/grammar.js';

// Measure grammar work separately from tokenization and matrix projections.
// Probe every possible leading byte before committing each single-byte token.
function cpuMs() {
  const { user, system } = process.cpuUsage();
  return (user + system) / 1000;
}

function benchmark(label, schema, value) {
  const bytes = Buffer.from(JSON.stringify(value));
  const compile = [],
    decode = [];
  for (let round = 0; round < 11; round++) {
    const start = cpuMs();
    const grammar = new JsonConstraint(schema);
    const ready = cpuMs();
    for (let i = 0; i < bytes.length; i++) {
      for (let b = 0; b < 256; b++) grammar.canStart(b);
      grammar.advance(bytes.subarray(i, i + 1));
    }
    const done = cpuMs();
    if (!grammar.complete) throw Error('Incomplete ' + label);
    if (round >= 2) {
      compile.push(ready - start);
      decode.push(done - ready);
    }
  }
  const median = (times) => times.sort((a, b) => a - b)[4].toFixed(3);
  console.log(label, '· compile', median(compile), 'ms · decode', median(decode), 'ms');
}

console.log(process.version, '· median CPU time over 9 runs');
for (const width of [4, 32, 128]) {
  const keys = Array.from({ length: width }, (_, i) => 'field_' + i);
  const properties = Object.fromEntries(keys.map((k) => [k, { type: 'string' }]));
  const value = Object.fromEntries(keys.map((k) => [k, 'ok']));
  benchmark(width + ' fields', { type: 'object', properties, required: keys }, value);
}
const values = Array.from({ length: 1024 }, (_, i) => 'city/district/' + i);
benchmark('1024 strings', { type: 'string', enum: values }, values[721]);
const items = { type: 'integer', minimum: 0, maximum: 1023 };
benchmark('32 bounded integers', { type: 'array', items }, Array.from({ length: 32 }, (_, i) => i * 31));
