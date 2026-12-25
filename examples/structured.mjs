import { readFile } from 'node:fs/promises';
import { Ollama } from 'ollama-typescript/client';

const client = new Ollama({ host: process.env.OLLAMA_HOST });
const format = JSON.parse(await readFile(new URL('./capital.schema.json', import.meta.url), 'utf8'));
const reply = await client.chat({
  model: 'smollm2:135m',
  messages: [{ role: 'user', content: 'Return JSON with the capital of France.' }],
  format,
  options: { temperature: 0, num_predict: 40 },
  logprobs: true,
  top_logprobs: 2,
});

console.log(JSON.parse(reply.message.content));
console.table(reply.logprobs.map(({ token, logprob }) => ({ token, logprob })));
