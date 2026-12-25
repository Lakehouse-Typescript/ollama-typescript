import { Ollama } from 'ollama-typescript/client';
const client = new Ollama({ host: process.env.OLLAMA_HOST });
const stream = await client.chat({
  model: 'smollm2:135m',
  stream: true,
  messages: [
    { role: 'user', content: process.argv.slice(2).join(' ') || 'What is the capital of France?' },
  ],
  options: { temperature: 0, num_predict: 24 },
});
for await (const chunk of stream) process.stdout.write(chunk.message.content);
process.stdout.write('\n');
