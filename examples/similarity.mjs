import { Ollama } from 'ollama-typescript/client';
const client = new Ollama({ host: process.env.OLLAMA_HOST });
const input = ['A dog is running', 'A puppy runs', 'Database schema migration'];
const {
  embeddings: [query, ...vectors],
} = await client.embed({ model: 'all-minilm', input });
for (const [index, vector] of vectors.entries()) {
  const score = query.reduce((sum, x, i) => sum + x * vector[i], 0);
  console.log(score.toFixed(3), input[index + 1]);
}
