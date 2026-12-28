# Ollama TypeScript — Local GGUF inference and embeddings in Node.js

Run language models on your CPU and stream the reply to a CLI or TypeScript client. The local HTTP server also supports structured JSON, function calls and text embeddings.

Node.js 22.15+ · [`ollama-typescript` on npm](https://www.npmjs.com/package/ollama-typescript) · [Quick start](#quick-start) · [Features](https://github.com/Lakehouse-Typescript/ollama-typescript/blob/main/FEATURES.md) · [Guide](https://github.com/Lakehouse-Typescript/ollama-typescript/blob/main/GUIDE.md) · [Ecosystem](https://github.com/Lakehouse-Typescript/lakehouse-ecosystem-docs) · [Apache 2.0](LICENSE)

## Quick start

Install the package and start the local server.

```sh
npm install ollama-typescript
npx ollama serve
```

In a second terminal, run these commands from the same directory.

```sh
curl --fail http://127.0.0.1:11434/api/version
npx ollama run smollm2:135m --temperature 0 --num-predict 24 "What is the capital of France?"
```

The version endpoint returns JSON. The first chat downloads and verifies `smollm2:135m` from the Ollama registry, then prints the reply. The 271 MB model uses about 538 MB for decoded weights, plus memory for the tokenizer and context.

## Stream a reply

With the server running, save this as `chat.mjs` and run `node chat.mjs`. Each chunk adds text to the reply. The final chunk reports the token count.

```ts
import { Ollama } from 'ollama-typescript/client';

const client = new Ollama({ host: 'http://127.0.0.1:11434' });
const stream = await client.chat({
  model: 'smollm2:135m',
  messages: [{ role: 'user', content: 'Why do leaves look green?' }],
  options: { temperature: 0, num_predict: 48 },
  stream: true,
});

for await (const part of stream) {
  process.stdout.write(part.message.content);
  if (part.done) console.log('\nGenerated tokens:', part.eval_count);
}
```

[Model sizes](https://github.com/Lakehouse-Typescript/ollama-typescript/blob/main/GUIDE.md#models-and-memory) · [Structured JSON](https://github.com/Lakehouse-Typescript/ollama-typescript/blob/main/GUIDE.md#generate-structured-json) · [Embeddings](https://github.com/Lakehouse-Typescript/ollama-typescript/blob/main/GUIDE.md#compute-embeddings) · [Serve a model](https://github.com/Lakehouse-Typescript/ollama-typescript/blob/main/GUIDE.md#embed-the-server)
