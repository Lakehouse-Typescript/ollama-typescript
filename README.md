# Ollama TypeScript

Run a GGUF language model locally on your CPU. Chat from the command line or stream replies to a TypeScript client. The Node.js server also handles structured JSON, function calls and text embeddings.

Node.js 22.15+ · [`ollama-typescript` on npm](https://www.npmjs.com/package/ollama-typescript) · [Quick start](#quick-start) · [Install from source](#install-from-source) · [CLI](#command-line) · [Features](https://github.com/Lakehouse-Typescript/ollama-typescript/blob/main/FEATURES.md) · [Guide](https://github.com/Lakehouse-Typescript/ollama-typescript/blob/main/GUIDE.md) · [Ecosystem](https://github.com/Lakehouse-Typescript/lakehouse-ecosystem-docs) · [Apache 2.0](LICENSE)

## Quick start

Start the server and leave this terminal open.

```sh
npm install ollama-typescript
npx ollama serve
```

Open a second terminal in the same directory. Check the version, then ask the model a question.

```sh
curl --fail http://127.0.0.1:11434/api/version
npx ollama run smollm2:135m --temperature 0 --num-predict 24 "What is the capital of France?"
```

`curl` prints the server version as JSON. On first use, the CLI downloads and verifies `smollm2:135m` from the Ollama registry, then prints the reply.

The download is 271 MB. The weights take about 538 MB of memory, plus space for the tokenizer and context.

## Stream a reply

With the server still running, save this as `chat.mjs` and run `node chat.mjs`. You’ll see the reply as it arrives, followed by the number of generated tokens.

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

## Command line

Use `npx ollama --help` for options and `npx ollama --version` to check the installed version.

With the server running, compare `npx ollama list` with `npx ollama ps`. The first shows available models and the second shows which ones are loaded. The [streaming example](https://github.com/Lakehouse-Typescript/lakehouse-ecosystem-docs/blob/main/docs/guides/independent-packages.md#stream-a-chat-response) exercises a multilingual reply.

[Model sizes](https://github.com/Lakehouse-Typescript/ollama-typescript/blob/main/GUIDE.md#models-and-memory) · [Structured JSON](https://github.com/Lakehouse-Typescript/ollama-typescript/blob/main/GUIDE.md#generate-structured-json) · [Embeddings](https://github.com/Lakehouse-Typescript/ollama-typescript/blob/main/GUIDE.md#compute-embeddings) · [Serve a model](https://github.com/Lakehouse-Typescript/ollama-typescript/blob/main/GUIDE.md#embed-the-server)

## Install from source

From the repository root, install this checkout in a temporary project. The last command prints the version of the installed `ollama` CLI.

```sh
npm install
app=$(mktemp -d)
npm pack --silent --pack-destination "$app"
npm --prefix "$app" install "$app"/*.tgz
"$app/node_modules/.bin/ollama" --version
```
