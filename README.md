# Ollama TypeScript — Local GGUF inference and embeddings

Run GGUF language models and generate embeddings on a CPU with a TypeScript inference engine for Node.js. Use the local HTTP server, CLI, or streaming client on Node.js 22.15+. The engine uses Node.js built-ins.

[Quick start](#quick-start) · [Features](https://github.com/Lakehouse-Typescript/ollama-typescript/blob/main/FEATURES.md) · [Client](#stream-a-reply) · [Structured output](#generate-structured-json) · [Tools](#request-a-function-call) · [Local models](#create-a-model) · [Embeddings](#compute-embeddings) · [Apache 2.0](LICENSE)

## Quick start

The installed command is `ollama`. Its aliases are `ollama-ts` and `ollama-typescript`.

Install the CLI and library in your project and start the local server.

```sh
npm install ollama-typescript
npx ollama serve
```

In another terminal in the same directory, check that the server is ready.

```sh
curl --fail http://127.0.0.1:11434/api/version
```

The JSON response includes a `version` string. This check runs before any
model download. To try a short chat, run the following command. The first
run downloads and verifies the model from the public Ollama registry.

```sh
npx ollama run smollm2:135m --temperature 0 --num-predict 24 "What is the capital of France?"
```

Run `npx ollama run smollm2:135m` to start an interactive chat. Use
`/clear` for a fresh conversation and `/bye` to exit. Pipe text into `run` for
a single reply. Use `--raw` to supply the complete prompt.

| Model | Download | Decoded weights | Use |
| --- | ---: | ---: | --- |
| `smollm2:135m` | 271 MB | 538 MB | Short chats and completions |
| `qwen2.5:0.5b` | 398 MB | 1.98 GB | Multilingual chat |
| `all-minilm` | 46 MB | 90 MB | 384-dimensional text embeddings |

Allow extra memory for the tokenizer, temporary buffers, and attention cache.
The engine expands weights to float32 at load time. Short prompts and concise
replies work well on a CPU.

The server uses up to four CPU threads by default. Set a thread count with
`npx ollama serve --threads 2` or `startServer({ threads: 2 })`.
Threads share a single copy of the weights. Choose one thread to leave
more CPU time for other applications.

## Stream a reply

Use the `/client` import to connect to an existing server. The [chat example](examples/chat.mjs)
shows the request loop, and the [structured example](examples/structured.mjs)
uses a schema for a machine-readable answer.

Run `node node_modules/ollama-typescript/examples/chat.mjs` after the quick start. To use the client in an application, import it from `ollama-typescript/client`.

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

`num_predict` sets the maximum number of generated tokens. The final
response reports `eval_count`, which can be smaller when the model finishes
early. Use this count to compare runs, since a streamed chunk can contain
more than one character.

The client returns one response by default. Set `stream: true` for an async
iterator. Break out of the loop or call `await stream.return()` to stop early.
This releases the response even before the first read and ends a waiting
`next()` with `done: true`. To reject a waiting read with a cancellation
reason, pass an `AbortSignal` as `signal` and abort it.

The discovery calls `version({ signal })`, `list({ signal })` and
`ps({ signal })` also accept cancellation. For example, use
`await client.list({ signal: AbortSignal.timeout(5000) })` to give the
server five seconds to list installed models.

The client also connects to an existing Ollama server. The client-only
import uses the standard Fetch and Streams APIs.

### Connect another application

Use `http://127.0.0.1:11434` as the server root for Ollama clients such as
`ChatOllama`. For an OpenAI-compatible Chat Completions client, set the API
root to `http://127.0.0.1:11434/v1`. Both clients can use the same
`smollm2:135m` model from the quick start. Check the installed model names
with `curl --fail http://127.0.0.1:11434/api/tags`.

## Generate structured JSON

Use a JSON Schema to constrain the model as it generates each token.
The example limits the capital to three candidate cities.

```sh
npx ollama run smollm2:135m --temperature 0 --format node_modules/ollama-typescript/examples/capital.schema.json "Return JSON with the capital of France."
node node_modules/ollama-typescript/examples/structured.mjs
```

The CLI also accepts `--format json` for a free-form object or array. In the
client, pass `format: 'json'` or a schema object to `generate` or `chat`.
The [structured example](examples/structured.mjs) parses the result and
prints each token's log probability. Set `logprobs: true` and
`top_logprobs: 2` to inspect the two leading alternatives per token.

## Request a function call

Run `node node_modules/ollama-typescript/examples/tools.mjs` to let the model select arguments for a
weather lookup. The [example](examples/tools.mjs) uses sample data and
sends the lookup result back to the model for a structured summary. It
checks both fields against the observation before presenting the summary.

The application controls execution. Check each function name and argument,
invoke the corresponding local implementation, and append the assistant
message followed by a `role: 'tool'` result. Choose `tool_choice: 'required'`
for a mandatory call or use the default `'auto'` for a call or direct answer.

## Compute embeddings

```sh
npx ollama pull all-minilm
npx ollama embed all-minilm "A cat sleeps on the sofa."
node node_modules/ollama-typescript/examples/similarity.mjs
```

`embed` accepts one string or an array and returns unit vectors in input order.
The dot product of two unit vectors gives their cosine similarity.

## Create a model

Save the following as `Modelfile` and run the commands below.

```text
FROM smollm2:135m
SYSTEM """Answer each question in a single sentence."""
PARAMETER temperature 0
PARAMETER num_predict 40
```

```sh
npx ollama create concise -f Modelfile
npx ollama run concise "How does a compass work?"
npx ollama show concise
npx ollama stop concise
```

For local weights, use `FROM ./model.gguf` with a supported GGUF file.
Paths resolve from the Modelfile directory. The CLI uploads the file by
SHA-256 digest. Derived models share the original weight blob.

## Embed the server

```ts
import { ModelStore, Ollama, startServer } from 'ollama-typescript';

const store = new ModelStore('./models');
const server = await startServer({ store, port: 0 });
try {
  const client = new Ollama({ host: server.url });
  await client.pull({ model: 'all-minilm' });
  const result = await client.embed({ model: 'all-minilm', input: ['oak', 'maple'] });
  console.log(result.embeddings.length);
} finally {
  await server.close();
}
```

The default address is `http://127.0.0.1:11434`. Set `OLLAMA_HOST` or
`--host` for the CLI. Keep this unauthenticated service on a trusted local
interface. Set `OLLAMA_TS_MODELS` to choose a store directory.
If unset, the store uses `OLLAMA_MODELS`. The default is
`~/.ollama-typescript/models`. The server supports asynchronous disposal.

## Handle errors

Import `OllamaError` and `isOllamaError` from `ollama-typescript` or
`ollama-typescript/errors`. Use `isOllamaError(error, 404)` to narrow a caught
value and its `status` in TypeScript. The guard checks the error class and the
exact status.

## Development

| Command | Purpose |
| --- | --- |
| `npm run typecheck` | Check TypeScript types |
| `npm test` | Build and run the offline suite with a generated GGUF model |
| `npm run test:models` | Exercise all three models locally, downloading about 715 MB on the first run |
| `npm run bench -- smollm2:135m 4` | Measure local inference with four threads |
| `npm pack` | Build an installable tarball |

The model suite uses `.local/models` by default. Set `OLLAMA_TS_MODELS` to
reuse a different store. The suite checks a greedy reference completion,
normalized embedding coordinates, semantic similarity, streaming, unloading, schema constraints, token scores,
and tool requests.

The benchmark uses the same model store as the model suite. Run it with a
cached model and a thread count from 1 to 32. An optional third argument
sets the prompt length in tokens, as in `npm run bench -- all-minilm 4 193`.
The benchmark reports load time, peak process memory, and medians from
five warm runs. Each run measures a fresh prompt followed by an identical
retry, including up to five decode steps for language models. Compare one
and four threads on the same machine to choose a setting.

To measure tokenization separately, run `npm run build` followed by
`node scripts/benchmark-tokenizer.mjs smollm2:135m`. The script reads a
cached model's vocabulary without loading its weights. It reports the median
of seven warm runs on a short prompt, repeated prose, source code, a run of
one character and a long word with varied letters.

After building, run `node scripts/benchmark-sampling.mjs` to measure token
selection alone. It reports the median of 21 warm draws at each `top_k`
setting using 151,936 synthetic scores. This benchmark runs offline.

See [FEATURES.md](FEATURES.md) for supported endpoints, model layouts, and
runtime limits.

### Compare parallel projections

Use a row count that leaves a partial worker tile. The parallel fixtures
check output order, bias, floating-point reduction order and the values
retained by earlier results.

```sh
npm run build
node --test test/parallel.test.mjs
```
