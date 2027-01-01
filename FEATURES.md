# Ollama TypeScript compatibility

[Project overview](README.md) · [Quick start](README.md#quick-start) · [CLI](README.md#command-line) · [Guide](GUIDE.md)

[HTTP routes](#http-routes) · [Engine](#engine) · [Structured replies](#structured-replies) · [Function calls](#function-calls) · [Token probabilities](#token-probabilities) · [Generation controls](#generation-controls) · [Runtime and storage](#runtime-and-storage)

The implementation targets the [local Ollama HTTP API](https://docs.ollama.com/api/introduction).
The tables below list supported requests and model formats. The three models in the
[quick start](README.md#quick-start) have end-to-end checks.

## HTTP routes

| Method | Path | Behavior |
| --- | --- | --- |
| GET, HEAD | `/` | Service health |
| GET | `/api/version`, `/api/tags`, `/api/ps` | Package version, available models, resident model |
| POST | `/api/generate`, `/api/chat` | Text completion and chat, NDJSON or a single JSON reply |
| POST | `/api/embed`, `/api/embeddings` | Batch and legacy single-input embeddings |
| POST | `/api/show` | Model details, template, parameters, license, GGUF metadata |
| POST | `/api/pull` | Pull a single-file model from the public registry with digest verification |
| HEAD, POST | `/api/blobs/sha256:…` | Check and upload a content-addressed blob |
| POST | `/api/create`, `/api/copy` | Create from a local tag or uploaded GGUF, copy a tag |
| DELETE | `/api/delete` | Remove the tag and retain cached blobs for reuse |
| GET | `/v1/models`, `/v1/models/{id}` | OpenAI-compatible model listing and retrieval |
| POST | `/v1/completions`, `/v1/chat/completions` | Single-choice text output with JSON or SSE and optional streamed usage |
| POST | `/v1/embeddings` | Text or token ID inputs with float or little-endian float32 base64 output |

Native generation, chat, pull, and create routes default to streaming over
HTTP. The TypeScript client defaults to buffered responses. Native stream
errors use an `error` record. Final generation records include counts and
nanosecond durations. The OpenAI-compatible routes default to JSON.

## Engine

- GGUF v2 and v3, little-endian. F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1,
  Q8_0, Q4_K, Q5_K, and Q6_K tensor blocks.
- Dense Llama, Qwen2, and Qwen3 layouts with byte-level BPE, grouped-query
  attention, rotary positions, RMS normalization, SwiGLU, tied or independent
  output weights, and optional query/key normalization. Chat uses ChatML or
  Llama 3 headers selected from the vocabulary. Raw generation accepts
  a complete prompt. Try the preview support for Qwen3 and Llama 3 headers.
- BERT with uncased WordPiece, learned positions, bidirectional attention,
  GELU, mean pooling, and L2 normalization. Decoder embeddings use the last
  normalized hidden state. Use `dimensions` for a renormalized prefix.
  BERT batches share matrix work across short texts, with independent
  positions, attention and pooling for each text. Pass an input array to
  `client.embed` or token sequences to `model.embedBatch`. Results follow
  input order, including duplicates. The server groups identical inputs within
  a request before dispatch. Each position contributes to the token count.
- `/v1/embeddings` accepts text, text batches, a token ID list, or a batch
  of token ID lists. Each list represents one complete input from the
  model's tokenizer. The server checks IDs against the loaded vocabulary.
- The supported workload is local text inference. For vision, custom
  template execution, cloud models, and
  authenticated registries, use an upstream server with those capabilities.
- `ollama-typescript/engine` exposes `inspectGGUF`, `loadModel`, `chatPrompt`,
  and the synchronous `generate` and `generateParts` iterators. Each loaded model owns a mutable
  attention cache. Run one sequence at a time per instance.
- Direct engine calls default to one thread. Use `loadModel(path, undefined, 4)`
  to share matrix calculations across four threads. Call `model.close()` when
  finished to release the helper threads.

## Structured replies

The native [structured output](https://docs.ollama.com/capabilities/structured-outputs)
interface accepts `format: "json"` for an object or array, or a JSON Schema
object for typed output. The OpenAI-compatible endpoints accept
`response_format.type` values `text`, `json_object`, and `json_schema`.
Pass the schema in `response_format.json_schema.schema`.

The decoder groups tokens by leading byte and checks each candidate against
the current grammar state. For narrow choices it computes scores only for
eligible tokens. Requests with `logprobs` use the full vocabulary to preserve
the model's original probabilities. It can cross field boundaries and split UTF-8 characters
between tokens. A complete document ends generation. With a format set,
the grammar controls stopping in place of text stop strings. If the output
budget runs out mid-document, the API returns an error and honors the request's
`keep_alive`. Retry with a larger `num_predict` or `num_ctx` to reuse the
resident model. Set `keep_alive: 0` to release it even when a reply ends early.
For streaming, wait for the final success record before parsing the assembled text.

| Schema feature | Supported form |
| --- | --- |
| Objects | Up to 128 declared properties, any field order, `required`, boolean `additionalProperties` |
| Arrays | Homogeneous `items`, `minItems`, `maxItems` |
| Strings | UTF-8, JSON escapes, `minLength`, `maxLength` |
| Numbers | JSON numbers, integers, inclusive integer ranges of up to 1,024 values with both bounds supplied |
| Choices | Boolean, null, `const`, `enum`, type lists, `anyOf` |
| Reuse | Local JSON Pointer references to definitions, up to 32 schema levels |

For named properties, generation chooses from the declared keys. An open
object with zero declared properties allows arbitrary keys. Schema annotations
such as descriptions and titles are accepted. The server checks keywords before inference and identifies any that need to change.

An `enum` or `const` narrows the combined choices of a type list, `anyOf`, or
local `$ref`. For example, `{"type":["string","null"],"enum":["Paris"]}`
allows only `"Paris"`. Include `null` in the enum to allow it as a result.
Object keys can appear in any order when comparing values. Array order matters.
Generation starts once the intersection contains at least one choice. The validator reports an empty intersection up front.

Run `npm run build && node scripts/benchmark-grammar.mjs` to measure schema
compilation and byte matching on a CPU without loading model weights.

The OpenAI-compatible chat route accepts developer instructions as system
messages and joins text content parts with a newline. Native clients use
plain text messages.

## Function calls

Chat accepts [function tools](https://docs.ollama.com/capabilities/tool-calling)
with object parameter schemas. The decoder uses a constrained JSON choice
between the permitted functions and, in auto mode, a direct answer. Each
function uses its own argument schema. Tool mode and formatted or scored
text replies are separate request modes.

- `tool_choice` accepts `auto`, `required`, `none`, or a named function
  selector such as `{"type":"function","function":{"name":"weather"}}`.
- Up to 32 distinct functions can be offered. A response can request up to
  eight calls. Set `parallel_tool_calls: false` for a single call.
- The server emits a complete tool selection in one streamed delta. Native
  arguments are objects. The OpenAI-compatible route provides JSON strings,
  call IDs and the `tool_calls` finish reason.
- The caller runs the chosen functions. Include the assistant's original
  calls and corresponding results on the next turn. Native results use
  `tool_name` and OpenAI-compatible results use `tool_call_id`.

## Token probabilities

Native chat and generation support `logprobs: true` and `top_logprobs`
from 0 to 20. Each record contains the token text, original bytes, and
natural log probability under the model distribution before penalties,
temperature, candidate filters, and grammar constraints. A constrained
choice can therefore differ from the highest-scoring alternative. Use
the byte arrays to reconstruct characters split across tokens.

OpenAI-compatible chat returns `choices[].logprobs.content`. Text completions
accept an integer `logprobs` count and return token, log probability,
alternative, and text offset arrays. Each text alternatives map includes
the sampled token, even when a grammar selects it outside the top scores.
The offsets count Unicode code points
from the start of the completion. Tokens that split one UTF-8 character
share its starting offset in both streamed and buffered responses.

## Generation controls

| Option | Default | Meaning |
| --- | --- | --- |
| `temperature` | 0.8 | Set to 0 for greedy selection |
| `num_predict` | 128 | Output token budget, with negative values using the available context |
| `num_ctx` | Model and runtime limit | Combined prompt and output window |
| `seed` | Random | Reproducible sampling within this implementation |
| `top_k`, `top_p`, `min_p` | 40, 0.9, 0 | Candidate filters |
| `repeat_penalty`, `repeat_last_n` | 1.1, 64 | Repetition controls |
| `frequency_penalty`, `presence_penalty` | 0, 0 | Count and occurrence penalties |
| `stop` | Model defaults | Stop strings matched across token boundaries |

Model parameters override engine defaults. Request options take priority.
Generation retains the most recent prompt tokens and reserves at least one
output position. Embedding requests truncate long inputs by default. Set
`truncate: false` to receive an error when an input exceeds the context.
If a request reuses the resident model, rejecting an oversized input or
invalid embedding dimensions preserves the model and its original idle deadline.

## Runtime and storage

The server accepts up to 32 inference requests including the running request.
If a client disconnects while waiting, its slot becomes available immediately.
Remaining requests run in arrival order. A full queue returns HTTP 503.
One model worker coordinates inference. It uses up to four CPU threads by default,
including itself, and shares weights across them. Set `--threads` on `serve`
or `threads` in `startServer` to choose a count from 1 to 32. Small operations
run on the coordinating thread. The server reuses shared prompt prefixes
and releases the previous model when switching weights. `keep_alive` accepts
seconds or a string such as `"30s"` or `"5m"`. The default is five minutes. A negative value keeps a model
resident. Zero releases it after the response. Send an empty generation
request to load a model, or include `keep_alive: 0` to unload it.

The loader keeps quantized GGUF matrices packed and shares their bytes across threads.
Each thread decodes tiles of up to 65,536 weights or one full row for wider matrices.
Dense weights and normalization vectors use float32. The default weight storage budget
is 4 GiB. Use `startServer({ quantized: 'float32' })` to expand all weights at startup. Configure `maxWeightBytes` in
`startServer` for a different budget. The attention cache is bounded by the
model context, 8,192 tokens, and 512 MiB of key/value data. JSON requests
accept up to 4 MiB, with a separate 8 GiB per-blob default for weights.

Each decoder keeps up to 64 steps from the latest prompt and continuation,
capped at 8 MiB. It saves raw scores for full projections and hidden states
for filtered projections, allowing retries with fresh schemas or token
probabilities. A retry samples again
with the current settings and reuses scores while the token sequence matches.
At the first change, computation resumes from the matching prefix. BERT
models reuse up to 32 recent embeddings. Decoders reuse the latest embedding
while its context is active. The server releases these caches on model unload.

The store writes a manifest after its layers pass verification. A failed pull
leaves the existing tag available. Choose models from trusted sources and
review their licenses with `show`.
