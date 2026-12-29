import { parentPort, workerData } from 'node:worker_threads';
import { loadModel, generateParts, chatPrompt } from './engine/index.js';
import { IncompleteJsonError } from './engine/grammar.js';
import { normalize } from './engine/math.js';
import { toolMessages, parseToolOutput, type ToolPlan } from './tools.js';
import type { Message, Options, GenerationControls } from './types.js';

export interface Job extends GenerationControls {
  plan?: ToolPlan;
  options: Options;
  system: string;
  messages?: Message[];
  prompt?: string;
  raw?: boolean;
  input?: (string | number[])[];
  inputCounts?: number[];
  base64?: boolean;
  dimensions?: number;
  truncate?: boolean;
}
function encodeEmbedding(vector: number[]) {
  const bytes = Buffer.allocUnsafe(vector.length * 4);
  for (let i = 0; i < vector.length; i++) bytes.writeFloatLE(vector[i], i * 4);
  return bytes.toString('base64');
}

const port = parentPort!;
const model = loadModel(workerData.path, workerData.maxBytes, workerData.threads, { quantized: workerData.quantized });
port.postMessage({ ready: model.maxContext });
port.on('message', (job: Job) => {
  try {
    const { options, input, dimensions } = job;
    if (input) {
      const limit = Math.min(options.num_ctx ?? model.maxContext, model.maxContext);
      if (
        dimensions !== undefined &&
        (!Number.isInteger(dimensions) || dimensions < 1 || dimensions > model.dim)
      )
        return port.postMessage({ invalidInput: 'Invalid embedding dimensions' });
      let prompt_eval_count = 0;
      const sequences: number[][] = [];
      for (const item of input) {
        if (Array.isArray(item) && item.some((id) => id < 0 || id >= model.tokenizer.tokens.length))
          return port.postMessage({ invalidInput: 'Token ID outside the model vocabulary' });
        let ids = typeof item === 'string' ? model.tokenizer.encode(item) : item;
        if (ids.length > limit) {
          if (job.truncate === false)
            return port.postMessage({ invalidInput: 'Input exceeds the context length' });
          ids =
            model.bert && typeof item === 'string'
              ? [...ids.slice(0, limit - 1), ids.at(-1)!]
              : ids.slice(0, limit);
        }
        prompt_eval_count += ids.length * (job.inputCounts?.[sequences.length] ?? 1);
        sequences.push(ids);
      }
      const vectors = model.bert
        ? model.embedBatch(sequences)
        : sequences.map((ids) => (ids.length ? model.embed(ids) : []));
      const unique =
        dimensions && dimensions < model.dim
          ? vectors.map((vector) => normalize(Float32Array.from(vector.slice(0, dimensions))))
          : vectors;
      const embeddings = job.base64 ? unique.map(encodeEmbedding) : unique;
      port.postMessage({ result: { embeddings, prompt_eval_count } });
      return;
    }
    if (!job.messages?.length && !job.prompt) {
      port.postMessage({ result: { done_reason: 'load' } });
      return;
    }
    const prompt = job.raw
      ? job.prompt!
      : chatPrompt(
          model,
          toolMessages(job.messages ?? [{ role: 'user', content: job.prompt! }], job.system, job.plan),
          job.system,
        );
    const generator = generateParts(model, prompt, options, job);
    let payload = '';
    for (;;) {
      const { value, done } = generator.next();
      if (done) {
        if (job.plan) port.postMessage({ chunk: parseToolOutput(payload) });
        port.postMessage({ result: value });
        break;
      }
      if (job.plan) payload += value.text;
      else port.postMessage({ chunk: value });
    }
  } catch (e) {
    if (e instanceof IncompleteJsonError) port.postMessage({ incomplete: e.message });
    else port.postMessage({ error: (e as Error).message });
  }
});
