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
  input?: string[];
  dimensions?: number;
  truncate?: boolean;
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
      for (const text of input) {
        let ids = model.tokenizer.encode(text);
        if (ids.length > limit) {
          if (job.truncate === false)
            return port.postMessage({ invalidInput: 'Input exceeds the context length' });
          ids = model.bert ? [...ids.slice(0, limit - 1), ids.at(-1)!] : ids.slice(0, limit);
        }
        prompt_eval_count += ids.length;
        sequences.push(ids);
      }
      const vectors = model.bert
        ? model.embedBatch(sequences)
        : sequences.map((ids) => (ids.length ? model.embed(ids) : []));
      const embeddings = dimensions
        ? vectors.map((vector) => normalize(Float32Array.from(vector.slice(0, dimensions))))
        : vectors;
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
