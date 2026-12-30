import { HttpError } from './store.js';
import { validateOptions } from './engine/index.js';
import type { Job } from './worker.js';
import type { Options, JsonSchema } from './types.js';
import { planTools } from './tools.js';
import { JsonConstraint } from './engine/grammar.js';

export type Body = Record<string, unknown>;
export function bad(message: string): never {
  throw new HttpError(400, message);
}
export function object(v: unknown): Body {
  if (!v || typeof v !== 'object' || Array.isArray(v)) bad('Expected JSON object');
  return v as Body;
}
export function string(v: unknown, key: string): string {
  if (typeof v !== 'string') bad('Expected string for ' + key);
  return v;
}
export function bool(v: unknown, fallback: boolean) {
  if (v === undefined) return fallback;
  if (typeof v !== 'boolean') bad('Expected boolean');
  return v;
}
export function embeddingInputs(input: unknown, open: boolean): string[] | number[][] {
  if (open && Array.isArray(input)) {
    if (!input.length) bad('Expected at least one embedding input');
    if (typeof input[0] === 'number' || Array.isArray(input[0])) {
      const sequences = typeof input[0] === 'number' ? [input] : input;
      if (!sequences.every((ids) => Array.isArray(ids) && ids.length && ids.every(Number.isSafeInteger)))
        bad('Expected nonempty lists of token IDs');
      return sequences;
    }
  }
  if (!Array.isArray(input)) return [string(input, 'input')];
  if (input.every((v) => typeof v === 'string')) return input;
  bad('Expected string for input');
}
// A batch contains either strings or exact integer sequences. Keep one
// worker input per distinct prompt while retaining every response index.
export function groupInputs(job: Job, inputs: string[] | number[][]) {
  if (inputs.length > 1024) bad('At most 1024 inputs per request');
  if (
    inputs.length < 2 ||
    (typeof inputs[0] === 'string' && new Set<string | number[]>(inputs).size === inputs.length)
  ) {
    job.input = inputs;
    return;
  }
  const seen = new Map<string, number>();
  const unique: (string | number[])[] = [];
  const order: number[] = [];
  const counts: number[] = [];
  for (const item of inputs) {
    const key = typeof item === 'string' ? item : item.join(',');
    let index = seen.get(key);
    if (index === undefined) {
      index = unique.length;
      seen.set(key, index);
      unique.push(item);
      counts.push(0);
    }
    order.push(index);
    counts[index]++;
  }
  job.input = unique;
  if (unique.length < inputs.length) {
    job.inputCounts = counts;
    return order;
  }
}
export function options(v: unknown): Options {
  const o = object(v === undefined ? {} : v);
  validateOptions(o);
  return o;
}
export function generationControls(job: Job, body: Body, open: boolean, chat: boolean) {
  if (
    body.tools !== undefined ||
    body.tool_choice !== undefined ||
    body.parallel_tool_calls !== undefined
  ) {
    if (!chat) bad('Tools require chat');
    job.plan = planTools(body.tools ?? [], body.tool_choice, bool(body.parallel_tool_calls, true));
  }
  if (body.format !== undefined && body.format !== null && body.format !== '') {
    if (open) bad('Use response_format for this endpoint');
    job.format = body.format === 'json' ? 'json' : (object(body.format) as JsonSchema);
  }
  if (body.response_format != null) {
    if (!open) bad('Use format for this endpoint');
    const f = object(body.response_format);
    if (f.type === 'json_object') job.format = { type: 'object' };
    else if (f.type === 'json_schema') job.format = object(object(f.json_schema).schema) as JsonSchema;
    else if (f.type !== 'text') bad('Unknown response_format');
  }
  if (open && !chat && body.logprobs != null) {
    if (typeof body.logprobs !== 'number') bad('Expected a logprobs count');
    job.logprobs = true;
    job.top_logprobs = body.logprobs;
  } else {
    job.logprobs = bool(body.logprobs ?? undefined, false);
    if (body.top_logprobs != null) job.top_logprobs = body.top_logprobs as number;
  }
  const k = job.top_logprobs;
  if (k !== undefined && (!job.logprobs || !Number.isInteger(k) || k < 0 || k > 20))
    bad('top_logprobs requires logprobs and an integer from 0 to 20');
  if (job.plan) {
    if (job.format || job.logprobs)
      bad('Use tool calling separately from response formats and logprobs');
    job.format = job.plan.schema;
  }
  if (job.format) new JsonConstraint(job.format);
}
