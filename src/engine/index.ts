import { type LanguageModel } from './model.js';
import { IncompleteJsonError, JsonConstraint } from './grammar.js';
import type { Message, Options, GenerationControls, Logprob } from '../types.js';
export { loadModel, type LanguageModel } from './model.js';
export { inspectGGUF, type Header, type Metadata, type Tensor } from './gguf.js';
export { Tokenizer } from './tokenizer.js';
export type {
  Options,
  Message,
  JsonSchema,
  OutputFormat,
  GenerationControls,
  Logprob,
} from '../types.js';

export function validateOptions(options: Options) {
  if (!options || typeof options !== 'object' || Array.isArray(options))
    throw Error('Expected options object');
  const bounds: Record<string, [number, number, boolean?]> = {
    temperature: [0, 100],
    num_ctx: [2, 1048576, true],
    num_predict: [-2, 1048576, true],
    seed: [-1, 4294967295, true],
    top_k: [0, 1000000, true],
    top_p: [0, 1],
    min_p: [0, 1],
    repeat_penalty: [0, 100],
    repeat_last_n: [-1, 1048576, true],
    frequency_penalty: [-2, 2],
    presence_penalty: [-2, 2],
  };
  for (const [key, v] of Object.entries(options)) {
    if (key === 'stop') {
      if (
        !Array.isArray(v) ||
        v.length > 128 ||
        !v.every((s) => typeof s === 'string' && s.length > 0 && s.length <= 4096)
      )
        throw Error('Invalid stop sequences');
      continue;
    }
    if (!Object.hasOwn(bounds, key)) throw Error('Unsupported option ' + key);
    const [min, max, integer] = bounds[key];
    if (!Number.isFinite(v) || v < min || v > max || (integer && !Number.isInteger(v)))
      throw Error('Invalid option ' + key);
  }
}

function random(seed?: number) {
  if (seed === undefined || seed === -1) return Math.random;
  let state = seed;
  return () => {
    // Mulberry32 mixes neighboring seeds before the first sample.
    state = (state + 0x6d2b79f5) >>> 0;
    let x = Math.imul(state ^ (state >>> 15), state | 1);
    x ^= x + Math.imul(x ^ (x >>> 7), x | 61);
    return ((x ^ (x >>> 14)) >>> 0) / 4294967296;
  };
}

type Selection = number[] | ((id: number) => boolean);

function allowedTokens(tokenizer: LanguageModel['tokenizer'], constraint: JsonConstraint): Selection {
  const { first, groups } = tokenizer.tokenPrefixes();
  function allowed(id: number) {
    const byte = first[id];
    if (byte === 256) return constraint.complete && tokenizer.end.has(id);
    return constraint.canStart(byte) && constraint.accepts(tokenizer.tokenBytes(id));
  }
  // Prefer dense projection for open strings or any other broad prefix set.
  const limit = Math.floor(first.length / 32);
  const ids: number[] = [];
  for (let b = 0; b < groups.length; b++) {
    const group = groups[b];
    if (!group.length || !constraint.canStart(b)) continue;
    if (ids.length + group.length > limit) return allowed;
    for (const id of group) ids.push(id);
  }
  if (constraint.complete) {
    for (const id of tokenizer.end) if (id >= 0 && id < first.length) ids.push(id);
  }
  // Preserve the vocabulary's tie order for greedy and seeded sampling.
  return ids.filter(allowed).sort((a, b) => a - b);
}

// Stable high-to-low order for large or unbounded top_k. Equal scores must
// retain candidate order because the same random draw should pick the same id.
function rankTokens(logits: Float32Array, candidates?: number[], allowed?: (id: number) => boolean) {
  const length = candidates?.length ?? logits.length;
  let order = new Uint32Array(length);
  let count = 0;
  for (let j = 0; j < length; j++) {
    const id = candidates ? candidates[j] : j;
    if (!allowed || allowed(id)) order[count++] = id;
  }
  order = order.subarray(0, count);
  // Avoid vocabulary-sized scratch space for a sparse grammar.
  const compare = (a: number, b: number) => logits[b] - logits[a];
  if (count < 1024 || count * 32 < logits.length) return order.sort(compare);

  // Map IEEE 754 bits to ascending unsigned keys. Positive scores run in
  // reverse bit order, negatives already have increasing magnitude. Tie ±0.
  const bits = new Uint32Array(logits.buffer, logits.byteOffset, logits.length);
  const keys = new Uint32Array(logits.length);
  const low = new Uint32Array(2048),
    mid = new Uint32Array(2048),
    high = new Uint32Array(1024);
  for (let j = 0; j < count; j++) {
    const id = order[j];
    if (Number.isNaN(logits[id])) return Array.from(order).sort(compare);
    const word = logits[id] === 0 ? 0 : bits[id];
    const key = word >>> 31 ? word : ~word & 0x7fffffff;
    keys[id] = key;
    low[key & 2047]++;
    mid[(key >>> 11) & 2047]++;
    high[key >>> 22]++;
  }

  // Three stable counting passes, least significant digit first.
  let scratch = new Uint32Array(count);
  let shift = 0;
  for (const offsets of [low, mid, high]) {
    let start = 0;
    for (let i = 0; i < offsets.length; i++) {
      const size = offsets[i];
      offsets[i] = start;
      start += size;
    }
    for (let i = 0; i < count; i++) {
      const id = order[i];
      scratch[offsets[(keys[id] >>> shift) & 2047]++] = id;
    }
    [order, scratch] = [scratch, order];
    shift += 11;
  }
  return order;
}

export function sample(
  logits: Float32Array,
  history: number[],
  opts: Options,
  rng: () => number,
  selection?: Selection,
) {
  const allowed = typeof selection === 'function' ? selection : undefined;
  const candidates = Array.isArray(selection) ? selection : undefined;
  const length = candidates?.length ?? logits.length;
  const {
    temperature = 0.8,
    top_k = 40,
    top_p = 0.9,
    min_p = 0,
    repeat_penalty = 1.1,
    repeat_last_n = 64,
    frequency_penalty = 0,
    presence_penalty = 0,
  } = opts;
  const counts = new Map<number, number>();
  for (
    let j = repeat_last_n < 0 ? 0 : Math.max(0, history.length - repeat_last_n);
    j < history.length;
    j++
  ) {
    const id = history[j];
    counts.set(id, 1 + (counts.get(id) ?? 0));
  }
  for (const [id, count] of counts) {
    const v = logits[id],
      p = repeat_penalty || 1;
    logits[id] = (v > 0 ? v / p : v * p) - frequency_penalty * count - presence_penalty;
  }
  if (temperature === 0 || top_k === 1) {
    let best = -1;
    for (let j = 0; j < length; j++) {
      const i = candidates ? candidates[j] : j;
      if ((best < 0 || logits[i] > logits[best]) && (!allowed || allowed(i))) best = i;
    }
    if (best < 0 || !Number.isFinite(logits[best])) throw Error('No valid next token');
    return best;
  }
  // Most requests only need a few dozen candidates out of a large vocabulary.
  let order: number[] | Uint32Array;
  if (top_k > 0 && top_k <= 256) {
    order = [];
    let cutoff = -Infinity;
    for (let j = 0; j < length; j++) {
      const i = candidates ? candidates[j] : j;
      if (logits[i] <= cutoff && order.length === top_k) continue;
      if (allowed && !allowed(i)) continue;
      let pos = order.length;
      while (pos > 0 && logits[i] > logits[order[pos - 1]]) pos--;
      order.splice(pos, 0, i);
      if (order.length > top_k) order.pop();
      if (order.length === top_k) cutoff = logits[order[top_k - 1]];
    }
  } else {
    order = rankTokens(logits, candidates, allowed);
  }
  const best = order[0];
  if (!Number.isFinite(logits[best])) throw Error('No valid next token');
  const probs: number[] = [];
  let sum = 0;
  for (let i = 0; i < Math.min(top_k || order.length, order.length); i++) {
    const prob = Math.exp((logits[order[i]] - logits[best]) / temperature);
    if (prob < min_p) break;
    probs.push(prob);
    sum += prob;
  }
  let mass = 0;
  for (const p of probs) {
    mass += p;
    if (mass >= top_p * sum) break;
  }
  let draw = rng() * mass;
  for (let i = 0; i < probs.length; i++) if ((draw -= probs[i]) <= 0) return order[i];
  return best;
}

export function chatPrompt(model: LanguageModel, messages: Message[], system = '') {
  const turns =
    system && messages[0]?.role !== 'system'
      ? [{ role: 'system', content: system }, ...messages]
      : messages;
  const ids = model.tokenizer.ids;
  if (ids.has('<|im_start|>'))
    return (
      turns.map((m) => '<|im_start|>' + m.role + '\n' + m.content + '<|im_end|>\n').join('') +
      '<|im_start|>assistant\n'
    );
  if (ids.has('<|start_header_id|>'))
    return (
      turns
        .map((m) => '<|start_header_id|>' + m.role + '<|end_header_id|>\n\n' + m.content + '<|eot_id|>')
        .join('') + '<|start_header_id|>assistant<|end_header_id|>\n\n'
    );
  throw Error('Unknown chat template. Use raw generation.');
}

// KMP fallback lengths let overlapping stops resume without rescanning prior
// tokens. Stop strings are limited to 4096 UTF-16 code units.
function stopFallback(stop: string) {
  const fallback = new Uint16Array(stop.length);
  for (let i = 1, n = 0; i < stop.length; i++) {
    while (n && stop[i] !== stop[n]) n = fallback[n - 1];
    if (stop[i] === stop[n]) n++;
    fallback[i] = n;
  }
  return fallback;
}

export class StopBuffer {
  private pending = '';
  private readonly patterns: { stop: string; matched: number; fallback?: Uint16Array }[];
  constructor(stops: string[]) {
    this.patterns = stops.map((stop) => ({ stop, matched: 0 }));
  }
  push(piece: string) {
    if (!this.patterns.length || !piece) return { text: piece, done: false };
    const length = this.pending.length + piece.length;
    let first = length,
      hold = 0,
      longest = '';
    for (const pattern of this.patterns) {
      const { stop } = pattern;
      let n = pattern.matched;
      for (let i = 0; i < piece.length; i++) {
        // Most stop strings never match a prefix. Build the table only on demand.
        while (n && piece[i] !== stop[n]) {
          const fallback = (pattern.fallback ??= stopFallback(stop));
          n = fallback[n - 1];
        }
        if (piece[i] === stop[n]) n++;
        if (n === stop.length) {
          // Another stop can finish later in this piece but start earlier.
          first = Math.min(first, this.pending.length + i + 1 - n);
          break;
        }
      }
      pattern.matched = n;
      if (n > hold) {
        hold = n;
        longest = stop;
      }
    }
    if (first < length) return { text: (this.flush() + piece).slice(0, first), done: true };
    // The held suffix is exactly a prefix of one stop. Reference that prefix
    // directly so a growing match doesn't require copying the entire buffer.
    const emit = length - hold;
    const text =
      emit <= this.pending.length
        ? this.pending.slice(0, emit)
        : this.pending + piece.slice(0, emit - this.pending.length);
    this.pending = longest.slice(0, hold);
    return { text, done: false };
  }
  flush() {
    const s = this.pending;
    this.pending = '';
    for (const pattern of this.patterns) pattern.matched = 0;
    return s;
  }
}

function probability(model: LanguageModel, logits: Float32Array, id: number, k: number): Logprob {
  // Report the model distribution before sampling controls and grammar masks.
  const top: number[] = [];
  let max = -Infinity;
  for (let i = 0; i < logits.length; i++) {
    max = Math.max(max, logits[i]);
    if (!k || (top.length === k && logits[i] <= logits[top[k - 1]])) continue;
    let j = top.length;
    while (j && logits[i] > logits[top[j - 1]]) j--;
    top.splice(j, 0, i);
    if (top.length > k) top.pop();
  }
  let sum = 0;
  for (let i = 0; i < logits.length; i++) sum += Math.exp(logits[i] - max);
  const logZ = Math.log(sum) + max;
  function entry(i: number) {
    const bytes = model.tokenizer.tokenBytes(i);
    return {
      token: Buffer.from(bytes).toString('utf8'),
      bytes: Array.from(bytes),
      logprob: logits[i] - logZ,
    };
  }
  return { ...entry(id), ...(k ? { top_logprobs: top.map(entry) } : {}) };
}

export interface GenerationPart {
  text: string;
  logprobs?: Logprob[];
}
export function* generateParts(
  model: LanguageModel,
  prompt: string,
  options: Options = {},
  controls: GenerationControls = {},
  check = () => {},
) {
  return yield* generateWithContext(model, prompt, options, controls, check, (part) => part);
}

// A suspended generator owns its cache. Retain one completed cache for prompt retries.
type Context = ReturnType<NonNullable<LanguageModel['createContext']>>;
const idleContexts = new WeakMap<LanguageModel, Context>();

function* generateWithContext<T>(
  model: LanguageModel,
  prompt: string,
  options: Options,
  controls: GenerationControls,
  check: () => void,
  emit: (part: GenerationPart) => T,
) {
  const context = idleContexts.get(model) ?? model.createContext?.();
  idleContexts.delete(model);
  try {
    return yield* decodeParts(model, context ?? model, prompt, options, controls, check, emit);
  } finally {
    if (context) idleContexts.set(model, context);
  }
}

function* decodeParts<T>(
  model: LanguageModel,
  context: Pick<LanguageModel, 'logits' | 'next'>,
  prompt: string,
  options: Options,
  controls: GenerationControls,
  check: () => void,
  emit: (part: GenerationPart) => T,
) {
  validateOptions(options);
  const { format, logprobs, top_logprobs = 0 } = controls;
  if (
    !Number.isInteger(top_logprobs) ||
    top_logprobs < 0 ||
    top_logprobs > 20 ||
    (top_logprobs && !logprobs)
  )
    throw Error('top_logprobs requires logprobs and an integer from 0 to 20');
  const constraint = format === undefined ? undefined : new JsonConstraint(format);
  const rng = random(options.seed),
    decoder = new TextDecoder(),
    filter = !constraint && options.stop?.length ? new StopBuffer(options.stop) : undefined;
  const limit = Math.min(options.num_ctx ?? model.maxContext, model.maxContext);
  const tokenizer = model.tokenizer;
  const ids = tokenizer.encode(prompt).slice(-(limit - 1));
  const requested = options.num_predict ?? 128;
  const count = Math.min(requested < 0 ? limit : requested, limit - ids.length);
  const start = process.hrtime.bigint();
  let selection = constraint && allowedTokens(tokenizer, constraint);
  // Reported probabilities always use the full, unmasked distribution.
  const projectedRows = () => (!logprobs && Array.isArray(selection) ? selection : undefined);
  let logits = context.logits(ids, check, projectedRows());
  const promptTime = process.hrtime.bigint();
  const prompt_eval_count = ids.length;
  let eval_count = 0,
    stopped = false,
    endToken = false;
  const pending: Logprob[] = [];
  let emittedBytes = 0;
  function part(text: string): GenerationPart {
    if (!logprobs) return { text };
    emittedBytes += Buffer.byteLength(text);
    const rows: Logprob[] = [];
    while (pending.length && emittedBytes > 0) {
      const row = pending.shift()!;
      emittedBytes -= row.bytes.length;
      rows.push(row);
    }
    return { text, logprobs: rows };
  }
  for (let i = 0; i < count; i++) {
    check();
    const id = sample(logprobs ? logits.slice() : logits, ids, options, rng, selection);
    eval_count++;
    if (tokenizer.end.has(id)) {
      endToken = true;
      break;
    }
    ids.push(id);
    const bytes = tokenizer.tokenBytes(id);
    constraint?.advance(bytes);
    if (logprobs) pending.push(probability(model, logits, id, top_logprobs));
    const decoded = decoder.decode(bytes, { stream: true });
    const piece = filter?.push(decoded) ?? { text: decoded, done: constraint?.finished };
    if (piece.text) yield emit(part(piece.text));
    if (piece.done) {
      stopped = true;
      break;
    }
    if (i + 1 < count) {
      if (constraint) selection = allowedTokens(tokenizer, constraint);
      logits = context.next(id, check, projectedRows());
    }
  }
  if (constraint && !constraint.complete)
    throw new IncompleteJsonError('JSON output incomplete. Increase num_predict or num_ctx.');
  // Bytes buffered after a stop belong to the discarded suffix. Otherwise
  // the decoder's final character can itself complete a stop sequence.
  if (!stopped) {
    const tail = decoder.decode();
    const last = filter?.push(tail) ?? { text: tail, done: false };
    stopped = last.done;
    const rest = last.text + (filter?.flush() ?? '');
    if (rest) yield emit(part(rest));
  }
  return {
    done_reason: stopped || endToken || constraint?.complete ? ('stop' as const) : ('length' as const),
    prompt_eval_count,
    eval_count,
    prompt_eval_duration: Number(promptTime - start),
    eval_duration: Number(process.hrtime.bigint() - promptTime),
  };
}

export function* generate(
  model: LanguageModel,
  prompt: string,
  options: Options = {},
  check = () => {},
  controls: GenerationControls = {},
) {
  return yield* generateWithContext(model, prompt, options, controls, check, (part) => part.text);
}
