import { loadWeights } from './gguf.js';
import { allocateWeights, rowOf, type Matrix, type MatrixPart } from './weights.js';
import { attention, norm, normalize, residual, selectedLogits, type Vector } from './math.js';
import { createProjector, encoderBatchSize, stagingElements, validateThreads } from './parallel.js';
import { Tokenizer } from './tokenizer.js';

function startsWith(history: number[], ids: number[]) {
  if (history.length < ids.length) return false;
  for (let i = 0; i < ids.length; i++) if (history[i] !== ids[i]) return false;
  return true;
}

function rotation(size: number, pos: number, base: number, factors?: Vector) {
  // Every layer uses the same angles for this position. Retain double
  // precision until the rotated query and key are stored as float32.
  const angles = new Float64Array(size);
  for (let i = 0; i < size / 2; i++) {
    const angle = (pos * base ** ((-2 * i) / size)) / (factors?.[i] ?? 1);
    angles[2 * i] = Math.cos(angle);
    angles[2 * i + 1] = Math.sin(angle);
  }
  return angles;
}

function rotary(x: Vector, angles: Float64Array, interleaved: boolean) {
  const size = angles.length,
    delta = interleaved ? 1 : size / 2;
  for (let i = 0; i < size / 2; i++) {
    const cos = angles[2 * i],
      sin = angles[2 * i + 1];
    for (let j = interleaved ? 2 * i : i; j < x.length; j += size) {
      const a = x[j],
        b = x[j + delta];
      x[j] = a * cos - b * sin;
      x[j + delta] = a * sin + b * cos;
    }
  }
}

const attentionNames = ['attn_q', 'attn_k', 'attn_v'];
const feedForwardNames = ['ffn_up', 'ffn_gate'];

function* projectionGroups(names: IterableIterator<string>) {
  for (const name of names) {
    const match = /^(blk\.\d+\.)(attn_q|ffn_gate)\.weight$/.exec(name);
    if (!match) continue;
    const parts = match[2] === 'attn_q' ? attentionNames : feedForwardNames;
    yield parts.map((part) => match[1] + part + '.weight');
  }
}

export function loadModel(path: string, maxBytes = 4 * 1024 ** 3, threads = 1, options: { quantized?: 'packed' | 'float32' } = {}) {
  if (!Number.isSafeInteger(maxBytes) || maxBytes <= 0)
    throw Error('Invalid weight memory limit');
  validateThreads(threads);
  if (options.quantized !== undefined && !['packed', 'float32'].includes(options.quantized))
    throw Error('Expected quantized storage to be packed or float32');
  const { metadata: m, get, matrix, has, packed, weightBytes } = loadWeights(
    path, maxBytes, threads > 1, projectionGroups, options.quantized !== 'float32',
  );
  const arch = String(m['general.architecture']);
  if (!['llama', 'qwen2', 'qwen3', 'bert'].includes(arch))
    throw Error('Unsupported model architecture ' + arch);
  const bert = arch === 'bert';
  const tokenizer = new Tokenizer(m);
  const num = (name: string, fallback?: number) => Number(m[arch + '.' + name] ?? fallback);
  const dim = num('embedding_length'),
    ff = num('feed_forward_length'),
    layers = num('block_count');
  const heads = num('attention.head_count'),
    kvHeads = num('attention.head_count_kv', heads);
  const size = num('attention.key_length', dim / heads),
    kv = kvHeads * size,
    qdim = heads * size;
  const context = num('context_length'),
    eps = num(bert ? 'attention.layer_norm_epsilon' : 'attention.layer_norm_rms_epsilon', 1e-5);
  const base = num('rope.freq_base', 10000);
  const pooling = num('pooling_type', 1);
  if (bert && ![1, 2, 3].includes(pooling)) throw Error('Unsupported BERT pooling type ' + pooling);
  const scaling = m[arch + '.rope.scaling.type'];
  const factor = scaling === 'linear' ? num('rope.scaling.factor') : 1;
  if (!Number.isFinite(factor) || factor <= 0) throw Error('Invalid linear RoPE scaling factor');
  if (
    ![dim, ff, layers, heads, kvHeads, size, context].every((x) => Number.isSafeInteger(x) && x > 0) ||
    layers > 512 ||
    heads % kvHeads ||
    size % 2 ||
    num('rope.dimension_count', size) !== size ||
    num('attention.value_length', size) !== size ||
    bert !== tokenizer.bert
  )
    throw Error('Unsupported model dimensions');
  const tokens = tokenizer.tokens.length;
  const table = matrix('token_embd.weight', dim, tokens);
  const row = (id: number) => {
    if (!Number.isInteger(id) || id < 0 || id >= tokens) throw Error('Invalid token id');
    return rowOf(table, id, dim);
  };
  const matrices: Matrix[] = [];
  function bind(w: Matrix, bias?: Vector) {
    matrices.push(w);
    if (bias) matrices.push(bias);
    return (x: Vector[], tails?: Uint8Array) => project(w, x, bias, tails);
  }
  function projection(name: string, cols: number, rows: number) {
    return bind(
      matrix(name + '.weight', cols, rows),
      has(name + '.bias') ? get(name + '.bias', rows) : undefined,
    );
  }
  function combined(prefix: string, names: string[], widths: number[]) {
    const rows = widths.reduce((a, b) => a + b, 0);
    let bias: Vector | undefined;
    const parts: MatrixPart[] = [];
    let offset = 0;
    for (const [i, part] of names.entries()) {
      const name = prefix + part;
      const w = matrix(name + '.weight', dim, widths[i]);
      if (w instanceof Float32Array) parts.push(w);
      else parts.push(...w.parts);
      if (has(name + '.bias')) {
        bias ??= allocateWeights(rows, threads > 1);
        bias.set(get(name + '.bias', widths[i]), offset);
      }
      offset += widths[i];
    }
    return bind(packed.get(prefix + names[0] + '.weight') ?? { length: rows * dim, parts }, bias);
  }
  function normalization(name: string, width = dim) {
    const w = get(name + '.weight', width),
      b = bert ? get(name + '.bias', width) : undefined;
    return (x: Vector) => norm(x, w, eps, b);
  }
  const weights = Array.from({ length: layers }, (_, i) => {
    const prefix = 'blk.' + i + '.';
    const proj = (name: string, cols: number, rows: number) => projection(prefix + name, cols, rows);
    function headNorm(name: string) {
      if (!has(prefix + name + '.weight')) return (x: Vector) => x;
      const scale = normalization(prefix + name, size);
      return (x: Vector) => {
        for (let j = 0; j < x.length; j += size) x.set(scale(x.subarray(j, j + size)), j);
        return x;
      };
    }
    const qkv = combined(prefix, attentionNames, [qdim, kv, kv]);
    const qNorm = headNorm('attn_q_norm'),
      kNorm = headNorm('attn_k_norm');
    return {
      attentionInputs(x: Vector[], tails?: Uint8Array) {
        const projected = qkv(x, tails);
        const queries: Vector[] = [],
          keys: Vector[] = [],
          values: Vector[] = [];
        for (const vec of projected) {
          queries.push(qNorm(vec.subarray(0, qdim)));
          // Only keys and values live beyond this layer in a decoder.
          const cache = bert ? vec.subarray(qdim) : vec.slice(qdim);
          keys.push(kNorm(cache.subarray(0, kv)));
          values.push(cache.subarray(kv));
        }
        return { queries, keys, values };
      },
      output: proj('attn_output', qdim, dim),
      before: normalization(prefix + (bert ? 'attn_output_norm' : 'attn_norm')),
      after: normalization(prefix + (bert ? 'layer_output_norm' : 'ffn_norm')),
      up: bert ? proj('ffn_up', dim, ff) : combined(prefix, feedForwardNames, [ff, ff]),
      down: proj('ffn_down', ff, dim),
    };
  });
  const positions = bert ? matrix('position_embd.weight', dim, context) : undefined;
  const types = bert
    ? rowOf(matrix('token_types.weight', dim, Number(m['tokenizer.ggml.token_type_count'] ?? 2)), 0, dim)
    : undefined;
  const embedNorm = bert ? normalization('token_embd_norm') : undefined;
  const outputNorm = bert ? undefined : normalization('output_norm');
  const output = has('output.weight') ? matrix('output.weight', dim, tokens) : table;
  const factors = has('rope_freqs.weight') ? get('rope_freqs.weight', size / 2) : undefined;
  const maxContext = Math.min(context, 8192, Math.floor((512 * 1024 ** 2) / (8 * kv * layers)));
  const replayLimit = Math.min(64, Math.floor((8 * 1024 ** 2) / (Math.max(tokens, dim) * 4)));
  const embeddingLimit = Math.min(bert ? 32 : 1, Math.floor(65536 / (maxContext + dim)));
  if (!bert) matrices.push(output);
  const { project, close } = createProjector(matrices, threads);

  // Keep grouped projections in shared staging even on wider encoders.
  const batchLimit = Math.min(
    encoderBatchSize,
    Math.floor(stagingElements / Math.max(dim, ff, qdim + 2 * kv)),
  );

  function encodeBert(sequences: number[][], check: () => void) {
    // Share only the matrix projections. Positions, attention and pooling
    // each start over at the beginning of every input.
    let hidden: Vector[] = [];
    const ranges = sequences.map((ids) => {
      const start = hidden.length;
      for (let i = 0; i < ids.length; i++) {
        const x = row(ids[i]);
        const position = rowOf(positions!, i, dim);
        for (let j = 0; j < dim; j++) x[j] += position[j] + types![j];
        hidden.push(embedNorm!(x));
      }
      return { start, end: hidden.length };
    });
    const tails = sequences.length > 1 ? new Uint8Array(hidden.length) : undefined;
    if (tails) for (const { start, end } of ranges) tails.fill(1, end - ((end - start) % 4), end);
    for (const b of weights) {
      check();
      const { queries, keys, values } = b.attentionInputs(hidden, tails);
      for (const { start, end } of ranges) {
        const k = keys.slice(start, end),
          v = values.slice(start, end);
        for (let i = start; i < end; i++) queries[i] = attention(queries[i], k, v, size);
      }
      const out = b.output(queries, tails);
      const mid = hidden.map((x, i) => b.before(residual(x, out[i])));
      const up = b.up(mid, tails);
      for (const vec of up)
        for (let j = 0; j < ff; j++) {
          const v = vec[j];
          vec[j] = 0.5 * v * (1 + Math.tanh(0.7978845608 * (v + 0.044715 * v * v * v)));
        }
      const down = b.down(up, tails);
      hidden = mid.map((x, i) => b.after(residual(x, down[i])));
    }
    return ranges.map(({ start, end }) => {
      if (pooling === 2) return normalize(hidden[start]);
      if (pooling === 3) return normalize(hidden[end - 1]);
      const pooled = new Float32Array(dim);
      for (let i = start; i < end; i++) residual(pooled, hidden[i]);
      return normalize(pooled);
    });
  }

  function createContext() {
    const blocks = weights.map((weight) => ({ ...weight, keys: [] as Vector[], values: [] as Vector[] }));
    const embeddings: { ids: number[]; vector: number[] }[] = [];
    const history: number[] = [];
    // The KV cache can extend beyond the active cursor during a retry. Reuse
    // the stored results only while the new sequence follows that token path.
    let cursor = 0,
      promptLength = 0;
    const replay: ({ scores: Vector } | { hidden: Vector })[] = [];

    function step(ids: number[], check: () => void, needOutput = true) {
      const pos = history.length;
      if (pos + ids.length > maxContext) throw Error('Context full');
      const hidden = ids.map(row);
      const angles = ids.map((_, i) => rotation(size, (pos + i) / factor, base, factors));
      // A full group uses a different dot-product order from a tail token.
      const finalGroup = ids.length % 4 === 0 ? 4 : 1;
      const finalStart = needOutput ? ids.length - finalGroup : ids.length;
      for (const b of blocks) {
        check();
        const { queries: q, keys: k, values: v } = b.attentionInputs(hidden.map(b.before));
        // Only the final group needs the last layer's output. Cache every
        // key and value in order so each query still sees exactly its past.
        const start = b === blocks[layers - 1] ? finalStart : 0;
        const attended: Vector[] = [];
        for (let i = 0; i < ids.length; i++) {
          rotary(k[i], angles[i], arch === 'llama');
          b.keys[pos + i] = k[i];
          b.values[pos + i] = v[i];
          if (i < start) continue;
          rotary(q[i], angles[i], arch === 'llama');
          attended.push(attention(q[i], b.keys, b.values, size));
        }
        if (!attended.length) break;
        const out = b.output(attended);
        const mid = out.map((x, i) => b.after(residual(hidden[start + i], x)));
        const up = b.up(mid);
        for (let i = 0; i < up.length; i++) {
          const u = up[i];
          for (let j = 0; j < ff; j++) {
            const gate = u[ff + j];
            u[j] *= gate / (1 + Math.exp(-gate));
          }
          up[i] = u.subarray(0, ff);
        }
        const down = b.down(up);
        for (let i = 0; i < down.length; i++) residual(hidden[start + i], down[i]);
      }
      history.push(...ids);
      cursor = history.length;
      if (needOutput) return outputNorm!(hidden.at(-1)!);
    }

    function truncate(length: number) {
      cursor = history.length = length;
      for (const b of blocks) b.keys.length = b.values.length = length;
    }

    function evaluate(ids: number[], check: () => void) {
      if (!ids.length || ids.length > maxContext) throw Error('Invalid input length');
      replay.length = embeddings.length = 0;
      promptLength = 0;
      let common = 0;
      while (common < cursor && common < ids.length - 1 && history[common] === ids[common]) common++;
      truncate(common);
      let i = common;
      for (; i + 16 < ids.length; i += 16) step(ids.slice(i, i + 16), check, false);
      return step(ids.slice(i), check)!;
    }

    function cachedEmbedding(ids: number[], check: () => void) {
      const hit = embeddings.findIndex((e) => e.ids.length === ids.length && startsWith(e.ids, ids));
      if (hit < 0) return;
      check();
      const [entry] = embeddings.splice(hit, 1);
      embeddings.unshift(entry);
      if (!bert) cursor = ids.length;
      return entry.vector.slice();
    }

    function remember(ids: number[], vector: number[]) {
      if (!embeddingLimit) return;
      embeddings.unshift({ ids: ids.slice(), vector: vector.slice() });
      if (embeddings.length > embeddingLimit) embeddings.pop();
    }

    function embedBatch(inputs: number[][], check = () => {}): number[][] {
      if (!bert) return inputs.map((ids) => embed(ids, check));
      const results = new Array<number[]>(inputs.length);
      let count = 0;
      const pending: { ids: number[]; indices: number[] }[] = [];
      function flush() {
        if (!count) return;
        const vectors = encodeBert(
          pending.map((e) => e.ids),
          check,
        );
        pending.forEach(({ ids, indices }, i) => {
          const vector = vectors[i];
          remember(ids, vector);
          for (const index of indices) results[index] = index === indices[0] ? vector : vector.slice();
        });
        pending.length = count = 0;
      }
      for (const [index, ids] of inputs.entries()) {
        if (!ids.length || ids.length > maxContext) throw Error('Invalid input length');
        const cached = cachedEmbedding(ids, check);
        if (cached) {
          results[index] = cached;
          continue;
        }
        const duplicate = pending.find((e) => e.ids.length === ids.length && startsWith(e.ids, ids));
        if (duplicate) {
          duplicate.indices.push(index);
          continue;
        }
        if (count + ids.length > batchLimit) flush();
        pending.push({ ids, indices: [index] });
        count += ids.length;
      }
      flush();
      return results;
    }

    function embed(ids: number[], check = () => {}): number[] {
      if (bert) return embedBatch([ids], check)[0];
      const cached = cachedEmbedding(ids, check);
      if (cached) return cached;
      const vector = normalize(evaluate(ids, check));
      remember(ids, vector);
      return vector;
    }
    // A later retry may use a different grammar or ask for raw logprobs.
    // Retain the hidden state instead of caching a partially scored vocabulary.
    function scores(hidden: Vector, candidates?: readonly number[]) {
      return candidates ? selectedLogits(output, hidden, candidates) : project(output, [hidden])[0];
    }
    function scoreAndRemember(index: number, hidden: Vector, candidates?: readonly number[]) {
      const logits = scores(hidden, candidates);
      if (index === replay.length && index < replayLimit)
        replay.push(candidates ? { hidden } : { scores: logits.slice() });
      return logits;
    }
    function replayScores(index: number, candidates?: readonly number[]) {
      const entry = replay[index];
      if ('hidden' in entry) return scores(entry.hidden, candidates);
      if (!candidates) return entry.scores.slice();
      const masked = new Float32Array(tokens).fill(-Infinity);
      for (const id of candidates) masked[id] = entry.scores[id];
      return masked;
    }

    return {
      embed,
      embedBatch,
      logits(ids: number[], check = () => {}, candidates?: readonly number[]): Vector {
        if (bert) throw Error('Embedding model does not support generation');
        if (replay.length && ids.length === promptLength && startsWith(history, ids)) {
          check();
          cursor = promptLength;
          return replayScores(0, candidates);
        }
        const hidden = evaluate(ids, check);
        promptLength = ids.length;
        return scoreAndRemember(0, hidden, candidates);
      },
      next(id: number, check = () => {}, candidates?: readonly number[]): Vector {
        if (bert) throw Error('Embedding model does not support generation');
        const index = cursor + 1 - promptLength;
        if (replay[index] && history[cursor] === id) {
          check();
          cursor++;
          return replayScores(index, candidates);
        }
        if (cursor < history.length) {
          truncate(cursor);
          replay.length = Math.min(replay.length, index);
        }
        return scoreAndRemember(index, step([id], check)!, candidates);
      },
    };
  }

  return {
    arch,
    weightBytes,
    close,
    tokenizer,
    maxContext,
    dim,
    bert,
    ...createContext(),
    createContext,
  };
}
// Custom implementations used by generate() may have no resources to release.
type LoadedModel = ReturnType<typeof loadModel>;
export type LanguageModel = Omit<LoadedModel, 'close' | 'embedBatch' | 'weightBytes' | 'createContext'> &
  Partial<Pick<LoadedModel, 'close' | 'embedBatch' | 'weightBytes' | 'createContext'>>;
