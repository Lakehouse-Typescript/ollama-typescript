import { loadWeights } from './gguf.js';
import { attention, norm, normalize, residual, type Vector } from './math.js';
import { createProjector, validateThreads } from './parallel.js';
import { Tokenizer } from './tokenizer.js';

function rotary(
  x: Vector,
  size: number,
  pos: number,
  base: number,
  interleaved: boolean,
  factors?: Vector,
) {
  for (let i = 0; i < size / 2; i++) {
    const angle = (pos * base ** ((-2 * i) / size)) / (factors?.[i] ?? 1);
    const cos = Math.cos(angle),
      sin = Math.sin(angle);
    const delta = interleaved ? 1 : size / 2;
    for (let j = interleaved ? 2 * i : i; j < x.length; j += size) {
      const a = x[j],
        b = x[j + delta];
      x[j] = a * cos - b * sin;
      x[j + delta] = a * sin + b * cos;
    }
  }
}

export function loadModel(path: string, maxBytes = 4 * 1024 ** 3, threads = 1) {
  if (!Number.isSafeInteger(maxBytes) || maxBytes <= 0)
    throw Error('Invalid decoded weight memory limit');
  validateThreads(threads);
  const { metadata: m, get, has, weights } = loadWeights(path, maxBytes, threads > 1);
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
  const table = get('token_embd.weight', dim, tokens);
  const row = (id: number) => {
    if (!Number.isInteger(id) || id < 0 || id >= tokens) throw Error('Invalid token id');
    return table.slice(id * dim, (id + 1) * dim);
  };
  function projection(name: string, cols: number, rows: number) {
    const w = get(name + '.weight', cols, rows),
      b = has(name + '.bias') ? get(name + '.bias', rows) : undefined;
    return (x: Vector[]) => project(w, x, b);
  }
  function normalization(name: string, width = dim) {
    const w = get(name + '.weight', width),
      b = bert ? get(name + '.bias', width) : undefined;
    return (x: Vector) => norm(x, w, eps, b);
  }
  const blocks = Array.from({ length: layers }, (_, i) => {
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
    const query = proj('attn_q', dim, qdim),
      key = proj('attn_k', dim, kv);
    const qNorm = headNorm('attn_q_norm'),
      kNorm = headNorm('attn_k_norm');
    return {
      query: (x: Vector[]) => query(x).map(qNorm),
      key: (x: Vector[]) => key(x).map(kNorm),
      value: proj('attn_v', dim, kv),
      output: proj('attn_output', qdim, dim),
      before: normalization(prefix + (bert ? 'attn_output_norm' : 'attn_norm')),
      after: normalization(prefix + (bert ? 'layer_output_norm' : 'ffn_norm')),
      up: proj('ffn_up', dim, ff),
      down: proj('ffn_down', ff, dim),
      gate: bert ? undefined : proj('ffn_gate', dim, ff),
      keys: [] as Vector[],
      values: [] as Vector[],
    };
  });
  const positions = bert ? get('position_embd.weight', dim, context) : undefined;
  const types = bert
    ? get('token_types.weight', dim, Number(m['tokenizer.ggml.token_type_count'] ?? 2))
    : undefined;
  const embedNorm = bert ? normalization('token_embd_norm') : undefined;
  const outputNorm = bert ? undefined : normalization('output_norm');
  const output = has('output.weight') ? get('output.weight', dim, tokens) : table;
  const factors = has('rope_freqs.weight') ? get('rope_freqs.weight', size / 2) : undefined;
  const maxContext = Math.min(context, 8192, Math.floor((512 * 1024 ** 2) / (8 * kv * layers)));
  const history: number[] = [];
  const { project, close } = createProjector([...weights.values()], threads);

  function encodeBert(ids: number[], check: () => void) {
    let hidden: Vector[] = ids.map((id, i) => {
      const x = row(id);
      for (let j = 0; j < dim; j++) x[j] += positions![i * dim + j] + types![j];
      return embedNorm!(x);
    });
    for (const b of blocks) {
      check();
      const keys = b.key(hidden),
        values = b.value(hidden);
      const out = b.output(b.query(hidden).map((q) => attention(q, keys, values, size)));
      const mid = hidden.map((x, i) => b.before(residual(x, out[i])));
      const up = b.up(mid);
      for (const vec of up)
        for (let j = 0; j < ff; j++) {
          const v = vec[j];
          vec[j] = 0.5 * v * (1 + Math.tanh(0.7978845608 * (v + 0.044715 * v * v * v)));
        }
      const down = b.down(up);
      hidden = mid.map((x, i) => b.after(residual(x, down[i])));
    }
    const pooled = new Float32Array(dim);
    for (const vec of hidden) residual(pooled, vec);
    return pooled;
  }

  function step(ids: number[], check: () => void): Vector {
    const pos = history.length;
    if (pos + ids.length > maxContext) throw Error('Context full');
    const hidden = ids.map(row);
    for (const b of blocks) {
      check();
      const input = hidden.map(b.before),
        q = b.query(input),
        k = b.key(input),
        v = b.value(input);
      // Insert keys in sequence order so a query can only attend to its past.
      const attended = q.map((query, i) => {
        rotary(query, size, pos + i, base, arch === 'llama', factors);
        rotary(k[i], size, pos + i, base, arch === 'llama', factors);
        b.keys[pos + i] = k[i];
        b.values[pos + i] = v[i];
        return attention(query, b.keys, b.values, size);
      });
      const out = b.output(attended);
      const mid = hidden.map((x, i) => b.after(residual(x, out[i])));
      const up = b.up(mid),
        gate = b.gate!(mid);
      for (let i = 0; i < up.length; i++) {
        const u = up[i],
          g = gate[i];
        for (let j = 0; j < ff; j++) u[j] *= g[j] / (1 + Math.exp(-g[j]));
      }
      const down = b.down(up);
      for (let i = 0; i < hidden.length; i++) residual(hidden[i], down[i]);
    }
    history.push(...ids);
    return outputNorm!(hidden.at(-1)!);
  }

  // Keep the common prompt prefix, recomputing the last token for its logits.
  function evaluate(ids: number[], check: () => void) {
    if (!ids.length || ids.length > maxContext) throw Error('Invalid input length');
    if (bert) return encodeBert(ids, check);
    let common = 0;
    while (common < ids.length - 1 && history[common] === ids[common]) common++;
    history.length = common;
    for (const b of blocks) b.keys.length = b.values.length = common;
    let result: Vector;
    for (let i = common; i < ids.length; i += 16) result = step(ids.slice(i, i + 16), check);
    return result!;
  }
  return {
    arch,
    close,
    tokenizer,
    maxContext,
    dim,
    bert,
    embed(ids: number[], check = () => {}): number[] {
      return normalize(evaluate(ids, check));
    },
    logits(ids: number[], check = () => {}): Vector {
      if (bert) throw Error('Embedding model does not support generation');
      return project(output, [evaluate(ids, check)])[0];
    },
    next(id: number, check = () => {}): Vector {
      if (bert) throw Error('Embedding model does not support generation');
      return project(output, [step([id], check)])[0];
    },
  };
}
// Custom implementations used by generate() may have no resources to release.
export type LanguageModel = Omit<ReturnType<typeof loadModel>, 'close'> & { close?(): void };
