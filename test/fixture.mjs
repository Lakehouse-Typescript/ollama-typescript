import { mkdtemp, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { ModelStore, startServer, Ollama } from '../dist/index.js';

function u32(n) {
  const b = Buffer.alloc(4);
  b.writeUInt32LE(n);
  return b;
}
function u64(n) {
  const b = Buffer.alloc(8);
  b.writeBigUInt64LE(BigInt(n));
  return b;
}
function str(s) {
  return Buffer.concat([u64(Buffer.byteLength(s)), Buffer.from(s)]);
}
function align(b) {
  return Buffer.concat([b, Buffer.alloc((32 - (b.length % 32)) % 32)]);
}

// A one-layer transformer with a dominant output row. Zero projections make
// the residual path deterministic. The default preferred token is "a".
export function fixture(arch = 'llama', context = 128, preferred = 'a', rows = {}, options = {}) {
  let n = 256;
  const tokens = Array.from({ length: 256 }, (_, i) =>
    String.fromCharCode((i >= 33 && i <= 126) || (i >= 161 && i <= 172) || i >= 174 ? i : n++),
  );
  tokens.push('<|im_start|>', '<|im_end|>');
  const fields = {
    'general.architecture': arch,
    'general.file_type': 0,
    [arch + '.block_count']: 1,
    [arch + '.context_length']: context,
    [arch + '.embedding_length']: 4,
    [arch + '.feed_forward_length']: 4,
    [arch + '.attention.head_count']: 1,
    'tokenizer.ggml.model': 'gpt2',
    'tokenizer.ggml.tokens': tokens,
    'tokenizer.ggml.merges': [],
    'tokenizer.ggml.token_type': tokens.map((_, i) => (i >= 256 ? 3 : 1)),
    'tokenizer.ggml.eos_token_id': 257,
    ...options.metadata,
  };
  const metadata = Object.entries(fields).flatMap(([k, v]) => {
    if (Array.isArray(v))
      return [
        str(k),
        u32(9),
        u32(typeof v[0] === 'number' ? 4 : 8),
        u64(v.length),
        ...v.map((x) => (typeof x === 'number' ? u32(x) : str(x))),
      ];
    return [str(k), ...(typeof v === 'number' ? [u32(4), u32(v)] : [u32(8), str(v)])];
  });
  const tensors = [],
    payload = [];
  let offset = 0;
  function tensor(name, shape, fill) {
    tensors.push(
      Buffer.concat([str(name.endsWith('.bias') ? name : name + '.weight'), u32(shape.length), ...shape.map(u64), u32(0), u64(offset)]),
    );
    const values = new Float32Array(shape.reduce((a, b) => a * b)).fill(fill);
    if (options.attention && /^blk[.]0[.]attn_(q|k|v|output)$/.test(name))
      for (let i = 0; i < 4; i++) values[i * 5] = 1;
    if (name === 'token_embd')
      for (const [id, row] of Object.entries(rows)) values.set(row, Number(id) * 4);
    if (name === 'output')
      values.fill(1, preferred.charCodeAt(0) * 4, (preferred.charCodeAt(0) + 1) * 4);
    const buf = align(Buffer.from(values.buffer));
    payload.push(buf);
    offset += buf.length;
  }
  if (arch === 'bert') {
    tensor('position_embd', [4, context], 0);
    tensor('token_types', [4, 2], 0);
    for (const name of ['token_embd_norm', 'blk.0.attn_output_norm', 'blk.0.layer_output_norm']) {
      tensor(name, [4], 1);
      tensor(name + '.bias', [4], 0);
    }
  }
  tensor('token_embd', [4, tokens.length], 1);
  tensor('output', [4, tokens.length], 0);
  for (const key of ['output_norm', 'blk.0.attn_norm', 'blk.0.ffn_norm']) tensor(key, [4], 1);
  for (const key of ['attn_q', 'attn_k', 'attn_v', 'attn_output', 'ffn_up', 'ffn_down', 'ffn_gate'])
    tensor('blk.0.' + key, [4, 4], 0);
  return Buffer.concat([
    align(
      Buffer.concat([
        Buffer.from('GGUF'),
        u32(3),
        u64(tensors.length),
        u64(Object.keys(fields).length),
        ...metadata,
        ...tensors,
      ]),
    ),
    ...payload,
  ]);
}
export async function setup(t, config = {}, context = 128, preferred = 'a', rows) {
  const dir = await mkdtemp(join(tmpdir(), 'ollama-ts-'));
  t.after(() => rm(dir, { recursive: true, force: true }));
  const store = new ModelStore(dir);
  const file = join(dir, 'tiny.gguf');
  await writeFile(file, fixture('llama', context, preferred, rows));
  await store.importFile('tiny', file);
  const server = await startServer({ port: 0, store, ...config });
  t.after(() => server.close());
  const client = new Ollama({ host: server.url });
  const post = (path, body) => fetch(server.url + path, { method: 'POST', body: JSON.stringify(body) });
  return { server, client, store, file, dir, post };
}
