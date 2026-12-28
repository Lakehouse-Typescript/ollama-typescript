// GGML type id -> [values per block, bytes per block].
export const layouts = new Map<number, [number, number]>([
  [0, [1, 4]],
  [1, [1, 2]],
  [2, [32, 18]],
  [3, [32, 20]],
  [6, [32, 22]],
  [7, [32, 24]],
  [8, [32, 34]],
  [12, [256, 144]],
  [13, [256, 176]],
  [14, [256, 210]],
  [30, [1, 2]],
]);

const halves = Float32Array.from({ length: 65536 }, (_, i) => {
  const exp = (i >> 10) & 31,
    frac = i & 1023;
  const value =
    exp === 31 ? (frac ? NaN : Infinity) : exp ? (1024 + frac) * 2 ** (exp - 25) : frac * 2 ** -24;
  return i & 32768 ? -value : value;
});

export function allocateWeights(length: number, shared: boolean) {
  return shared ? new Float32Array(new SharedArrayBuffer(length * 4)) : new Float32Array(length);
}

export function decode(data: Buffer, type: number, destination: Float32Array | boolean = false) {
  const layout = layouts.get(type);
  if (!layout || data.length % layout[1]) throw Error('Invalid weight block');
  const [block, stride] = layout;
  const length = (data.length / stride) * block;
  const out = typeof destination === 'boolean' ? allocateWeights(length, destination) : destination;
  if (out.length !== length) throw Error('Invalid weight destination length');
  // Keep the common dense formats out of the quantized block dispatch loop.
  if (type === 1) {
    const view = new DataView(data.buffer, data.byteOffset, data.byteLength);
    for (let i = 0; i < length; i++) out[i] = halves[view.getUint16(i * 2, true)];
    return out;
  }
  if (type === 0) {
    const view = new DataView(data.buffer, data.byteOffset, data.byteLength);
    for (let i = 0; i < length; i++) out[i] = view.getFloat32(i * 4, true);
    return out;
  }
  const signed = new Int8Array(data.buffer, data.byteOffset, data.byteLength);
  const bits = new Uint32Array(out.buffer, out.byteOffset, out.length);
  const half = (p: number) => halves[data[p] | (data[p + 1] << 8)];
  for (let p = 0, i = 0; p < data.length; p += stride, i += block) {
    if (type === 30) {
      bits[i] = data.readUInt16LE(p) << 16;
      continue;
    }
    if (type === 14) {
      // Q6_K packs four groups of high bits into each byte.
      const d = half(p + 208);
      // Each run of 16 values shares a scale and the same bit positions.
      for (let group = 0; group < 16; group++) {
        const base = group >> 3,
          lane = (group & 1) * 16;
        const lo = p + base * 64 + ((group >> 1) & 1) * 32 + lane;
        const hi = p + 128 + base * 32 + lane;
        const scale = d * signed[p + 192 + group];
        for (let j = 0; j < 16; j++) {
          const low = (data[lo + j] >> (group & 4)) & 15;
          const high = (data[hi + j] >> (group & 6)) & 3;
          out[i + group * 16 + j] = scale * (low + 16 * high - 32);
        }
      }
      continue;
    }
    const d = half(p);
    if (type === 12 || type === 13) {
      const min = half(p + 2);
      for (let g = 0; g < 8; g++) {
        const a = data[p + 4 + (g % 4)],
          b = data[p + 8 + (g % 4)],
          c = data[p + 12 + (g % 4)];
        const scale = d * (g < 4 ? a & 63 : (c & 15) | ((a >> 6) << 4));
        const bias = min * (g < 4 ? b & 63 : (c >> 4) | ((b >> 6) << 4));
        const base = p + (type === 13 ? 48 : 16) + (g >> 1) * 32;
        for (let k = 0; k < 32; k++) {
          const lo = (data[base + k] >> ((g & 1) * 4)) & 15;
          const hi = type === 13 ? ((data[p + 16 + k] >> g) & 1) * 16 : 0;
          out[i + g * 32 + k] = scale * (lo + hi) - bias;
        }
      }
    } else if (type === 8) {
      for (let j = 0; j < 32; j++) out[i + j] = d * signed[p + 2 + j];
    } else {
      const five = type === 6 || type === 7;
      const bias = type & 1 ? half(p + 2) : 0;
      const high = five ? data.readUInt32LE(p + stride - 20) : 0;
      // The low and high nibbles encode two runs of 16 weights.
      const zero = five ? 16 : 8;
      for (let j = 0; j < 16; j++) {
        const packed = data[p + stride - 16 + j];
        const a = (packed & 15) | (((high >>> j) & 1) << 4);
        const b = (packed >> 4) | (((high >>> (j + 16)) & 1) << 4);
        out[i + j] = type & 1 ? d * a + bias : d * (a - zero);
        out[i + j + 16] = type & 1 ? d * b + bias : d * (b - zero);
      }
    }
  }
  return out;
}

// Plain records survive structured cloning when the projection pool starts.
// Quantized data stays in GGML block order, shared by all worker threads.
export interface Quantized {
  type: number;
  data: Uint8Array;
  length: number;
}
export type MatrixPart = Float32Array | Quantized;
export type Matrix = Float32Array | { length: number; parts: MatrixPart[] };

export function unpack(part: Quantized, offset: number, out: Float32Array) {
  const [block, stride] = layouts.get(part.type)!;
  const start = part.data.byteOffset + (offset / block) * stride;
  const bytes = Buffer.from(part.data.buffer, start, (out.length / block) * stride);
  return decode(bytes, part.type, out);
}

export function rowOf(matrix: Matrix, index: number, width: number): Float32Array {
  const start = index * width;
  if (matrix instanceof Float32Array) return matrix.slice(start, start + width);
  let offset = start;
  for (const part of matrix.parts) {
    if (offset < part.length) {
      return part instanceof Float32Array
        ? part.slice(offset, offset + width)
        : unpack(part, offset, new Float32Array(width));
    }
    offset -= part.length;
  }
  throw Error('Invalid matrix row');
}
