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
  if (!layout || data.length % layout[1]) {
    throw Error('Invalid weight block');
  }
  const [block, stride] = layout;
  const length = (data.length / stride) * block;
  const out = typeof destination === 'boolean' ? allocateWeights(length, destination) : destination;
  if (out.length !== length) {
    throw Error('Invalid weight destination length');
  }
  // Dispatch once per tile so each decoder uses fixed block dimensions.
  if (type === 1) {
    const view = new DataView(data.buffer, data.byteOffset, data.byteLength);
    for (let i = 0; i < length; i++) {
      out[i] = halves[view.getUint16(i * 2, true)];
    }
    return out;
  }
  if (type === 0) {
    const view = new DataView(data.buffer, data.byteOffset, data.byteLength);
    for (let i = 0; i < length; i++) {
      out[i] = view.getFloat32(i * 4, true);
    }
    return out;
  }
  if (type === 30) {
    const bits = new Uint32Array(out.buffer, out.byteOffset, out.length);
    for (let i = 0; i < length; i++) {
      bits[i] = data.readUInt16LE(i * 2) << 16;
    }
    return out;
  }
  if (type === 14) {
    return decodeQ6K(data, out);
  }
  if (type === 12 || type === 13) {
    return decodeQ4Q5K(data, stride, out);
  }
  if (type === 8) {
    const signed = new Int8Array(data.buffer, data.byteOffset, data.byteLength);
    for (let p = 0, i = 0; p < data.length; p += 34, i += 32) {
      const scale = halves[data[p] | (data[p + 1] << 8)];
      for (let j = 0; j < 32; j += 4) {
        out[i + j] = scale * signed[p + j + 2];
        out[i + j + 1] = scale * signed[p + j + 3];
        out[i + j + 2] = scale * signed[p + j + 4];
        out[i + j + 3] = scale * signed[p + j + 5];
      }
    }
    return out;
  }
  return decodeQ4Q5(data, type, stride, out);
}

function decodeQ4Q5(data: Uint8Array, type: number, stride: number, out: Float32Array) {
  // Q4 and Q5 store the first 16 weights in the low nibbles, then the
  // next 16 in the high nibbles. Q5 has a separate fifth bit per weight.
  const view = new DataView(data.buffer, data.byteOffset, data.byteLength);
  if (type & 1) {
    // Q4_1 and Q5_1 store an explicit minimum instead of a fixed zero point.
    for (let p = 0, i = 0; p < data.length; p += stride, i += 32) {
      const scale = halves[view.getUint16(p, true)];
      const min = halves[view.getUint16(p + 2, true)];
      let high = type === 7 ? view.getUint32(p + 4, true) : 0;
      for (let j = 0; j < 16; j++, high >>>= 1) {
        const packed = data[p + stride - 16 + j];
        out[i + j] = scale * ((packed & 15) | ((high & 1) << 4)) + min;
        out[i + j + 16] = scale * ((packed >> 4) | ((high >>> 12) & 16)) + min;
      }
    }
    return out;
  }

  const five = type === 6, zero = five ? 16 : 8;
  for (let p = 0, i = 0; p < data.length; p += stride, i += 32) {
    const scale = halves[view.getUint16(p, true)];
    let high = five ? view.getUint32(p + 2, true) : 0;
    const base = p + stride - 16;
    // Consume four bits from each half of the Q5 high-bit word at once.
    for (let j = 0; j < 16; j += 4, high >>>= 4) {
      const a = data[base + j], b = data[base + j + 1],
        c = data[base + j + 2], d = data[base + j + 3];
      out[i + j] = scale * ((a & 15) + ((high & 1) << 4) - zero);
      out[i + j + 1] = scale * ((b & 15) + ((high & 2) << 3) - zero);
      out[i + j + 2] = scale * ((c & 15) + ((high & 4) << 2) - zero);
      out[i + j + 3] = scale * ((d & 15) + ((high & 8) << 1) - zero);
      out[i + j + 16] = scale * ((a >> 4) + ((high >>> 12) & 16) - zero);
      out[i + j + 17] = scale * ((b >> 4) + ((high >>> 13) & 16) - zero);
      out[i + j + 18] = scale * ((c >> 4) + ((high >>> 14) & 16) - zero);
      out[i + j + 19] = scale * ((d >> 4) + ((high >>> 15) & 16) - zero);
    }
  }
  return out;
}

// Groups 4..7 split their six-bit parameters between the spare bits
// of groups 0..3 and the low (scale) or high (minimum) nibble.
function kParam(data: Uint8Array, p: number, group: number, shift: 0 | 4) {
  const index = p + 4 + (group & 3);
  const v = data[index + shift];
  return group < 4 ? v & 63 : ((v >> 6) << 4) | ((data[index + 8] >> shift) & 15);
}

function decodeQ4Q5K(data: Uint8Array, stride: number, out: Float32Array) {
  const five = stride === 176;
  for (let p = 0, i = 0; p < data.length; p += stride, i += 256) {
    const d = halves[data[p] | (data[p + 1] << 8)];
    const min = halves[data[p + 2] | (data[p + 3] << 8)];
    // Adjacent groups share every byte of the nibble stream.
    for (let g = 0; g < 8; g += 2) {
      const s0 = d * kParam(data, p, g, 0),
        s1 = d * kParam(data, p, g + 1, 0);
      const m0 = min * kParam(data, p, g, 4),
        m1 = min * kParam(data, p, g + 1, 4);
      const base = p + (five ? 48 : 16) + g * 16;
      const dest = i + g * 32;
      for (let j = 0; j < 32; j++) {
        const x = data[base + j];
        const high = five ? data[p + 16 + j] >> g : 0;
        out[dest + j] = s0 * ((x & 15) | ((high & 1) << 4)) - m0;
        out[dest + j + 32] = s1 * ((x >> 4) | ((high & 2) << 3)) - m1;
      }
    }
  }
  return out;
}

function decodeQ6K(data: Uint8Array, out: Float32Array) {
  const signed = new Int8Array(data.buffer, data.byteOffset, data.byteLength);
  for (let p = 0, i = 0; p < data.length; p += 210, i += 256) {
    const d = halves[data[p + 208] | (data[p + 209] << 8)];
    // One byte supplies the top two bits of four weights 32 positions apart.
    for (let group = 0; group < 4; group++) {
      const half = group >> 1,
        lane = group & 1;
      const lo = p + half * 64 + lane * 16,
        hi = p + 128 + group * 16;
      const s = p + 192 + half * 8 + lane;
      const s0 = d * signed[s],
        s1 = d * signed[s + 2],
        s2 = d * signed[s + 4],
        s3 = d * signed[s + 6];
      const dest = i + half * 128 + lane * 16;
      for (let j = 0; j < 16; j++) {
        const a = data[lo + j],
          b = data[lo + j + 32],
          high = data[hi + j];
        out[dest + j] = s0 * ((a & 15) + ((high & 3) << 4) - 32);
        out[dest + j + 32] = s1 * ((b & 15) + ((high & 12) << 2) - 32);
        out[dest + j + 64] = s2 * ((a >> 4) + (high & 48) - 32);
        out[dest + j + 96] = s3 * ((b >> 4) + ((high & 192) >> 2) - 32);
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

// A half-precision scale times a signed 4, 5 or 8 bit integer is exactly
// representable in float32. These symmetric formats can skip the decode
// tile for one token. Keep the same four sums and order as linearRows.
export function tryProjectPackedRows(
  part: Quantized,
  offset: number,
  x: Float32Array | Float64Array,
  bias: Float32Array | undefined,
  y: Float32Array,
  first: number,
  last: number,
) {
  const { type, data } = part;
  if (type === 8) {
    const signed = new Int8Array(data.buffer, data.byteOffset, data.byteLength);
    let p = (offset / 32) * 34;
    for (let r = first; r < last; r++) {
      let a = 0, b = 0, c = 0, d = 0;
      for (let i = 0; i < x.length; i += 32, p += 34) {
        const scale = halves[data[p] | (data[p + 1] << 8)];
        for (let j = 0; j < 32; j += 4) {
          a += scale * signed[p + j + 2] * x[i + j];
          b += scale * signed[p + j + 3] * x[i + j + 1];
          c += scale * signed[p + j + 4] * x[i + j + 2];
          d += scale * signed[p + j + 5] * x[i + j + 3];
        }
      }
      y[r] = a + b + c + d + (bias?.[r] ?? 0);
    }
    return true;
  }
  if (type !== 2 && type !== 6) {
    return false;
  }

  const view = new DataView(data.buffer, data.byteOffset, data.byteLength);
  const stride = type === 6 ? 22 : 18;
  const zero = type === 6 ? 16 : 8;
  let p = (offset / 32) * stride;
  for (let r = first; r < last; r++) {
    let a = 0, b = 0, c = 0, d = 0;
    for (let i = 0; i < x.length; i += 32, p += stride) {
      const scale = halves[view.getUint16(p, true)];
      let high = type === 6 ? view.getUint32(p + 2, true) : 0;
      const base = p + stride - 16;
      // Finish the low nibbles before the high ones to preserve rounding.
      for (let j = 0; j < 16; j += 4, high >>>= 4) {
        a += scale * ((data[base + j] & 15) + ((high & 1) << 4) - zero) * x[i + j];
        b += scale * ((data[base + j + 1] & 15) + ((high & 2) << 3) - zero) * x[i + j + 1];
        c += scale * ((data[base + j + 2] & 15) + ((high & 4) << 2) - zero) * x[i + j + 2];
        d += scale * ((data[base + j + 3] & 15) + ((high & 8) << 1) - zero) * x[i + j + 3];
      }
      for (let j = 0; j < 16; j += 4, high >>>= 4) {
        a += scale * ((data[base + j] >> 4) + ((high & 1) << 4) - zero) * x[i + j + 16];
        b += scale * ((data[base + j + 1] >> 4) + ((high & 2) << 3) - zero) * x[i + j + 17];
        c += scale * ((data[base + j + 2] >> 4) + ((high & 4) << 2) - zero) * x[i + j + 18];
        d += scale * ((data[base + j + 3] >> 4) + ((high & 8) << 1) - zero) * x[i + j + 19];
      }
    }
    y[r] = a + b + c + d + (bias?.[r] ?? 0);
  }
  return true;
}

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
