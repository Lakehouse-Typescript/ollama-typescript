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

export function decode(data: Buffer, type: number) {
  const layout = layouts.get(type);
  if (!layout || data.length % layout[1]) throw Error('Invalid weight block');
  const [block, stride] = layout;
  const out = new Float32Array((data.length / stride) * block);
  const bits = new Uint32Array(out.buffer);
  const half = (p: number) => halves[data[p] | (data[p + 1] << 8)];
  for (let p = 0, i = 0; p < data.length; p += stride, i += block) {
    if (type === 0) {
      out[i] = data.readFloatLE(p);
      continue;
    }
    if (type === 1) {
      out[i] = half(p);
      continue;
    }
    if (type === 30) {
      bits[i] = data.readUInt16LE(p) << 16;
      continue;
    }
    if (type === 14) {
      // Q6_K packs four groups of high bits into each byte.
      const d = half(p + 208);
      for (let j = 0; j < 256; j++) {
        const lane = j % 32,
          group = (j >> 5) & 3,
          base = j >> 7;
        const lo = (data[p + base * 64 + (group & 1) * 32 + lane] >> (group >= 2 ? 4 : 0)) & 15;
        const hi = (data[p + 128 + base * 32 + lane] >> (2 * group)) & 3;
        out[i + j] = d * data.readInt8(p + 192 + (j >> 4)) * (lo + 16 * hi - 32);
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
      for (let j = 0; j < 32; j++) out[i + j] = d * data.readInt8(p + 2 + j);
    } else {
      const five = type === 6 || type === 7;
      const bias = type & 1 ? half(p + 2) : 0;
      const high = five ? data.readUInt32LE(p + stride - 20) : 0;
      for (let j = 0; j < 32; j++) {
        const lo = (data[p + stride - 16 + (j & 15)] >> (j < 16 ? 0 : 4)) & 15;
        const value = lo + ((high >>> j) & 1) * 16;
        out[i + j] = type & 1 ? d * value + bias : d * (value - (five ? 16 : 8));
      }
    }
  }
  return out;
}
