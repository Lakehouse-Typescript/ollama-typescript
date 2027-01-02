import type { Vector } from './math.js';

export function rotation(size: number, pos: number, base: number, factors?: Vector) {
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

export function rotary(x: Vector, angles: Float64Array, interleaved: boolean) {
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

export const attentionNames = ['attn_q', 'attn_k', 'attn_v'];

export const feedForwardNames = ['ffn_up', 'ffn_gate'];

export function* projectionGroups(names: IterableIterator<string>) {
  for (const name of names) {
    const match = /^(blk\.\d+\.)(attn_q|ffn_gate)\.weight$/.exec(name);
    if (!match) continue;
    const parts = match[2] === 'attn_q' ? attentionNames : feedForwardNames;
    yield parts.map((part) => match[1] + part + '.weight');
  }
}
