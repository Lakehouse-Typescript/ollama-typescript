export type Vector = Float32Array;
export function linear(w: Vector, x: Vector, b?: Vector): Vector {
  const n = x.length,
    y = new Float32Array(w.length / n);
  linearRows(w, x, b, y, 0, y.length);
  return y;
}
function linearRows(
  w: Vector,
  x: Vector,
  b: Vector | undefined,
  y: Vector,
  first: number,
  last: number,
) {
  const n = x.length;
  for (let i = first, p = first * n; i < last; i++) {
    let a = 0,
      c = 0,
      d = 0,
      e = 0;
    const start = p,
      end = p + n;
    for (; p + 3 < end; p += 4) {
      a += w[p] * x[p - start];
      c += w[p + 1] * x[p - start + 1];
      d += w[p + 2] * x[p - start + 2];
      e += w[p + 3] * x[p - start + 3];
    }
    for (; p < end; p++) a += w[p] * x[p - start];
    y[i] = a + c + d + e + (b?.[i] ?? 0);
  }
}
export function residual(x: Vector, y: Vector) {
  for (let i = 0; i < x.length; i++) x[i] += y[i];
  return x;
}
export function norm(x: Vector, w: Vector, eps: number, b?: Vector) {
  let mean = 0,
    sum = 0;
  if (b) {
    for (let i = 0; i < x.length; i++) mean += x[i];
    mean /= x.length;
  }
  for (let i = 0; i < x.length; i++) sum += (x[i] - mean) ** 2;
  const inv = 1 / Math.sqrt(eps + sum / x.length);
  const y = new Float32Array(x.length);
  for (let i = 0; i < x.length; i++) y[i] = (x[i] - mean) * inv * w[i] + (b?.[i] ?? 0);
  return y;
}
export function normalize(x: Vector) {
  let sum = 0;
  for (const v of x) sum += v * v;
  const scale = 1 / (Math.sqrt(sum) || 1);
  return Array.from(x, (v) => v * scale);
}
export function attention(q: Vector, keys: Vector[], values: Vector[], headSize: number) {
  const groups = q.length / keys[0].length,
    factor = 1 / Math.sqrt(headSize);
  const out = new Float32Array(q.length),
    scores = new Float32Array(keys.length);
  for (let h = 0; h < q.length; h += headSize) {
    const offset = Math.floor(h / headSize / groups) * headSize;
    let max = -Infinity,
      sum = 0;
    for (let p = 0; p < keys.length; p++) {
      let dot = 0;
      for (let i = 0; i < headSize; i++) dot += q[h + i] * keys[p][offset + i];
      scores[p] = dot * factor;
      max = Math.max(max, scores[p]);
    }
    for (let p = 0; p < keys.length; p++) sum += scores[p] = Math.exp(scores[p] - max);
    for (let p = 0; p < keys.length; p++) {
      const prob = scores[p] / sum;
      for (let i = 0; i < headSize; i++) out[h + i] += prob * values[p][offset + i];
    }
  }
  return out;
}

// Project four prompt tokens per weight read. Decode stays on the single-vector path.
export function projectBatch(w: Vector, inputs: Vector[], bias?: Vector) {
  const rows = w.length / inputs[0].length;
  const outputs = inputs.map(() => new Float32Array(rows));
  projectRows(w, inputs, bias, outputs, 0, rows);
  return outputs;
}

export function projectRows(
  w: Vector,
  inputs: Vector[],
  bias: Vector | undefined,
  outputs: Vector[],
  first: number,
  last: number,
) {
  const n = inputs[0].length;
  let t = 0;
  for (; t + 3 < inputs.length; t += 4) {
    const a = inputs[t],
      b = inputs[t + 1],
      c = inputs[t + 2],
      d = inputs[t + 3];
    const u = outputs[t],
      v = outputs[t + 1],
      y = outputs[t + 2],
      z = outputs[t + 3];
    for (let r = first, p = first * n; r < last; r++) {
      let s0 = 0,
        s1 = 0,
        s2 = 0,
        s3 = 0;
      for (let j = 0; j < n; j++) {
        const x = w[p++];
        s0 += x * a[j];
        s1 += x * b[j];
        s2 += x * c[j];
        s3 += x * d[j];
      }
      const add = bias?.[r] ?? 0;
      u[r] = s0 + add;
      v[r] = s1 + add;
      y[r] = s2 + add;
      z[r] = s3 + add;
    }
  }
  for (; t < inputs.length; t++) linearRows(w, inputs[t], bias, outputs[t], first, last);
}
