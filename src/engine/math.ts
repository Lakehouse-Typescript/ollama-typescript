export type Vector = Float32Array;
export function linear(w: Vector, x: Vector, b?: Vector): Vector {
  const n = x.length,
    y = new Float32Array(w.length / n);
  linearRows(w, x, b, y, 0, y.length);
  return y;
}
// Use the same dot products as a full projection for a narrow grammar.
export function selectedLogits(w: Vector, x: Vector, ids: readonly number[]) {
  const out = new Float32Array(w.length / x.length).fill(-Infinity);
  for (const id of ids) linearRows(w, x, undefined, out, id, id + 1);
  return out;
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
  // Reuse each input load for two rows. Keep the four independent sums
  // and their reduction order so single-token results remain bit-identical.
  for (let i = first, p = first * n; i < last; i += 2, p += 2 * n) {
    const q = i + 1 < last ? p + n : p;
    let a0 = 0,
      a1 = 0,
      a2 = 0,
      a3 = 0;
    let b0 = 0,
      b1 = 0,
      b2 = 0,
      b3 = 0;
    let j = 0;
    for (; j + 3 < n; j += 4) {
      const v0 = x[j],
        v1 = x[j + 1],
        v2 = x[j + 2],
        v3 = x[j + 3];
      a0 += w[p + j] * v0;
      a1 += w[p + j + 1] * v1;
      a2 += w[p + j + 2] * v2;
      a3 += w[p + j + 3] * v3;
      b0 += w[q + j] * v0;
      b1 += w[q + j + 1] * v1;
      b2 += w[q + j + 2] * v2;
      b3 += w[q + j + 3] * v3;
    }
    for (; j < n; j++) {
      a0 += w[p + j] * x[j];
      b0 += w[q + j] * x[j];
    }
    y[i] = a0 + a1 + a2 + a3 + (b?.[i] ?? 0);
    if (i + 1 < last) y[i + 1] = b0 + b1 + b2 + b3 + (b?.[i + 1] ?? 0);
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
      const key = keys[p];
      let dot = 0,
        i = 0;
      for (; i + 3 < headSize; i += 4) {
        dot += q[h + i] * key[offset + i];
        dot += q[h + i + 1] * key[offset + i + 1];
        dot += q[h + i + 2] * key[offset + i + 2];
        dot += q[h + i + 3] * key[offset + i + 3];
      }
      for (; i < headSize; i++) dot += q[h + i] * key[offset + i];
      scores[p] = dot * factor;
      max = Math.max(max, scores[p]);
    }
    for (let p = 0; p < keys.length; p++) sum += scores[p] = Math.exp(scores[p] - max);
    // Accumulate four positions per output read, preserving the float32
    // rounding that occurs after each individual value contribution.
    let p = 0;
    for (; p + 3 < keys.length; p += 4) {
      const a = scores[p] / sum,
        b = scores[p + 1] / sum,
        c = scores[p + 2] / sum,
        d = scores[p + 3] / sum;
      const u = values[p],
        v = values[p + 1],
        w = values[p + 2],
        z = values[p + 3];
      for (let i = 0; i < headSize; i++) {
        const j = offset + i;
        let x = Math.fround(out[h + i] + a * u[j]);
        x = Math.fround(x + b * v[j]);
        x = Math.fround(x + c * w[j]);
        out[h + i] = x + d * z[j];
      }
    }
    for (; p < keys.length; p++) {
      const prob = scores[p] / sum,
        value = values[p];
      for (let i = 0; i < headSize; i++) out[h + i] += prob * value[offset + i];
    }
  }
  return out;
}

// Project four prompt tokens per weight read. Decode stays on the single-vector path.
export function projectBatch(w: Vector, inputs: Vector[], bias?: Vector, singles?: Uint8Array) {
  const rows = w.length / inputs[0].length;
  const outputs = inputs.map(() => new Float32Array(rows));
  projectRows(w, inputs, bias, outputs, 0, rows, singles);
  return outputs;
}

export function projectRows(
  w: Vector,
  inputs: Vector[],
  bias: Vector | undefined,
  outputs: Vector[],
  first: number,
  last: number,
  singles?: Uint8Array,
) {
  const n = inputs[0].length;
  for (let t = 0; t < inputs.length;) {
    // Each sequence's final one to three tokens follow the same reduction
    // order they would use in a separate projection.
    if (t + 3 >= inputs.length || singles?.[t]) {
      linearRows(w, inputs[t], bias, outputs[t], first, last);
      t++;
      continue;
    }
    const a = inputs[t],
      b = inputs[t + 1],
      c = inputs[t + 2],
      d = inputs[t + 3];
    const u = outputs[t],
      v = outputs[t + 1],
      y = outputs[t + 2],
      z = outputs[t + 3];
    // Two rows by four tokens keeps both weight and activation reads shared.
    for (let r = first, p = first * n; r < last; r += 2, p += 2 * n) {
      const q = r + 1 < last ? p + n : p;
      let s0 = 0,
        s1 = 0,
        s2 = 0,
        s3 = 0;
      let t0 = 0,
        t1 = 0,
        t2 = 0,
        t3 = 0;
      for (let j = 0; j < n; j++) {
        const x = w[p + j],
          next = w[q + j];
        const aj = a[j],
          bj = b[j],
          cj = c[j],
          dj = d[j];
        s0 += x * aj;
        s1 += x * bj;
        s2 += x * cj;
        s3 += x * dj;
        t0 += next * aj;
        t1 += next * bj;
        t2 += next * cj;
        t3 += next * dj;
      }
      const add = bias?.[r] ?? 0;
      u[r] = s0 + add;
      v[r] = s1 + add;
      y[r] = s2 + add;
      z[r] = s3 + add;
      if (r + 1 < last) {
        const offset = bias?.[r + 1] ?? 0;
        u[r + 1] = t0 + offset;
        v[r + 1] = t1 + offset;
        y[r + 1] = t2 + offset;
        z[r + 1] = t3 + offset;
      }
    }
    t += 4;
  }
}
