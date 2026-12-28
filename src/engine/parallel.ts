import type { Matrix } from './weights.js';
import { Worker } from 'node:worker_threads';
import { projectBatch, projectRows, type Vector } from './math.js';

export function validateThreads(threads: number) {
  if (!Number.isInteger(threads) || threads < 1 || threads > 32)
    throw Error('threads must be an integer from 1 to 32');
  return threads;
}

export const encoderBatchSize = 128;
export const stagingElements = 256 * 1024;
// Keep dispatch overhead small relative to the work in each tile.
const tileWeights = 64 * 1024;
const minimumWork = 2 * tileWeights;

// One synchronous projection at a time per model. Weights are immutable and
// each claimed tile owns disjoint output rows until it signals completion.
const enum Field {
  Epoch,
  Available,
  Pending,
  Matrix,
  Bias,
  Columns,
  Batch,
  HasSingles,
  Tile,
}
interface SharedJob {
  control: Int32Array;
  weights: Matrix[];
  input: Float64Array;
  output: Vector;
  singles: Uint8Array;
}

function vectors<T extends Vector | Float64Array>(data: T, width: number, count: number) {
  return Array.from({ length: count }, (_, i) => data.subarray(i * width, (i + 1) * width) as T);
}

function claim(control: Int32Array) {
  for (;;) {
    const left = Atomics.load(control, Field.Available);
    if (!left) return -1;
    if (Atomics.compareExchange(control, Field.Available, left, left - 1) === left) return left - 1;
  }
}

function compute(job: SharedJob) {
  const { control, weights, input, output } = job;
  let epoch: number | undefined;
  let xs: Float64Array[] = [],
    ys: Vector[] = [];
  for (;;) {
    // Claim before reading the descriptor. A late worker may join a newer job.
    const tile = claim(control);
    if (tile < 0) return;
    const w = weights[control[Field.Matrix]],
      cols = control[Field.Columns],
      rows = w.length / cols;
    if (epoch !== control[Field.Epoch]) {
      epoch = control[Field.Epoch];
      xs = vectors(input, cols, control[Field.Batch]);
      ys = vectors(output, rows, control[Field.Batch]);
    }
    const size = control[Field.Tile];
    projectRows(
      w,
      xs,
      weights[control[Field.Bias]] as Vector | undefined,
      ys,
      tile * size,
      Math.min(rows, (tile + 1) * size),
      control[Field.HasSingles] ? job.singles : undefined,
    );
    if (Atomics.sub(control, Field.Pending, 1) === 1) {
      Atomics.notify(control, Field.Pending);
      return;
    }
  }
}

export function listen(job: SharedJob) {
  const { control } = job;
  let epoch = 0;
  for (;;) {
    Atomics.wait(control, Field.Epoch, epoch);
    epoch = Atomics.load(control, Field.Epoch);
    compute(job);
  }
}

export function createProjector(weights: Matrix[], threads: number) {
  const workers: Worker[] = [];
  function close() {
    for (const worker of workers.splice(0)) void worker.terminate();
  }
  if (threads === 1 || !weights.some((w) => w.length > tileWeights))
    return { project: projectBatch, close };
  const indices = new Map(weights.map((w, i) => [w, i]));
  const control = new Int32Array(new SharedArrayBuffer((Field.Tile + 1) * Int32Array.BYTES_PER_ELEMENT));
  // Widen activations once during staging. Each worker can then reuse the
  // exact double values across all rows without converting every operand.
  const input = new Float64Array(
    new SharedArrayBuffer(stagingElements * Float64Array.BYTES_PER_ELEMENT),
  );
  const output = new Float32Array(
    new SharedArrayBuffer(stagingElements * Float32Array.BYTES_PER_ELEMENT),
  );
  const singles = new Uint8Array(new SharedArrayBuffer(encoderBatchSize));
  const job = { weights, control, input, output, singles };
  try {
    for (let i = 1; i < threads; i++) {
      const worker = new Worker(new URL('./projection-worker.js', import.meta.url), {
        workerData: job,
        execArgv: [],
      });
      worker.on('error', close);
      worker.unref();
      workers.push(worker);
    }
  } catch {
    close();
  }
  function project(w: Matrix, xs: Vector[], bias?: Vector, tails?: Uint8Array): Vector[] {
    const cols = xs[0].length,
      rows = w.length / cols,
      count = xs.length;
    if (
      !workers.length ||
      w.length <= tileWeights ||
      w.length * count < minimumWork ||
      (tails && count > singles.length)
    )
      return projectBatch(w, xs, bias, tails);
    if (cols * count > input.length || rows * count > output.length) {
      // Long encoder inputs can exceed the staging buffers. Split between
      // groups of four so the tail uses the same arithmetic as a single batch.
      const capacity = Math.floor(Math.min(input.length / cols, output.length / rows) / 4) * 4;
      if (!capacity || tails) return projectBatch(w, xs, bias, tails);
      const outputs: Vector[] = [];
      for (let i = 0; i < count; i += capacity)
        outputs.push(...project(w, xs.slice(i, i + capacity), bias));
      return outputs;
    }
    // Align tiles to pairs of rows in both projection loops.
    const target = count >= 4 ? tileWeights / 3 : tileWeights;
    const waves = Math.max(1, Math.round(w.length / (target * threads)));
    const size = 2 * Math.ceil(rows / (2 * waves * threads));
    const tiles = Math.ceil(rows / size);
    for (let i = 0; i < count; i++) input.set(xs[i], i * cols);
    control[Field.Matrix] = indices.get(w)!;
    control[Field.Bias] = bias ? indices.get(bias)! : -1;
    control[Field.Columns] = cols;
    if (tails) singles.set(tails);
    control[Field.HasSingles] = tails ? 1 : 0;
    control[Field.Batch] = count;
    control[Field.Tile] = size;
    // Publish only after the descriptor and inputs are ready. The caller
    // participates, so even a worker still starting up cannot delay this job.
    Atomics.store(control, Field.Pending, tiles);
    Atomics.add(control, Field.Epoch, 1);
    Atomics.store(control, Field.Available, tiles);
    Atomics.notify(control, Field.Epoch);
    compute(job);
    for (;;) {
      const left = Atomics.load(control, Field.Pending);
      if (!left) break;
      // An interrupted helper must never strand the synchronous caller.
      if (Atomics.wait(control, Field.Pending, left, 2000) === 'timed-out') {
        close();
        return projectBatch(w, xs, bias, tails);
      }
    }
    return xs.map((_, i) => output.slice(i * rows, (i + 1) * rows));
  }
  return { project, close };
}
