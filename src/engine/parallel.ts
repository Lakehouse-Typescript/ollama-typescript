import { Worker } from 'node:worker_threads';
import { projectBatch, projectRows, type Vector } from './math.js';

export function validateThreads(threads: number) {
  if (!Number.isInteger(threads) || threads < 1 || threads > 32)
    throw Error('threads must be an integer from 1 to 32');
  return threads;
}

// Keep dispatch overhead small relative to the work in each tile.
const tileWeights = 64 * 1024;
const minimumWork = 4 * tileWeights;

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
  Tile,
}
interface SharedJob {
  control: Int32Array;
  weights: Vector[];
  input: Vector;
  output: Vector;
}

function vectors(data: Vector, width: number, count: number) {
  return Array.from({ length: count }, (_, i) => data.subarray(i * width, (i + 1) * width));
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
  let xs: Vector[] = [],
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
    projectRows(w, xs, weights[control[Field.Bias]], ys, tile * size, Math.min(rows, (tile + 1) * size));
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

export function createProjector(weights: Vector[], threads: number) {
  const workers: Worker[] = [];
  function close() {
    for (const worker of workers.splice(0)) void worker.terminate();
  }
  if (threads === 1 || !weights.some((w) => w.length > tileWeights))
    return { project: projectBatch, close };
  const indices = new Map(weights.map((w, i) => [w, i]));
  const control = new Int32Array(new SharedArrayBuffer((Field.Tile + 1) * Int32Array.BYTES_PER_ELEMENT));
  const input = new Float32Array(new SharedArrayBuffer(1024 ** 2));
  const output = new Float32Array(new SharedArrayBuffer(1024 ** 2));
  const job = { weights, control, input, output };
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
  function project(w: Vector, xs: Vector[], bias?: Vector) {
    const cols = xs[0].length,
      rows = w.length / cols,
      count = xs.length;
    if (
      !workers.length ||
      w.length <= tileWeights ||
      w.length * count < minimumWork ||
      cols * count > input.length ||
      rows * count > output.length
    )
      return projectBatch(w, xs, bias);
    const size = Math.max(1, Math.ceil(tileWeights / cols));
    const tiles = Math.ceil(rows / size);
    for (let i = 0; i < count; i++) input.set(xs[i], i * cols);
    control[Field.Matrix] = indices.get(w)!;
    control[Field.Bias] = bias ? indices.get(bias)! : -1;
    control[Field.Columns] = cols;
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
        return projectBatch(w, xs, bias);
      }
    }
    return xs.map((_, i) => output.slice(i * rows, (i + 1) * rows));
  }
  return { project, close };
}
