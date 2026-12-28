import { closeSync, fstatSync, openSync, readSync } from 'node:fs';
import { endianness } from 'node:os';
import { allocateWeights, decode, layouts, type Matrix } from './weights.js';

type Scalar = number | boolean | string;
export type Metadata = Record<string, Scalar | Scalar[]>;
export interface Tensor {
  name: string;
  shape: number[];
  type: number;
  offset: number;
  bytes: number;
}
export interface Header {
  metadata: Metadata;
  tensors: Map<string, Tensor>;
  parameters: number;
}

function bounded(n: number, max: number, label: string) {
  if (!Number.isSafeInteger(n) || n < 0 || n > max) throw Error('Invalid GGUF ' + label);
  return n;
}

function read(fd: number, start: number, length: number) {
  return readInto(fd, start, Buffer.allocUnsafe(length));
}

function readInto(fd: number, start: number, data: Buffer) {
  const length = data.length;
  let pos = 0;
  while (pos < length) {
    const count = readSync(fd, data, pos, length - pos, start + pos);
    if (!count) throw Error('Truncated GGUF file');
    pos += count;
  }
  return data;
}

function header(fd: number): Header {
  const size = fstatSync(fd).size;
  const limit = Math.min(size, 64 * 1024 ** 2);
  let pos = 0,
    start = 0;
  let data: Buffer = Buffer.alloc(0);
  // Read just the metadata and tensor table, even for multi-gigabyte files.
  function take(n: number) {
    if (n > limit - pos) throw Error('Truncated or oversized GGUF header');
    if (pos + n > start + data.length) {
      start = pos;
      data = read(fd, start, Math.min(limit - pos, Math.max(n, 1024 ** 2)));
    }
    pos += n;
    return pos - n - start;
  }
  function u32() {
    const offset = take(4);
    return data.readUInt32LE(offset);
  }
  function u64() {
    const offset = take(8);
    return bounded(Number(data.readBigUInt64LE(offset)), Number.MAX_SAFE_INTEGER, 'integer');
  }
  function string() {
    const n = u64(),
      offset = take(n);
    return data.toString('utf8', offset, offset + n);
  }
  function scalar(kind: number): Scalar {
    if (kind === 8) return string();
    if (kind === 10) return u64();
    const width = [1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8][kind];
    if (!width) throw Error('Unsupported GGUF metadata type ' + kind);
    const offset = take(width);
    switch (kind) {
      case 0:
        return data[offset];
      case 1:
        return data.readInt8(offset);
      case 2:
        return data.readUInt16LE(offset);
      case 3:
        return data.readInt16LE(offset);
      case 4:
        return data.readUInt32LE(offset);
      case 5:
        return data.readInt32LE(offset);
      case 6:
        return data.readFloatLE(offset);
      case 7:
        return data[offset] !== 0;
      case 11:
        return Number(data.readBigInt64LE(offset));
      case 12:
        return data.readDoubleLE(offset);
      default:
        throw Error('Unsupported GGUF metadata type ' + kind);
    }
  }
  if (u32() !== 0x46554747 || ![2, 3].includes(u32())) throw Error('Expected a GGUF v2 or v3 model');
  const count = bounded(u64(), 100000, 'tensor count');
  const keys = bounded(u64(), 100000, 'metadata count');
  const metadata: Metadata = Object.create(null);
  let elements = 0;
  for (let i = 0; i < keys; i++) {
    const key = string();
    if (Object.hasOwn(metadata, key)) throw Error('Duplicate GGUF metadata key');
    const kind = u32();
    if (kind === 9) {
      const element = u32();
      const length = u64();
      bounded((elements += length), 4000000, 'metadata array size');
      metadata[key] = Array.from({ length }, () => scalar(element));
    } else metadata[key] = scalar(kind);
  }
  const tensors = new Map<string, Tensor>();
  let parameters = 0;
  for (let i = 0; i < count; i++) {
    const name = string();
    const shape = Array.from({ length: bounded(u32(), 4, 'rank') }, u64);
    const type = u32(),
      offset = u64();
    const layout = layouts.get(type);
    if (!layout) throw Error('Unsupported GGUF weight type ' + type);
    const [block, stride] = layout;
    const n = shape.reduce((a, b) => a * b, 1);
    if (!shape.length || !n || shape[0] % block || tensors.has(name))
      throw Error('Invalid tensor ' + name);
    bounded((parameters += n), Number.MAX_SAFE_INTEGER, 'parameter count');
    tensors.set(name, { name, shape, type, offset, bytes: (n / block) * stride });
  }
  const alignment = Number(metadata['general.alignment'] ?? 32);
  if (!alignment || alignment & (alignment - 1) || alignment > 65536 || !Number.isInteger(alignment))
    throw Error('Invalid GGUF alignment');
  const payload = Math.ceil(pos / alignment) * alignment;
  let end = payload;
  for (const tensor of [...tensors.values()].sort((a, b) => a.offset - b.offset)) {
    tensor.offset += payload;
    if (tensor.offset < end || tensor.offset % alignment) throw Error('Invalid tensor offset');
    end = bounded(tensor.offset + tensor.bytes, size, 'tensor extent');
  }
  if (!count) throw Error('GGUF contains no weights');
  return { metadata, tensors, parameters };
}

export function inspectGGUF(path: string): Header {
  const fd = openSync(path, 'r');
  try {
    return header(fd);
  } finally {
    closeSync(fd);
  }
}

export function loadWeights(
  path: string,
  maxBytes: number,
  shared = false,
  groups?: (names: IterableIterator<string>) => Iterable<string[]>,
  keepQuantized = false,
) {
  const fd = openSync(path, 'r');
  try {
    const { metadata, tensors, parameters } = header(fd);
    const compressed = new Set<string>();
    let weightBytes = parameters * 4;
    if (keepQuantized) {
      for (const t of tensors.values()) {
        const [block] = layouts.get(t.type)!;
        if (block === 1 || t.shape.length !== 2) continue;
        compressed.add(t.name);
        weightBytes -= t.shape[0] * t.shape[1] * 4 - t.bytes;
      }
    }
    if (weightBytes > maxBytes) throw Error('Model exceeds the weight memory limit');
    const weights = new Map<string, Matrix>();
    // Decode each group straight into one backing store, in logical row
    // order even when the source tensors use different quantization formats.
    const packed = new Map<string, Float32Array>();
    for (const names of groups?.(tensors.keys()) ?? []) {
      const lengths = names.map((name) => {
        const tensor = tensors.get(name);
        if (!tensor) throw Error('Missing or incompatible tensor ' + name);
        return tensor.shape.reduce((a, b) => a * b, 1);
      });
      // Mixed groups retain the original block format of each matrix.
      if (names.some((name) => compressed.has(name))) continue;
      const buffer = allocateWeights(
        lengths.reduce((a, b) => a + b, 0),
        shared,
      );
      packed.set(names[0], buffer);
      let offset = 0;
      for (const [i, name] of names.entries()) {
        weights.set(name, buffer.subarray(offset, offset + lengths[i]));
        offset += lengths[i];
      }
    }
    // Reuse one staging buffer across tensors. Each chunk ends on a GGML
    // block boundary, even for formats with a non-power-of-two stride.
    const scratch = Buffer.allocUnsafe(Math.min(1024 ** 2, parameters * 4));
    for (const t of tensors.values()) {
      const [block, stride] = layouts.get(t.type)!;
      const length = (t.bytes / stride) * block;
      if (compressed.has(t.name)) {
        const data = shared ? new Uint8Array(new SharedArrayBuffer(t.bytes)) : new Uint8Array(t.bytes);
        readInto(fd, t.offset, Buffer.from(data.buffer));
        weights.set(t.name, { length, parts: [{ type: t.type, data, length }] });
        continue;
      }
      const output = weights.get(t.name) ?? allocateWeights(length, shared);
      if (!(output instanceof Float32Array)) throw Error('Invalid weight storage');
      if (t.type === 0 && endianness() === 'LE') {
        readInto(fd, t.offset, Buffer.from(output.buffer, output.byteOffset, output.byteLength));
      } else {
        const chunk = Math.floor(scratch.length / stride) * stride;
        for (let at = 0; at < t.bytes; at += chunk) {
          const bytes = Math.min(chunk, t.bytes - at);
          const data = readInto(fd, t.offset + at, scratch.subarray(0, bytes));
          const first = (at / stride) * block;
          decode(data, t.type, output.subarray(first, first + (bytes / stride) * block));
        }
      }
      weights.set(t.name, output);
    }
    function matrix(name: string, cols: number, rows = 1) {
      const t = tensors.get(name);
      if (!t || t.shape[0] !== cols || (t.shape[1] ?? 1) !== rows || t.shape.length > 2) {
        throw Error('Missing or incompatible tensor ' + name);
      }
      return weights.get(name)!;
    }
    function get(name: string, cols: number, rows = 1) {
      const value = matrix(name, cols, rows);
      if (!(value instanceof Float32Array)) throw Error('Expected dense tensor ' + name);
      return value;
    }
    return { metadata, weights, weightBytes, packed, get, matrix, has: (name: string) => weights.has(name) };
  } finally {
    closeSync(fd);
  }
}
export type Weights = ReturnType<typeof loadWeights>;
