import { createHash, randomUUID } from 'node:crypto';
import { createReadStream, createWriteStream } from 'node:fs';
import { access, mkdir, readFile, readdir, rename, rm, stat, writeFile } from 'node:fs/promises';
import { join } from 'node:path';
import { homedir } from 'node:os';
import { pipeline } from 'node:stream/promises';
import { inspectGGUF, validateOptions } from './engine/index.js';
import type { ModelInfo, Options, Progress, ShowResponse } from './types.js';

export class HttpError extends Error {
  constructor(
    readonly status: number,
    message: string,
  ) {
    super(message);
  }
}
export function modelName(input: string) {
  if (
    typeof input !== 'string' ||
    input.length > 180 ||
    !/^([a-z0-9][a-z0-9_.-]*\/)?[a-z0-9][a-z0-9_.-]*(:[a-z0-9][a-z0-9_.-]*)?$/i.test(input)
  )
    throw new HttpError(400, 'Invalid model name');
  const name = input.toLowerCase().replace(/^library\//, '');
  return name.includes(':') ? name : name + ':latest';
}
export function validateDigest(digest: string) {
  if (typeof digest !== 'string' || !/^sha256:[a-f0-9]{64}$/.test(digest))
    throw new HttpError(400, 'Invalid SHA-256 digest');
  return digest;
}
export interface StoredModel extends ModelInfo {
  system: string;
  parameters: Options;
  template: string;
  license: string;
  blob: string;
}
export function summary(m: StoredModel): ModelInfo {
  const { name, model, modified_at, size, digest, details } = m;
  return { name, model, modified_at, size, digest, details };
}
type Layer = { mediaType: string; digest: string; size: number };
type Update = (event: Progress) => void;
type Settings = Partial<Pick<StoredModel, 'system' | 'parameters' | 'template' | 'license'>>;
const formats: Record<number, string> = {
  0: 'F32',
  1: 'F16',
  2: 'Q4_0',
  3: 'Q4_1',
  7: 'Q8_0',
  8: 'Q5_0',
  9: 'Q5_1',
  14: 'Q4_K_S',
  15: 'Q4_K_M',
  16: 'Q5_K_S',
  17: 'Q5_K_M',
  18: 'Q6_K',
  32: 'BF16',
};
const missing = (e: unknown) => (e as NodeJS.ErrnoException).code === 'ENOENT';
const checksum = (text: string) => createHash('sha256').update(text).digest('hex');
export class ModelStore {
  constructor(
    readonly root = process.env.OLLAMA_TS_MODELS || process.env.OLLAMA_MODELS || join(homedir(), '.ollama-typescript', 'models'),
    readonly registry = 'https://registry.ollama.ai',
    readonly maxBlobBytes = 8 * 1024 ** 3,
  ) {}
  private file(name: string) {
    return join(this.root, 'manifests', encodeURIComponent(modelName(name)) + '.json');
  }
  blob(digest: string) {
    return join(this.root, 'blobs', validateDigest(digest).replace(':', '-'));
  }
  async has(digest: string) {
    try {
      await access(this.blob(digest));
      return true;
    } catch (e) {
      if (missing(e)) return false;
      throw e;
    }
  }
  async get(name: string): Promise<StoredModel> {
    try {
      return JSON.parse(await readFile(this.file(name), 'utf8'));
    } catch (e) {
      if (missing(e)) throw new HttpError(404, 'model "' + name + '" not found');
      throw e;
    }
  }
  async list() {
    const dir = join(this.root, 'manifests');
    await mkdir(dir, { recursive: true });
    const models: ModelInfo[] = [];
    for (const file of await readdir(dir)) {
      if (!file.endsWith('.json')) continue;
      try {
        models.push(summary(await this.get(decodeURIComponent(file.slice(0, -5)))));
      } catch (e) {
        if (!(e instanceof HttpError && e.status === 404)) throw e;
      }
    }
    return models.sort((a, b) => b.modified_at.localeCompare(a.modified_at));
  }
  async delete(name: string) {
    try {
      await rm(this.file(name));
    } catch (e) {
      if (missing(e)) throw new HttpError(404, 'Model not found');
      throw e;
    }
  }
  private async save(name: string, model: StoredModel) {
    const file = this.file(name),
      temp = file + '.' + randomUUID();
    await mkdir(join(this.root, 'manifests'), { recursive: true });
    try {
      const tag = modelName(name);
      await writeFile(
        temp,
        JSON.stringify({ ...model, name: tag, model: tag, modified_at: new Date().toISOString() }),
        { flag: 'wx' },
      );
      await rename(temp, file);
    } finally {
      await rm(temp, { force: true });
    }
  }
  async copy(source: string, destination: string) {
    await this.save(destination, await this.get(source));
  }

  async put(
    source: AsyncIterable<Uint8Array>,
    expected?: string,
    signal?: AbortSignal,
    update?: Update,
    total?: number,
  ) {
    if (expected) validateDigest(expected);
    await mkdir(join(this.root, 'blobs'), { recursive: true });
    const temp = join(this.root, 'blobs', randomUUID() + '.part');
    const hash = createHash('sha256'),
      limit = this.maxBlobBytes;
    let completed = 0,
      last = 0;
    try {
      await pipeline(
        source,
        async function* (chunks) {
          for await (const chunk of chunks) {
            completed += chunk.byteLength;
            if (completed > limit || (total !== undefined && completed > total))
              throw new HttpError(413, 'Blob exceeds size limit');
            hash.update(chunk);
            if (Date.now() - last > 150 || completed === total) {
              last = Date.now();
              update?.({
                status: 'pulling ' + expected?.slice(7, 19),
                digest: expected,
                total,
                completed,
              });
            }
            yield chunk;
          }
        },
        createWriteStream(temp, { flags: 'wx' }),
        { signal },
      );
      const digest = 'sha256:' + hash.digest('hex');
      if ((expected && expected !== digest) || (total !== undefined && total !== completed))
        throw new HttpError(400, 'Blob checksum or size mismatch');
      signal?.throwIfAborted();
      await rename(temp, this.blob(digest));
      return digest;
    } finally {
      await rm(temp, { force: true });
    }
  }
  async importFile(name: string, path: string, settings: Settings = {}) {
    modelName(name);
    const digest = await this.put(createReadStream(path));
    await this.create(name, digest, settings);
  }
  async create(name: string, blob: string, settings: Settings = {}, parent = '') {
    const path = this.blob(blob);
    if (!(await this.has(blob))) throw new HttpError(404, 'Missing model blob');
    const { metadata: m, parameters: count } = inspectGGUF(path);
    const family = String(m['general.architecture']);
    const { parameters = {}, system = '', template = '', license = '' } = settings;
    validateOptions(parameters);
    if (typeof system !== 'string') throw new HttpError(400, 'Invalid system prompt');
    const details = {
      parent_model: parent,
      format: 'gguf',
      family,
      families: [family],
      parameter_size: count >= 1e9 ? (count / 1e9).toFixed(2) + 'B' : (count / 1e6).toFixed(2) + 'M',
      quantization_level: formats[Number(m['general.file_type'])] ?? 'unknown',
    };
    const data = { blob, system, parameters, template, license, details };
    await this.save(name, {
      ...data,
      name,
      model: name,
      digest: checksum(JSON.stringify(data)),
      size: (await stat(path)).size,
      modified_at: '',
    });
  }
  async show(name: string, verbose = false): Promise<ShowResponse> {
    const model = await this.get(name);
    const { metadata } = inspectGGUF(this.blob(model.blob));
    if (!verbose)
      for (const [k, v] of Object.entries(metadata))
        if (Array.isArray(v) && v.length > 32) metadata[k] = [];
    const { system, parameters, license, template, details, modified_at } = model;
    const params = Object.entries(parameters).flatMap(([k, v]) =>
      (Array.isArray(v) ? v : [v]).map((item) => k + ' ' + JSON.stringify(item)),
    );
    const modelfile = [
      'FROM ' + model.name,
      ...(system ? ['SYSTEM """' + system + '"""'] : []),
      ...params.map((p) => 'PARAMETER ' + p),
    ].join('\n');
    return {
      system,
      parameters: params.join('\n'),
      modelfile,
      license,
      template,
      details,
      modified_at,
      capabilities: details.family === 'bert' ? ['embedding'] : ['completion', 'tools'],
      model_info: metadata,
    };
  }

  async pull(input: string, update: Update = () => {}, signal?: AbortSignal) {
    const name = modelName(input);
    const [repo, tag] = name.split(':');
    const base = this.registry + '/v2/' + (repo.includes('/') ? repo : 'library/' + repo);
    async function request(url: string) {
      const r = await fetch(url, {
        signal,
        headers: { accept: 'application/vnd.docker.distribution.manifest.v2+json' },
      });
      if (!r.ok || !r.body) {
        await r.body?.cancel();
        throw new HttpError(r.status === 404 ? 404 : 502, 'Registry returned ' + r.status);
      }
      return r;
    }
    update({ status: 'pulling manifest' });
    const res = await request(base + '/manifests/' + tag);
    const { layers } = (await res.json()) as { layers: Layer[] };
    if (!Array.isArray(layers) || layers.length > 128)
      throw new HttpError(502, 'Invalid registry manifest');
    const type = (l: Layer) => l.mediaType.replace('application/vnd.ollama.image.', '');
    const models = layers.filter((l) => type(l) === 'model');
    if (models.length !== 1 || layers.some((l) => ['adapter', 'projector'].includes(type(l))))
      throw new HttpError(400, 'Expected a single GGUF model');
    const settings: Settings = {};
    for (const layer of layers) {
      const kind = type(layer);
      if (!['model', 'system', 'template', 'params', 'license'].includes(kind)) continue;
      const { size, digest } = layer;
      const path = this.blob(digest);
      if (
        !Number.isSafeInteger(size) ||
        size < 0 ||
        size > (kind === 'model' ? this.maxBlobBytes : 4 * 1024 ** 2)
      )
        throw new HttpError(413, 'Layer exceeds size limit');
      let valid = false;
      if ((await this.has(digest)) && (await stat(path)).size === size) {
        update({ status: 'verifying sha256 digest', digest });
        const hash = createHash('sha256');
        for await (const part of createReadStream(path, { signal })) hash.update(part);
        valid = 'sha256:' + hash.digest('hex') === digest;
      }
      if (!valid) {
        const r = await request(base + '/blobs/' + digest);
        await this.put(r.body! as unknown as AsyncIterable<Uint8Array>, digest, signal, update, size);
      }
      if (kind === 'model') continue;
      const value = await readFile(path, 'utf8');
      if (kind === 'params') settings.parameters = JSON.parse(value);
      else if (kind === 'license') settings.license = (settings.license ?? '') + value;
      else if (kind === 'system' || kind === 'template') settings[kind] = value;
    }
    signal?.throwIfAborted();
    update({ status: 'writing manifest' });
    await this.create(name, models[0].digest, settings);
    update({ status: 'success' });
  }
}
