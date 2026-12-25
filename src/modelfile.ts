import { validateOptions } from './engine/index.js';
import type { Options } from './types.js';

export function parseModelfile(source: string) {
  const lines = source.split(/\r?\n/);
  let from = '',
    system: string | undefined;
  const parameters: Options = {};
  for (let i = 0; i < lines.length; i++) {
    const line = lines[i].trim();
    if (!line || line.startsWith('#')) continue;
    const match = /^(\w+)\s+(.+)$/.exec(line);
    if (!match) throw Error('Invalid Modelfile line ' + (i + 1));
    const key = match[1].toUpperCase();
    let value = match[2];
    if (value.startsWith('"""')) {
      value = value.slice(3);
      while (!value.includes('"""') && i + 1 < lines.length) value += '\n' + lines[++i];
      if (!value.endsWith('"""')) throw Error('Unclosed multiline string');
      value = value.slice(0, -3);
    } else if (value.startsWith('"')) value = JSON.parse(value);
    if (key === 'FROM') {
      if (from) throw Error('Expected a single FROM directive');
      from = value;
    } else if (key === 'SYSTEM') system = value;
    else if (key === 'PARAMETER') {
      const parts = /^(\w+)\s+(.+)$/.exec(value);
      if (!parts) throw Error('Invalid PARAMETER on line ' + (i + 1));
      const [, name, raw] = parts;
      if (name === 'stop') (parameters.stop ??= []).push(raw.startsWith('"') ? JSON.parse(raw) : raw);
      else
        Object.defineProperty(parameters, name, {
          value: Number(raw),
          enumerable: true,
          configurable: true,
        });
    } else throw Error('Unsupported Modelfile directive ' + key);
  }
  if (!from) throw Error('Missing FROM directive');
  validateOptions(parameters);
  return { from, system, parameters };
}
