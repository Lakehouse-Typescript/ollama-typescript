#!/usr/bin/env node
import { createHash } from 'node:crypto';
import { createReadStream, openAsBlob } from 'node:fs';
import { readFile } from 'node:fs/promises';
import { dirname, resolve } from 'node:path';
import { createInterface } from 'node:readline/promises';
import { parseArgs } from 'node:util';
import pkg from '../package.json' with { type: 'json' };
import { Ollama, OllamaError, type Message, type Options, type OutputFormat } from './client.js';
import { parseModelfile } from './modelfile.js';
import { startServer } from './server.js';

const invokedName = process.argv[1]?.split(/[\\/]/).pop();
const cliName = invokedName === "ollama-ts" || invokedName === "ollama-typescript"
  ? invokedName
  : "ollama";

const help = `Usage: ${cliName} <command> [options]

  serve [--threads N] [--float32]  Start the local server
  pull MODEL                  Download and verify a model
  create MODEL -f Modelfile   Build from a local GGUF or a model
  run MODEL [PROMPT]          Chat, read stdin, or start an interactive session
  embed MODEL TEXT            Print a JSON embedding
  list | ps                   List available or loaded models
  show MODEL                  Print model details
  cp SOURCE DESTINATION       Copy a model
  rm MODEL                    Remove a local tag
  stop MODEL                  Unload a model
  version                     Print the server version

Use --host http://127.0.0.1:11434 or OLLAMA_HOST to select the server.
Use --format json or --format schema.json to constrain the reply.
Generation flags: --raw, --temperature N, --seed N, --num-predict N, --num-ctx N

Options:
  -h, --help  Show this help
  --version   Print the installed version

Example:
  ${cliName} list --host http://127.0.0.1:11434`;

async function main() {
  const {
    values: v,
    positionals: [cmd, name, ...rest],
  } = parseArgs({
    allowPositionals: true,
    options: {
      help: { type: 'boolean', short: 'h' },
      host: { type: 'string' },
      threads: { type: 'string' },
      float32: { type: 'boolean' },
      file: { type: 'string', short: 'f' },
      raw: { type: 'boolean' },
      format: { type: 'string' },
      temperature: { type: 'string' },
      seed: { type: 'string' },
      'num-predict': { type: 'string' },
      'num-ctx': { type: 'string' },
      version: { type: 'boolean' },
    },
  });
  if (v.version) {
    console.log(pkg.version);
    return;
  }
  if (v.help || !cmd || cmd === 'help') {
    console.log(help);
    return;
  }
  const host = v.host ?? process.env.OLLAMA_HOST ?? 'http://127.0.0.1:11434';
  const explicitURL = host.includes('://');
  const url = new URL(explicitURL ? host : 'http://' + host);
  if ((!explicitURL || cmd === 'serve') && !url.port && !/:80(?:\/|$)/.test(host)) url.port = '11434';
  if (cmd === 'serve') {
    if (url.protocol !== 'http:') throw Error('The local server uses HTTP');
    const server = await startServer({
      host: url.hostname.replace(/^\[|\]$/g, ''),
      port: Number(url.port || 80),
      quantized: v.float32 ? 'float32' : 'packed',
      threads: v.threads === undefined ? undefined : Number(v.threads),
    });
    console.log('Listening on ' + server.url);
    process.once('SIGINT', server.close);
    process.once('SIGTERM', server.close);
    return;
  }
  const client = new Ollama({ host: url.origin + url.pathname });
  if (cmd === 'version') {
    console.log((await client.version()).version);
    return;
  }
  if (cmd === 'list' || cmd === 'ls' || cmd === 'ps') {
    const { models } = cmd === 'ps' ? await client.ps() : await client.list();
    console.log('NAME\tID\tSIZE\tFAMILY');
    for (const m of models)
      console.log(
        [m.name, m.digest.slice(0, 12), (m.size / 1e6).toFixed(1) + ' MB', m.details.family].join('\t'),
      );
    return;
  }
  if (!name) throw Error(`Expected a model name. See ${cliName} --help`);
  const model = name;
  async function pull() {
    for await (const e of await client.pull({ model, stream: true })) {
      const percent = e.total ? ' ' + Math.floor((100 * (e.completed ?? 0)) / e.total) + '%' : '';
      process.stderr.write(e.status + percent + '\n');
    }
  }
  switch (cmd) {
    case 'pull':
      return pull();
    case 'stop':
      await client.generate({ model, keep_alive: 0 });
      return;
    case 'show':
      console.log(JSON.stringify(await client.show({ model }), null, 2));
      return;
    case 'rm':
      await client.delete({ model });
      return;
    case 'cp':
      if (!rest[0]) throw Error('Expected a destination name');
      return client.copy({ source: model, destination: rest[0] });
    case 'create': {
      const path = resolve(v.file ?? 'Modelfile');
      const { from, ...settings } = parseModelfile(await readFile(path, 'utf8'));
      if (/\.gguf$/i.test(from)) {
        const file = resolve(dirname(path), from),
          hash = createHash('sha256');
        for await (const chunk of createReadStream(file)) hash.update(chunk);
        const digest = 'sha256:' + hash.digest('hex');
        if (!(await client.hasBlob(digest))) await client.createBlob(digest, await openAsBlob(file));
        await client.create({ model, files: { 'model.gguf': digest }, ...settings });
      } else await client.create({ model, from, ...settings });
      console.log('Created ' + model);
      return;
    }
    case 'run':
    case 'embed':
      break;
    default:
      throw Error('Unknown command ' + cmd + `. See ${cliName} --help`);
  }
  const format: OutputFormat | undefined =
    v.format === undefined
      ? undefined
      : v.format === 'json'
        ? 'json'
        : JSON.parse(await readFile(v.format, 'utf8'));
  if (
    format !== undefined &&
    format !== 'json' &&
    (!format || typeof format !== 'object' || Array.isArray(format))
  )
    throw Error('Expected a JSON schema object');
  if (format !== undefined && cmd === 'embed') throw Error('Use --format with run');
  const opts: Options = {};
  for (const key of ['temperature', 'seed', 'num-predict', 'num-ctx'] as const)
    if (v[key] !== undefined) Object.assign(opts, { [key.replace('-', '_')]: Number(v[key]) });
  let prompt = rest.join(' ');
  if (!prompt && !process.stdin.isTTY) {
    process.stdin.setEncoding('utf8');
    for await (const chunk of process.stdin) prompt += chunk;
  }
  if (cmd === 'embed') {
    console.log(JSON.stringify((await client.embed({ model, input: prompt })).embeddings[0]));
    return;
  }
  try {
    await client.show({ model });
  } catch (e) {
    if (e instanceof OllamaError && e.status === 404) await pull();
    else throw e;
  }
  const messages: Message[] = [];
  async function ask(content: string) {
    messages.push({ role: 'user', content });
    const stream = v.raw
      ? await client.generate({ model, prompt: content, raw: true, format, options: opts, stream: true })
      : await client.chat({ model, messages, format, options: opts, stream: true });
    let answer = '';
    for await (const part of stream) {
      const text = 'message' in part ? part.message.content : part.response;
      if (!format) process.stdout.write(text);
      answer += text;
    }
    if (format) process.stdout.write(answer);
    process.stdout.write('\n');
    messages.push({ role: 'assistant', content: answer });
  }
  if (prompt) return ask(prompt);
  if (!process.stdin.isTTY) throw Error('Expected a prompt on stdin');
  const rl = createInterface({ input: process.stdin, output: process.stdout });
  try {
    let closed = false;
    rl.once('close', () => { closed = true; });
    rl.setPrompt('>>> ');
    rl.prompt();
    for await (const line of rl) {
      if (line === '/bye' || line === '/exit') break;
      if (line === '/clear') messages.length = 0;
      else if (line.trim()) await ask(line);
      if (!closed) rl.prompt();
    }
  } finally {
    rl.close();
  }
}
main().catch((e) => {
  if (e instanceof Error && "code" in e && e.code === "ERR_PARSE_ARGS_UNKNOWN_OPTION") {
    const message = e.message.split(". To specify a positional argument")[0];
    console.error(`${cliName}: ${message}\nRun ${cliName} --help for usage.`);
  } else {
    console.error(
      e.cause?.code === 'ECONNREFUSED' ? `Connection refused. Start ${cliName} serve.` : e.message,
    );
  }
  process.exitCode = 1;
});
