import type { Metadata } from './gguf.js';

let extra = 256;
const alphabet = Array.from({ length: 256 }, (_, b) =>
  String.fromCharCode((b >= 33 && b <= 126) || (b >= 161 && b <= 172) || b >= 174 ? b : extra++),
);
const byte = new Map(alphabet.map((s, i) => [s, i]));
const gpt = /'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+/gu;
const qwen =
  /'s|'t|'re|'ve|'m|'ll|'d|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+/giu;
const llama3 = new RegExp(qwen.source.replace('|\\p{N}|', '|\\p{N}{1,3}|'), 'giu');

export class Tokenizer {
  readonly tokens: string[];
  readonly ids = new Map<string, number>();
  readonly end = new Set<number>();
  readonly bos: number;
  readonly bert: boolean;
  private readonly pre: string;
  private readonly cache: Uint8Array[] = [];
  private readonly specialIds = new Set<number>();
  private prefixes?: { first: Uint16Array; groups: number[][] };
  private readonly ranks = new Map<string, number>();
  private readonly specials: RegExp | undefined;
  private readonly addBos: boolean;
  private readonly unknown: number;
  private readonly eos: number;

  constructor(meta: Metadata) {
    const get = (key: string) => meta['tokenizer.ggml.' + key];
    const kind = get('model');
    this.bert = kind === 'bert';
    if (!this.bert && kind !== 'gpt2') throw Error('Unsupported tokenizer ' + kind);
    this.pre = String(get('pre') ?? 'gpt-2');
    this.tokens = get('tokens') as string[];
    if (!Array.isArray(this.tokens) || !this.tokens.every((t) => typeof t === 'string'))
      throw Error('Invalid vocabulary');
    this.bos = Number(get('cls_token_id') ?? get('bos_token_id'));
    this.addBos = Boolean(get('add_bos_token'));
    this.eos = Number(get('eos_token_id'));
    this.unknown = Number(get('unknown_token_id'));
    this.end.add(this.eos);
    const types = get('token_type') as number[] | undefined;
    const specials: string[] = [];
    this.tokens.forEach((s, i) => {
      this.ids.set(s, i);
      if (s && (types?.[i] === 3 || types?.[i] === 4)) {
        specials.push(s);
        this.specialIds.add(i);
      }
      if (['<|endoftext|>', '<|im_end|>', '<|eot_id|>', '<|end_of_text|>', '<|endofturn|>'].includes(s))
        this.end.add(i);
    });
    if (!this.bert) {
      const merges = get('merges');
      if (!Array.isArray(merges)) throw Error('Missing BPE merges');
      merges.forEach((m, i) => this.ranks.set(String(m), i));
      if (specials.length)
        this.specials = new RegExp(
          '(' +
            specials
              .sort((a, b) => b.length - a.length)
              .map((s) => s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&'))
              .join('|') +
            ')',
          'g',
        );
    }
  }

  encode(text: string, special = true): number[] {
    if (this.bert) return [this.bos, ...this.wordPiece(text), this.eos];
    const ids: number[] = [];
    const parts = special && this.specials ? text.split(this.specials) : [text];
    const pattern = this.pre.startsWith('qwen') ? qwen : this.pre === 'llama-bpe' ? llama3 : gpt;
    for (let i = 0; i < parts.length; i++) {
      if (i % 2) {
        ids.push(this.ids.get(parts[i])!);
        continue;
      }
      const chunks = this.pre === 'smollm' ? parts[i].split(/(\p{N})/u) : [parts[i]];
      for (const chunk of chunks)
        for (const [word] of chunk.matchAll(pattern)) {
          const symbols = Array.from(Buffer.from(word), (b) => alphabet[b]);
          for (const token of this.merge(symbols)) {
            const id = this.ids.get(token);
            if (id === undefined) throw Error('Missing BPE token');
            ids.push(id);
          }
        }
    }
    if (this.addBos && ids[0] !== this.bos) ids.unshift(this.bos);
    return ids;
  }

  isSpecial(id: number) {
    return this.specialIds.has(id);
  }

  // Index only the leading byte. Most candidates in a structural JSON
  // state can be excluded before allocating or decoding the whole token.
  tokenPrefixes() {
    if (!this.prefixes) {
      const first = new Uint16Array(this.tokens.length);
      const groups: number[][] = Array.from({ length: 256 }, () => []);
      for (let id = 0; id < this.tokens.length; id++) {
        const text = this.tokens[id];
        if (!text || this.isSpecial(id) || this.end.has(id)) {
          first[id] = 256;
          continue;
        }
        const b = byte.get(text[0]) ?? 63;
        first[id] = b;
        groups[b].push(id);
      }
      this.prefixes = { first, groups };
    }
    return this.prefixes;
  }

  tokenBytes(id: number) {
    return (this.cache[id] ??= this.bytes(id));
  }

  bytes(id: number) {
    return Uint8Array.from(Array.from(this.tokens[id], (s) => byte.get(s) ?? 63));
  }

  private merge(symbols: string[]) {
    // Each round merges all occurrences of the best-ranked adjacent pair.
    while (symbols.length > 1) {
      let rank = Infinity,
        best = -1;
      for (let j = 1; j < symbols.length; j++) {
        const r = this.ranks.get(symbols[j - 1] + ' ' + symbols[j]);
        if (r !== undefined && r < rank) {
          rank = r;
          best = j;
        }
      }
      if (best < 0) break;
      const a = symbols[best - 1],
        b = symbols[best];
      let write = 0;
      for (let j = 0; j < symbols.length; j++) {
        if (symbols[j] === a && symbols[j + 1] === b) {
          symbols[write++] = a + b;
          j++;
        } else symbols[write++] = symbols[j];
      }
      symbols.length = write;
    }
    return symbols;
  }

  private wordPiece(text: string) {
    const ids: number[] = [];
    const normalized = text.toLowerCase().normalize('NFD').replace(/\p{M}/gu, '');
    for (const [word] of normalized.matchAll(
      /[\p{Script=Han}\p{P}\p{S}]|[^\s\p{P}\p{S}\p{Script=Han}\p{C}]+/gu,
    )) {
      const start = ids.length;
      for (let i = 0; i < word.length;) {
        let end = Math.min(word.length, i + 100),
          id;
        while (end > i) {
          id = this.ids.get((i ? '' : '▁') + word.slice(i, end));
          if (id !== undefined) break;
          end--;
        }
        if (id === undefined) {
          ids.length = start;
          ids.push(this.unknown);
          break;
        }
        ids.push(id);
        i = end;
      }
    }
    return ids;
  }
}
