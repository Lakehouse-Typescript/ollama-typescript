import type { JsonSchema, OutputFormat } from '../types.js';

// A rule consumes bytes, then continues at the supplied state. A token may cross
// several syntax boundaries, or end in the middle of a UTF-8 character.
interface State {
  final?: boolean;
  next(byte: number): State | undefined;
}
type Rule = (after: State) => State;
const end: State = { final: true, next: () => undefined };
const empty: Rule = (after) => after;
const seq =
  (...parts: Rule[]): Rule =>
  (after) =>
    parts.reduceRight((tail, rule) => rule(tail), after);
function union(states: State[]): State {
  if (states.length === 1) return states[0];
  return {
    final: states.some((s) => s.final),
    next(byte) {
      // Most bytes enter at most one branch, even in a large vocabulary.
      let first: State | undefined;
      let others: Set<State> | undefined;
      for (const s of states) {
        const n = s.next(byte);
        if (!n || n === first) continue;
        if (!first) first = n;
        else (others ??= new Set([first])).add(n);
      }
      return others ? union([...others]) : first;
    },
  };
}
const choice =
  (...rules: Rule[]): Rule =>
  (after) =>
    union(rules.map((r) => r(after)));
const lazy =
  (rule: () => Rule): Rule =>
  (after) => {
    let start: State | undefined;
    return { next: (b) => (start ??= rule()(after)).next(b) };
  };
function matchBytes(bytes: Buffer, i: number, done: () => State): State {
  return i === bytes.length
    ? done()
    : { next: (b) => (b === bytes[i] ? matchBytes(bytes, i + 1, done) : undefined) };
}
function literal(text: string): Rule {
  const bytes = Buffer.from(text);
  return (after) => matchBytes(bytes, 0, () => after);
}

// Group distinct literals only along the prefix being explored. Once a single
// candidate remains, compare its suffix directly without building more maps.
function matchPrefix<T extends { bytes: Buffer }>(
  entries: T[],
  done: (entry: T) => State,
  offset = 0,
): State {
  if (entries.length === 1) return matchBytes(entries[0].bytes, offset, () => done(entries[0]));
  const groups = new Map<number, T[]>();
  let terminal: State | undefined;
  for (const entry of entries) {
    if (entry.bytes.length === offset) {
      terminal = done(entry);
      continue;
    }
    const b = entry.bytes[offset];
    const group = groups.get(b);
    if (group) group.push(entry);
    else groups.set(b, [entry]);
  }
  const more: State = {
    next(b) {
      const group = groups.get(b);
      if (group) return matchPrefix(group, done, offset + 1);
    },
  };
  // A number such as 1 can end here or extend to 10 or 101.
  return terminal ? union([terminal, more]) : more;
}
function literals(texts: string[]): Rule {
  const entries = texts.map((text) => ({ bytes: Buffer.from(text) }));
  return (after) => matchPrefix(entries, () => after);
}
const byteIf =
  (test: (b: number) => boolean): Rule =>
  (after) => ({ next: (b) => (test(b) ? after : undefined) });
const range = (a: number, b: number) => byteIf((x) => x >= a && x <= b);
const optional = (rule: Rule) => choice(empty, rule);
const space = optional(literal(' '));
const comma = seq(literal(','), space);
const colon = seq(literal(':'), space);
const digit = range(48, 57);
const digits: Rule = (after) => {
  const state: State = { final: after.final, next: (b) => (b >= 48 && b <= 57 ? state : after.next(b)) };
  return state;
};
const integer = seq(optional(literal('-')), choice(literal('0'), seq(range(49, 57), digits)));
const numeric = seq(
  integer,
  optional(seq(literal('.'), digit, digits)),
  optional(
    seq(choice(literal('e'), literal('E')), optional(choice(literal('+'), literal('-'))), digit, digits),
  ),
);
const hex = byteIf((b) => (b >= 48 && b <= 57) || (b >= 65 && b <= 70) || (b >= 97 && b <= 102));
// Count a UTF-16 surrogate pair escape as a single Unicode scalar, just
// like the equivalent four-byte UTF-8 sequence.
const hexD = byteIf((b) => b === 68 || b === 100);
const unicodeEscape = seq(
  literal('u'),
  choice(
    seq(
      byteIf(
        (b) =>
          b !== 68 &&
          b !== 100 &&
          ((b >= 48 && b <= 57) || (b >= 65 && b <= 70) || (b >= 97 && b <= 102)),
      ),
      hex,
      hex,
      hex,
    ),
    seq(hexD, range(48, 55), hex, hex),
    seq(
      hexD,
      byteIf((b) => [56, 57, 65, 66, 97, 98].includes(b)),
      hex,
      hex,
      literal('\\u'),
      hexD,
      byteIf((b) => (b >= 67 && b <= 70) || (b >= 99 && b <= 102)),
      hex,
      hex,
    ),
  ),
);
const continuation = range(128, 191);
const character = choice(
  byteIf((b) => b >= 32 && b < 128 && b !== 34 && b !== 92),
  seq(
    literal('\\'),
    choice(
      byteIf((b) => [34, 47, 92, 98, 102, 110, 114, 116].includes(b)),
      unicodeEscape,
    ),
  ),
  seq(range(194, 223), continuation),
  seq(
    choice(
      seq(range(224, 224), range(160, 191)),
      seq(range(225, 236), continuation),
      seq(range(237, 237), range(128, 159)),
      seq(range(238, 239), continuation),
    ),
    continuation,
  ),
  seq(
    choice(
      seq(range(240, 240), range(144, 191)),
      seq(range(241, 243), continuation),
      seq(range(244, 244), range(128, 143)),
    ),
    continuation,
    continuation,
  ),
);
function quoted(min = 0, max = Infinity): Rule {
  const body =
    (count: number): Rule =>
    (after) => {
      const state: State = { next: (b) => (b === 34 && count >= min ? after : more?.next(b)) };
      // Unbounded strings can reuse the same character rules after the minimum.
      const more =
        count < max
          ? character(count >= min && max === Infinity ? state : lazy(() => body(count + 1))(after))
          : undefined;
      return state;
    };
  return seq(literal('"'), body(0));
}
function array(item: Rule, min = 0, max = Infinity): Rule {
  const rest = (n: number): Rule =>
    lazy(() => {
      const options: Rule[] = [];
      if (n >= min) options.push(literal(']'));
      if (n < max) options.push(seq(n ? comma : empty, item, rest(n + 1)));
      return choice(...options);
    });
  return seq(literal('['), rest(0));
}
function freeObject(value: Rule): Rule {
  const member = seq(quoted(), colon, value);
  const rest = (first: boolean): Rule =>
    lazy(() => choice(literal('}'), seq(first ? empty : comma, member, rest(false))));
  return seq(literal('{'), rest(true));
}
function fields(props: Record<string, Rule>, required: Set<string>): Rule {
  const members = Object.entries(props).map(([name, rule]) => ({
    bytes: Buffer.from(JSON.stringify(name)),
    required: required.has(name),
    value: seq(colon, rule),
  }));
  const remaining = (available: typeof members, first: boolean): Rule =>
    lazy(() => {
      const alternatives: Rule[] = [];
      if (!available.some((f) => f.required)) alternatives.push(literal('}'));
      if (available.length) {
        // Only build the selected field's value and remaining keys. Speculative
        // token checks must leave the other branches untouched.
        const member: Rule = (after) =>
          matchPrefix(available, (field) => {
            const rest = remaining(available.filter((f) => f !== field), false);
            return field.value(rest(after));
          });
        alternatives.push(seq(first ? empty : comma, member));
      }
      return choice(...alternatives);
    });
  return seq(literal('{'), remaining(members, true));
}
const bool = choice(literal('true'), literal('false'));
const nil = literal('null');
const anyValue: Rule = lazy(() =>
  choice(quoted(), numeric, bool, nil, array(anyValue), freeObject(anyValue)),
);
const keywords = new Set([
  'type',
  'properties',
  'additionalProperties',
  'required',
  'enum',
  'const',
  'items',
  'minItems',
  'maxItems',
  'minLength',
  'maxLength',
  'minimum',
  'maximum',
  'description',
  'title',
  'default',
  'examples',
  '$schema',
  '$defs',
  'definitions',
  '$ref',
  'anyOf',
  '$id',
]);
function invalid(detail: string): never {
  throw Error('Invalid or unsupported JSON schema: ' + detail);
}
function object(v: unknown): v is Record<string, unknown> {
  return !!v && typeof v === 'object' && !Array.isArray(v);
}
function bounds(min: unknown, max: unknown) {
  if (min === undefined) min = 0;
  if (
    typeof min !== 'number' ||
    !Number.isSafeInteger(min) ||
    min < 0 ||
    (max !== undefined && (typeof max !== 'number' || !Number.isSafeInteger(max) || max < min))
  )
    invalid('bounds');
  return [min, Number(max ?? Infinity)];
}

// Compare object literals independently of member order, including objects in
// arrays. Only the rules used to check a parent literal need this ordering.
function comparisonText(value: unknown) {
  if (value === null || typeof value !== 'object') return JSON.stringify(value);
  return JSON.stringify(value, (_, v: unknown) =>
    object(v) ? Object.fromEntries(Object.keys(v).sort().map((k) => [k, v[k]])) : v,
  );
}

function restrict(
  rule: Rule,
  fixed: unknown,
  values: unknown[] | undefined,
  checkingParent: boolean,
): Rule {
  if (values !== undefined && (!Array.isArray(values) || !values.length || values.length > 1024))
    invalid('enum');
  if (fixed !== undefined && values) {
    const key = comparisonText(fixed);
    if (!values.some((v) => comparisonText(v) === key)) invalid('empty enum intersection');
  }
  const start = rule(end);
  const choices = new Set<string>();
  const candidates = fixed === undefined ? values ?? [] : [fixed];
  for (const value of candidates) {
    const key = comparisonText(value);
    if (key === undefined || !consume(start, Buffer.from(key))?.final) continue;
    choices.add(!checkingParent && typeof value === 'object' ? JSON.stringify(value) : key);
  }
  if (!choices.size) invalid('empty enum intersection');
  return literals([...choices]);
}

function compile(root: JsonSchema): Rule {
  let nodes = 0;
  function visit(s: JsonSchema, depth = 0, scope = root, checkingParent = false): Rule {
    if (!object(s) || depth > 32 || ++nodes > 1024) invalid('schema depth or size');
    for (const key of Object.keys(s)) if (!keywords.has(key)) invalid(key);
    // Each tool's parameter schema can bring its own local definitions.
    if (s.$defs !== undefined || s.definitions !== undefined) scope = s;
    // Intersect finite choices with the whole union. A nullable type can have
    // valid string choices even when none of its choices are null.
    const finite = s.const !== undefined || s.enum !== undefined;
    const sub = (v: JsonSchema) => visit(v, depth + 1, scope, checkingParent || finite);
    if (!finite) return shape(s, sub, scope);
    const { const: fixed, enum: values, ...base } = s;
    return restrict(shape(base, sub, scope), fixed, values, checkingParent);
  }
  function shape(s: JsonSchema, sub: (v: JsonSchema) => Rule, scope: JsonSchema): Rule {
    if (s.$ref !== undefined) {
      if (typeof s.$ref !== 'string' || !s.$ref.startsWith('#/')) invalid('local $ref expected');
      let target: unknown = scope;
      for (const part of s.$ref.slice(2).split('/')) {
        const key = part.replace(/~1/g, '/').replace(/~0/g, '~');
        if (!object(target) || !Object.hasOwn(target, key)) invalid('missing $ref');
        target = target[key];
      }
      if (
        Object.keys(s).some(
          (k) => !['$ref', 'description', 'title', '$defs', 'definitions', '$schema'].includes(k),
        )
      )
        invalid('$ref siblings');
      return sub(target as JsonSchema);
    }
    if (s.anyOf !== undefined) {
      if (!Array.isArray(s.anyOf) || !s.anyOf.length || s.anyOf.length > 64) invalid('anyOf');
      if (
        Object.keys(s).some(
          (k) =>
            !['anyOf', 'description', 'title', '$defs', 'definitions', '$schema', 'default'].includes(k),
        )
      )
        invalid('anyOf siblings');
      return choice(...s.anyOf.map(sub));
    }
    if (Array.isArray(s.type)) {
      if (!s.type.length || s.type.length > 7 || !s.type.every((t) => typeof t === 'string'))
        invalid('type list');
      return choice(...s.type.map((type) => sub({ ...s, type })));
    }
    if (s.type !== undefined && typeof s.type !== 'string') invalid('type');
    const type =
      s.type ??
      (s.properties !== undefined || s.required !== undefined || s.additionalProperties !== undefined
        ? 'object'
        : s.items !== undefined || s.minItems !== undefined || s.maxItems !== undefined
          ? 'array'
          : s.minLength !== undefined || s.maxLength !== undefined
            ? 'string'
            : s.minimum !== undefined || s.maximum !== undefined
              ? 'number'
              : undefined);
    let rule: Rule;
    switch (type) {
      case 'object': {
        const props = s.properties === undefined ? {} : s.properties;
        if (!object(props) || Object.keys(props).length > 128) invalid('properties');
        const required = s.required === undefined ? [] : s.required;
        if (
          !Array.isArray(required) ||
          required.some((k) => typeof k !== 'string' || !Object.hasOwn(props, k))
        )
          invalid('required');
        if (s.additionalProperties !== undefined && typeof s.additionalProperties !== 'boolean')
          invalid('additionalProperties');
        if (!Object.keys(props).length && s.additionalProperties !== false) rule = freeObject(anyValue);
        else
          rule = fields(
            Object.fromEntries(Object.entries(props).map(([name, p]) => [name, sub(p as JsonSchema)])),
            new Set(required),
          );
        break;
      }
      case 'array':
        rule = array(s.items === undefined ? anyValue : sub(s.items), ...bounds(s.minItems, s.maxItems));
        break;
      case 'string':
        rule = quoted(...bounds(s.minLength, s.maxLength));
        break;
      case 'integer': {
        if (s.minimum === undefined && s.maximum === undefined) rule = integer;
        else {
          const lo = s.minimum,
            hi = s.maximum;
          if (
            typeof lo !== 'number' ||
            typeof hi !== 'number' ||
            !Number.isSafeInteger(lo) ||
            !Number.isSafeInteger(hi) ||
            hi < lo ||
            hi - lo > 1023
          )
            invalid('bounded integer range');
          rule = literals(Array.from({ length: hi - lo + 1 }, (_, i) => String(lo + i)));
        }
        break;
      }
      case 'number':
        if (s.minimum !== undefined || s.maximum !== undefined) invalid('number bounds');
        rule = numeric;
        break;
      case 'boolean':
        rule = bool;
        break;
      case 'null':
        rule = nil;
        break;
      case undefined:
        rule = anyValue;
        break;
      default:
        invalid('type ' + String(type));
    }
    return rule;
  }
  return visit(root);
}
function consume(s: State, bytes: Uint8Array): State | undefined {
  for (const b of bytes) {
    const next = s.next(b);
    if (!next) return;
    s = next;
  }
  return s;
}
export class IncompleteJsonError extends Error {}

export class JsonConstraint {
  private state: State;
  private first: (State | false | undefined)[] = [];
  constructor(format: OutputFormat) {
    this.state = (format === 'json' ? choice(freeObject(anyValue), array(anyValue)) : compile(format))(
      end,
    );
  }
  get complete() {
    return !!this.state.final;
  }
  get finished() {
    return this.state === end;
  }
  private transition(byte: number) {
    return (this.first[byte] ??= this.state.next(byte) ?? false);
  }
  canStart(byte: number) {
    return !!this.transition(byte);
  }
  private preview(bytes: Uint8Array) {
    if (!bytes.length) return;
    const next = this.transition(bytes[0]);
    return next && (bytes.length === 1 ? next : consume(next, bytes.subarray(1)));
  }
  accepts(bytes: Uint8Array) {
    return !!this.preview(bytes);
  }
  advance(bytes: Uint8Array) {
    if (!bytes.length) return;
    const next = this.preview(bytes);
    if (!next) throw Error('Token violates JSON constraint');
    if (next === this.state) return;
    this.state = next;
    this.first.length = 0;
  }
}
