import type { JsonSchema, Message, Tool, ToolCall } from './types.js';

function record(value: unknown): Record<string, unknown> {
  if (!value || typeof value !== 'object' || Array.isArray(value)) throw Error('Expected a tool object');
  return value as Record<string, unknown>;
}
function nameOf(value: unknown): string {
  if (typeof value !== 'string' || !/^[-a-zA-Z0-9_]{1,64}$/.test(value))
    throw Error('Invalid tool name');
  return value;
}
function textContent(content: unknown, compatible: boolean): string {
  if (typeof content === 'string') { return content; }
  if (!compatible || !Array.isArray(content)) { throw Error('Expected text content'); }
  return content
    .map((part) => {
      const item = record(part);
      if (item.type !== 'text' || typeof item.text !== 'string') {
        throw Error('Expected text content parts');
      }
      return item.text;
    })
    .join('\n');
}

export function parseMessages(input: unknown, compatible = false): Message[] {
  if (!Array.isArray(input)) throw Error('Expected messages array');
  const pending: { name: string; id?: string }[] = [];
  const messages = input.map((raw) => {
    const m = record(raw);
    if (m.images) throw Error('Only text messages are supported');
    const role = compatible && m.role === 'developer' ? 'system' : m.role;
    if (role !== 'user' && role !== 'system' && role !== 'assistant' && role !== 'tool')
      throw Error('Invalid message role');
    const content = textContent(
      m.content ?? (role === 'assistant' && m.tool_calls ? '' : undefined),
      compatible,
    );
    const msg: Message = { role, content };
    if (role === 'tool') {
      const i = pending.findIndex((t) =>
        m.tool_call_id !== undefined
          ? t.id === m.tool_call_id
          : m.tool_name === undefined || m.tool_name === t.name,
      );
      if (i < 0) throw Error('Tool result requires a matching assistant call');
      msg.tool_name = pending.splice(i, 1)[0].name;
    } else if (pending.length) throw Error('Missing tool result');
    if (m.tool_calls !== undefined) {
      if (role !== 'assistant' || !Array.isArray(m.tool_calls))
        throw Error('Expected assistant tool calls');
      msg.tool_calls = m.tool_calls.map((call) => {
        const c = record(call),
          fn = record(c.function),
          name = nameOf(fn.name);
        if (
          c.id !== undefined &&
          (typeof c.id !== 'string' || !c.id || pending.some((p) => p.id === c.id))
        )
          throw Error('Invalid tool call id');
        const args = record(typeof fn.arguments === 'string' ? JSON.parse(fn.arguments) : fn.arguments);
        pending.push({ name, id: c.id });
        return { function: { name, arguments: args } };
      });
    }
    return msg;
  });
  if (pending.length) throw Error('Missing tool result');
  return messages;
}

export interface ToolPlan {
  tools: Tool[];
  auto: boolean;
  parallel: boolean;
  schema: JsonSchema;
}
export function planTools(
  input: unknown,
  choice: unknown = 'auto',
  parallel = true,
): ToolPlan | undefined {
  if (!Array.isArray(input) || input.length > 32) throw Error('Expected up to 32 tools');
  const seen = new Set<string>();
  let tools: Tool[] = input.map((raw) => {
    const tool = record(raw),
      fn = record(tool.function),
      name = nameOf(fn.name);
    if (tool.type !== 'function' || seen.has(name)) throw Error('Expected unique function tools');
    seen.add(name);
    if (fn.description !== undefined && typeof fn.description !== 'string')
      throw Error('Expected tool description');
    const parameters =
      fn.parameters === undefined
        ? { type: 'object', additionalProperties: false }
        : record(fn.parameters);
    if (parameters.type !== undefined && parameters.type !== 'object')
      throw Error('Tool parameters must describe an object');
    return {
      type: 'function',
      function: {
        name,
        description: fn.description,
        parameters: { ...parameters, type: 'object' } as JsonSchema,
      },
    };
  });
  if (choice === 'none' || (!tools.length && choice === 'auto')) return;
  if (choice !== 'auto' && choice !== 'required') {
    const selected = record(choice);
    if (selected.type !== 'function') throw Error('Expected a function tool choice');
    const name = nameOf(record(selected.function).name);
    tools = tools.filter((t) => t.function.name === name);
  }
  if (!tools.length) throw Error('No matching tool for tool_choice');
  const variants: JsonSchema[] = tools.map((t) => ({
    type: 'object',
    properties: { name: { const: t.function.name }, arguments: t.function.parameters! },
    required: ['name', 'arguments'],
    additionalProperties: false,
  }));
  const auto = choice === 'auto';
  const options: JsonSchema[] = [{ anyOf: variants }];
  if (parallel) options.push({ type: 'array', items: { anyOf: variants }, minItems: 1, maxItems: 8 });
  if (auto)
    options.push({
      type: 'object',
      properties: { answer: { type: 'string' } },
      required: ['answer'],
      additionalProperties: false,
    });
  return { tools, auto, parallel, schema: { anyOf: options } };
}

export function toolMessages(messages: Message[], system: string, plan?: ToolPlan): Message[] {
  const turns = messages.map((m): Message => {
    if (m.role === 'tool')
      return {
        role: 'user',
        content:
          '<tool_response>\n' +
          JSON.stringify({ name: m.tool_name, result: m.content }) +
          '\n</tool_response>',
      };
    if (!m.tool_calls?.length) return m;
    const calls = m.tool_calls.map(
      (c) =>
        '<tool_call>\n' +
        JSON.stringify({ name: c.function.name, arguments: c.function.arguments }) +
        '\n</tool_call>',
    );
    return { role: 'assistant', content: [m.content, ...calls].filter(Boolean).join('\n') };
  });
  if (!plan) return turns;
  const prior = turns[0]?.role === 'system' ? turns.shift()!.content : system;
  const instructions = [
    prior,
    'Available functions:',
    ...plan.tools.map((t) => JSON.stringify(t.function)),
    'Reply with a JSON object containing "name" and "arguments" to call a function.',
    plan.parallel ? 'For multiple calls return an array of call objects.' : '',
    plan.auto ? 'For a direct reply use {"answer":"your answer"}.' : '',
  ];
  return [{ role: 'system', content: instructions.filter(Boolean).join('\n') }, ...turns];
}

export function parseToolOutput(text: string): { text: string; calls?: ToolCall[] } {
  const value = JSON.parse(text);
  if (typeof value?.answer === 'string') return { text: value.answer };
  const calls = (Array.isArray(value) ? value : [value]).map((call, index) => ({
    function: { name: nameOf(call.name), arguments: record(call.arguments), index },
  }));
  return { text: '', calls };
}
