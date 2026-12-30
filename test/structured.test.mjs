import { test } from 'node:test';
import assert from 'node:assert/strict';
import { writeFile } from 'node:fs/promises';
import { join } from 'node:path';
import { execFile } from 'node:child_process';
import { promisify } from 'node:util';
import { JsonConstraint } from '../dist/engine/grammar.js';
import { parseMessages, parseToolOutput, planTools, toolMessages } from '../dist/tools.js';
import { setup } from './fixture.mjs';

const model = 'tiny',
  messages = [{ role: 'user', content: 'hi' }],
  options = { temperature: 0, num_predict: 90 };
const format = {
  type: 'object',
  properties: { label: { enum: ['a', 'b'] }, count: { type: 'integer', minimum: 2, maximum: 4 } },
  required: ['count', 'label'],
  additionalProperties: false,
};
const tools = [
  {
    type: 'function',
    function: {
      name: 'weather',
      parameters: { type: 'object', properties: { city: { const: 'Paris' } }, required: ['city'] },
    },
  },
];
function matches(schema, text) {
  const grammar = new JsonConstraint(schema);
  const bytes = Buffer.from(text);
  if (!grammar.accepts(bytes)) return false;
  grammar.advance(bytes);
  return grammar.complete;
}
test('JSON byte grammar handles UTF-8, escapes, values and token boundaries', () => {
  const text = JSON.stringify({ answer: 'café 🦊\n"\\', list: [true, false, null, 1.5, -24, 1e-7] });
  const bytes = Buffer.from(text);
  for (let split = 1; split < bytes.length; split++) {
    const c = new JsonConstraint('json');
    const first = bytes.subarray(0, split),
      second = bytes.subarray(split);
    assert.ok(c.accepts(first));
    c.advance(first);
    assert.ok(!c.complete);
    assert.ok(c.accepts(second));
    c.advance(second);
    assert.ok(c.finished);
  }
  for (const invalid of [
    '[01]',
    '[1.]',
    '[1e]',
    '[-]',
    '[true,]',
    '{"k":}',
    '{"x":2,}',
    '{"a":"\\q"}',
    '[2]junk',
    '[{}',
    '["x\n"]',
  ])
    assert.equal(matches('json', invalid), false, invalid);
  assert.equal(new JsonConstraint('json').accepts(Buffer.from([91, 34, 0xc0, 0x80, 34, 93])), false);
});
test('nested schema enforces fields, cardinality, enum, nullable types and references', () => {
  const schema = {
    type: 'object',
    $defs: { row: format },
    properties: {
      rows: { type: 'array', items: { $ref: '#/$defs/row' }, minItems: 1, maxItems: 2 },
      info: { type: ['string', 'null'], maxLength: 2 },
    },
    required: ['rows'],
  };
  const row = { label: 'a', count: 3 };
  for (const obj of [
    { rows: [row] },
    { rows: [row, row], info: null },
    { info: '🦊é', rows: [{ count: 4, label: 'b' }] },
  ])
    assert.ok(matches(schema, JSON.stringify(obj)));
  for (const obj of [
    {},
    { rows: [] },
    { rows: [row, row, row] },
    { rows: [row], other: true },
    { rows: [row], info: 'abc' },
    { rows: [{ count: 1, label: 'b' }] },
    { rows: [{ label: 'a' }] },
    { rows: [{ label: 'z', count: 3 }] },
  ])
    assert.ok(!matches(schema, JSON.stringify(obj)));
  assert.ok(!matches(format, '{"count":2,"count":3,"label":"a"}'));
  assert.ok(matches({ anyOf: [{ const: 'ok' }, { type: 'boolean' }] }, 'false'));
});
test('unrecognized and contradictory schemas produce errors', () => {
  for (const f of [
    { type: 'wat' },
    { type: 'string', pattern: 'x' },
    { type: 'integer', minimum: 6, maximum: 3 },
    { enum: [] },
    { type: 'boolean', const: 'no' },
    { type: 'array', minItems: 3, maxItems: 2 },
    { $ref: '#/missing' },
    { properties: {}, required: ['x'] },
    { anyOf: [] },
  ])
    assert.throws(() => new JsonConstraint(f), /schema/);
});
test('enum and const restrict the combined type list, including nullable fields', () => {
  const schema = { type: ['string', 'null'], enum: ['Paris', 'Rome', 12], minLength: 5 };
  assert.ok(matches(schema, '"Paris"'));
  for (const other of ['null', '"Rome"', '12', '"Berlin"']) assert.ok(!matches(schema, other));
  assert.ok(matches({ type: ['integer', 'null'], const: null }, 'null'));
  assert.ok(matches({ type: ['boolean', 'array'], enum: [[true]] }, '[true]'));
  assert.throws(() => new JsonConstraint({ ...schema, enum: [false, 'Rome'] }), /empty enum/);
  assert.throws(() => new JsonConstraint({ ...schema, type: ['string', 'bad'] }), /type bad/);
});
test('const and enum compare JSON objects by value and arrays in order', () => {
  const value = { city: 'Hanoi', data: [{ a: true, b: 2 }, null] };
  const copy = { data: [{ b: 2, a: true }, null], city: 'Hanoi' };
  const schema = { type: 'object', enum: [copy], const: value };
  assert.ok(matches(schema, JSON.stringify(value)));
  const nested = {
    properties: {
      city: { type: 'string' },
      data: { items: { anyOf: [{ const: copy.data[0] }, { type: 'null' }] } },
    },
  };
  assert.ok(matches({ ...nested, const: value }, JSON.stringify(value)));
  assert.ok(matches({ ...nested, enum: [copy] }, JSON.stringify(copy)));
  const wrong = { data: [{ a: false, b: 2 }] };
  assert.throws(() => new JsonConstraint({ ...nested, const: wrong }), /empty enum/);
  for (const other of [
    { ...copy, extra: false },
    { ...copy, data: copy.data.toReversed() },
    { ...copy, data: [{ b: 2, a: false }, null] },
  ])
    assert.throws(() => new JsonConstraint({ ...schema, enum: [other] }), /empty enum/);
});
test('finite choices narrow local references and anyOf without dropping branch constraints', () => {
  const schema = {
    $defs: { name: { type: ['string', 'null'], minLength: 2 } },
    $ref: '#/$defs/name',
    enum: ['ok', 'x', 3],
  };
  assert.ok(matches(schema, '"ok"'));
  for (const other of ['"x"', 'null', '3']) assert.ok(!matches(schema, other));
  const choice = { anyOf: [{ type: 'boolean' }, { type: 'null' }], enum: [false, 'ok'] };
  assert.ok(matches(choice, 'false'));
  for (const other of ['true', 'null', '"ok"']) assert.ok(!matches(choice, other));
  assert.throws(() => new JsonConstraint({ ...choice, enum: [42] }), /empty enum/);
  assert.throws(() => new JsonConstraint({ ...schema, enum: 'ok' }), /enum/);
  assert.throws(() => new JsonConstraint({ ...schema, minimum: 0 }), /siblings/);
});
test('prefix choices can end or continue inside a token without leaking into other branches', () => {
  const item = { type: 'integer', minimum: -10, maximum: 101, enum: [-10, -1, 1, 1, 10, 101] };
  const schema = { type: 'array', items: item };
  const bytes = Buffer.from('[-1,-10,1,10,101]');
  for (let split = 1; split < bytes.length; split++) {
    const g = new JsonConstraint(schema);
    const prefix = bytes.subarray(0, split);
    const tail = bytes.subarray(split);
    assert.ok(g.accepts(prefix));
    g.advance(prefix);
    assert.ok(g.accepts(tail));
    assert.ok(!g.accepts(Buffer.concat([tail, Buffer.from('0')])));
    g.advance(tail);
    assert.ok(g.finished);
  }
  for (const value of ['[-101]', '[100]', '[11]', '[1,0]', '[1,]']) assert.ok(!matches(schema, value));
  const g = new JsonConstraint(item);
  g.advance(Buffer.from('1'));
  assert.ok(g.complete && !g.finished && g.canStart(48));
  g.advance(Buffer.from('01'));
  assert.ok(g.finished);
});
test('shared key prefixes keep independent values, required fields and duplicate checks', () => {
  const names = ['a', 'aa', 'a"b', 'a\\b', 'a🦊', '__proto__', '', 'constructor'];
  const properties = Object.fromEntries(names.map((name, i) => [name, { const: i }]));
  const schema = { type: 'object', properties, required: ['a', 'aa'] };
  const text = JSON.stringify(Object.fromEntries(names.map((key, i) => [key, i]).reverse()));
  const g = new JsonConstraint(schema);
  for (const b of Buffer.from(text)) {
    assert.ok(g.canStart(b));
    g.advance(Uint8Array.of(b));
  }
  assert.ok(g.finished);
  assert.ok(matches(schema, '{"aa": 1, "a":0}'));
  for (const wrong of ['{"a":0}', '{"a":0,"aa":0}', '{"a":0,"aa":1,"a":0}', '{"aaa":0}'])
    assert.ok(!matches(schema, wrong));
  const partial = new JsonConstraint(schema);
  partial.advance(Buffer.from('{"a":0,"a'));
  assert.ok(!partial.accepts(Buffer.from('"')));
  assert.ok(partial.accepts(Buffer.from('a":1}')));
});
test('nullable choices work through native JSON, OpenAI streaming and tool arguments', async (t) => {
  const { client, post } = await setup(t, {}, 1024);
  const schema = {
    type: 'object',
    properties: { city: { type: ['string', 'null'], enum: ['Paris'] } },
    required: ['city'],
  };
  const native = await client.generate({ model, prompt: 'hi', options, format: schema });
  assert.deepEqual(JSON.parse(native.response), { city: 'Paris' });
  const stream = await post('/v1/chat/completions', {
    model,
    messages,
    temperature: 0,
    stream: true,
    response_format: { type: 'json_schema', json_schema: { name: 'city', schema } },
  });
  assert.equal(stream.status, 200);
  const frames = (await stream.text()).trim().split('\n\n');
  assert.equal(frames.pop(), 'data: [DONE]');
  const text = frames.map((s) => JSON.parse(s.slice(6)).choices[0].delta.content ?? '').join('');
  assert.equal(text, native.response);
  const result = await client.chat({
    model,
    messages,
    options,
    tools: [{ type: 'function', function: { name: 'weather', parameters: schema } }],
    tool_choice: 'required',
    parallel_tool_calls: false,
  });
  assert.deepEqual(result.message.tool_calls[0].function.arguments, { city: 'Paris' });
});
test('native generate and chat enforce schemas before sampling and stream scores', async (t) => {
  const { client } = await setup(t);
  const raw = await client.generate({
    model,
    prompt: 'hi',
    format,
    options,
    logprobs: true,
    top_logprobs: 3,
  });
  assert.deepEqual(JSON.parse(raw.response), { label: 'a', count: 2 });
  assert.equal(raw.done_reason, 'stop');
  assert.equal(raw.logprobs.map((l) => l.token).join(''), raw.response);
  assert.equal(raw.logprobs[0].top_logprobs.length, 3);
  assert.equal(raw.logprobs[0].top_logprobs[0].token, 'a');
  assert.ok(raw.logprobs[0].logprob < raw.logprobs[0].top_logprobs[0].logprob);
  const chat = await Array.fromAsync(
    await client.chat({
      model,
      messages,
      format,
      options,
      stream: true,
      logprobs: true,
      top_logprobs: 3,
    }),
  );
  assert.deepEqual(
    chat.flatMap((c) => c.logprobs ?? []),
    raw.logprobs,
  );
  assert.equal(chat.map((c) => c.message.content).join(''), raw.response);
  assert.equal(chat.at(-1).done, true);
  await assert.rejects(client.generate({ model, prompt: 'hi', options, format: 'json' }), /incomplete/);
});
test('generic JSON generation closes a complete document before the token limit', async (t) => {
  const { client } = await setup(t, {}, 128, ']');
  const result = await client.generate({ model, prompt: 'hi', options, format: 'json' });
  assert.deepEqual(JSON.parse(result.response), []);
  assert.equal(result.eval_count, 2);
  assert.equal(result.done_reason, 'stop');
});
test('stochastic masking, exact UTF-8 byte records and incomplete results', async (t) => {
  const { client } = await setup(t);
  const req = {
    model,
    prompt: 'hi',
    format: { const: '🌊' },
    options: { temperature: 0.8, seed: 0, top_k: 0, num_predict: 10 },
    logprobs: true,
  };
  const reply = await client.generate(req);
  assert.equal(JSON.parse(reply.response), '🌊');
  assert.equal(Buffer.from(reply.logprobs.flatMap((l) => l.bytes)).toString(), reply.response);
  const short = { ...req, options: { num_predict: 2 } };
  await assert.rejects(client.generate(short), /incomplete/);
  await assert.rejects(Array.fromAsync(await client.generate({ ...short, stream: true })), /incomplete/);
  for (const invalid of [
    { logprobs: false, top_logprobs: 2 },
    { top_logprobs: -1 },
    { top_logprobs: 21 },
    { format: { pattern: 'oops' } },
  ])
    await assert.rejects(client.generate({ ...req, ...invalid }), (e) => e.status === 400);
});
test('raw token probabilities and top alternatives match softmax without sampling bias', async (t) => {
  const { client } = await setup(t);
  const { logprobs } = await client.generate({
    model,
    prompt: 'hi',
    options: { ...options, num_predict: 3, repeat_penalty: 2 },
    logprobs: true,
    top_logprobs: 2,
  });
  const logit = 4 / Math.sqrt(1 + 1e-5);
  const expected = logit - Math.log(Math.exp(logit) + 257);
  assert.equal(logprobs.length, 3);
  for (const row of logprobs) {
    assert.equal(row.token, 'a');
    assert.ok(Math.abs(row.logprob - expected) < 1e-5);
    assert.deepEqual(row.bytes, [97]);
  }
});
test('OpenAI-compatible JSON schema, text offsets and streamed chat scores', async (t) => {
  const { post } = await setup(t);
  const response_format = {
    type: 'json_schema',
    json_schema: { name: 'test', strict: true, schema: format },
  };
  const chat = await (
    await post('/v1/chat/completions', {
      model,
      messages,
      temperature: 0,
      response_format,
      logprobs: true,
      top_logprobs: 1,
    })
  ).json();
  const choice = chat.choices[0];
  assert.equal(JSON.parse(choice.message.content).count, 2);
  assert.equal(choice.logprobs.content[0].top_logprobs.length, 1);
  const text = await (
    await post('/v1/completions', { model, prompt: 'hey', temperature: 0, max_tokens: 3, logprobs: 2 })
  ).json();
  assert.deepEqual(text.choices[0].logprobs.text_offset, [0, 1, 2]);
  assert.deepEqual(text.choices[0].logprobs.tokens, ['a', 'a', 'a']);
  const sse = await (
    await post('/v1/chat/completions', {
      model,
      messages,
      temperature: 0,
      stream: true,
      max_tokens: 2,
      logprobs: true,
      top_logprobs: 2,
    })
  ).text();
  const data = sse.trim().split('\n\n');
  assert.equal(data.pop(), 'data: [DONE]');
  assert.equal(JSON.parse(data[0].slice(6)).choices[0].logprobs.content[0].token, 'a');
});
test('compatible chat maps developer instructions and preserves text part boundaries', async (t) => {
  const { post } = await setup(t);
  const path = '/v1/chat/completions';
  const prompt = [
    { role: 'developer', content: 'Reply briefly.' },
    { role: 'user', content: [{ type: 'text', text: 'first' }, { type: 'text', text: 'second' }] },
  ];
  const plain = [
    { role: 'system', content: 'Reply briefly.' },
    { role: 'user', content: 'first\nsecond' },
  ];
  assert.deepEqual(parseMessages(prompt, true), plain);
  const request = { model, temperature: 0, max_tokens: 3 };
  const result = await (await post(path, { ...request, messages: prompt })).json();
  const reference = await (await post(path, { ...request, messages: plain })).json();
  assert.equal(result.choices[0].message.content, 'aaa');
  assert.deepEqual(result.usage, reference.usage);
  assert.equal((await post('/api/chat', { model, messages: prompt })).status, 400);
  for (const part of [{ type: 'image_url', image_url: {} }, { type: 'text', text: 42 }]) {
    const messages = [{ role: 'user', content: [part] }];
    assert.equal((await post(path, { model, messages })).status, 400);
  }
});

test('text completions retain the sampled token outside the highest scoring alternatives', async (t) => {
  const { post } = await setup(t);
  const request = {
    model,
    prompt: 'hi',
    temperature: 0,
    logprobs: 1,
    response_format: { type: 'json_schema', json_schema: { schema: { const: 'z' } } },
  };
  const path = '/v1/completions';
  const { logprobs } = (await (await post(path, request)).json()).choices[0];
  assert.deepEqual(logprobs.tokens, ['"', 'z', '"']);
  for (const [i, token] of logprobs.tokens.entries()) {
    assert.equal(logprobs.top_logprobs[i][token], logprobs.token_logprobs[i]);
    assert.ok(logprobs.top_logprobs[i].a > logprobs.token_logprobs[i]);
  }
  const response = await post(path, { ...request, stream: true });
  const frames = (await response.text()).trim().split('\n\n').slice(0, -1);
  const scores = frames.flatMap((frame) => JSON.parse(frame.slice(6)).choices[0].logprobs?.top_logprobs ?? []);
  assert.deepEqual(scores, logprobs.top_logprobs);
});

test('completion offsets agree across buffered and streamed tokens splitting UTF-8', async (t) => {
  const { post } = await setup(t);
  const value = 'àộ🌊x';
  const body = {
    model,
    prompt: 'hi',
    logprobs: 0,
    response_format: { type: 'json_schema', json_schema: { schema: { const: value } } },
  };
  // One token per byte in the fixture. Include both JSON quotes.
  const expected = [0, 1, 1, 2, 2, 2, 3, 3, 3, 3, 4, 5];
  const result = await (await post('/v1/completions', body)).json();
  assert.equal(result.choices[0].text, JSON.stringify(value));
  assert.deepEqual(result.choices[0].logprobs.text_offset, expected);
  const response = await post('/v1/completions', { ...body, stream: true });
  const frames = (await response.text()).trim().split('\n\n');
  assert.equal(frames.pop(), 'data: [DONE]');
  const parts = frames.map((frame) => JSON.parse(frame.slice(6)).choices[0]);
  assert.deepEqual(parts.flatMap((part) => part.logprobs?.text_offset ?? []), expected);
});
test('CLI accepts a schema file and writes one JSON document', async (t) => {
  const { server, dir } = await setup(t);
  const path = join(dir, 'schema.json');
  await writeFile(path, JSON.stringify(format));
  const { stdout } = await promisify(execFile)(process.execPath, [
    'dist/cli.js',
    '--host',
    server.url,
    'run',
    model,
    'hi',
    '--format',
    path,
    '--temperature',
    '0',
  ]);
  assert.deepEqual(JSON.parse(stdout), { label: 'a', count: 2 });
});
test('native required calls expose typed arguments and accept follow-up results', async (t) => {
  const { client } = await setup(t, {}, 1024);
  const req = { model, messages, tools, tool_choice: 'required', parallel_tool_calls: false, options };
  const { message } = await client.chat(req);
  assert.deepEqual(message, {
    role: 'assistant',
    content: '',
    tool_calls: [{ function: { name: 'weather', index: 0, arguments: { city: 'Paris' } } }],
  });
  const chunks = await Array.fromAsync(await client.chat({ ...req, stream: true }));
  assert.deepEqual(chunks[0].message, message);
  assert.equal(chunks.length, 2);
  const result = await client.chat({
    model,
    messages: [...messages, message, { role: 'tool', tool_name: 'weather', content: '18 degrees' }],
    options: { temperature: 0, num_predict: 1 },
  });
  assert.equal(result.message.content, 'a');
});
test('OpenAI tool choices, call IDs, history and streaming', async (t) => {
  const { post } = await setup(t, {}, 1024);
  const req = {
    model,
    messages,
    temperature: 0,
    tools,
    tool_choice: { type: 'function', function: { name: 'weather' } },
    parallel_tool_calls: false,
  };
  const path = '/v1/chat/completions';
  const c = (await (await post(path, req)).json()).choices[0];
  assert.equal(c.finish_reason, 'tool_calls');
  const call = c.message.tool_calls[0];
  assert.match(call.id, /^call_/);
  assert.deepEqual(JSON.parse(call.function.arguments), { city: 'Paris' });
  const follow = {
    model,
    messages: [...messages, c.message, { role: 'tool', tool_call_id: call.id, content: 'sunny' }],
    max_tokens: 2,
    temperature: 0,
  };
  assert.equal((await (await post(path, follow)).json()).choices[0].message.content, 'aa');
  const stream = await (await post(path, { ...req, stream: true })).text();
  const frames = stream
    .trim()
    .split('\n\n')
    .slice(0, -1)
    .map((s) => JSON.parse(s.slice(6)).choices[0]);
  assert.equal(frames[0].delta.tool_calls[0].index, 0);
  assert.equal(frames.at(-1).finish_reason, 'tool_calls');
  assert.equal(
    (await post(path, { ...req, tool_choice: { type: 'function', function: { name: 'other' } } }))
      .status,
    400,
  );
});
test('automatic calls allow direct answers, parallel calls and only matching argument schemas', () => {
  const plan = planTools([
    ...tools,
    {
      type: 'function',
      function: { name: 'time', parameters: { type: 'object', additionalProperties: false } },
    },
  ]);
  const pair = [
    { name: 'weather', arguments: { city: 'Paris' } },
    { name: 'time', arguments: {} },
  ];
  assert.ok(matches(plan.schema, JSON.stringify(pair)));
  assert.ok(!matches(plan.schema, JSON.stringify({ name: 'time', arguments: { city: 'Paris' } })));
  assert.ok(matches(plan.schema, '{"answer":"hello"}'));
  assert.deepEqual(parseToolOutput('{"answer":"hello"}'), { text: 'hello' });
  const { calls } = parseToolOutput(JSON.stringify(pair));
  assert.equal(calls[1].function.index, 1);
  const turns = toolMessages(
    parseMessages([
      { role: 'assistant', content: '', tool_calls: calls },
      { role: 'tool', tool_name: 'weather', content: 'sunny' },
      { role: 'tool', tool_name: 'time', content: 'noon' },
    ]),
    '',
  );
  assert.match(turns[0].content, /weather/);
  assert.match(turns[2].content, /noon/);
  assert.throws(() => planTools([...tools, ...tools]), /unique/);
  assert.throws(() => parseMessages([{ role: 'tool', tool_name: 'time', content: 'noon' }]), /matching/);
  assert.equal(planTools(tools, 'none'), undefined);
});

test('tool history requires a result for each call and handles separate local definitions', () => {
  const call = { type: 'function', id: 'one', function: { name: 'weather', arguments: '{}' } };
  const history = [{ role: 'assistant', content: null, tool_calls: [call] }];
  assert.throws(() => parseMessages(history), /Missing tool result/);
  assert.throws(
    () => parseMessages([...history, { role: 'tool', tool_call_id: 'wrong', content: 'sunny' }]),
    /matching/,
  );
  const definitions = ['one', 'two'].map((name) => ({
    type: 'function',
    function: {
      name,
      parameters: {
        type: 'object',
        $defs: { key: { const: name } },
        properties: { x: { $ref: '#/$defs/key' } },
        required: ['x'],
      },
    },
  }));
  const plan = planTools(definitions, 'required', false);
  assert.ok(matches(plan.schema, '{"arguments":{"x":"two"},"name":"two"}'));
  assert.ok(!matches(plan.schema, '{"arguments":{"x":"one"},"name":"two"}'));
});

test('CLI writes a structured reply only once it is complete', async (t) => {
  const { dir, server } = await setup(t);
  const path = join(dir, 'schema.json');
  await writeFile(path, JSON.stringify(format));
  await assert.rejects(
    promisify(execFile)(process.execPath, [
      'dist/cli.js',
      '--host',
      server.url,
      'run',
      model,
      'hi',
      '--format',
      path,
      '--num-predict',
      '2',
    ]),
    (e) => e.stdout === '' && e.stderr.includes('incomplete'),
  );
});

test('literal and escaped non-BMP characters count as a single scalar', () => {
  const face = String.raw`"\ud83d\ude03"`;
  const one = { type: 'string', minLength: 1, maxLength: 1 };
  assert.ok(matches(one, face));
  assert.ok(matches(one, '"😃"'));
  assert.ok(!matches({ type: 'string', minLength: 2 }, face));
  assert.ok(!matches(one, String.raw`"\ud83d"`));
});
