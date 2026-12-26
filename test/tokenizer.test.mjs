import assert from 'node:assert/strict';
import { test } from 'node:test';
import { Tokenizer } from '../dist/index.js';

function tokenizer(merges, bos = false) {
  const tokens = [...'abcxyĠÃ©', ...merges.map((m) => m.replace(' ', '')), 'xyxy'];
  return new Tokenizer({
    'tokenizer.ggml.model': 'gpt2',
    'tokenizer.ggml.tokens': tokens,
    'tokenizer.ggml.merges': merges,
    'tokenizer.ggml.token_type': tokens.map((token) => (token === 'xyxy' ? 3 : 1)),
    'tokenizer.ggml.bos_token_id': tokens.length - 1,
    'tokenizer.ggml.add_bos_token': bos,
  });
}

// Apply the first matching rule to every non-overlapping occurrence in a round.
function reference(word, rules) {
  let pieces = Array.from(word);
  for (;;) {
    const pair = rules.find(([a, b]) => pieces.some((p, i) => p === a && pieces[i + 1] === b));
    if (!pair) return pieces;
    const [a, b] = pair;
    const next = [];
    for (let i = 0; i < pieces.length; i++) {
      if (pieces[i] === a && pieces[i + 1] === b) {
        next.push(a + b);
        i++;
      } else next.push(pieces[i]);
    }
    pieces = next;
  }
}

test('long BPE words preserve merge rounds, overlaps and both neighboring pairs', () => {
  // A new "aa a" outranks "a a" but must wait for the current round to finish.
  const merges = ['x y', 'aa a', 'a a', 'aa aa', 'b c', 'a bc', 'bc a', 'b a', 'c b', 'ba cb'];
  const t = tokenizer(merges);
  const rules = merges.map((m) => m.split(' '));
  for (const size of [62, 63, 64, 65, 126, 127, 128, 129, 511, 1024]) {
    for (const pattern of ['a', 'abcabacb', 'aaaabca', 'bcaaaaab']) {
      const word = 'xy' + pattern.repeat(Math.ceil(size / pattern.length)).slice(0, size);
      const expected = reference(word, rules).map((token) => t.ids.get(token));
      assert.deepEqual(t.encode(word), expected);
    }
  }
});

test('repeated BPE words respect leading spaces, UTF-8, special tokens and BOS', () => {
  const t = tokenizer(['a b', 'Ġ ab', 'Ã ©', 'x y'], true);
  const words = 'ab ab é'.repeat(12);
  const ids = (s) => t.encode(s).map((id) => t.tokens[id]);
  const group = ['ab', 'Ġab', 'Ġ', 'Ã©'];
  const expected = Array.from({ length: 12 }, () => group).flat();
  assert.deepEqual(ids('xyxy' + words + 'xyxy' + words), [
    'xyxy', ...expected, 'xyxy', ...expected,
  ]);
  assert.deepEqual(t.encode('xyxy'.repeat(32), false), [
    t.bos,
    ...Array(64).fill(t.ids.get('xy')),
  ]);
  assert.deepEqual(ids(words), ['xyxy', ...expected]);
});

test('reusing a long multi-byte word preserves every token without spreading the result', () => {
  const t = tokenizer(['Ã ©']);
  const word = 'é'.repeat(140000);
  const ids = t.encode(word + 'xyxy' + word);
  assert.equal(ids.length, 2 * word.length + 1);
  assert.equal(ids[word.length], t.ids.get('xyxy'));
  const accent = t.ids.get('Ã©');
  assert.ok(ids.every((id, i) => i === word.length || id === accent));
});
