import assert from 'node:assert/strict';
import { test } from 'node:test';
import { OllamaError, isOllamaError } from 'ollama-typescript/errors';
import { isOllamaError as fromRoot } from 'ollama-typescript';

test('OllamaError matches by class and status', () => {
  assert.equal(fromRoot, isOllamaError);
  const error = new OllamaError('Missing model', 404);
  assert.equal(isOllamaError(error, -1), false);
  assert.equal(isOllamaError(error, -1, 404), true);
  assert.ok(isOllamaError(error, 404));
  assert.ok(isOllamaError(error));
  assert.equal(isOllamaError({ status: 404 }), false);
  assert.equal(isOllamaError(null), false);
});
