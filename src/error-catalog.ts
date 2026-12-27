import { OllamaError } from './client.js';

export { OllamaError } from './client.js';

/** Match OllamaError and optionally narrow its HTTP status. */
export function isOllamaError<Code extends OllamaError['status']>(
  error: unknown, status: Code, ...others: Code[]
): error is OllamaError & { readonly status: Code };
export function isOllamaError(
  error: unknown, ...statuses: OllamaError['status'][]
): error is OllamaError;
export function isOllamaError(
  error: unknown, ...statuses: OllamaError['status'][]
): error is OllamaError {
  return error instanceof OllamaError &&
    (statuses.length === 0 || statuses.includes(error.status));
}
