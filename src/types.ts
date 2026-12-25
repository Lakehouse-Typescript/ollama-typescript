export interface Options {
  temperature?: number;
  seed?: number;
  num_predict?: number;
  num_ctx?: number;
  top_k?: number;
  top_p?: number;
  min_p?: number;
  repeat_penalty?: number;
  repeat_last_n?: number;
  frequency_penalty?: number;
  presence_penalty?: number;
  stop?: string[];
}
export interface Message {
  role: 'system' | 'user' | 'assistant' | 'tool';
  tool_calls?: ToolCall[];
  tool_name?: string;
  tool_call_id?: string;
  content: string;
}
export interface ModelRequest {
  model: string;
  signal?: AbortSignal;
}
export interface InferenceRequest extends ModelRequest {
  options?: Options;
  keep_alive?: string | number;
}
export interface GenerationControls {
  format?: OutputFormat;
  logprobs?: boolean;
  top_logprobs?: number;
}
export interface GenerateRequest extends InferenceRequest, GenerationControls {
  prompt?: string;
  system?: string;
  raw?: boolean;
  stream?: boolean;
}
export interface ChatRequest extends InferenceRequest, GenerationControls {
  tools?: Tool[];
  tool_choice?: ToolChoice;
  parallel_tool_calls?: boolean;
  messages: Message[];
  stream?: boolean;
}
export interface EmbedRequest extends InferenceRequest {
  input: string | string[];
  truncate?: boolean;
  dimensions?: number;
}
export interface Metrics {
  total_duration: number;
  load_duration: number;
  prompt_eval_count: number;
  prompt_eval_duration: number;
  eval_count: number;
  eval_duration: number;
}
export interface BaseResponse extends Partial<Metrics> {
  logprobs?: Logprob[];
  model: string;
  created_at: string;
  done: boolean;
  done_reason?: 'length' | 'stop' | 'load' | 'unload';
}
export interface GenerateResponse extends BaseResponse {
  response: string;
}
export interface ChatResponse extends BaseResponse {
  message: Message;
}
export interface EmbedResponse {
  model: string;
  embeddings: number[][];
  total_duration: number;
  load_duration: number;
  prompt_eval_count: number;
}
export interface Details {
  parent_model: string;
  format: string;
  family: string;
  families: string[];
  parameter_size: string;
  quantization_level: string;
}
export interface ModelInfo {
  name: string;
  model: string;
  modified_at: string;
  size: number;
  digest: string;
  details: Details;
}
export interface RunningModel extends ModelInfo {
  expires_at: string;
  size_vram: number;
  context_length: number;
}
export interface ShowResponse {
  details: Details;
  capabilities: string[];
  model_info: Record<string, unknown>;
  parameters: string;
  system: string;
  template: string;
  license: string;
  modelfile: string;
  modified_at: string;
}
export interface CreateRequest extends ModelRequest {
  from?: string;
  files?: Record<string, string>;
  system?: string;
  parameters?: Options;
  stream?: boolean;
}
export interface Progress {
  status: string;
  digest?: string;
  total?: number;
  completed?: number;
}

export interface JsonSchema {
  type?: string | string[];
  properties?: Record<string, JsonSchema>;
  required?: string[];
  additionalProperties?: boolean;
  items?: JsonSchema;
  enum?: unknown[];
  const?: unknown;
  anyOf?: JsonSchema[];
  minItems?: number;
  maxItems?: number;
  minLength?: number;
  maxLength?: number;
  minimum?: number;
  maximum?: number;
  $ref?: string;
  $defs?: Record<string, JsonSchema>;
  [key: string]: unknown;
}
export type OutputFormat = 'json' | JsonSchema;
export interface TokenLogprob {
  token: string;
  logprob: number;
  bytes: number[];
}
export interface Logprob extends TokenLogprob {
  top_logprobs?: TokenLogprob[];
}
export interface Tool {
  type: 'function';
  function: { name: string; description?: string; parameters?: JsonSchema };
}
export interface ToolCall {
  function: { name: string; arguments: Record<string, unknown>; index?: number };
}
export type ToolChoice = 'auto' | 'none' | 'required' | { type: 'function'; function: { name: string } };
