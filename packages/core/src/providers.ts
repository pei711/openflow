import type { ChatMessage, ToolCall } from "./protocol.js";

export interface ToolSchema {
  name: string;
  description: string;
  parameters: Record<string, unknown>;
}

export interface LlmResponse {
  content: string;
  toolCalls: ToolCall[];
  inputTokens: number;
  outputTokens: number;
  reasoningContent?: string;
}

export interface LlmProvider {
  readonly name: string;
  readonly model: string;
  chat(messages: ChatMessage[], tools: ToolSchema[]): Promise<LlmResponse>;
}

/** OpenAI-compatible chat completions provider (works with OpenAI, DeepSeek, etc.). */
export class OpenAICompatibleProvider implements LlmProvider {
  readonly name = "openai-compatible";
  readonly model: string;
  private readonly baseUrl: string;
  private readonly apiKey: string;

  constructor(opts: { baseUrl?: string; apiKey: string; model: string }) {
    this.baseUrl = (opts.baseUrl ?? "https://api.openai.com/v1").replace(/\/+$/, "");
    this.apiKey = opts.apiKey;
    this.model = opts.model;
  }

  async chat(messages: ChatMessage[], tools: ToolSchema[]): Promise<LlmResponse> {
    const body: Record<string, unknown> = {
      model: this.model,
      messages: messages.map((m) => {
        if (m.role === "assistant" && m.tool_calls?.length) {
          return {
            role: "assistant",
            content: m.content ?? null,
            tool_calls: m.tool_calls.map((tc) => ({
              id: tc.id,
              type: "function",
              function: {
                name: tc.name,
                arguments: JSON.stringify(tc.arguments),
              },
            })),
          };
        }
        return {
          role: m.role,
          content: m.content ?? "",
          ...(m.tool_call_id ? { tool_call_id: m.tool_call_id } : {}),
          ...(m.name ? { name: m.name } : {}),
        };
      }),
    };

    if (tools.length > 0) {
      body.tools = tools.map((t) => ({
        type: "function",
        function: {
          name: t.name,
          description: t.description,
          parameters: t.parameters,
        },
      }));
    }

    const res = await fetch(`${this.baseUrl}/chat/completions`, {
      method: "POST",
      headers: {
        "content-type": "application/json",
        authorization: `Bearer ${this.apiKey}`,
      },
      body: JSON.stringify(body),
    });
    if (!res.ok) {
      throw new Error(`OpenAI-compatible API error ${res.status}: ${await res.text()}`);
    }
    const json = (await res.json()) as {
      choices?: Array<{
        message?: {
          content?: string | null;
          reasoning_content?: string;
          tool_calls?: Array<{
            id: string;
            function: { name: string; arguments: string };
          }>;
        };
      }>;
      usage?: { prompt_tokens?: number; completion_tokens?: number };
    };
    const msg = json.choices?.[0]?.message;
    const toolCalls: ToolCall[] = (msg?.tool_calls ?? []).map((tc) => {
      let args: Record<string, unknown> = {};
      try {
        args = JSON.parse(tc.function.arguments || "{}") as Record<string, unknown>;
      } catch {
        args = {};
      }
      return { id: tc.id, name: tc.function.name, arguments: args };
    });

    return {
      content: msg?.content ?? "",
      toolCalls,
      reasoningContent: msg?.reasoning_content,
      inputTokens: json.usage?.prompt_tokens ?? 0,
      outputTokens: json.usage?.completion_tokens ?? 0,
    };
  }
}

/** Anthropic Messages API provider using native fetch. */
export class AnthropicProvider implements LlmProvider {
  readonly name = "anthropic";
  readonly model: string;
  private readonly apiKey: string;
  private readonly baseUrl: string;

  constructor(opts: { apiKey: string; model?: string; baseUrl?: string }) {
    this.apiKey = opts.apiKey;
    this.model = opts.model ?? "claude-sonnet-4-20250514";
    this.baseUrl = (opts.baseUrl ?? "https://api.anthropic.com").replace(/\/+$/, "");
  }

  async chat(messages: ChatMessage[], tools: ToolSchema[]): Promise<LlmResponse> {
    const system = messages
      .filter((m) => m.role === "system")
      .map((m) => m.content ?? "")
      .join("\n\n");

    const convMessages = messages
      .filter((m) => m.role !== "system")
      .map((m) => {
        if (m.role === "tool") {
          return {
            role: "user",
            content: [
              {
                type: "tool_result",
                tool_use_id: m.tool_call_id ?? "",
                content: m.content ?? "",
              },
            ],
          };
        }
        if (m.role === "assistant" && m.tool_calls?.length) {
          return {
            role: "assistant",
            content: [
              ...(m.content ? [{ type: "text", text: m.content }] : []),
              ...m.tool_calls.map((tc) => ({
                type: "tool_use",
                id: tc.id,
                name: tc.name,
                input: tc.arguments,
              })),
            ],
          };
        }
        return { role: m.role, content: m.content ?? "" };
      });

    const body: Record<string, unknown> = {
      model: this.model,
      max_tokens: 4096,
      messages: convMessages,
      ...(system ? { system } : {}),
      ...(tools.length > 0
        ? {
            tools: tools.map((t) => ({
              name: t.name,
              description: t.description,
              input_schema: t.parameters,
            })),
          }
        : {}),
    };

    const res = await fetch(`${this.baseUrl}/v1/messages`, {
      method: "POST",
      headers: {
        "content-type": "application/json",
        "x-api-key": this.apiKey,
        "anthropic-version": "2023-06-01",
      },
      body: JSON.stringify(body),
    });
    if (!res.ok) {
      throw new Error(`Anthropic API error ${res.status}: ${await res.text()}`);
    }

    const json = (await res.json()) as {
      content?: Array<
        | { type: "text"; text: string }
        | { type: "tool_use"; id: string; name: string; input: Record<string, unknown> }
      >;
      usage?: { input_tokens?: number; output_tokens?: number };
    };

    let content = "";
    const toolCalls: ToolCall[] = [];
    for (const block of json.content ?? []) {
      if (block.type === "text") {
        content += block.text;
      } else if (block.type === "tool_use") {
        toolCalls.push({ id: block.id, name: block.name, arguments: block.input });
      }
    }

    return {
      content,
      toolCalls,
      inputTokens: json.usage?.input_tokens ?? 0,
      outputTokens: json.usage?.output_tokens ?? 0,
    };
  }
}

export type MockHandler = (messages: ChatMessage[], tools: ToolSchema[], callIndex: number) => LlmResponse | Promise<LlmResponse>;

/** Deterministic mock provider for offline demos and integration tests. */
export class MockProvider implements LlmProvider {
  readonly name = "mock";
  readonly model = "openflow-mock-v1";
  private callIndex = 0;
  private readonly handler: MockHandler;

  constructor(handler?: MockHandler) {
    this.handler =
      handler ??
      ((messages, _tools, idx) => {
        if (idx === 0) {
          return {
            content: "Inspecting workspace files first.",
            toolCalls: [
              { id: "mock-list-1", name: "list_files", arguments: { dir: "." } },
            ],
            inputTokens: 120,
            outputTokens: 24,
          };
        }
        const lastUser = [...messages].reverse().find((m) => m.role === "user")?.content ?? "";
        const lastTool = [...messages].reverse().find((m) => m.role === "tool")?.content ?? "";
        const preview = lastTool.slice(0, 260);
        return {
          content: `[Mock OpenFlow] Completed request: "${lastUser}".\nWorkspace snapshot:\n${preview}`,
          toolCalls: [],
          inputTokens: 180,
          outputTokens: 48,
        };
      });
  }

  async chat(messages: ChatMessage[], tools: ToolSchema[]): Promise<LlmResponse> {
    const idx = this.callIndex++;
    return this.handler(messages, tools, idx);
  }
}

/** Auto-select a real provider from environment variables, or fall back to MockProvider. */
export function createProviderFromEnv(forceMock = false): LlmProvider {
  if (forceMock) return new MockProvider();
  if (process.env.OPENAI_API_KEY) {
    return new OpenAICompatibleProvider({
      apiKey: process.env.OPENAI_API_KEY,
      baseUrl: process.env.OPENAI_BASE_URL ?? "https://api.openai.com/v1",
      model: process.env.OPENFLOW_MODEL ?? process.env.OPENAI_MODEL ?? "gpt-4o-mini",
    });
  }
  if (process.env.ANTHROPIC_API_KEY) {
    return new AnthropicProvider({
      apiKey: process.env.ANTHROPIC_API_KEY,
      model: process.env.OPENFLOW_MODEL ?? "claude-sonnet-4-20250514",
    });
  }
  return new MockProvider();
}
