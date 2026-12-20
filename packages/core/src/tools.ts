import { createHash } from "node:crypto";
import { mkdir, readdir, readFile, writeFile } from "node:fs/promises";
import path from "node:path";
import type { RustEngineClient } from "./engine-client.js";
import type { ToolCall } from "./protocol.js";
import type { ToolSchema } from "./providers.js";

export type ToolEffect = "read" | "write";

export interface ToolContext {
  workspace: string;
  sessionKey: string;
  turnId: string;
  stepIndex: number;
  engine: RustEngineClient;
}

export interface ToolResult {
  ok: boolean;
  output: string;
  trackedFiles?: string[];
  error?: string;
}

export interface ToolDefinition {
  name: string;
  description: string;
  effect: ToolEffect;
  parameters: Record<string, unknown>;
  requiresApproval?: boolean;
  execute(args: Record<string, unknown>, ctx: ToolContext): Promise<ToolResult>;
}

export type ApprovalCallback = (call: ToolCall, reason: string) => Promise<boolean>;

function resolveWorkspacePath(workspace: string, relOrAbs: string): { full: string; rel: string } {
  const root = path.resolve(workspace);
  const full = path.resolve(root, relOrAbs);
  const rel = path.relative(root, full).replace(/\\/g, "/");
  if (rel.startsWith("..") || path.isAbsolute(rel)) {
    throw new Error(`Path escapes workspace boundary: ${relOrAbs}`);
  }
  return { full, rel: rel || "." };
}

function makeIdempotencyKey(sessionKey: string, turnId: string, stepIndex: number, call: ToolCall): string {
  const raw = `${sessionKey}\0${turnId}\0${stepIndex}\0${call.id}\0${call.name}\0${JSON.stringify(call.arguments)}`;
  return createHash("sha256").update(raw).digest("hex").slice(0, 24);
}

/** Registry managing built-in and custom tools with strict effect classification. */
export class ToolRegistry {
  private readonly tools = new Map<string, ToolDefinition>();

  register(tool: ToolDefinition): void {
    this.tools.set(tool.name, tool);
  }

  get(name: string): ToolDefinition | undefined {
    return this.tools.get(name);
  }

  schemas(): ToolSchema[] {
    return [...this.tools.values()].map((t) => ({
      name: t.name,
      description: t.description,
      parameters: t.parameters,
    }));
  }
}

export function createBuiltinToolRegistry(): ToolRegistry {
  const reg = new ToolRegistry();

  reg.register({
    name: "read_file",
    description: "Read UTF-8 contents of a file inside the workspace.",
    effect: "read",
    parameters: {
      type: "object",
      properties: { path: { type: "string" } },
      required: ["path"],
    },
    async execute(args, ctx) {
      const { full, rel } = resolveWorkspacePath(ctx.workspace, String(args.path ?? ""));
      const content = await readFile(full, "utf8");
      return { ok: true, output: content, trackedFiles: [rel] };
    },
  });

  reg.register({
    name: "write_file",
    description: "Write UTF-8 contents to a file inside the workspace (creates parents).",
    effect: "write",
    parameters: {
      type: "object",
      properties: {
        path: { type: "string" },
        content: { type: "string" },
      },
      required: ["path", "content"],
    },
    async execute(args, ctx) {
      const { full, rel } = resolveWorkspacePath(ctx.workspace, String(args.path ?? ""));
      await mkdir(path.dirname(full), { recursive: true });
      await writeFile(full, String(args.content ?? ""), "utf8");
      return { ok: true, output: `Wrote ${rel}`, trackedFiles: [rel] };
    },
  });

  reg.register({
    name: "edit_file",
    description: "Replace an exact target snippet inside a workspace file.",
    effect: "write",
    parameters: {
      type: "object",
      properties: {
        path: { type: "string" },
        target: { type: "string" },
        replacement: { type: "string" },
      },
      required: ["path", "target", "replacement"],
    },
    async execute(args, ctx) {
      const { full, rel } = resolveWorkspacePath(ctx.workspace, String(args.path ?? ""));
      const target = String(args.target ?? "");
      const replacement = String(args.replacement ?? "");
      const content = await readFile(full, "utf8");
      const idx = content.indexOf(target);
      if (idx === -1) {
        return { ok: false, output: "", error: `Target snippet not found in ${rel}` };
      }
      // Literal slice avoids JS String.replace special expansion of $', $&, $$, $`, $1.
      const updated = content.slice(0, idx) + replacement + content.slice(idx + target.length);
      await writeFile(full, updated, "utf8");
      return { ok: true, output: `Edited ${rel}`, trackedFiles: [rel] };
    },
  });

  reg.register({
    name: "list_files",
    description: "List files and directories inside a workspace directory.",
    effect: "read",
    parameters: {
      type: "object",
      properties: { dir: { type: "string" } },
    },
    async execute(args, ctx) {
      const { full, rel } = resolveWorkspacePath(ctx.workspace, String(args.dir ?? "."));
      const entries = await readdir(full, { withFileTypes: true });
      const lines = entries
        .filter((e) => e.name !== ".git" && e.name !== ".openflow" && e.name !== "node_modules" && e.name !== "target")
        .sort((a, b) => a.name.localeCompare(b.name))
        .map((e) => (e.isDirectory() ? `${e.name}/` : e.name));
      return { ok: true, output: `Directory ${rel}:\n${lines.join("\n")}` };
    },
  });

  reg.register({
    name: "search_files",
    description: "Search for a substring across workspace text files using native Rust SIMD search.",
    effect: "read",
    parameters: {
      type: "object",
      properties: {
        query: { type: "string" },
        dir: { type: "string" },
      },
      required: ["query"],
    },
    async execute(args, ctx) {
      const query = String(args.query ?? "");
      if (!query) return { ok: false, output: "", error: "query must be non-empty" };
      const dir = String(args.dir ?? ".");
      const matches = await ctx.engine.searchFiles(query, dir, 50);
      return { ok: true, output: matches.length ? matches.join("\n") : "(no matches)" };
    },
  });

  reg.register({
    name: "shell_exec",
    description: "Execute a shell command through the Rust sandbox policy gate.",
    effect: "write",
    parameters: {
      type: "object",
      properties: {
        command: { type: "string" },
        timeout_secs: { type: "number" },
      },
      required: ["command"],
    },
    async execute(args, ctx) {
      const command = String(args.command ?? "");
      const timeoutSecs = typeof args.timeout_secs === "number" ? args.timeout_secs : undefined;
      const res = await ctx.engine.execSandboxed(command, timeoutSecs);
      if (res.blocked) {
        return { ok: false, output: "", error: `Sandbox blocked: ${res.stderr}` };
      }
      if (res.timed_out) {
        return { ok: false, output: res.stdout, error: res.stderr };
      }
      const combined = [res.stdout.trim(), res.stderr.trim()].filter(Boolean).join("\n");
      return {
        ok: res.exit_code === 0,
        output: combined || `(exit ${res.exit_code})`,
        ...(res.exit_code !== 0 ? { error: `exit_code=${res.exit_code}` } : {}),
      };
    },
  });

  reg.register({
    name: "git_status",
    description: "Show concise git status for the workspace.",
    effect: "read",
    parameters: { type: "object", properties: {} },
    async execute(_args, ctx) {
      const res = await ctx.engine.execSandboxed("git status -sb");
      return { ok: res.exit_code === 0, output: res.stdout || res.stderr };
    },
  });

  reg.register({
    name: "git_diff",
    description: "Show git diff stat for the workspace.",
    effect: "read",
    parameters: { type: "object", properties: {} },
    async execute(_args, ctx) {
      const res = await ctx.engine.execSandboxed("git diff --stat");
      return { ok: res.exit_code === 0, output: res.stdout || "(clean)" };
    },
  });

  return reg;
}

export interface ExecutedToolCall {
  call: ToolCall;
  result: ToolResult;
  cached: boolean;
}

export interface ToolExecutorOptions {
  /** Whether to persist idempotency checkpoints for side-effect-free read tools (default: false). */
  checkpointReads?: boolean;
}

/**
 * Dispatches read-only tool calls concurrently (`Promise.all`) while running
 * mutating tool calls strictly serially with approval gating, idempotency
 * caching via Rust `checkpoint.*` (WAL-backed, writes only by default), and
 * workspace boundary enforcement.
 */
export class ToolExecutor {
  private readonly checkpointReads: boolean;
  private readonly writeCache = new Map<string, ToolResult>();

  constructor(
    private readonly registry: ToolRegistry,
    private readonly approvalCallback?: ApprovalCallback,
    opts?: ToolExecutorOptions,
  ) {
    this.checkpointReads = opts?.checkpointReads ?? false;
  }

  async executeBatch(
    calls: ToolCall[],
    ctx: ToolContext,
    hooks?: {
      onBatch?: (mode: "parallel_read" | "serial_write", names: string[]) => void;
      onResult?: (name: string, cached: boolean, ok: boolean) => void;
    },
  ): Promise<ExecutedToolCall[]> {
    const readCalls: ToolCall[] = [];
    const writeCalls: ToolCall[] = [];

    for (const call of calls) {
      const def = this.registry.get(call.name);
      // Fail-closed: undeclared tools execute serially and fail inside runSingle.
      if (def?.effect === "read") {
        readCalls.push(call);
      } else {
        writeCalls.push(call);
      }
    }

    const resultsById = new Map<string, ExecutedToolCall>();

    if (readCalls.length > 0) {
      hooks?.onBatch?.("parallel_read", readCalls.map((c) => c.name));
      const settled = await Promise.all(readCalls.map((c) => this.runSingle(c, ctx)));
      for (const item of settled) {
        resultsById.set(item.call.id, item);
        hooks?.onResult?.(item.call.name, item.cached, item.result.ok);
      }
    }

    if (writeCalls.length > 0) {
      hooks?.onBatch?.("serial_write", writeCalls.map((c) => c.name));
      for (const call of writeCalls) {
        const item = await this.runSingle(call, ctx);
        resultsById.set(item.call.id, item);
        hooks?.onResult?.(item.call.name, item.cached, item.result.ok);
      }
    }

    return calls.map((c) => resultsById.get(c.id)!);
  }

  private async runSingle(call: ToolCall, ctx: ToolContext): Promise<ExecutedToolCall> {
    const def = this.registry.get(call.name);
    if (!def) {
      return {
        call,
        cached: false,
        result: { ok: false, output: "", error: `Unknown tool: ${call.name}` },
      };
    }

    const shouldCheckpoint = def.effect === "write" || this.checkpointReads;
    const idempotencyKey = shouldCheckpoint
      ? makeIdempotencyKey(ctx.sessionKey, ctx.turnId, ctx.stepIndex, call)
      : "";

    if (shouldCheckpoint) {
      const localKey = `${ctx.sessionKey}\0${idempotencyKey}`;
      const localHit = this.writeCache.get(localKey);
      if (localHit) {
        return { call, cached: true, result: localHit };
      }
      const cached = await ctx.engine.getCachedStep(ctx.sessionKey, idempotencyKey);
      if (cached.hit) {
        const res = cached.result as ToolResult;
        this.writeCache.set(localKey, res);
        return { call, cached: true, result: res };
      }
    }

    if (def.requiresApproval && this.approvalCallback) {
      const approved = await this.approvalCallback(call, `Tool '${call.name}' requires approval`);
      if (!approved) {
        return {
          call,
          cached: false,
          result: { ok: false, output: "", error: "User denied approval" },
        };
      }
    }

    let result: ToolResult;
    try {
      result = await def.execute(call.arguments, ctx);
    } catch (err) {
      result = {
        ok: false,
        output: "",
        error: err instanceof Error ? err.message : String(err),
      };
    }

    if (shouldCheckpoint) {
      const localKey = `${ctx.sessionKey}\0${idempotencyKey}`;
      this.writeCache.set(localKey, result);
      await ctx.engine.recordStep({
        session_key: ctx.sessionKey,
        step_index: ctx.stepIndex,
        idempotency_key: idempotencyKey,
        tool_name: call.name,
        tool_result: result,
        tracked_files: result.trackedFiles ?? [],
      });
    }

    return { call, cached: false, result };
  }
}
