import { spawn, type ChildProcessWithoutNullStreams } from "node:child_process";
import { existsSync } from "node:fs";
import path from "node:path";
import readline from "node:readline";
import { fileURLToPath } from "node:url";
import type {
  BranchReplayDiff,
  BusyPolicy,
  ChatMessage,
  CommandCheckResult,
  CommandExecResult,
  EditSavepoint,
  EngineHealth,
  EvalDimension,
  FullEvalBundle,
  GovernRequest,
  GovernedContext,
  Origin,
  ResumeVerificationResult,
  RetrievalHit,
  RollbackOutcome,
  SchedulerStatus,
  ShadowSnapshotInfo,
  ShellMode,
  StepCheckpointRecord,
  TrajectoryRecord,
  TurnSummary,
  WorktreeInfo,
  WorktreeMergeResult,
} from "./protocol.js";

export interface RustEngineOptions {
  workspace: string;
  binaryPath?: string;
  userPool?: number;
  systemPool?: number;
  requestTimeoutMs?: number;
  onStderr?: (line: string) => void;
}

interface PendingRequest {
  resolve: (value: unknown) => void;
  reject: (err: Error) => void;
  timer: NodeJS.Timeout;
}

/** Locate compiled `openflow-engine` binary relative to repo root or env override. */
export function resolveEngineBinary(explicitPath?: string): string {
  if (explicitPath) return explicitPath;
  if (process.env.OPENFLOW_ENGINE_BIN) return process.env.OPENFLOW_ENGINE_BIN;

  const exe = process.platform === "win32" ? "openflow-engine.exe" : "openflow-engine";
  const thisDir = path.dirname(fileURLToPath(import.meta.url));
  const candidates = [
    path.resolve(thisDir, "../../../target/release", exe),
    path.resolve(thisDir, "../../../target/debug", exe),
    path.resolve(process.cwd(), "target/release", exe),
    path.resolve(process.cwd(), "target/debug", exe),
  ];
  for (const candidate of candidates) {
    if (existsSync(candidate)) {
      return candidate;
    }
  }
  return exe;
}

/**
 * Multiplexed NDJSON JSON-RPC 2.0 client communicating with `openflow-engine serve`
 * over stdio. All runtime guarantees (idempotent checkpoints, drift guards,
 * savepoint rollback, RRF memory, context governance, sandbox, worktrees, replay)
 * delegate directly to the Rust engine.
 */
export class RustEngineClient {
  private readonly proc: ChildProcessWithoutNullStreams;
  private readonly rl: readline.Interface;
  private readonly pending = new Map<number, PendingRequest>();
  private readonly timeoutMs: number;
  private nextId = 1;
  private closed = false;
  private stderrTail: string[] = [];

  constructor(opts: RustEngineOptions) {
    const bin = resolveEngineBinary(opts.binaryPath);
    const args = ["--workspace", path.resolve(opts.workspace), "serve"];
    if (opts.userPool !== undefined) args.push("--user-pool", String(opts.userPool));
    if (opts.systemPool !== undefined) args.push("--system-pool", String(opts.systemPool));

    this.timeoutMs = opts.requestTimeoutMs ?? 30_000;
    this.proc = spawn(bin, args, { stdio: ["pipe", "pipe", "pipe"] });

    this.rl = readline.createInterface({ input: this.proc.stdout });
    this.rl.on("line", (line) => this.handleLine(line));

    this.proc.stderr.on("data", (chunk: Buffer) => {
      const text = chunk.toString("utf8");
      for (const line of text.split(/\r?\n/)) {
        if (!line.trim()) continue;
        this.stderrTail.push(line);
        if (this.stderrTail.length > 20) this.stderrTail.shift();
        opts.onStderr?.(line);
      }
    });

    this.proc.on("exit", (code, signal) => {
      this.closed = true;
      const reason = `openflow-engine exited (code=${code}, signal=${signal})${
        this.stderrTail.length ? `: ${this.stderrTail.join(" | ")}` : ""
      }`;
      for (const [id, entry] of this.pending) {
        clearTimeout(entry.timer);
        entry.reject(new Error(reason));
        this.pending.delete(id);
      }
    });

    this.proc.on("error", (err) => {
      this.closed = true;
      for (const [id, entry] of this.pending) {
        clearTimeout(entry.timer);
        entry.reject(err);
        this.pending.delete(id);
      }
    });
  }

  private handleLine(raw: string): void {
    const trimmed = raw.trim();
    if (!trimmed) return;
    let parsed: { id?: number | null; result?: unknown; error?: { code: number; message: string } };
    try {
      parsed = JSON.parse(trimmed) as typeof parsed;
    } catch {
      return;
    }
    if (typeof parsed.id !== "number") return;
    const entry = this.pending.get(parsed.id);
    if (!entry) return;
    this.pending.delete(parsed.id);
    clearTimeout(entry.timer);
    if (parsed.error) {
      entry.reject(new Error(`RPC ${parsed.error.code}: ${parsed.error.message}`));
    } else {
      entry.resolve(parsed.result);
    }
  }

  async call<T>(method: string, params: Record<string, unknown> = {}): Promise<T> {
    if (this.closed) {
      throw new Error(`RustEngineClient is closed (cannot call ${method})`);
    }
    const id = this.nextId++;
    const payload = JSON.stringify({ jsonrpc: "2.0", id, method, params }) + "\n";

    return new Promise<T>((resolve, reject) => {
      const timer = setTimeout(() => {
        this.pending.delete(id);
        reject(new Error(`RPC timeout after ${this.timeoutMs}ms: ${method}`));
      }, this.timeoutMs);

      this.pending.set(id, {
        resolve: (value) => resolve(value as T),
        reject,
        timer,
      });

      this.proc.stdin.write(payload, (err) => {
        if (err) {
          clearTimeout(timer);
          this.pending.delete(id);
          reject(err);
        }
      });
    });
  }

  health(): Promise<EngineHealth> {
    return this.call("engine.health");
  }

  // --- Scheduler ---
  schedulerStatus(): Promise<SchedulerStatus> {
    return this.call("scheduler.status");
  }

  submitLease(
    conversationId: string,
    prompt: string,
    origin: Origin = "user",
    policy: BusyPolicy = "append",
  ): Promise<{ turn_id: string; outcome: unknown }> {
    return this.call("scheduler.submit_lease", {
      conversation_id: conversationId,
      prompt,
      origin,
      policy,
    });
  }

  cancelLane(conversationId: string): Promise<{ conversation_id: string; stopped: number }> {
    return this.call("scheduler.cancel_lane", { conversation_id: conversationId });
  }

  // --- Memory ---
  appendSummary(params: {
    session_key: string;
    text?: string;
    user_message?: string;
    final_answer?: string;
    embedding?: number[];
  }): Promise<TurnSummary> {
    return this.call("memory.append_summary", params);
  }

  async searchMemory(query: string, limit = 3, queryEmbedding?: number[]): Promise<RetrievalHit[]> {
    const res = await this.call<{ hits: RetrievalHit[] }>("memory.search", {
      query,
      limit,
      query_embedding: queryEmbedding,
    });
    return res.hits;
  }

  // --- Context governance ---
  governContext(req: GovernRequest): Promise<GovernedContext> {
    return this.call("context.govern", req as unknown as Record<string, unknown>);
  }

  validateHistory(messages: ChatMessage[]): Promise<{ valid: boolean; errors: string[] }> {
    return this.call("context.validate_history", { messages });
  }

  // --- Edit savepoints & failure memory ---
  beginSavepoint(params: {
    session_key: string;
    turn_id: string;
    target_files: string[];
    baseline_failures?: string[];
  }): Promise<EditSavepoint> {
    return this.call("savepoint.begin", params);
  }

  recordPostEdit(savepointId: string): Promise<{ ok: boolean }> {
    return this.call("savepoint.record_post_edit", { savepoint_id: savepointId });
  }

  evaluateRollback(params: {
    savepoint_id: string;
    after_failures: string[];
    error_output?: string;
    goal?: string;
  }): Promise<RollbackOutcome> {
    return this.call("savepoint.evaluate_rollback", params);
  }

  async drainFailureMemory(sessionKey: string): Promise<string> {
    const res = await this.call<{ block: string }>("savepoint.drain_failure_memory", {
      session_key: sessionKey,
    });
    return res.block;
  }

  // --- Checkpoints & shadow git ---
  recordStep(params: {
    session_key: string;
    step_index: number;
    idempotency_key: string;
    tool_name: string;
    tool_result: unknown;
    tracked_files?: string[];
  }): Promise<StepCheckpointRecord> {
    return this.call("checkpoint.record_step", params);
  }

  getCachedStep(sessionKey: string, idempotencyKey: string): Promise<{ hit: boolean; result: unknown }> {
    return this.call("checkpoint.get_cached", {
      session_key: sessionKey,
      idempotency_key: idempotencyKey,
    });
  }

  async trackFiles(sessionKey: string, trackedFiles: string[]): Promise<number> {
    if (trackedFiles.length === 0) return 0;
    const res = await this.call<{ updated: number }>("checkpoint.track_files", {
      session_key: sessionKey,
      tracked_files: trackedFiles,
    });
    return res.updated;
  }

  verifyResume(sessionKey: string): Promise<ResumeVerificationResult> {
    return this.call("checkpoint.verify_resume", { session_key: sessionKey });
  }

  async shadowSnapshot(turnId: string, note = "turn"): Promise<ShadowSnapshotInfo | null> {
    const res = await this.call<{ snapshot: ShadowSnapshotInfo | null }>("checkpoint.shadow_snapshot", {
      turn_id: turnId,
      note,
    });
    return res.snapshot;
  }

  async shadowList(limit = 20): Promise<ShadowSnapshotInfo[]> {
    const res = await this.call<{ snapshots: ShadowSnapshotInfo[] }>("checkpoint.shadow_list", { limit });
    return res.snapshots;
  }

  // --- Git worktrees ---
  createWorktree(taskId: string, baseRef?: string): Promise<WorktreeInfo> {
    return this.call("worktree.create", { task_id: taskId, base_ref: baseRef });
  }

  async listWorktrees(): Promise<WorktreeInfo[]> {
    const res = await this.call<{ worktrees: WorktreeInfo[] }>("worktree.list");
    return res.worktrees;
  }

  async diffWorktree(taskId: string): Promise<string> {
    const res = await this.call<{ diff: string }>("worktree.diff", { task_id: taskId });
    return res.diff;
  }

  mergeWorktree(taskId: string): Promise<WorktreeMergeResult> {
    return this.call("worktree.merge", { task_id: taskId });
  }

  removeWorktree(taskId: string, deleteBranch = true): Promise<{ ok: boolean }> {
    return this.call("worktree.remove", { task_id: taskId, delete_branch: deleteBranch });
  }

  // --- Sandbox ---
  validateSandboxConfig(config: Record<string, unknown>): Promise<{ valid: boolean; error?: string }> {
    return this.call("sandbox.validate_config", config);
  }

  checkCommand(command: string, mode?: ShellMode): Promise<CommandCheckResult> {
    return this.call("sandbox.check_command", { command, mode });
  }

  setSandboxMode(mode: ShellMode): Promise<{ mode: ShellMode }> {
    return this.call("sandbox.set_mode", { mode });
  }

  execSandboxed(command: string, timeoutSecs?: number): Promise<CommandExecResult> {
    return this.call("sandbox.exec", { command, timeout_secs: timeoutSecs });
  }

  // --- Native Rust filesystem tools (SIMD search, literal edit, batch exec) ---
  async searchFiles(query: string, dir = ".", maxMatches = 50): Promise<string[]> {
    const res = await this.call<{ matches: string[] }>("tools.search_files", {
      query,
      dir,
      max_matches: maxMatches,
    });
    return res.matches;
  }

  async editFileNative(filePath: string, target: string, replacement: string): Promise<string> {
    const res = await this.call<{ path: string }>("tools.edit_file", {
      path: filePath,
      target,
      replacement,
    });
    return res.path;
  }

  async execToolBatch(params: {
    session_key: string;
    turn_id: string;
    step_index: number;
    calls: Array<{ id: string; name: string; arguments: Record<string, unknown> }>;
  }): Promise<Array<{ id: string; name: string; ok: boolean; cached: boolean; output: string; error?: string }>> {
    const res = await this.call<{
      results: Array<{ id: string; name: string; ok: boolean; cached: boolean; output: string; error?: string }>;
    }>("tools.exec_batch", params);
    return res.results;
  }

  // --- Trajectory & offline branch replay ---
  saveTrajectory(filePath: string, record: TrajectoryRecord): Promise<{ ok: boolean; path: string }> {
    return this.call("trajectory.save", { path: filePath, record });
  }

  loadTrajectory(filePath: string): Promise<TrajectoryRecord> {
    return this.call("trajectory.load", { path: filePath });
  }

  replayTrajectory(params: {
    record: TrajectoryRecord;
    fork_step: number;
    branch_steps: TrajectoryRecord["steps"];
    replayed_outcome?: string;
  }): Promise<{ replayed: TrajectoryRecord; diff: BranchReplayDiff }> {
    return this.call("trajectory.replay", params);
  }

  // --- 4D Evaluation Suite ---
  runEval(
    dimension: EvalDimension = "all",
    opts: { outputDir?: string; preregistered?: boolean } = {},
  ): Promise<FullEvalBundle | Record<string, unknown>> {
    if (dimension === "all") {
      return this.call<FullEvalBundle>("eval.run_all", {
        output_dir: opts.outputDir,
        preregistered: opts.preregistered ?? false,
      });
    }
    return this.call(`eval.run_${dimension}`);
  }

  async close(): Promise<void> {
    if (this.closed) return;
    this.closed = true;
    try {
      this.proc.stdin.end();
    } catch {
      // ignore already-closed pipe
    }
    this.rl.close();
    await new Promise<void>((resolve) => {
      const timer = setTimeout(() => {
        try {
          this.proc.kill();
        } catch {
          // ignore
        }
        resolve();
      }, 2_000);
      this.proc.once("exit", () => {
        clearTimeout(timer);
        resolve();
      });
    });
  }
}
