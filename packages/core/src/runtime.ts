import { randomUUID } from "node:crypto";
import path from "node:path";
import { RustEngineClient } from "./engine-client.js";
import type {
  BusyPolicy,
  ChatMessage,
  ContextBudget,
  Origin,
  RuntimeEvent,
  ShellMode,
  TrajectoryRecord,
} from "./protocol.js";
import type { LlmProvider } from "./providers.js";
import { SessionLaneBridge } from "./scheduler-bridge.js";
import {
  createBuiltinToolRegistry,
  ToolExecutor,
  type ApprovalCallback,
  type ToolRegistry,
} from "./tools.js";

export interface OpenFlowRuntimeOptions {
  workspace: string;
  provider: LlmProvider;
  engineBinaryPath?: string;
  systemRules?: string;
  budget?: ContextBudget;
  maxStepsPerTurn?: number;
  allowDriftResume?: boolean;
  registry?: ToolRegistry;
  approvalCallback?: ApprovalCallback;
  userPool?: number;
  systemPool?: number;
  onEvent?: (event: RuntimeEvent) => void;
}

export interface RunTurnOptions {
  sessionKey: string;
  prompt: string;
  origin?: Origin;
  policy?: BusyPolicy;
  constraints?: string[];
  saveSnapshot?: boolean;
  saveTrajectory?: boolean;
}

export interface RunTurnResult {
  turnId: string;
  sessionKey: string;
  output: string;
  steps: number;
  totalInputTokens: number;
  driftBlocked: boolean;
  driftedFiles: string[];
  trajectoryPath?: string;
  snapshotCommit?: string;
}

const DEFAULT_SYSTEM_RULES = [
  "You are OpenFlow, a deterministic Coding Agent Runtime.",
  "Always inspect files before editing, keep changes minimal, verify results, and never touch the user's .git metadata.",
].join("\n");

/**
 * End-to-end TypeScript agent runtime backed by the Rust `openflow-engine` daemon.
 * Orchestrates: drift guard -> RRF memory recall -> layered context governance ->
 * multi-step LLM/tool loop (parallel read / serial write + idempotency + sandbox) ->
 * turn summary persistence -> shadow-git snapshot -> JSONL trajectory recording.
 */
export class OpenFlowRuntime {
  readonly workspace: string;
  readonly engine: RustEngineClient;
  readonly provider: LlmProvider;
  readonly registry: ToolRegistry;
  private readonly executor: ToolExecutor;
  private readonly lanes: SessionLaneBridge;
  private readonly histories = new Map<string, ChatMessage[]>();
  private readonly systemRules: string;
  private readonly budget: ContextBudget;
  private readonly maxSteps: number;
  private readonly allowDriftResume: boolean;
  private readonly onEvent?: (event: RuntimeEvent) => void;

  constructor(opts: OpenFlowRuntimeOptions) {
    this.workspace = path.resolve(opts.workspace);
    this.provider = opts.provider;
    this.systemRules = opts.systemRules ?? DEFAULT_SYSTEM_RULES;
    this.budget = opts.budget ?? {
      context_window: 32_768,
      reserve_output: 4_096,
      safety_margin: 1_024,
    };
    this.maxSteps = opts.maxStepsPerTurn ?? 8;
    this.allowDriftResume = opts.allowDriftResume ?? false;
    this.registry = opts.registry ?? createBuiltinToolRegistry();
    this.executor = new ToolExecutor(this.registry, opts.approvalCallback);
    this.lanes = new SessionLaneBridge(opts.userPool ?? 4, opts.systemPool ?? 2);
    this.onEvent = opts.onEvent;

    this.engine = new RustEngineClient({
      workspace: this.workspace,
      binaryPath: opts.engineBinaryPath,
      userPool: opts.userPool ?? 4,
      systemPool: opts.systemPool ?? 2,
    });
  }

  private emit(event: RuntimeEvent): void {
    this.onEvent?.(event);
  }

  getHistory(sessionKey: string): ChatMessage[] {
    return this.histories.get(sessionKey) ?? [];
  }

  clearHistory(sessionKey: string): void {
    this.histories.delete(sessionKey);
  }

  setSandboxMode(mode: ShellMode): Promise<{ mode: ShellMode }> {
    return this.engine.setSandboxMode(mode);
  }

  cancelSession(sessionKey: string): number {
    return this.lanes.cancelLane(sessionKey);
  }

  runTurn(opts: RunTurnOptions): Promise<RunTurnResult> {
    const turnId = `turn-${randomUUID().slice(0, 12)}`;
    return this.lanes.submit(
      opts.sessionKey,
      turnId,
      opts.origin ?? "user",
      opts.policy ?? "append",
      () => this.executeTurn(turnId, opts),
    );
  }

  private async executeTurn(turnId: string, opts: RunTurnOptions): Promise<RunTurnResult> {
    const { sessionKey, prompt } = opts;
    this.emit({ type: "turn_started", sessionKey, turnId, prompt });

    // 1. Verify checkpoint resume & SHA-256 workspace drift before touching anything.
    const verify = await this.engine.verifyResume(sessionKey);
    if (verify.drift_detected && !this.allowDriftResume) {
      this.emit({ type: "drift_detected", sessionKey, driftedFiles: verify.drifted_files });
      const msg = `Workspace drift detected in: ${verify.drifted_files.join(", ")}. Halting resume to avoid trusting stale state.`;
      this.emit({ type: "turn_failed", sessionKey, turnId, error: msg });
      return {
        turnId,
        sessionKey,
        output: msg,
        steps: 0,
        totalInputTokens: 0,
        driftBlocked: true,
        driftedFiles: verify.drifted_files,
      };
    }

    // 2. Hybrid RRF memory recall (BM25 + Semantic/TF-IDF Top-3) + pending failure memory.
    const recalled = await this.engine.searchMemory(prompt, 3);
    this.emit({ type: "memory_recalled", sessionKey, hits: recalled });
    const failureMemory = await this.engine.drainFailureMemory(sessionKey);

    const history = [...(this.histories.get(sessionKey) ?? [])];
    const trajectory: TrajectoryRecord = {
      trajectory_id: `tr-${randomUUID().slice(0, 12)}`,
      session_key: sessionKey,
      task_id: turnId,
      steps: [],
      outcome: "unknown",
      metadata: { provider: this.provider.name, model: this.provider.model },
    };

    const schemas = this.registry.schemas();
    let finalOutput = "";
    let totalInputTokens = 0;
    let stepIndex = 0;
    const touchedFiles = new Set<string>();
    const workingMessages: ChatMessage[] = [{ role: "user", content: prompt }];

    try {
      for (stepIndex = 0; stepIndex < this.maxSteps; stepIndex++) {
        // 3. Govern layered context within dynamic token budget via Rust.
        const governed = await this.engine.governContext({
          system_rules: this.systemRules,
          active_request: "",
          working_memory: failureMemory,
          recalled_memories: recalled.map((h) => h.text),
          history: [...history, ...workingMessages],
          budget: this.budget,
          protect_recent_turns: 2,
          constraints: opts.constraints ?? [],
          touched_files: [...touchedFiles],
        });
        this.emit({ type: "context_governed", sessionKey, context: governed });

        const startedAt = Date.now();
        const llmRes = await this.provider.chat(governed.messages, schemas);
        const latencyMs = Date.now() - startedAt;
        totalInputTokens += llmRes.inputTokens || governed.estimated_tokens;

        if (llmRes.toolCalls.length === 0) {
          finalOutput = llmRes.content;
          trajectory.steps.push({
            step_index: stepIndex,
            turn_id: turnId,
            model_input_tokens: llmRes.inputTokens || governed.estimated_tokens,
            model_output: llmRes.content,
            tool_calls: [],
            tool_results: [],
            constraints_preserved: opts.constraints ?? [],
            latency_ms: latencyMs,
            status: "ok",
          });
          stepIndex += 1;
          break;
        }

        // Record assistant tool_calls message in working history.
        workingMessages.push({
          role: "assistant",
          content: llmRes.content || null,
          tool_calls: llmRes.toolCalls,
          ...(llmRes.reasoningContent ? { reasoning_content: llmRes.reasoningContent } : {}),
        });

        // 4. Execute tools: read-only concurrently, mutating serially with idempotency cache.
        const executed = await this.executor.executeBatch(
          llmRes.toolCalls,
          {
            workspace: this.workspace,
            sessionKey,
            turnId,
            stepIndex,
            engine: this.engine,
          },
          {
            onBatch: (mode, names) => this.emit({ type: "tool_batch", sessionKey, mode, names }),
            onResult: (name, cached, ok) =>
              this.emit({ type: "tool_result", sessionKey, name, cached, ok }),
          },
        );

        for (const item of executed) {
          for (const f of item.result.trackedFiles ?? []) touchedFiles.add(f);
          workingMessages.push({
            role: "tool",
            tool_call_id: item.call.id,
            name: item.call.name,
            content: item.result.ok
              ? item.result.output
              : `ERROR: ${item.result.error ?? item.result.output}`,
          });
        }

        trajectory.steps.push({
          step_index: stepIndex,
          turn_id: turnId,
          model_input_tokens: llmRes.inputTokens || governed.estimated_tokens,
          model_output: llmRes.content,
          tool_calls: llmRes.toolCalls,
          tool_results: executed.map((e) => ({ name: e.call.name, ok: e.result.ok, cached: e.cached })),
          constraints_preserved: opts.constraints ?? [],
          latency_ms: latencyMs,
          status: executed.every((e) => e.result.ok) ? "ok" : "error",
        });
      }

      // Append completed turn to persistent session history (keeping tool pairing intact).
      history.push(...workingMessages);
      if (finalOutput) {
        history.push({ role: "assistant", content: finalOutput });
      }
      this.histories.set(sessionKey, history);

      // Single lightweight hash-only checkpoint RPC per turn so read files remain
      // drift-protected without issuing 2 heavy RPCs per read-only tool call.
      if (touchedFiles.size > 0) {
        await this.engine.trackFiles(sessionKey, [...touchedFiles]);
      }

      // 5. Persist summary, shadow-git snapshot, and trajectory JSONL.
      await this.engine.appendSummary({
        session_key: sessionKey,
        user_message: prompt,
        final_answer: finalOutput,
      });

      let snapshotCommit: string | undefined;
      if (opts.saveSnapshot !== false) {
        const snap = await this.engine.shadowSnapshot(turnId, prompt.slice(0, 60));
        if (snap) {
          snapshotCommit = snap.commit_id;
          this.emit({ type: "snapshot_created", sessionKey, snapshot: snap });
        }
      }

      trajectory.outcome = "passed";
      let trajectoryPath: string | undefined;
      if (opts.saveTrajectory !== false) {
        trajectoryPath = path.join(this.workspace, ".openflow", "trajectories", `${turnId}.jsonl`);
        await this.engine.saveTrajectory(trajectoryPath, trajectory);
      }

      this.emit({
        type: "turn_completed",
        sessionKey,
        turnId,
        output: finalOutput,
        steps: stepIndex,
        tokens: totalInputTokens,
      });

      return {
        turnId,
        sessionKey,
        output: finalOutput,
        steps: stepIndex,
        totalInputTokens,
        driftBlocked: false,
        driftedFiles: [],
        trajectoryPath,
        snapshotCommit,
      };
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);
      trajectory.outcome = "error";
      this.emit({ type: "turn_failed", sessionKey, turnId, error: message });
      throw err;
    }
  }

  async close(): Promise<void> {
    await this.engine.close();
  }
}
