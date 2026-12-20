export type Origin = "user" | "cron" | "subagent";
export type BusyPolicy = "append" | "interrupt" | "inject";
export type ShellMode = "normal" | "install";

export interface SchedulerStatus {
  draining: boolean;
  active_lanes: number;
  running_turns: number;
  pending_turns: number;
  inject_mailbox_turns: number;
  user_permits_available: number;
  system_permits_available: number;
  user_pool_size: number;
  system_pool_size: number;
}

export interface EngineHealth {
  ok: boolean;
  version: string;
  workspace: string;
  state_dir: string;
  sandbox_mode: ShellMode;
  scheduler: SchedulerStatus;
}

export interface ToolCall {
  id: string;
  name: string;
  arguments: Record<string, unknown>;
}

export interface ChatMessage {
  role: "system" | "user" | "assistant" | "tool";
  content?: string | null;
  tool_calls?: ToolCall[];
  tool_call_id?: string;
  name?: string;
  reasoning_content?: string;
}

export interface ContextBudget {
  context_window: number;
  reserve_output: number;
  safety_margin: number;
}

export interface StructuredCompact {
  goal: string;
  constraints: string[];
  files: string[];
  decisions: string[];
  blockers: string[];
  next_steps: string[];
}

export interface GovernRequest {
  system_rules: string;
  active_request?: string;
  working_memory?: string;
  recalled_memories?: string[];
  skills?: string[];
  history?: ChatMessage[];
  budget?: ContextBudget;
  protect_recent_turns?: number;
  constraints?: string[];
  touched_files?: string[];
  decisions?: string[];
  blockers?: string[];
  next_steps?: string[];
}

export interface GovernedContext {
  messages: ChatMessage[];
  estimated_tokens: number;
  max_prompt_tokens: number;
  ok: boolean;
  over_by: number;
  pressure_stage: "normal" | "snipped" | "pruned" | "compacted" | string;
  snipped_tool_outputs: number;
  pruned_turns: number;
  compacted: StructuredCompact | null;
  warnings: string[];
}

export interface LaneScore {
  rank: number;
  score: number;
}

export interface RetrievalHit {
  summary_id: string;
  session_key: string;
  text: string;
  created_at: string;
  rrf_score: number;
  lanes: Record<string, LaneScore>;
}

export interface TurnSummary {
  summary_id: string;
  session_key: string;
  text: string;
  created_at: string;
}

export interface EditSavepoint {
  savepoint_id: string;
  session_key: string;
  turn_id: string;
  baseline_failures: string[];
}

export interface RollbackOutcome {
  status: "no_regression" | "rolled_back" | "blocked_external_modification" | string;
  new_regressions: string[];
  restored_files: string[];
  conflict_files: string[];
  failure_fingerprint: string | null;
  replan_required: boolean;
  failure_memory_block: string;
}

export interface StepCheckpointRecord {
  session_key: string;
  step_index: number;
  idempotency_key: string;
  tool_name: string;
  tool_result: unknown;
  file_hashes: Record<string, string>;
  created_at: string;
}

export interface ResumeVerificationResult {
  can_resume: boolean;
  drift_detected: boolean;
  drifted_files: string[];
  completed_keys: string[];
  cached_results: Record<string, unknown>;
  last_step_index: number;
}

export interface ShadowSnapshotInfo {
  commit_id: string;
  message: string;
  changed_files: string[];
}

export interface WorktreeInfo {
  task_id: string;
  branch: string;
  path: string;
}

export interface WorktreeMergeResult {
  merged: boolean;
  conflict: boolean;
  branch: string;
  message: string;
}

export interface CommandCheckResult {
  allowed: boolean;
  requires_approval: boolean;
  mode: ShellMode;
  reason: string;
}

export interface CommandExecResult {
  exit_code: number;
  stdout: string;
  stderr: string;
  timed_out: boolean;
  blocked: boolean;
  mode: ShellMode;
}

export interface TrajectoryStep {
  step_index: number;
  turn_id: string;
  model_input_tokens: number;
  model_output: string;
  tool_calls: unknown[];
  tool_results: unknown[];
  constraints_preserved: string[];
  latency_ms: number;
  status: string;
}

export interface TrajectoryRecord {
  trajectory_id: string;
  session_key: string;
  task_id: string;
  steps: TrajectoryStep[];
  outcome: string;
  metadata: Record<string, unknown>;
}

export interface BranchReplayDiff {
  fork_step: number;
  prefix_reused_steps: number;
  first_divergence_step: number | null;
  tool_diffs: Array<{
    step_index: number;
    original_tools: unknown[];
    replayed_tools: unknown[];
  }>;
  token_delta: number;
  constraint_delta: number;
  original_outcome: string;
  replayed_outcome: string;
  classification: "improvement" | "regression" | "equivalent" | string;
}

export type RuntimeEvent =
  | { type: "turn_started"; sessionKey: string; turnId: string; prompt: string }
  | { type: "drift_detected"; sessionKey: string; driftedFiles: string[] }
  | { type: "memory_recalled"; sessionKey: string; hits: RetrievalHit[] }
  | { type: "context_governed"; sessionKey: string; context: GovernedContext }
  | { type: "tool_batch"; sessionKey: string; mode: "parallel_read" | "serial_write"; names: string[] }
  | { type: "tool_result"; sessionKey: string; name: string; cached: boolean; ok: boolean }
  | { type: "savepoint_rollback"; sessionKey: string; outcome: RollbackOutcome }
  | { type: "snapshot_created"; sessionKey: string; snapshot: ShadowSnapshotInfo }
  | { type: "turn_completed"; sessionKey: string; turnId: string; output: string; steps: number; tokens: number }
  | { type: "turn_failed"; sessionKey: string; turnId: string; error: string };
