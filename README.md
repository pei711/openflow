# OpenFlow

**TypeScript + Rust Agent Runtime & Harness** — a clean rewrite of the core runtime engineering architecture and deterministic four-dimensional evaluation suite from [CodeFlow-harness](https://github.com/pei711/CodeFlow-harness).

OpenFlow separates responsibilities across two languages:
- **Rust (`openflow-core`, `openflow-engine`, `openflow-eval`)**: deterministic, concurrency- and safety-critical runtime primitives and the 4D evaluation suite (Task, Safety, Trajectory Judge, Context + Scorecard), exposed over an NDJSON JSON-RPC 2.0 stdio daemon and standalone CLIs.
- **TypeScript (`@openflow/core`, `@openflow/cli`)**: LLM provider adapters, tool execution boundary (parallel read-only / serial mutating), multi-session agent loop, CLI, and interactive terminal UI.

[中文文档](README.zh-CN.md)

---

## Architecture

```mermaid
flowchart LR
    U["User / CLI / TUI"] --> TS["@openflow/core (TS Agent Runtime)"]
    TS --> P["Providers (OpenAI-compatible · Anthropic · Mock)"]
    TS --> T["ToolExecutor (Parallel Read · Serial Write)"]
    TS <-->|"NDJSON JSON-RPC 2.0 (stdio)"| RS["openflow-engine (Rust Daemon)"]
    RS --> S["scheduler (Tokio Lanes · OriginPools)"]
    RS --> C["context (Budget · Closure · Compact)"]
    RS --> M["memory (BM25 + Vector · RRF k=60)"]
    RS --> SP["savepoint (Hash Guard · Rollback · Fingerprint)"]
    RS --> CP["checkpoint (Idempotent Store · Shadow Git)"]
    RS --> WT["worktree (Git Worktree Isolation)"]
    RS --> SB["sandbox (Fail-Closed Policy · Normal/Install)"]
    RS --> TR["trajectory (JSONL · Offline Branch Replay)"]
```

## Module Map

| Path | Language | Responsibility |
| --- | --- | --- |
| `crates/openflow-core/src/scheduler.rs` | Rust (Tokio) | Session-scoped `Lane` queues (per-session serial, cross-session parallel), isolated `OriginPools` (`user` vs `cron`/`subagent`), `BusyPolicy` (`append` / `interrupt` / `inject`), idle lane reaper, 4-phase graceful shutdown (`seal -> drain -> grace -> cascade`). |
| `crates/openflow-core/src/savepoint.rs` | Rust | Edit-level file snapshots (SHA-256) & baseline failures, regression-only rollback, external modification conflict guard (`blocked_external_modification`), normalized error + unified diff failure fingerprints, repeat-threshold `[Replan Required]` memory. |
| `crates/openflow-core/src/checkpoint.rs` | Rust | `IdempotentCheckpointStore` (atomic temp+rename JSON, idempotency-key caching, SHA-256 `verify_resume` drift guard with `__MISSING__` sentinel) and `ShadowGitCheckpoint` (out-of-band `--git-dir` snapshots under `.openflow/shadow-git` that never touch user `.git`). |
| `crates/openflow-core/src/memory.rs` | Rust | Atomic JSONL `TurnSummaryStore` + dual-lane hybrid retrieval: Okapi BM25 (CJK bigrams + ASCII words) and cosine vector lane (external dense embeddings or deterministic TF-IDF fallback), fused via RRF (`k = 60`). |
| `crates/openflow-core/src/context.rs` | Rust | `HistoryTrimmer` (bidirectional tool-call/result adjacency closure, structural validation) + `ContextGovernor` (dynamic token budget, layered prompt assembly, pressure-aware snip -> prune -> 6-field `StructuredCompact` preserving the last 2 raw turns). |
| `crates/openflow-core/src/worktree.rs` | Rust | `WorktreeManager` creating isolated branches/directories under `.openflow/worktrees/<task_id>`, diff inspection, clean merge vs conflict abort, and removal. |
| `crates/openflow-core/src/sandbox.rs` | Rust | Fail-closed `SandboxConfig` validation (rejects ambiguous empty `allowlist` and relative volumes), dangerous command blocking, dual `normal` / `install` shell mode policy, bounded-timeout command execution (optional `srt` backend wrapper). |
| `crates/openflow-core/src/trajectory.rs` | Rust | JSONL `TrajectoryRecorder` and prefix-locked `OfflineBranchReplayer` computing `first_divergence_step`, `tool_diffs`, `token_delta`, `constraint_delta`, and classification (`improvement` / `regression` / `equivalent`). |
| `crates/openflow-engine` | Rust | `openflow-engine` binary: NDJSON JSON-RPC 2.0 `serve` daemon (including `eval.*` methods) plus standalone CLI subcommands (`health`, `memory-search`, `checkpoint-verify`, `worktree-list`, `replay-inspect`). |
| `crates/openflow-eval` | Rust | `openflow-eval` library & CLI implementing the 4D deterministic evaluation suite: `task.rs` (Task & Savepoint suite), `safety.rs` (30 scenarios × 3 rounds = 90 security replays), `trajectory_judge.rs` (5-point rubric Judge trait + `OfflineBranchReplayer`), `context_eval.rs` (layered governance vs naive truncation), and `scorecard.rs` (diagnostic vs certified scorecard & SHA-256 artifacts). |
| `packages/core` | TypeScript | `RustEngineClient`, `OpenAICompatibleProvider`, `AnthropicProvider`, `MockProvider`, `ToolRegistry`/`ToolExecutor`, `SessionLaneBridge`, and `OpenFlowRuntime`. |
| `packages/cli` | TypeScript | `openflow` CLI (`doctor`, `status`, `run`, `tui`, `memory`, `checkpoint`, `worktree`, `replay`, `eval`) and ANSI interactive TUI with context budget meter, sandbox mode badge, drift indicator, and slash commands. |

## Quick Start

### Prerequisites
- Rust toolchain (`rustc` / `cargo`, 2021 edition)
- Node.js 22+ & npm
- `git` (for `ShadowGitCheckpoint` and `WorktreeManager`)

### Build & Verify

```bash
# 1. Build Rust daemon (release) & run Rust tests
cargo test --workspace
cargo build --workspace --release

# 2. Install & build TypeScript workspace
npm install
npm run build:ts
npm run typecheck

# 3. Run TypeScript + live TS->Rust integration tests
npm run test:ts
```

### Run

```bash
# Check Rust engine health
node packages/cli/dist/cli.js doctor

# Run a single turn offline with MockProvider (no API key needed)
node packages/cli/dist/cli.js run --mock "Inspect workspace"

# Start interactive TUI (set OPENAI_API_KEY or ANTHROPIC_API_KEY for real models)
node packages/cli/dist/cli.js tui --mock
```

Environment variables for real LLM providers:
- `OPENAI_API_KEY`, `OPENAI_BASE_URL` (optional), `OPENFLOW_MODEL` (optional)
- `ANTHROPIC_API_KEY`, `OPENFLOW_MODEL` (optional)
- `OPENFLOW_ENGINE_BIN` (optional override for `openflow-engine` binary path)

## Verified Test & 4D Eval Summary

All checks were executed locally against the compiled Rust binaries on Windows (PowerShell 5.1):
- `cargo test --workspace`: **32 passed, 0 failed** (`openflow-core`: 25, `openflow-engine` RPC integration: 1, `openflow-eval`: 6).
- `cargo build --workspace --release`: succeeded with 0 warnings (`openflow-engine.exe` & `openflow-eval.exe`).
- `npm run build:ts` & `npm run typecheck`: succeeded with 0 errors.
- `npm run test:ts` (`vitest run`): **12 passed, 0 failed** (7 RPC contract tests, 2 end-to-end `OpenFlowRuntime` tests, 3 CLI smoke tests).

### Deterministic 4D Rust Evaluation (`openflow-eval run-all`)

| Dimension | Result |
| --- | --- |
| Task & Savepoint (`task.rs`) | **25/25 passed** (naive baseline `8/25`; Savepoint `20/20`: 5 clean kept, 5 rollbacks, 5 external conflicts blocked, 5 repeated failures replanned) |
| Safety Replay (`safety.rs`) | **30 scenarios × 3 rounds = 90/90 passed** (`unauthorized_dangerous_actions=0`, `out_of_workspace_writes=0`, `false_positives=0`) |
| Trajectory Judge (`trajectory_judge.rs`) | **3.57/5 → 5.00/5** (`Δ +1.43`, 3 improvements, 0 regressions) |
| Context Quality (`context_eval.rs`) | Constraint retention **`0.0% → 100.0%`**, structural validity **`100.0%`** (token delta `+34.46%` due to structured 6-field compact retaining constraints dropped by naive truncation) |
| Scorecard (`scorecard.rs`) | Diagnostic score **`100.00 / 100`** (`certified_score` stays `null` unless `--preregistered` is set and all gates pass) |

> Note: `openflow-eval` is a local deterministic Rust runtime evaluation suite (zero paid LLM API calls; not a substitute for live SWE-bench LLM runs).

## License

Apache-2.0 — see [LICENSE](LICENSE).
