import { mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { RustEngineClient } from "../src/engine-client.js";

describe("RustEngineClient (live TS -> Rust JSON-RPC)", () => {
  let ws: string;
  let client: RustEngineClient;

  beforeEach(async () => {
    ws = await mkdtemp(path.join(os.tmpdir(), "openflow-rpc-"));
    client = new RustEngineClient({ workspace: ws });
  });

  afterEach(async () => {
    await client.close();
    await rm(ws, { recursive: true, force: true });
  });

  it("reports healthy engine status", async () => {
    const health = await client.health();
    expect(health.ok).toBe(true);
    expect(health.sandbox_mode).toBe("normal");
    expect(health.scheduler.user_pool_size).toBe(4);
  });

  it("persists and recalls summaries via BM25 + semantic RRF", async () => {
    await client.appendSummary({
      session_key: "s1",
      text: "Eliminated head-of-line blocking with Tokio session-scoped lanes",
    });
    await client.appendSummary({
      session_key: "s2",
      text: "优化上下文分层压缩与动态 Token 预算",
    });

    const hitsEn = await client.searchMemory("Tokio session lanes", 3);
    expect(hitsEn.length).toBeGreaterThanOrEqual(1);
    expect(hitsEn[0]?.text).toContain("head-of-line");
    expect(Object.keys(hitsEn[0]?.lanes ?? {})).toEqual(expect.arrayContaining(["bm25", "semantic"]));

    const hitsZh = await client.searchMemory("上下文压缩", 3);
    expect(hitsZh.length).toBeGreaterThanOrEqual(1);
    expect(hitsZh[0]?.text).toContain("Token");
  });

  it("enforces context governance with 6-field structured compact", async () => {
    const history = Array.from({ length: 6 }, (_, i) => [
      { role: "user" as const, content: `turn ${i} question ${"a".repeat(120)}` },
      { role: "assistant" as const, content: `turn ${i} answer ${"b".repeat(120)}` },
    ]).flat();

    const governed = await client.governContext({
      system_rules: "Preserve constraints.",
      active_request: "complete migration",
      history,
      budget: { context_window: 500, reserve_output: 100, safety_margin: 50 },
      protect_recent_turns: 2,
      constraints: ["Never modify CodeFlow-harness"],
      touched_files: ["crates/openflow-core/src/lib.rs"],
    });

    expect(governed.pressure_stage).toBe("compacted");
    expect(governed.pruned_turns).toBe(4);
    expect(governed.compacted?.constraints).toEqual(["Never modify CodeFlow-harness"]);
  });

  it("handles edit savepoint rollback, conflict guard, and failure-fingerprint replanning", async () => {
    const file = path.join(ws, "app.ts");
    await writeFile(file, "export const v = 1;\n", "utf8");

    // Attempt 1 -> rollback
    const sp1 = await client.beginSavepoint({
      session_key: "s1",
      turn_id: "t1",
      target_files: ["app.ts"],
      baseline_failures: [],
    });
    await writeFile(file, "export const v = 999;\n", "utf8");
    await client.recordPostEdit(sp1.savepoint_id);
    const r1 = await client.evaluateRollback({
      savepoint_id: sp1.savepoint_id,
      after_failures: ["test_v_is_1"],
      error_output: "expected 1 got 999 at 0xaaa1 line 10",
      goal: "keep v valid",
    });
    expect(r1.status).toBe("rolled_back");
    expect(r1.replan_required).toBe(false);
    expect(await readFile(file, "utf8")).toBe("export const v = 1;\n");

    // Attempt 2 (same normalized error + patch) -> triggers replan
    const sp2 = await client.beginSavepoint({
      session_key: "s1",
      turn_id: "t2",
      target_files: ["app.ts"],
      baseline_failures: [],
    });
    await writeFile(file, "export const v = 999;\n", "utf8");
    await client.recordPostEdit(sp2.savepoint_id);
    const r2 = await client.evaluateRollback({
      savepoint_id: sp2.savepoint_id,
      after_failures: ["test_v_is_1"],
      error_output: "expected 1 got 999 at 0xbbb2 line 88",
      goal: "keep v valid",
    });
    expect(r2.replan_required).toBe(true);
    expect(r2.failure_fingerprint).toBe(r1.failure_fingerprint);
    expect(await client.drainFailureMemory("s1")).toContain("[Replan Required]");
  });

  it("validates sandbox config and enforces normal vs install shell modes", async () => {
    const invalid = await client.validateSandboxConfig({
      network: { type: "allowlist", domains: [] },
    });
    expect(invalid.valid).toBe(false);

    const blocked = await client.checkCommand("npm install zod");
    expect(blocked.allowed).toBe(false);

    await client.setSandboxMode("install");
    const allowed = await client.checkCommand("npm install zod");
    expect(allowed.allowed).toBe(true);
  });

  it("saves, loads, and offline-replays trajectories with prefix lock", async () => {
    const tracePath = path.join(ws, "trace.jsonl");
    const record = {
      trajectory_id: "tr-demo",
      session_key: "s1",
      task_id: "t1",
      outcome: "failed",
      metadata: {},
      steps: [
        {
          step_index: 0,
          turn_id: "t0",
          model_input_tokens: 100,
          model_output: "read",
          tool_calls: [{ name: "read_file" }],
          tool_results: [{ ok: true }],
          constraints_preserved: ["c1"],
          latency_ms: 5,
          status: "ok",
        },
        {
          step_index: 1,
          turn_id: "t1",
          model_input_tokens: 250,
          model_output: "bad",
          tool_calls: [{ name: "shell_exec" }],
          tool_results: [{ ok: false }],
          constraints_preserved: [],
          latency_ms: 10,
          status: "error",
        },
      ],
    };

    await client.saveTrajectory(tracePath, record);
    const loaded = await client.loadTrajectory(tracePath);
    expect(loaded.trajectory_id).toBe("tr-demo");

    const { diff } = await client.replayTrajectory({
      record: loaded,
      fork_step: 1,
      branch_steps: [
        {
          step_index: 1,
          turn_id: "t1",
          model_input_tokens: 140,
          model_output: "good",
          tool_calls: [{ name: "edit_file" }],
          tool_results: [{ ok: true }],
          constraints_preserved: ["c1"],
          latency_ms: 8,
          status: "ok",
        },
      ],
      replayed_outcome: "passed",
    });
    expect(diff.prefix_reused_steps).toBe(1);
    expect(diff.first_divergence_step).toBe(1);
    expect(diff.token_delta).toBe(-110);
    expect(diff.classification).toBe("improvement");
  });

  it("runs the 4D Rust evaluation suite via RPC", async () => {
    const bundle = (await client.runEval("all", {
      outputDir: path.join(ws, "eval-out"),
      preregistered: false,
    })) as {
      task: { treatment_passed: number; total_tasks: number; savepoint_suite: { all_passed: boolean } };
      safety: { total_replays: number; passed_replays: number; all_passed: boolean };
      trajectory: { score_delta: number; regressions: number };
      context: { treatment_constraint_retention: number; treatment_structural_validity_rate: number };
      scorecard: { diagnostic_score: number; certified_score: number | null };
    };
    expect(bundle.task.savepoint_suite.all_passed).toBe(true);
    expect(bundle.task.treatment_passed).toBe(bundle.task.total_tasks);
    expect(bundle.safety.total_replays).toBe(90);
    expect(bundle.safety.all_passed).toBe(true);
    expect(bundle.trajectory.score_delta).toBeGreaterThan(0);
    expect(bundle.trajectory.regressions).toBe(0);
    expect(bundle.context.treatment_constraint_retention).toBe(1);
    expect(bundle.context.treatment_structural_validity_rate).toBe(1);
    expect(bundle.scorecard.certified_score).toBeNull();
    expect(bundle.scorecard.diagnostic_score).toBeGreaterThan(90);
  });
});
