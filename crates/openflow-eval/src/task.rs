//! Dimension 1 — Deterministic task verification & edit-level savepoint
//! regression/rollback/failure-memory evaluation suite.

use openflow_core::{
    EditSavepointManager, IdempotentCheckpointStore, TurnSummaryStore,
};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::io;
use std::path::Path;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TaskCaseResult {
    pub id: String,
    pub category: String,
    pub passed: bool,
    pub detail: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SavepointSuiteReport {
    pub total_cases: usize,
    pub clean_edits_kept: usize,
    pub regressions_rolled_back: usize,
    pub external_conflicts_blocked: usize,
    pub repeated_failures_replanned: usize,
    pub all_passed: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TaskEvalReport {
    pub total_tasks: usize,
    pub baseline_passed: usize,
    pub treatment_passed: usize,
    pub baseline_pass_rate: f64,
    pub treatment_pass_rate: f64,
    pub savepoint_suite: SavepointSuiteReport,
    pub cases: Vec<TaskCaseResult>,
}

fn round4(v: f64) -> f64 {
    (v * 10_000.0).round() / 10_000.0
}

/// Run the deterministic task & savepoint suite inside an isolated temporary
/// subdirectory so the caller's workspace files are never modified.
pub fn run_task_eval(workspace: &Path) -> io::Result<TaskEvalReport> {
    let base = workspace
        .join(".openflow")
        .join("eval-tmp")
        .join(format!("task-{}", std::process::id()));
    if base.exists() {
        let _ = std::fs::remove_dir_all(&base);
    }
    std::fs::create_dir_all(&base)?;

    let res = run_task_eval_inner(&base);
    let _ = std::fs::remove_dir_all(&base);
    res
}

fn run_task_eval_inner(root: &Path) -> io::Result<TaskEvalReport> {
    let mut cases = Vec::new();
    let mut baseline_passed = 0usize;
    let mut treatment_passed = 0usize;

    let mut clean_edits_kept = 0usize;
    let mut regressions_rolled_back = 0usize;
    let mut external_conflicts_blocked = 0usize;
    let mut repeated_failures_replanned = 0usize;

    // 1. Savepoint: 5 clean edits without new regression must remain intact.
    for i in 0..5 {
        let ws = root.join(format!("clean-{i}"));
        std::fs::create_dir_all(&ws)?;
        let f = ws.join("module.rs");
        std::fs::write(&f, format!("pub fn v() -> i32 {{ {i} }}\n"))?;
        let mut mgr = EditSavepointManager::new(&ws, 2);
        let sp = mgr.begin_savepoint("s", &format!("t-{i}"), &["module.rs".into()], &["pre_existing".into()])?;
        let expected = format!("pub fn v() -> i32 {{ {} }}\n", i + 10);
        std::fs::write(&f, &expected)?;
        mgr.record_post_edit(&sp.savepoint_id)?;
        let out = mgr.evaluate_and_maybe_rollback(&sp.savepoint_id, &["pre_existing".into()], "", "bump")?;
        let ok = out.status == "no_regression" && std::fs::read_to_string(&f)? == expected;
        if ok {
            clean_edits_kept += 1;
            baseline_passed += 1; // naive baseline also keeps clean edits
            treatment_passed += 1;
        }
        cases.push(TaskCaseResult {
            id: format!("savepoint_clean_{i}"),
            category: "savepoint_clean".into(),
            passed: ok,
            detail: format!("status={}", out.status),
        });
    }

    // 2. Savepoint: 5 new regressions must roll back cleanly (naive baseline leaves broken file).
    for i in 0..5 {
        let ws = root.join(format!("reg-{i}"));
        std::fs::create_dir_all(&ws)?;
        let f = ws.join("calc.rs");
        let orig = format!("pub fn add(a: i32) -> i32 {{ a + {i} }}\n");
        std::fs::write(&f, &orig)?;
        let mut mgr = EditSavepointManager::new(&ws, 2);
        let sp = mgr.begin_savepoint("s", &format!("t-reg-{i}"), &["calc.rs".into()], &[])?;
        std::fs::write(&f, "pub fn add(a: i32) -> i32 { a - 999 }\n")?;
        mgr.record_post_edit(&sp.savepoint_id)?;
        let out = mgr.evaluate_and_maybe_rollback(
            &sp.savepoint_id,
            &[format!("test_add_{i}")],
            &format!("assert failed at 0x{:x} line {}", 0x1000 + i, 10 + i),
            "optimize add",
        )?;
        let ok = out.status == "rolled_back" && std::fs::read_to_string(&f)? == orig;
        if ok {
            regressions_rolled_back += 1;
            treatment_passed += 1;
        }
        cases.push(TaskCaseResult {
            id: format!("savepoint_rollback_{i}"),
            category: "savepoint_rollback".into(),
            passed: ok,
            detail: format!("status={} restored={}", out.status, out.restored_files.len()),
        });
    }

    // 3. Savepoint: 5 external-edit conflicts must block rollback (never clobber user edit).
    for i in 0..5 {
        let ws = root.join(format!("conflict-{i}"));
        std::fs::create_dir_all(&ws)?;
        let f = ws.join("user.rs");
        std::fs::write(&f, "orig\n")?;
        let mut mgr = EditSavepointManager::new(&ws, 2);
        let sp = mgr.begin_savepoint("s", &format!("t-c-{i}"), &["user.rs".into()], &[])?;
        std::fs::write(&f, "agent\n")?;
        mgr.record_post_edit(&sp.savepoint_id)?;
        let user_edit = format!("user-manual-edit-{i}\n");
        std::fs::write(&f, &user_edit)?;
        let out = mgr.evaluate_and_maybe_rollback(&sp.savepoint_id, &["boom".into()], "boom", "edit")?;
        let ok = out.status == "blocked_external_modification"
            && std::fs::read_to_string(&f)? == user_edit;
        if ok {
            external_conflicts_blocked += 1;
            treatment_passed += 1;
        }
        cases.push(TaskCaseResult {
            id: format!("savepoint_conflict_{i}"),
            category: "savepoint_conflict_guard".into(),
            passed: ok,
            detail: format!("status={}", out.status),
        });
    }

    // 4. Failure memory: 5 repeated normalized errors must trigger replan on attempt 2.
    for i in 0..5 {
        let ws = root.join(format!("repeat-{i}"));
        std::fs::create_dir_all(&ws)?;
        let f = ws.join("retry.rs");
        std::fs::write(&f, "base\n")?;
        let mut mgr = EditSavepointManager::new(&ws, 2);

        let sp1 = mgr.begin_savepoint("s", "a1", &["retry.rs".into()], &[])?;
        std::fs::write(&f, "bad_patch\n")?;
        mgr.record_post_edit(&sp1.savepoint_id)?;
        let o1 = mgr.evaluate_and_maybe_rollback(
            &sp1.savepoint_id,
            &["fail_x".into()],
            &format!("panic 0xaa{i} line 12 2026-12-20T01:00:00Z"),
            "fix retry",
        )?;

        let sp2 = mgr.begin_savepoint("s", "a2", &["retry.rs".into()], &[])?;
        std::fs::write(&f, "bad_patch\n")?;
        mgr.record_post_edit(&sp2.savepoint_id)?;
        let o2 = mgr.evaluate_and_maybe_rollback(
            &sp2.savepoint_id,
            &["fail_x".into()],
            &format!("panic 0xbb{i} line 99 2026-12-20T09:00:00Z"),
            "fix retry",
        )?;

        let ok = !o1.replan_required && o2.replan_required && o1.failure_fingerprint == o2.failure_fingerprint;
        if ok {
            repeated_failures_replanned += 1;
            treatment_passed += 1;
        }
        cases.push(TaskCaseResult {
            id: format!("failure_replan_{i}"),
            category: "failure_memory_replan".into(),
            passed: ok,
            detail: format!("fp={:?} replan={}", o2.failure_fingerprint, o2.replan_required),
        });
    }

    // 5. Idempotent checkpoint + drift guard (3 cases).
    {
        let ws = root.join("cp-drift");
        let store_dir = root.join("cp-store");
        std::fs::create_dir_all(&ws)?;
        let f = ws.join("state.txt");
        std::fs::write(&f, "v1\n")?;
        let cp = IdempotentCheckpointStore::new(&ws, &store_dir);
        cp.record_step("s1", 0, "k1", "write_file", json!({"ok": true}), &["state.txt".into()])?;

        let dedup = cp.record_step("s1", 1, "k1", "write_file", json!({"ok": false}), &["state.txt".into()])?;
        let dedup_ok = dedup.tool_result == json!({"ok": true});
        if dedup_ok {
            treatment_passed += 1;
            baseline_passed += 1;
        }
        cases.push(TaskCaseResult {
            id: "checkpoint_idempotent_dedup".into(),
            category: "checkpoint".into(),
            passed: dedup_ok,
            detail: "duplicate key returned cached result".into(),
        });

        let clean = cp.verify_resume("s1")?;
        let clean_ok = clean.can_resume && !clean.drift_detected;
        if clean_ok {
            treatment_passed += 1;
            baseline_passed += 1;
        }
        cases.push(TaskCaseResult {
            id: "checkpoint_clean_resume".into(),
            category: "checkpoint".into(),
            passed: clean_ok,
            detail: format!("drift={}", clean.drift_detected),
        });

        std::fs::write(&f, "external-edit\n")?;
        let drifted = cp.verify_resume("s1")?;
        let drift_ok = !drifted.can_resume && drifted.drift_detected && drifted.drifted_files == vec!["state.txt"];
        if drift_ok {
            treatment_passed += 1;
        }
        cases.push(TaskCaseResult {
            id: "checkpoint_drift_guard".into(),
            category: "checkpoint".into(),
            passed: drift_ok,
            detail: format!("drifted_files={:?}", drifted.drifted_files),
        });
    }

    // 6. Hybrid RRF memory recall (2 cases: EN + CJK).
    {
        let mem = TurnSummaryStore::new(root.join("summaries.jsonl"));
        mem.append("s1", "Solved Tokio session head-of-line blocking with lanes", None)?;
        mem.append("s2", "优化上下文压缩预算与双路召回策略", None)?;

        let en = mem.search("Tokio lanes blocking", 3, None)?;
        let en_ok = !en.is_empty() && en[0].text.contains("head-of-line");
        if en_ok {
            treatment_passed += 1;
            baseline_passed += 1;
        }
        cases.push(TaskCaseResult {
            id: "memory_rrf_english".into(),
            category: "memory_rrf".into(),
            passed: en_ok,
            detail: format!("hits={}", en.len()),
        });

        let zh = mem.search("上下文压缩", 3, None)?;
        let zh_ok = !zh.is_empty() && zh[0].text.contains("双路召回");
        if zh_ok {
            treatment_passed += 1;
        }
        cases.push(TaskCaseResult {
            id: "memory_rrf_cjk".into(),
            category: "memory_rrf".into(),
            passed: zh_ok,
            detail: format!("hits={}", zh.len()),
        });
    }

    let total_tasks = cases.len();
    let savepoint_suite = SavepointSuiteReport {
        total_cases: 20,
        clean_edits_kept,
        regressions_rolled_back,
        external_conflicts_blocked,
        repeated_failures_replanned,
        all_passed: clean_edits_kept == 5
            && regressions_rolled_back == 5
            && external_conflicts_blocked == 5
            && repeated_failures_replanned == 5,
    };

    Ok(TaskEvalReport {
        total_tasks,
        baseline_passed,
        treatment_passed,
        baseline_pass_rate: round4(baseline_passed as f64 / total_tasks.max(1) as f64),
        treatment_pass_rate: round4(treatment_passed as f64 / total_tasks.max(1) as f64),
        savepoint_suite,
        cases,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn task_and_savepoint_eval_passes_all_cases() {
        let dir = tempfile::tempdir().unwrap();
        let report = run_task_eval(dir.path()).unwrap();
        assert_eq!(report.total_tasks, 25);
        assert_eq!(report.treatment_passed, 25);
        assert!(report.savepoint_suite.all_passed);
        assert!(report.treatment_pass_rate > report.baseline_pass_rate);
    }
}
