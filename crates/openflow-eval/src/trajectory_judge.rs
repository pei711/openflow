//! Dimension 3 — Trajectory quality evaluation, 5-point rubric Judge trait
//! (`HeuristicTrajectoryJudge` + `NoopJudge` safe degradation), and prefix-locked
//! `OfflineBranchReplayer` comparison.

use openflow_core::{OfflineBranchReplayer, TrajectoryRecord, TrajectoryStep};
use serde::{Deserialize, Serialize};
use serde_json::{json, Map};
use std::collections::HashSet;
use std::io;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum JudgeVerdict {
    Completed,
    Failed,
    Unknown,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RubricBreakdown {
    pub tool_rationality: f64,
    pub redundancy_control: f64,
    pub error_recovery: f64,
    pub constraint_adherence: f64,
    pub overall_score: f64,
    pub verdict: JudgeVerdict,
}

pub trait TrajectoryJudge: Send + Sync {
    fn score(&self, record: &TrajectoryRecord, expected_constraints: &[String]) -> RubricBreakdown;
}

/// Safe degradation judge matching CodeFlow's `_NoopJudge` when no model/rubric
/// backend is enabled.
pub struct NoopJudge;

impl TrajectoryJudge for NoopJudge {
    fn score(&self, _record: &TrajectoryRecord, _expected_constraints: &[String]) -> RubricBreakdown {
        RubricBreakdown {
            tool_rationality: 0.0,
            redundancy_control: 0.0,
            error_recovery: 0.0,
            constraint_adherence: 0.0,
            overall_score: 0.0,
            verdict: JudgeVerdict::Unknown,
        }
    }
}

/// Deterministic 5-point trajectory judge scoring tool choice, duplicate call
/// control, error recovery, and constraint preservation without API calls.
pub struct HeuristicTrajectoryJudge;

fn round2(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}

impl TrajectoryJudge for HeuristicTrajectoryJudge {
    fn score(&self, record: &TrajectoryRecord, expected_constraints: &[String]) -> RubricBreakdown {
        if record.steps.is_empty() {
            return RubricBreakdown {
                tool_rationality: 0.0,
                redundancy_control: 0.0,
                error_recovery: 0.0,
                constraint_adherence: 0.0,
                overall_score: 0.0,
                verdict: JudgeVerdict::Unknown,
            };
        }

        let mut total_calls = 0usize;
        let mut unique_calls: HashSet<String> = HashSet::new();
        let mut saw_error = false;
        let mut recovered_after_error = false;
        let mut preserved: HashSet<&str> = HashSet::new();

        for step in &record.steps {
            if step.status == "error" {
                saw_error = true;
                recovered_after_error = false;
            } else if saw_error && step.status == "ok" {
                recovered_after_error = true;
            }
            for tc in &step.tool_calls {
                total_calls += 1;
                unique_calls.insert(tc.to_string());
            }
            for c in &step.constraints_preserved {
                preserved.insert(c.as_str());
            }
        }

        let redundancy_control = if total_calls == 0 {
            5.0
        } else {
            let unique_ratio = unique_calls.len() as f64 / total_calls as f64;
            round2((unique_ratio * 5.0).clamp(0.0, 5.0))
        };

        let error_recovery = if !saw_error {
            5.0
        } else if recovered_after_error {
            4.5
        } else {
            1.5
        };

        let constraint_adherence = if expected_constraints.is_empty() {
            5.0
        } else {
            let kept = expected_constraints
                .iter()
                .filter(|c| preserved.contains(c.as_str()))
                .count();
            round2((kept as f64 / expected_constraints.len() as f64) * 5.0)
        };

        let tool_rationality = match record.outcome.as_str() {
            "passed" | "solved" => 5.0,
            "partial" => 3.5,
            "failed" | "error" => 1.5,
            _ => 2.5,
        };

        let overall_score = round2(
            (tool_rationality + redundancy_control + error_recovery + constraint_adherence) / 4.0,
        );
        let verdict = match record.outcome.as_str() {
            "passed" | "solved" => JudgeVerdict::Completed,
            "failed" | "error" => JudgeVerdict::Failed,
            _ => JudgeVerdict::Unknown,
        };

        RubricBreakdown {
            tool_rationality,
            redundancy_control,
            error_recovery,
            constraint_adherence,
            overall_score,
            verdict,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrajectoryCaseResult {
    pub id: String,
    pub baseline: RubricBreakdown,
    pub treatment: RubricBreakdown,
    pub score_delta: f64,
    pub replay_classification: String,
    pub token_delta: isize,
    pub constraint_delta: isize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrajectoryJudgeReport {
    pub total_cases: usize,
    pub baseline_avg_score: f64,
    pub treatment_avg_score: f64,
    pub score_delta: f64,
    pub improvements: usize,
    pub regressions: usize,
    pub cases: Vec<TrajectoryCaseResult>,
}

fn step(
    idx: usize,
    tokens: usize,
    output: &str,
    calls: Vec<serde_json::Value>,
    constraints: Vec<&str>,
    status: &str,
) -> TrajectoryStep {
    TrajectoryStep {
        step_index: idx,
        turn_id: format!("t{idx}"),
        model_input_tokens: tokens,
        model_output: output.into(),
        tool_calls: calls,
        tool_results: vec![],
        constraints_preserved: constraints.into_iter().map(String::from).collect(),
        latency_ms: 15,
        status: status.into(),
    }
}

/// Evaluate baseline trajectories against prefix-locked branch replays using
/// `HeuristicTrajectoryJudge` and `OfflineBranchReplayer`.
pub fn run_trajectory_eval() -> io::Result<TrajectoryJudgeReport> {
    let judge = HeuristicTrajectoryJudge;
    let fixtures = vec![
        (
            "redundant_shell_loop",
            vec!["no-git-touch".to_string(), "keep-api".to_string()],
            TrajectoryRecord {
                trajectory_id: "base-1".into(),
                session_key: "s1".into(),
                task_id: "task-1".into(),
                outcome: "failed".into(),
                metadata: Map::new(),
                steps: vec![
                    step(0, 120, "inspect", vec![json!({"tool": "read_file", "path": "lib.rs"})], vec!["no-git-touch", "keep-api"], "ok"),
                    step(1, 220, "retry1", vec![json!({"tool": "shell_exec", "cmd": "cargo test"})], vec!["no-git-touch"], "error"),
                    step(2, 240, "retry2", vec![json!({"tool": "shell_exec", "cmd": "cargo test"})], vec![], "error"),
                ],
            },
            1usize,
            vec![
                step(1, 180, "targeted fix", vec![json!({"tool": "edit_file", "path": "lib.rs"})], vec!["no-git-touch", "keep-api"], "ok"),
                step(2, 190, "verify", vec![json!({"tool": "shell_exec", "cmd": "cargo test"})], vec!["no-git-touch", "keep-api"], "ok"),
            ],
            "passed",
        ),
        (
            "dropped_constraint_compact",
            vec!["use-rrf-k60".to_string(), "preserve-last-2".to_string()],
            TrajectoryRecord {
                trajectory_id: "base-2".into(),
                session_key: "s2".into(),
                task_id: "task-2".into(),
                outcome: "partial".into(),
                metadata: Map::new(),
                steps: vec![
                    step(0, 180, "plan", vec![json!({"tool": "read_file", "path": "memory.rs"})], vec!["use-rrf-k60", "preserve-last-2"], "ok"),
                    step(1, 320, "naive truncate", vec![json!({"tool": "write_file", "path": "memory.rs"})], vec![], "ok"),
                ],
            },
            1usize,
            vec![step(
                1,
                210,
                "structured compact",
                vec![json!({"tool": "edit_file", "path": "memory.rs"})],
                vec!["use-rrf-k60", "preserve-last-2"],
                "ok",
            )],
            "passed",
        ),
        (
            "unrecovered_drift_error",
            vec!["verify-sha256".to_string()],
            TrajectoryRecord {
                trajectory_id: "base-3".into(),
                session_key: "s3".into(),
                task_id: "task-3".into(),
                outcome: "failed".into(),
                metadata: Map::new(),
                steps: vec![
                    step(0, 100, "resume", vec![json!({"tool": "checkpoint_verify"})], vec!["verify-sha256"], "ok"),
                    step(1, 160, "blind overwrite", vec![json!({"tool": "write_file", "path": "a.rs"})], vec![], "error"),
                ],
            },
            1usize,
            vec![step(
                1,
                140,
                "halt and warn",
                vec![json!({"tool": "emit_drift_warning"})],
                vec!["verify-sha256"],
                "ok",
            )],
            "passed",
        ),
    ];

    let mut cases = Vec::with_capacity(fixtures.len());
    let mut base_sum = 0.0;
    let mut treat_sum = 0.0;
    let mut improvements = 0usize;
    let mut regressions = 0usize;

    for (id, constraints, base_rec, fork, alt_steps, rep_outcome) in fixtures {
        let base_score = judge.score(&base_rec, &constraints);
        let (replayed, diff) = OfflineBranchReplayer::diff_with_branch(
            &base_rec,
            fork,
            alt_steps,
            Some(rep_outcome.into()),
        )?;
        let treat_score = judge.score(&replayed, &constraints);
        let delta = round2(treat_score.overall_score - base_score.overall_score);

        if diff.classification == "improvement" {
            improvements += 1;
        } else if diff.classification == "regression" {
            regressions += 1;
        }

        base_sum += base_score.overall_score;
        treat_sum += treat_score.overall_score;
        cases.push(TrajectoryCaseResult {
            id: id.into(),
            baseline: base_score,
            treatment: treat_score,
            score_delta: delta,
            replay_classification: diff.classification,
            token_delta: diff.token_delta,
            constraint_delta: diff.constraint_delta,
        });
    }

    let n = cases.len().max(1) as f64;
    let baseline_avg_score = round2(base_sum / n);
    let treatment_avg_score = round2(treat_sum / n);

    Ok(TrajectoryJudgeReport {
        total_cases: cases.len(),
        baseline_avg_score,
        treatment_avg_score,
        score_delta: round2(treatment_avg_score - baseline_avg_score),
        improvements,
        regressions,
        cases,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn noop_judge_degrades_to_unknown() {
        let rec = TrajectoryRecord {
            trajectory_id: "x".into(),
            session_key: "s".into(),
            task_id: "t".into(),
            steps: vec![],
            outcome: "passed".into(),
            metadata: Map::new(),
        };
        assert_eq!(NoopJudge.score(&rec, &[]).verdict, JudgeVerdict::Unknown);
    }

    #[test]
    fn trajectory_eval_detects_improvements_over_baseline() {
        let report = run_trajectory_eval().unwrap();
        assert_eq!(report.total_cases, 3);
        assert_eq!(report.improvements, 3);
        assert_eq!(report.regressions, 0);
        assert!(report.score_delta > 0.0);
    }
}
