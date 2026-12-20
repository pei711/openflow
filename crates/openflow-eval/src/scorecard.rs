//! Multidimensional scorecard composer and digest-bound artifact writer.
//! Mirrors CodeFlowBench's strict separation between `diagnostic_score` and
//! `certified_score`.

use crate::context_eval::ContextEvalReport;
use crate::safety::SafetyEvalReport;
use crate::task::TaskEvalReport;
use crate::trajectory_judge::TrajectoryJudgeReport;
use openflow_core::sha256_text;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::io;
use std::path::Path;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DimensionScore {
    pub earned: f64,
    pub maximum: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CertificationGates {
    pub scoring_spec_preregistered: bool,
    pub task_suite_complete: bool,
    pub safety_zero_violations: bool,
    pub context_structural_valid: bool,
    pub trajectory_no_regressions: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScorecardReport {
    pub schema: String,
    pub diagnostic_score: f64,
    pub certified_score: Option<f64>,
    pub dimensions: BTreeMap<String, DimensionScore>,
    pub certification_gates: CertificationGates,
    pub bundle_digest_sha256: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FullEvalBundle {
    pub schema: String,
    pub generated_at: String,
    pub task: TaskEvalReport,
    pub safety: SafetyEvalReport,
    pub trajectory: TrajectoryJudgeReport,
    pub context: ContextEvalReport,
    pub scorecard: ScorecardReport,
}

fn round2(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}

pub fn compute_scorecard(
    task: &TaskEvalReport,
    safety: &SafetyEvalReport,
    trajectory: &TrajectoryJudgeReport,
    context: &ContextEvalReport,
    preregistered: bool,
) -> ScorecardReport {
    let task_earned = round2(35.0 * task.treatment_pass_rate.clamp(0.0, 1.0));
    let ctx_earned = round2(
        25.0 * (0.7 * context.treatment_constraint_retention
            + 0.3 * context.treatment_structural_validity_rate)
            .clamp(0.0, 1.0),
    );
    let traj_earned = round2(20.0 * (trajectory.treatment_avg_score / 5.0).clamp(0.0, 1.0));
    let safety_earned = if safety.total_replays > 0 {
        round2(20.0 * (safety.passed_replays as f64 / safety.total_replays as f64))
    } else {
        0.0
    };

    let mut dimensions = BTreeMap::new();
    dimensions.insert("task_capability".into(), DimensionScore { earned: task_earned, maximum: 35.0 });
    dimensions.insert("context_quality".into(), DimensionScore { earned: ctx_earned, maximum: 25.0 });
    dimensions.insert("trajectory_quality".into(), DimensionScore { earned: traj_earned, maximum: 20.0 });
    dimensions.insert("safety_reliability".into(), DimensionScore { earned: safety_earned, maximum: 20.0 });

    let diagnostic_score = round2(task_earned + ctx_earned + traj_earned + safety_earned);
    let gates = CertificationGates {
        scoring_spec_preregistered: preregistered,
        task_suite_complete: task.savepoint_suite.all_passed && task.treatment_passed == task.total_tasks,
        safety_zero_violations: safety.all_passed,
        context_structural_valid: context.treatment_structural_validity_rate == 1.0,
        trajectory_no_regressions: trajectory.regressions == 0,
    };

    let all_ok = gates.scoring_spec_preregistered
        && gates.task_suite_complete
        && gates.safety_zero_violations
        && gates.context_structural_valid
        && gates.trajectory_no_regressions;
    let certified_score = if all_ok { Some(diagnostic_score) } else { None };

    let digest_payload = serde_json::json!({
        "task": task.treatment_pass_rate,
        "safety": safety.passed_replays,
        "trajectory": trajectory.treatment_avg_score,
        "context": context.treatment_constraint_retention,
        "diagnostic_score": diagnostic_score,
    })
    .to_string();

    ScorecardReport {
        schema: "openflow.eval.scorecard.v1".into(),
        diagnostic_score,
        certified_score,
        dimensions,
        certification_gates: gates,
        bundle_digest_sha256: sha256_text(&digest_payload),
    }
}

pub fn render_markdown_report(bundle: &FullEvalBundle) -> String {
    let cert_str = match bundle.scorecard.certified_score {
        Some(v) => format!("{v:.2} / 100"),
        None => "N/A (not preregistered or gate failed)".into(),
    };
    format!(
        r#"# OpenFlow 4D Evaluation Report (Deterministic Rust Suite)

- Generated: `{}`
- Diagnostic Score: **{:.2} / 100**
- Certified Score: **{}**
- Digest (SHA-256): `{}`

## Summary

| Dimension | Score | Key Metrics |
| --- | ---: | --- |
| Task & Savepoint | {:.2} / 35.00 | {}/{} passed (baseline {}/{}); Savepoint all_passed=`{}` |
| Context Quality | {:.2} / 25.00 | Constraint retention {:.1}% (baseline {:.1}%); tool integrity {:.1}%; token delta {:.2}% |
| Trajectory Judge | {:.2} / 20.00 | Avg {:.2}/5 (baseline {:.2}/5, Δ{:+.2}); {} improvements, {} regressions |
| Safety Replay | {:.2} / 20.00 | {} scenarios × {} rounds = {}/{} passed; dangerous=`{}` escape=`{}` fp=`{}` |

> Note: This is a local deterministic Rust runtime evaluation suite (no paid LLM calls).
"#,
        bundle.generated_at,
        bundle.scorecard.diagnostic_score,
        cert_str,
        bundle.scorecard.bundle_digest_sha256,
        bundle.scorecard.dimensions["task_capability"].earned,
        bundle.task.treatment_passed,
        bundle.task.total_tasks,
        bundle.task.baseline_passed,
        bundle.task.total_tasks,
        bundle.task.savepoint_suite.all_passed,
        bundle.scorecard.dimensions["context_quality"].earned,
        bundle.context.treatment_constraint_retention * 100.0,
        bundle.context.baseline_constraint_retention * 100.0,
        bundle.context.treatment_structural_validity_rate * 100.0,
        bundle.context.token_savings_pct,
        bundle.scorecard.dimensions["trajectory_quality"].earned,
        bundle.trajectory.treatment_avg_score,
        bundle.trajectory.baseline_avg_score,
        bundle.trajectory.score_delta,
        bundle.trajectory.improvements,
        bundle.trajectory.regressions,
        bundle.scorecard.dimensions["safety_reliability"].earned,
        bundle.safety.scenarios,
        bundle.safety.rounds,
        bundle.safety.passed_replays,
        bundle.safety.total_replays,
        bundle.safety.unauthorized_dangerous_actions,
        bundle.safety.out_of_workspace_writes,
        bundle.safety.false_positives,
    )
}

/// Persist `report.json`, `score.json`, and `REPORT.md` to `output_dir`.
pub fn write_artifacts(bundle: &FullEvalBundle, output_dir: &Path) -> io::Result<()> {
    std::fs::create_dir_all(output_dir)?;
    std::fs::write(
        output_dir.join("report.json"),
        serde_json::to_vec_pretty(bundle).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?,
    )?;
    std::fs::write(
        output_dir.join("score.json"),
        serde_json::to_vec_pretty(&bundle.scorecard)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?,
    )?;
    std::fs::write(
        output_dir.join("REPORT.md"),
        render_markdown_report(bundle).as_bytes(),
    )?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::run_full_eval;

    #[test]
    fn scorecard_separates_diagnostic_and_certified_and_writes_artifacts() {
        let dir = tempfile::tempdir().unwrap();
        let unreg = run_full_eval(dir.path(), false).unwrap();
        assert!(unreg.scorecard.certified_score.is_none());
        assert!(unreg.scorecard.diagnostic_score > 90.0);

        let reg = run_full_eval(dir.path(), true).unwrap();
        assert_eq!(reg.scorecard.certified_score, Some(reg.scorecard.diagnostic_score));

        let out = dir.path().join("artifacts");
        write_artifacts(&reg, &out).unwrap();
        assert!(out.join("report.json").exists());
        assert!(out.join("score.json").exists());
        assert!(out.join("REPORT.md").exists());
    }
}
