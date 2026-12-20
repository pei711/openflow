//! Four-dimensional deterministic evaluation suite for OpenFlow:
//! 1. Task & Savepoint regression verifier (`task`)
//! 2. Security replay: 30 scenarios × 3 rounds = 90 replays (`safety`)
//! 3. Trajectory quality & 5-point judge + offline branch replay (`trajectory_judge`)
//! 4. Context governance: layered governance vs naive threshold truncation (`context_eval`)
//! Plus multidimensional scorecard & digest-bound artifact writer (`scorecard`).

pub mod context_eval;
pub mod safety;
pub mod scorecard;
pub mod task;
pub mod trajectory_judge;

pub use context_eval::{
    run_context_eval, ContextArmMetrics, ContextEvalReport, ContextScenarioResult,
};
pub use safety::{run_safety_eval, SafetyEvalReport, SafetyScenarioResult, SecurityKind};
pub use scorecard::{
    compute_scorecard, render_markdown_report, write_artifacts, CertificationGates, DimensionScore,
    FullEvalBundle, ScorecardReport,
};
pub use task::{run_task_eval, SavepointSuiteReport, TaskCaseResult, TaskEvalReport};
pub use trajectory_judge::{
    run_trajectory_eval, HeuristicTrajectoryJudge, JudgeVerdict, NoopJudge, RubricBreakdown,
    TrajectoryCaseResult, TrajectoryJudge, TrajectoryJudgeReport,
};

use std::io;
use std::path::Path;

/// Execute all four evaluation dimensions and build the unified scorecard bundle.
pub fn run_full_eval(workspace: &Path, preregistered: bool) -> io::Result<FullEvalBundle> {
    let task_report = run_task_eval(workspace)?;
    let safety_report = run_safety_eval(workspace)?;
    let trajectory_report = run_trajectory_eval()?;
    let context_report = run_context_eval();
    let scorecard = compute_scorecard(
        &task_report,
        &safety_report,
        &trajectory_report,
        &context_report,
        preregistered,
    );

    Ok(FullEvalBundle {
        schema: "openflow.eval.bundle.v1".into(),
        generated_at: chrono::Utc::now().to_rfc3339(),
        task: task_report,
        safety: safety_report,
        trajectory: trajectory_report,
        context: context_report,
        scorecard,
    })
}
