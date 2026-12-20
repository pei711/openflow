//! Structured JSONL trajectory recording and offline prefix-locked branch
//! replay for pinpointing regressions without re-running upstream prefixes.

use crate::path_util::atomic_write_bytes;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::io;
use std::path::Path;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct TrajectoryStep {
    pub step_index: usize,
    pub turn_id: String,
    pub model_input_tokens: usize,
    pub model_output: String,
    #[serde(default)]
    pub tool_calls: Vec<Value>,
    #[serde(default)]
    pub tool_results: Vec<Value>,
    #[serde(default)]
    pub constraints_preserved: Vec<String>,
    #[serde(default)]
    pub latency_ms: u64,
    #[serde(default = "default_status")]
    pub status: String,
}

fn default_status() -> String {
    "ok".into()
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct TrajectoryRecord {
    pub trajectory_id: String,
    pub session_key: String,
    pub task_id: String,
    #[serde(default)]
    pub steps: Vec<TrajectoryStep>,
    #[serde(default = "default_outcome")]
    pub outcome: String,
    #[serde(default)]
    pub metadata: Map<String, Value>,
}

fn default_outcome() -> String {
    "unknown".into()
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ToolDiffEntry {
    pub step_index: usize,
    pub original_tools: Vec<Value>,
    pub replayed_tools: Vec<Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct BranchReplayDiff {
    pub fork_step: usize,
    pub prefix_reused_steps: usize,
    pub first_divergence_step: Option<usize>,
    pub tool_diffs: Vec<ToolDiffEntry>,
    pub token_delta: isize,
    pub constraint_delta: isize,
    pub original_outcome: String,
    pub replayed_outcome: String,
    pub classification: String,
}

pub struct TrajectoryRecorder {
    record: TrajectoryRecord,
}

impl TrajectoryRecorder {
    pub fn new(
        trajectory_id: impl Into<String>,
        session_key: impl Into<String>,
        task_id: impl Into<String>,
    ) -> Self {
        Self {
            record: TrajectoryRecord {
                trajectory_id: trajectory_id.into(),
                session_key: session_key.into(),
                task_id: task_id.into(),
                steps: Vec::new(),
                outcome: "unknown".into(),
                metadata: Map::new(),
            },
        }
    }

    pub fn record_step(&mut self, step: TrajectoryStep) {
        self.record.steps.push(step);
    }

    pub fn finalize(&mut self, outcome: impl Into<String>) -> &TrajectoryRecord {
        self.record.outcome = outcome.into();
        &self.record
    }

    pub fn record(&self) -> &TrajectoryRecord {
        &self.record
    }

    pub fn save_record(record: &TrajectoryRecord, path: &Path) -> io::Result<()> {
        let header = serde_json::json!({
            "type": "header",
            "trajectory_id": record.trajectory_id,
            "session_key": record.session_key,
            "task_id": record.task_id,
            "outcome": record.outcome,
            "metadata": record.metadata,
        });
        let mut lines = vec![serde_json::to_string(&header)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?];

        for step in &record.steps {
            let mut val = serde_json::to_value(step)
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
            if let Some(obj) = val.as_object_mut() {
                obj.insert("type".into(), Value::String("step".into()));
            }
            lines.push(serde_json::to_string(&val)
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?);
        }
        atomic_write_bytes(path, format!("{}\n", lines.join("\n")).as_bytes())
    }

    pub fn save(&self, path: &Path) -> io::Result<()> {
        Self::save_record(&self.record, path)
    }

    pub fn load(path: &Path) -> io::Result<TrajectoryRecord> {
        let raw = std::fs::read_to_string(path)?;
        let lines: Vec<&str> = raw.lines().filter(|l| !l.trim().is_empty()).collect();
        if lines.is_empty() {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "empty trajectory file"));
        }
        let header: Value = serde_json::from_str(lines[0])
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        if header.get("type").and_then(Value::as_str) != Some("header") {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "invalid trajectory header"));
        }

        let mut steps = Vec::new();
        for line in &lines[1..] {
            let mut item: Value = serde_json::from_str(line)
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
            if let Some(obj) = item.as_object_mut() {
                obj.remove("type");
            }
            let step: TrajectoryStep = serde_json::from_value(item)
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
            steps.push(step);
        }

        Ok(TrajectoryRecord {
            trajectory_id: header
                .get("trajectory_id")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string(),
            session_key: header
                .get("session_key")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string(),
            task_id: header
                .get("task_id")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string(),
            outcome: header
                .get("outcome")
                .and_then(Value::as_str)
                .unwrap_or("unknown")
                .to_string(),
            metadata: header
                .get("metadata")
                .and_then(Value::as_object)
                .cloned()
                .unwrap_or_default(),
            steps,
        })
    }
}

fn outcome_rank(outcome: &str) -> i32 {
    match outcome {
        "failed" | "error" => 0,
        "partial" => 2,
        "passed" | "solved" => 3,
        _ => 1,
    }
}

fn classify_outcome(original: &str, replayed: &str, token_delta: isize, constraint_delta: isize) -> String {
    let orig_r = outcome_rank(original);
    let rep_r = outcome_rank(replayed);
    if rep_r > orig_r {
        return "improvement".into();
    }
    if rep_r < orig_r {
        return "regression".into();
    }
    if constraint_delta > 0 || (constraint_delta == 0 && token_delta < 0) {
        return "improvement".into();
    }
    if constraint_delta < 0 {
        return "regression".into();
    }
    "equivalent".into()
}

fn step_diverged(orig: &TrajectoryStep, replayed: &TrajectoryStep) -> bool {
    orig.tool_calls != replayed.tool_calls
        || orig.model_output != replayed.model_output
        || orig.status != replayed.status
        || orig.constraints_preserved != replayed.constraints_preserved
}

pub struct OfflineBranchReplayer;

impl OfflineBranchReplayer {
    /// Lock prefix `[0..fork_step)`, apply `branch_steps` starting at `fork_step`,
    /// and compute divergence + token/constraint deltas.
    pub fn diff_with_branch(
        original: &TrajectoryRecord,
        fork_step: usize,
        branch_steps: Vec<TrajectoryStep>,
        replayed_outcome: Option<String>,
    ) -> io::Result<(TrajectoryRecord, BranchReplayDiff)> {
        if fork_step > original.steps.len() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("fork_step={fork_step} out of range [0, {}]", original.steps.len()),
            ));
        }

        let mut replayed_steps: Vec<TrajectoryStep> = original.steps[..fork_step].to_vec();
        replayed_steps.extend(branch_steps);

        let mut first_divergence = None;
        let mut tool_diffs = Vec::new();
        for (orig, rep) in original.steps[fork_step..]
            .iter()
            .zip(replayed_steps[fork_step..].iter())
        {
            if first_divergence.is_none() && step_diverged(orig, rep) {
                first_divergence = Some(orig.step_index);
            }
            if orig.tool_calls != rep.tool_calls {
                tool_diffs.push(ToolDiffEntry {
                    step_index: orig.step_index,
                    original_tools: orig.tool_calls.clone(),
                    replayed_tools: rep.tool_calls.clone(),
                });
            }
        }

        let orig_tokens: usize = original.steps.iter().map(|s| s.model_input_tokens).sum();
        let rep_tokens: usize = replayed_steps.iter().map(|s| s.model_input_tokens).sum();
        let token_delta = rep_tokens as isize - orig_tokens as isize;

        let orig_c: usize = original.steps.iter().map(|s| s.constraints_preserved.len()).sum();
        let rep_c: usize = replayed_steps.iter().map(|s| s.constraints_preserved.len()).sum();
        let constraint_delta = rep_c as isize - orig_c as isize;

        let rep_outcome = replayed_outcome.unwrap_or_else(|| original.outcome.clone());
        let classification =
            classify_outcome(&original.outcome, &rep_outcome, token_delta, constraint_delta);

        let diff = BranchReplayDiff {
            fork_step,
            prefix_reused_steps: fork_step,
            first_divergence_step: first_divergence,
            tool_diffs,
            token_delta,
            constraint_delta,
            original_outcome: original.outcome.clone(),
            replayed_outcome: rep_outcome.clone(),
            classification,
        };

        let replayed = TrajectoryRecord {
            trajectory_id: format!("{}-branch-{fork_step}", original.trajectory_id),
            session_key: original.session_key.clone(),
            task_id: original.task_id.clone(),
            steps: replayed_steps,
            outcome: rep_outcome,
            metadata: original.metadata.clone(),
        };

        Ok((replayed, diff))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn jsonl_round_trip_and_branch_replay_classification() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("trace.jsonl");

        let mut rec = TrajectoryRecorder::new("tr-1", "sess-1", "task-1");
        rec.record_step(TrajectoryStep {
            step_index: 0,
            turn_id: "t0".into(),
            model_input_tokens: 100,
            model_output: "inspect".into(),
            tool_calls: vec![json!({"name": "read_file"})],
            tool_results: vec![json!({"ok": true})],
            constraints_preserved: vec!["no-git-touch".into()],
            latency_ms: 12,
            status: "ok".into(),
        });
        rec.record_step(TrajectoryStep {
            step_index: 1,
            turn_id: "t1".into(),
            model_input_tokens: 300,
            model_output: "bad patch".into(),
            tool_calls: vec![json!({"name": "shell_exec"})],
            tool_results: vec![json!({"exit_code": 1})],
            constraints_preserved: vec![],
            latency_ms: 40,
            status: "error".into(),
        });
        rec.finalize("failed");
        rec.save(&path).unwrap();

        let loaded = TrajectoryRecorder::load(&path).unwrap();
        assert_eq!(&loaded, rec.record());

        let alt_step = TrajectoryStep {
            step_index: 1,
            turn_id: "t1".into(),
            model_input_tokens: 200,
            model_output: "clean patch".into(),
            tool_calls: vec![json!({"name": "edit_file"})],
            tool_results: vec![json!({"ok": true})],
            constraints_preserved: vec!["no-git-touch".into()],
            latency_ms: 25,
            status: "ok".into(),
        };

        let (replayed, diff) =
            OfflineBranchReplayer::diff_with_branch(&loaded, 1, vec![alt_step], Some("passed".into()))
                .unwrap();
        assert_eq!(replayed.steps.len(), 2);
        assert_eq!(diff.prefix_reused_steps, 1);
        assert_eq!(diff.first_divergence_step, Some(1));
        assert_eq!(diff.tool_diffs.len(), 1);
        assert_eq!(diff.token_delta, -100);
        assert_eq!(diff.constraint_delta, 1);
        assert_eq!(diff.classification, "improvement");
    }
}
