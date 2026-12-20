//! Edit-level savepoints, regression-only rollback, external edit conflict guard,
//! and normalized failure-fingerprint memory to break retry loops.

use crate::path_util::{normalize_rel, resolve_contained, sha256_text};
use regex::Regex;
use serde::{Deserialize, Serialize};
use similar::TextDiff;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::io;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use uuid::Uuid;

fn normalize_regexes() -> &'static (Regex, Regex, Regex, Regex) {
    static RE: OnceLock<(Regex, Regex, Regex, Regex)> = OnceLock::new();
    RE.get_or_init(|| {
        (
            Regex::new(r"\b\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})?\b").unwrap(),
            Regex::new(r"0x[0-9a-fA-F]+").unwrap(),
            Regex::new(r"(?i)\bline\s+\d+\b").unwrap(),
            Regex::new(r"(?:[A-Za-z]:)?(?:[/\\][^/\\\s]+)*[/\\](?:tmp|temp|pytest-[^/\\\s]+)[/\\][^\s:]+").unwrap(),
        )
    })
}

/// Strip volatile timestamps, hex pointers, line numbers, and temp paths so
/// identical failures produce stable error hashes across retries.
pub fn normalize_error_text(error_output: &str) -> String {
    let text = error_output.trim();
    if text.is_empty() {
        return String::new();
    }
    let (ts_re, hex_re, line_re, tmp_re) = normalize_regexes();
    let text = ts_re.replace_all(text, "<TS>");
    let text = hex_re.replace_all(&text, "<ADDR>");
    let text = line_re.replace_all(&text, "line <N>");
    let text = tmp_re.replace_all(&text, "<TMP_PATH>");
    text.lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .collect::<Vec<_>>()
        .join("\n")
}

/// Compute a stable 16-hex failure fingerprint from `(goal, patch_hash, error_hash)`.
pub fn compute_failure_fingerprint(goal: &str, patch_hash: &str, error_hash: &str) -> String {
    let input = format!("{}\0{}\0{}", goal.trim(), patch_hash, error_hash);
    sha256_text(&input)[..16].to_string()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FileSnapshot {
    pub rel_path: String,
    pub existed: bool,
    pub original_content: Option<String>,
    pub original_hash: Option<String>,
    pub post_edit_hash: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EditSavepoint {
    pub savepoint_id: String,
    pub session_key: String,
    pub turn_id: String,
    pub baseline_failures: BTreeSet<String>,
    pub snapshots: BTreeMap<String, FileSnapshot>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FailureRecord {
    pub fingerprint: String,
    pub patch_hash: String,
    pub error_hash: String,
    pub new_regressions: Vec<String>,
    pub patch_summary: String,
    pub error_summary: String,
    pub attempts: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RollbackOutcome {
    pub status: String,
    pub new_regressions: Vec<String>,
    pub restored_files: Vec<String>,
    pub conflict_files: Vec<String>,
    pub failure_fingerprint: Option<String>,
    pub replan_required: bool,
    pub failure_memory_block: String,
}

pub struct EditSavepointManager {
    workspace_root: PathBuf,
    repeat_threshold: usize,
    savepoints: HashMap<String, EditSavepoint>,
    failure_records: HashMap<String, HashMap<String, FailureRecord>>,
    pending_failure_memory: HashMap<String, Vec<String>>,
}

impl EditSavepointManager {
    pub fn new(workspace_root: impl Into<PathBuf>, repeat_threshold: usize) -> Self {
        Self {
            workspace_root: workspace_root.into(),
            repeat_threshold: repeat_threshold.max(1),
            savepoints: HashMap::new(),
            failure_records: HashMap::new(),
            pending_failure_memory: HashMap::new(),
        }
    }

    fn read_current(&self, rel_path: &str) -> io::Result<(bool, Option<String>, Option<String>)> {
        let (full, _) = resolve_contained(&self.workspace_root, Path::new(rel_path))?;
        if !full.exists() || !full.is_file() {
            return Ok((false, None, None));
        }
        let content = std::fs::read_to_string(&full)?;
        let digest = sha256_text(&content);
        Ok((true, Some(content), Some(digest)))
    }

    /// Snapshot target files and test baseline before mutating edits run.
    pub fn begin_savepoint(
        &mut self,
        session_key: impl Into<String>,
        turn_id: impl Into<String>,
        target_files: &[String],
        baseline_failures: &[String],
    ) -> io::Result<EditSavepoint> {
        let mut snapshots = BTreeMap::new();
        for item in target_files {
            let rel = normalize_rel(Path::new(item), &self.workspace_root)?;
            let (existed, original_content, original_hash) = self.read_current(&rel)?;
            snapshots.insert(
                rel.clone(),
                FileSnapshot {
                    rel_path: rel,
                    existed,
                    original_content,
                    original_hash,
                    post_edit_hash: None,
                },
            );
        }
        let savepoint_id = format!("sp-{}", &Uuid::new_v4().simple().to_string()[..12]);
        let sp = EditSavepoint {
            savepoint_id: savepoint_id.clone(),
            session_key: session_key.into(),
            turn_id: turn_id.into(),
            baseline_failures: baseline_failures.iter().cloned().collect(),
            snapshots,
        };
        self.savepoints.insert(savepoint_id, sp.clone());
        Ok(sp)
    }

    /// Capture file hashes immediately after the agent finishes editing, before
    /// tests run, so later external edits by the user can be detected.
    pub fn record_post_edit(&mut self, savepoint_id: &str) -> io::Result<()> {
        let keys: Vec<String> = {
            let sp = self
                .savepoints
                .get(savepoint_id)
                .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, format!("unknown savepoint: {savepoint_id}")))?;
            sp.snapshots.keys().cloned().collect()
        };
        let mut digests = Vec::with_capacity(keys.len());
        for rel in &keys {
            let (_, _, digest) = self.read_current(rel)?;
            digests.push((rel.clone(), digest));
        }
        if let Some(sp) = self.savepoints.get_mut(savepoint_id) {
            for (rel, digest) in digests {
                if let Some(snap) = sp.snapshots.get_mut(&rel) {
                    snap.post_edit_hash = digest;
                }
            }
        }
        Ok(())
    }

    /// Compare `after_failures` against baseline. On new regressions:
    /// - abort with `blocked_external_modification` if any file drifted since post-edit hash
    /// - otherwise restore original file contents (or unlink newly created files)
    /// - compute failure fingerprint and queue failure memory block; mark
    ///   `replan_required = true` once `attempts >= repeat_threshold`.
    pub fn evaluate_and_maybe_rollback(
        &mut self,
        savepoint_id: &str,
        after_failures: &[String],
        error_output: &str,
        goal: &str,
    ) -> io::Result<RollbackOutcome> {
        let sp = self
            .savepoints
            .get(savepoint_id)
            .cloned()
            .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, format!("unknown savepoint: {savepoint_id}")))?;

        let after_set: BTreeSet<String> = after_failures.iter().cloned().collect();
        let new_regressions: Vec<String> = after_set
            .difference(&sp.baseline_failures)
            .cloned()
            .collect();

        if new_regressions.is_empty() {
            return Ok(RollbackOutcome {
                status: "no_regression".into(),
                new_regressions: Vec::new(),
                restored_files: Vec::new(),
                conflict_files: Vec::new(),
                failure_fingerprint: None,
                replan_required: false,
                failure_memory_block: String::new(),
            });
        }

        let mut conflict_files = Vec::new();
        let mut current_map = BTreeMap::new();
        for (rel, snap) in &sp.snapshots {
            let (existed, content, current_hash) = self.read_current(rel)?;
            let expected = snap
                .post_edit_hash
                .as_ref()
                .or(snap.original_hash.as_ref());
            if current_hash.as_ref() != expected {
                conflict_files.push(rel.clone());
            }
            current_map.insert(rel.clone(), (existed, content, current_hash));
        }

        if !conflict_files.is_empty() {
            conflict_files.sort();
            return Ok(RollbackOutcome {
                status: "blocked_external_modification".into(),
                new_regressions,
                restored_files: Vec::new(),
                conflict_files,
                failure_fingerprint: None,
                replan_required: false,
                failure_memory_block: String::new(),
            });
        }

        let mut diff_chunks = Vec::new();
        let mut restored_files = Vec::new();
        for (rel, snap) in &sp.snapshots {
            let cur_content = current_map
                .get(rel)
                .and_then(|(_, c, _)| c.as_deref())
                .unwrap_or("");
            let orig_content = snap.original_content.as_deref().unwrap_or("");
            let diff = TextDiff::from_lines(orig_content, cur_content)
                .unified_diff()
                .header(&format!("a/{rel}"), &format!("b/{rel}"))
                .to_string();
            if !diff.trim().is_empty() {
                diff_chunks.push(diff.trim_end().to_string());
            }

            let (full, _) = resolve_contained(&self.workspace_root, Path::new(rel))?;
            if snap.existed {
                if let Some(parent) = full.parent() {
                    std::fs::create_dir_all(parent)?;
                }
                std::fs::write(&full, orig_content)?;
            } else if full.exists() {
                std::fs::remove_file(&full)?;
            }
            restored_files.push(rel.clone());
        }

        let patch_text = diff_chunks.join("\n");
        let patch_hash = sha256_text(&patch_text);
        let normalized_error = normalize_error_text(error_output);
        let error_source = if normalized_error.is_empty() {
            new_regressions.join("|")
        } else {
            normalized_error.clone()
        };
        let error_hash = sha256_text(&error_source);
        let fingerprint = compute_failure_fingerprint(goal, &patch_hash, &error_hash);

        let session_records = self
            .failure_records
            .entry(sp.session_key.clone())
            .or_default();
        let record = if let Some(existing) = session_records.get_mut(&fingerprint) {
            existing.attempts += 1;
            existing.clone()
        } else {
            let rec = FailureRecord {
                fingerprint: fingerprint.clone(),
                patch_hash,
                error_hash,
                new_regressions: new_regressions.clone(),
                patch_summary: patch_text.chars().take(400).collect(),
                error_summary: error_source.chars().take(300).collect(),
                attempts: 1,
            };
            session_records.insert(fingerprint.clone(), rec.clone());
            rec
        };

        let replan_required = record.attempts >= self.repeat_threshold;
        let mut lines = vec![
            format!(
                "[Savepoint Rollback — failure_fingerprint={} attempt={}]",
                fingerprint, record.attempts
            ),
            format!(
                "Rolled back files: {}",
                if restored_files.is_empty() {
                    "none".to_string()
                } else {
                    restored_files.join(", ")
                }
            ),
            format!("New regressions detected: {}", new_regressions.join(", ")),
        ];
        if !record.error_summary.is_empty() {
            lines.push(format!("Normalized error: {}", record.error_summary));
        }
        if !record.patch_summary.is_empty() {
            lines.push(format!("Reverted patch:\n{}", record.patch_summary));
        }
        if replan_required {
            lines.push("[Replan Required] Identical patch + error repeated; discard this approach and choose a new strategy.".into());
        }
        let block = lines.join("\n");
        self.pending_failure_memory
            .entry(sp.session_key)
            .or_default()
            .push(block.clone());

        Ok(RollbackOutcome {
            status: "rolled_back".into(),
            new_regressions,
            restored_files,
            conflict_files: Vec::new(),
            failure_fingerprint: Some(fingerprint),
            replan_required,
            failure_memory_block: block,
        })
    }

    pub fn peek_failure_context(&self, session_key: &str) -> String {
        self.pending_failure_memory
            .get(session_key)
            .map(|blocks| blocks.join("\n\n"))
            .unwrap_or_default()
    }

    pub fn drain_failure_context(&mut self, session_key: &str) -> String {
        self.pending_failure_memory
            .remove(session_key)
            .map(|blocks| blocks.join("\n\n"))
            .unwrap_or_default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn no_regression_keeps_edits() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("app.rs");
        std::fs::write(&file, "fn a() { 1 }\n").unwrap();

        let mut mgr = EditSavepointManager::new(dir.path(), 2);
        let sp = mgr
            .begin_savepoint("s1", "t1", &["app.rs".into()], &["old_fail".into()])
            .unwrap();
        std::fs::write(&file, "fn a() { 2 }\n").unwrap();
        mgr.record_post_edit(&sp.savepoint_id).unwrap();

        let outcome = mgr
            .evaluate_and_maybe_rollback(&sp.savepoint_id, &["old_fail".into()], "", "fix")
            .unwrap();
        assert_eq!(outcome.status, "no_regression");
        assert_eq!(std::fs::read_to_string(&file).unwrap(), "fn a() { 2 }\n");
    }

    #[test]
    fn regression_rolls_back_modified_and_created_files() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("lib.rs");
        let created = dir.path().join("extra.rs");
        std::fs::write(&file, "pub fn x() -> i32 { 1 }\n").unwrap();

        let mut mgr = EditSavepointManager::new(dir.path(), 2);
        let sp = mgr
            .begin_savepoint("s1", "t1", &["lib.rs".into(), "extra.rs".into()], &[])
            .unwrap();
        std::fs::write(&file, "pub fn x() -> i32 { 99 }\n").unwrap();
        std::fs::write(&created, "// accidental\n").unwrap();
        mgr.record_post_edit(&sp.savepoint_id).unwrap();

        let outcome = mgr
            .evaluate_and_maybe_rollback(
                &sp.savepoint_id,
                &["tests::x_eq_1".into()],
                "assertion failed at 0xdeadbeef on line 42 at 2026-12-20T12:00:00Z",
                "optimize x",
            )
            .unwrap();
        assert_eq!(outcome.status, "rolled_back");
        assert_eq!(outcome.restored_files, vec!["extra.rs", "lib.rs"]);
        assert_eq!(std::fs::read_to_string(&file).unwrap(), "pub fn x() -> i32 { 1 }\n");
        assert!(!created.exists());
        assert!(!outcome.replan_required);
    }

    #[test]
    fn blocks_rollback_when_external_modification_detected() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("main.rs");
        std::fs::write(&file, "v0\n").unwrap();

        let mut mgr = EditSavepointManager::new(dir.path(), 2);
        let sp = mgr
            .begin_savepoint("s1", "t1", &["main.rs".into()], &[])
            .unwrap();
        std::fs::write(&file, "agent-edit\n").unwrap();
        mgr.record_post_edit(&sp.savepoint_id).unwrap();

        // Simulate user editing the file externally while tests were running.
        std::fs::write(&file, "user-edit\n").unwrap();

        let outcome = mgr
            .evaluate_and_maybe_rollback(&sp.savepoint_id, &["boom".into()], "boom", "goal")
            .unwrap();
        assert_eq!(outcome.status, "blocked_external_modification");
        assert_eq!(outcome.conflict_files, vec!["main.rs"]);
        assert_eq!(std::fs::read_to_string(&file).unwrap(), "user-edit\n");
    }

    #[test]
    fn repeated_normalized_failure_triggers_replan() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("calc.rs");
        std::fs::write(&file, "orig\n").unwrap();

        let mut mgr = EditSavepointManager::new(dir.path(), 2);

        let sp1 = mgr
            .begin_savepoint("s1", "t1", &["calc.rs".into()], &[])
            .unwrap();
        std::fs::write(&file, "bad\n").unwrap();
        mgr.record_post_edit(&sp1.savepoint_id).unwrap();
        let o1 = mgr
            .evaluate_and_maybe_rollback(
                &sp1.savepoint_id,
                &["t_fail".into()],
                "err 0x1111 line 10 2026-12-20T01:02:03Z",
                "fix calc",
            )
            .unwrap();
        assert!(!o1.replan_required);

        let sp2 = mgr
            .begin_savepoint("s1", "t2", &["calc.rs".into()], &[])
            .unwrap();
        std::fs::write(&file, "bad\n").unwrap();
        mgr.record_post_edit(&sp2.savepoint_id).unwrap();
        let o2 = mgr
            .evaluate_and_maybe_rollback(
                &sp2.savepoint_id,
                &["t_fail".into()],
                "err 0x2222 line 99 2026-12-20T05:06:07Z",
                "fix calc",
            )
            .unwrap();
        assert_eq!(o1.failure_fingerprint, o2.failure_fingerprint);
        assert!(o2.replan_required);
        assert!(o2.failure_memory_block.contains("[Replan Required]"));
        let drained = mgr.drain_failure_context("s1");
        assert!(drained.contains("[Replan Required]"));
        assert!(mgr.drain_failure_context("s1").is_empty());
    }
}
