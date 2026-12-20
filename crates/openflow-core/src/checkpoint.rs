//! Idempotent step checkpointing with SHA-256 workspace drift verification,
//! plus out-of-band shadow-git snapshots that never touch the user's `.git`.

use crate::path_util::{
    canonicalize_clean, normalize_rel, resolve_contained, sha256_bytes, sha256_text,
};
use chrono::Utc;
use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::{BTreeMap, HashMap};
use std::fs::OpenOptions;
use std::io::{self, BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{OnceLock, RwLock};

const MISSING_FILE_SENTINEL: &str = "__MISSING__";

const DEFAULT_SHADOW_EXCLUDES: &str = r#"# OpenFlow shadow-git default excludes
.openflow/
.codeflow/
__pycache__/
*.pyc
target/
dist/
build/
out/
node_modules/
.venv/
venv/
.env
.env.*
*.key
*.pem
*.crt
*.p12
secrets.yaml
secrets.yml
*.log
logs/
.DS_Store
Thumbs.db
.idea/
.vscode/
"#;

const GIT_IDENT: &[&str] = &[
    "-c",
    "user.name=OpenFlow",
    "-c",
    "user.email=openflow@local",
    "-c",
    "commit.gpgsign=false",
    "-c",
    "core.autocrlf=false",
];

fn safe_session_filename(session_key: &str) -> String {
    static RE: OnceLock<Regex> = OnceLock::new();
    let re = RE.get_or_init(|| Regex::new(r"[^a-zA-Z0-9._-]+").unwrap());
    let cleaned = re
        .replace_all(session_key.trim(), "-")
        .trim_matches('-')
        .to_string();
    let digest = &sha256_text(session_key)[..12];
    let prefix: String = if cleaned.is_empty() {
        "session".to_string()
    } else {
        cleaned.chars().take(48).collect()
    };
    format!("{prefix}-{digest}.json")
}

fn compute_file_sha256(workspace: &Path, rel_path: &str) -> io::Result<String> {
    let (target, _) = resolve_contained(workspace, Path::new(rel_path))?;
    if !target.exists() || !target.is_file() {
        return Ok(MISSING_FILE_SENTINEL.to_string());
    }
    let bytes = std::fs::read(&target)?;
    Ok(sha256_bytes(&bytes))
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StepCheckpointRecord {
    pub session_key: String,
    pub step_index: usize,
    pub idempotency_key: String,
    pub tool_name: String,
    pub tool_result: Value,
    pub file_hashes: BTreeMap<String, String>,
    pub created_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ResumeVerificationResult {
    pub can_resume: bool,
    pub drift_detected: bool,
    pub drifted_files: Vec<String>,
    pub completed_keys: Vec<String>,
    pub cached_results: BTreeMap<String, Value>,
    pub last_step_index: isize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct SessionCheckpointState {
    session_key: String,
    steps: HashMap<String, StepCheckpointRecord>,
    file_hashes: BTreeMap<String, String>,
    last_step_index: isize,
}

impl SessionCheckpointState {
    fn empty(session_key: &str) -> Self {
        Self {
            session_key: session_key.to_string(),
            steps: HashMap::new(),
            file_hashes: BTreeMap::new(),
            last_step_index: -1,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
enum CheckpointWalEntry {
    Step {
        record: StepCheckpointRecord,
        #[serde(default)]
        delta_hashes: BTreeMap<String, String>,
    },
    TrackFiles {
        file_hashes: BTreeMap<String, String>,
    },
}

/// Persists step-level idempotent tool results via an in-memory cache backed by
/// an append-only per-session JSONL WAL (O(1) reads & O(1) appends instead of
/// O(N²) full-file JSON rewrites). Also reads legacy `.json` checkpoint files.
pub struct IdempotentCheckpointStore {
    workspace: PathBuf,
    store_dir: PathBuf,
    cache: RwLock<HashMap<String, SessionCheckpointState>>,
}

impl IdempotentCheckpointStore {
    pub fn new(workspace: impl Into<PathBuf>, store_dir: impl Into<PathBuf>) -> Self {
        Self {
            workspace: workspace.into(),
            store_dir: store_dir.into(),
            cache: RwLock::new(HashMap::new()),
        }
    }

    fn legacy_session_path(&self, session_key: &str) -> PathBuf {
        self.store_dir.join(safe_session_filename(session_key))
    }

    fn wal_session_path(&self, session_key: &str) -> PathBuf {
        let base = safe_session_filename(session_key);
        let stem = base.strip_suffix(".json").unwrap_or(&base);
        self.store_dir.join(format!("{stem}.jsonl"))
    }

    fn load_from_disk(&self, session_key: &str) -> io::Result<SessionCheckpointState> {
        let wal_path = self.wal_session_path(session_key);
        if wal_path.exists() {
            let mut state = SessionCheckpointState::empty(session_key);
            let file = std::fs::File::open(&wal_path)?;
            let reader = BufReader::new(file);
            for line in reader.lines() {
                let line = line?;
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    continue;
                }
                if let Ok(entry) = serde_json::from_str::<CheckpointWalEntry>(trimmed) {
                    match entry {
                        CheckpointWalEntry::Step {
                            record,
                            delta_hashes,
                        } => {
                            state.last_step_index = state.last_step_index.max(record.step_index as isize);
                            for (k, v) in delta_hashes {
                                state.file_hashes.insert(k, v);
                            }
                            state.steps.insert(record.idempotency_key.clone(), record);
                        }
                        CheckpointWalEntry::TrackFiles { file_hashes } => {
                            for (k, v) in file_hashes {
                                state.file_hashes.insert(k, v);
                            }
                        }
                    }
                }
            }
            return Ok(state);
        }

        // Backward-compatibility: load legacy full-snapshot `.json` if present.
        let legacy_path = self.legacy_session_path(session_key);
        if legacy_path.exists() {
            let raw = std::fs::read_to_string(&legacy_path)?;
            return serde_json::from_str(&raw)
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e));
        }
        Ok(SessionCheckpointState::empty(session_key))
    }

    fn ensure_loaded(&self, session_key: &str) -> io::Result<()> {
        {
            let guard = self.cache.read().unwrap();
            if guard.contains_key(session_key) {
                return Ok(());
            }
        }
        let loaded = self.load_from_disk(session_key)?;
        let mut guard = self.cache.write().unwrap();
        guard.entry(session_key.to_string()).or_insert(loaded);
        Ok(())
    }

    fn append_wal(&self, session_key: &str, entry: &CheckpointWalEntry) -> io::Result<()> {
        std::fs::create_dir_all(&self.store_dir)?;
        let path = self.wal_session_path(session_key);
        let mut line = serde_json::to_vec(entry)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        line.push(b'\n');
        let mut file = OpenOptions::new().create(true).append(true).open(&path)?;
        file.write_all(&line)?;
        Ok(())
    }

    /// Record a completed tool call idempotently with O(1) cache check and
    /// O(1) single-line WAL append.
    pub fn record_step(
        &self,
        session_key: &str,
        step_index: usize,
        idempotency_key: &str,
        tool_name: &str,
        tool_result: Value,
        tracked_files: &[String],
    ) -> io::Result<StepCheckpointRecord> {
        if idempotency_key.trim().is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "idempotency_key must be non-empty",
            ));
        }
        self.ensure_loaded(session_key)?;

        // Fast path: key already recorded in memory.
        {
            let guard = self.cache.read().unwrap();
            if let Some(existing) = guard
                .get(session_key)
                .and_then(|s| s.steps.get(idempotency_key))
            {
                return Ok(existing.clone());
            }
        }

        // Compute SHA-256 only for files explicitly touched by this step.
        let mut delta_hashes = BTreeMap::new();
        for item in tracked_files {
            let rel = normalize_rel(Path::new(item), &self.workspace)?;
            let digest = compute_file_sha256(&self.workspace, &rel)?;
            delta_hashes.insert(rel, digest);
        }

        let record = {
            let mut guard = self.cache.write().unwrap();
            let state = guard
                .entry(session_key.to_string())
                .or_insert_with(|| SessionCheckpointState::empty(session_key));
            if let Some(existing) = state.steps.get(idempotency_key) {
                return Ok(existing.clone());
            }
            for (k, v) in &delta_hashes {
                state.file_hashes.insert(k.clone(), v.clone());
            }
            let rec = StepCheckpointRecord {
                session_key: session_key.to_string(),
                step_index,
                idempotency_key: idempotency_key.to_string(),
                tool_name: tool_name.to_string(),
                tool_result,
                // Store only this step's touched-file hashes in WAL to keep entries O(1).
                file_hashes: delta_hashes.clone(),
                created_at: Utc::now().to_rfc3339(),
            };
            state.steps.insert(idempotency_key.to_string(), rec.clone());
            state.last_step_index = state.last_step_index.max(step_index as isize);
            rec
        };

        self.append_wal(
            session_key,
            &CheckpointWalEntry::Step {
                record: record.clone(),
                delta_hashes,
            },
        )?;
        Ok(record)
    }

    /// Lightweight hash-only tracking for read files (called once per turn
    /// instead of two heavy checkpoint RPCs per read-only tool call).
    pub fn track_files(&self, session_key: &str, tracked_files: &[String]) -> io::Result<usize> {
        if tracked_files.is_empty() {
            return Ok(0);
        }
        self.ensure_loaded(session_key)?;

        let mut updated = BTreeMap::new();
        for item in tracked_files {
            let rel = normalize_rel(Path::new(item), &self.workspace)?;
            let digest = compute_file_sha256(&self.workspace, &rel)?;
            updated.insert(rel, digest);
        }

        let changed: BTreeMap<String, String> = {
            let mut guard = self.cache.write().unwrap();
            let state = guard
                .entry(session_key.to_string())
                .or_insert_with(|| SessionCheckpointState::empty(session_key));
            let mut diff = BTreeMap::new();
            for (rel, digest) in updated {
                if state.file_hashes.get(&rel) != Some(&digest) {
                    state.file_hashes.insert(rel.clone(), digest.clone());
                    diff.insert(rel, digest);
                }
            }
            diff
        };

        let count = changed.len();
        if count > 0 {
            self.append_wal(
                session_key,
                &CheckpointWalEntry::TrackFiles {
                    file_hashes: changed,
                },
            )?;
        }
        Ok(count)
    }

    /// O(1) pure in-memory lookup after initial session load.
    pub fn get_cached_result(
        &self,
        session_key: &str,
        idempotency_key: &str,
    ) -> io::Result<Option<Value>> {
        self.ensure_loaded(session_key)?;
        let guard = self.cache.read().unwrap();
        Ok(guard
            .get(session_key)
            .and_then(|s| s.steps.get(idempotency_key))
            .map(|r| r.tool_result.clone()))
    }

    /// Re-hash every tracked file and compare against the checkpoint state.
    /// Returns `can_resume = false` and `drift_detected = true` if any file
    /// was modified, deleted, or created after previously being missing.
    pub fn verify_resume(&self, session_key: &str) -> io::Result<ResumeVerificationResult> {
        self.ensure_loaded(session_key)?;
        let (expected_hashes, completed_keys, cached_results, last_step_index) = {
            let guard = self.cache.read().unwrap();
            let Some(state) = guard.get(session_key) else {
                return Ok(ResumeVerificationResult {
                    can_resume: true,
                    drift_detected: false,
                    drifted_files: Vec::new(),
                    completed_keys: Vec::new(),
                    cached_results: BTreeMap::new(),
                    last_step_index: -1,
                });
            };
            let mut keys: Vec<String> = state.steps.keys().cloned().collect();
            keys.sort();
            let cached: BTreeMap<String, Value> = state
                .steps
                .iter()
                .map(|(k, v)| (k.clone(), v.tool_result.clone()))
                .collect();
            (state.file_hashes.clone(), keys, cached, state.last_step_index)
        };

        let mut drifted_files = Vec::new();
        for (rel, expected_digest) in &expected_hashes {
            let current = compute_file_sha256(&self.workspace, rel)?;
            if &current != expected_digest {
                drifted_files.push(rel.clone());
            }
        }
        let drift_detected = !drifted_files.is_empty();
        Ok(ResumeVerificationResult {
            can_resume: !drift_detected,
            drift_detected,
            drifted_files,
            completed_keys,
            cached_results,
            last_step_index,
        })
    }

    pub fn clear_session(&self, session_key: &str) -> io::Result<bool> {
        self.cache.write().unwrap().remove(session_key);
        let mut removed = false;
        let wal = self.wal_session_path(session_key);
        if wal.exists() {
            std::fs::remove_file(wal)?;
            removed = true;
        }
        let legacy = self.legacy_session_path(session_key);
        if legacy.exists() {
            std::fs::remove_file(legacy)?;
            removed = true;
        }
        Ok(removed)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ShadowSnapshotInfo {
    pub commit_id: String,
    pub message: String,
    pub changed_files: Vec<String>,
}

/// Out-of-band shadow git repository storing per-turn filesystem snapshots
/// under `.openflow/shadow-git` without touching the user's `.git`.
pub struct ShadowGitCheckpoint {
    workspace: PathBuf,
    git_dir: PathBuf,
}

impl ShadowGitCheckpoint {
    pub fn new(workspace: impl Into<PathBuf>, git_dir: impl Into<PathBuf>) -> Self {
        Self {
            workspace: workspace.into(),
            git_dir: git_dir.into(),
        }
    }

    fn git(&self, args: &[&str]) -> io::Result<std::process::Output> {
        let ws = canonicalize_clean(&self.workspace)?;
        std::fs::create_dir_all(&self.git_dir)?;
        let gd = canonicalize_clean(&self.git_dir)?;

        let mut cmd = Command::new("git");
        cmd.args(GIT_IDENT)
            .arg(format!("--git-dir={}", gd.display()))
            .arg(format!("--work-tree={}", ws.display()))
            .args(args);
        cmd.output()
    }

    pub fn init(&self) -> io::Result<()> {
        let head = self.git_dir.join("HEAD");
        if !head.exists() {
            std::fs::create_dir_all(&self.git_dir)?;
            let gd = canonicalize_clean(&self.git_dir)?;
            let ws = canonicalize_clean(&self.workspace)?;
            let out = Command::new("git")
                .args(["init", "--bare", "--initial-branch=main"])
                .arg(&gd)
                .output()?;
            if !out.status.success() {
                return Err(io::Error::new(
                    io::ErrorKind::Other,
                    format!("shadow git init failed: {}", String::from_utf8_lossy(&out.stderr)),
                ));
            }
            let _ = Command::new("git")
                .arg(format!("--git-dir={}", gd.display()))
                .args(["config", "core.bare", "false"])
                .output();
            let _ = Command::new("git")
                .arg(format!("--git-dir={}", gd.display()))
                .args(["config", "core.worktree", &ws.display().to_string()])
                .output();
            let exclude_path = gd.join("info").join("exclude");
            if let Some(parent) = exclude_path.parent() {
                std::fs::create_dir_all(parent)?;
            }
            std::fs::write(exclude_path, DEFAULT_SHADOW_EXCLUDES)?;
        }
        Ok(())
    }

    pub fn snapshot_turn(&self, turn_id: &str, note: &str) -> io::Result<Option<ShadowSnapshotInfo>> {
        self.init()?;
        let add = self.git(&["add", "-A"])?;
        if !add.status.success() {
            return Err(io::Error::new(
                io::ErrorKind::Other,
                format!("shadow git add failed: {}", String::from_utf8_lossy(&add.stderr)),
            ));
        }

        let status = self.git(&["status", "--porcelain"])?;
        let status_text = String::from_utf8_lossy(&status.stdout).trim().to_string();
        let has_head = self.git(&["rev-parse", "--verify", "HEAD"])?.status.success();

        if has_head && status_text.is_empty() {
            return Ok(None);
        }

        let changed_files: Vec<String> = status_text
            .lines()
            .filter_map(|line| line.get(3..).map(|s| s.trim().to_string()))
            .collect();

        let msg = format!("openflow snapshot {turn_id}: {note}");
        let commit = self.git(&["commit", "--allow-empty", "-m", &msg])?;
        if !commit.status.success() {
            return Err(io::Error::new(
                io::ErrorKind::Other,
                format!("shadow git commit failed: {}", String::from_utf8_lossy(&commit.stderr)),
            ));
        }
        let rev = self.git(&["rev-parse", "--short=12", "HEAD"])?;
        let commit_id = String::from_utf8_lossy(&rev.stdout).trim().to_string();
        Ok(Some(ShadowSnapshotInfo {
            commit_id,
            message: msg,
            changed_files,
        }))
    }

    pub fn list_snapshots(&self, limit: usize) -> io::Result<Vec<ShadowSnapshotInfo>> {
        if !self.git_dir.join("HEAD").exists() {
            return Ok(Vec::new());
        }
        let n = limit.max(1).to_string();
        let out = self.git(&["log", "-n", &n, "--pretty=format:%h\t%s"])?;
        if !out.status.success() {
            return Ok(Vec::new());
        }
        Ok(String::from_utf8_lossy(&out.stdout)
            .lines()
            .filter_map(|ln| {
                let (hash, msg) = ln.split_once('\t')?;
                Some(ShadowSnapshotInfo {
                    commit_id: hash.to_string(),
                    message: msg.to_string(),
                    changed_files: Vec::new(),
                })
            })
            .collect())
    }

    pub fn restore_snapshot(&self, commit_id: &str) -> io::Result<()> {
        self.init()?;
        let out = self.git(&["checkout", commit_id, "--", "."])?;
        if !out.status.success() {
            return Err(io::Error::new(
                io::ErrorKind::Other,
                format!("shadow git restore failed: {}", String::from_utf8_lossy(&out.stderr)),
            ));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn idempotent_record_deduplicates_and_detects_drift() {
        let ws = tempfile::tempdir().unwrap();
        let store_dir = tempfile::tempdir().unwrap();
        let file = ws.path().join("src.rs");
        std::fs::write(&file, "let a = 1;\n").unwrap();

        let store = IdempotentCheckpointStore::new(ws.path(), store_dir.path());
        let r1 = store
            .record_step(
                "sess-1",
                0,
                "key-write-src",
                "edit_file",
                json!({"ok": true, "v": 1}),
                &["src.rs".into(), "missing.rs".into()],
            )
            .unwrap();
        let r2 = store
            .record_step(
                "sess-1",
                1,
                "key-write-src",
                "edit_file",
                json!({"ok": true, "v": 2}),
                &["src.rs".into()],
            )
            .unwrap();
        assert_eq!(r1.tool_result, json!({"ok": true, "v": 1}));
        assert_eq!(r2.tool_result, json!({"ok": true, "v": 1}));

        let clean = store.verify_resume("sess-1").unwrap();
        assert!(clean.can_resume);
        assert!(!clean.drift_detected);
        assert_eq!(clean.completed_keys, vec!["key-write-src"]);

        // Modify tracked file & create previously-missing file -> both detected as drift.
        std::fs::write(&file, "let a = 2;\n").unwrap();
        std::fs::write(ws.path().join("missing.rs"), "new\n").unwrap();

        let drifted = store.verify_resume("sess-1").unwrap();
        assert!(!drifted.can_resume);
        assert!(drifted.drift_detected);
        assert_eq!(drifted.drifted_files, vec!["missing.rs", "src.rs"]);
    }

    #[test]
    fn rejects_workspace_escape_in_checkpoint() {
        let ws = tempfile::tempdir().unwrap();
        let store_dir = tempfile::tempdir().unwrap();
        let store = IdempotentCheckpointStore::new(ws.path(), store_dir.path());
        let err = store
            .record_step("s", 0, "k", "t", json!({}), &["../secret.env".into()])
            .unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::PermissionDenied);
    }

    #[test]
    fn shadow_git_snapshots_and_restores_without_user_git() {
        let ws = tempfile::tempdir().unwrap();
        let shadow_dir = ws.path().join(".openflow").join("shadow-git");
        let file = ws.path().join("hello.txt");
        std::fs::write(&file, "v1\n").unwrap();

        let shadow = ShadowGitCheckpoint::new(ws.path(), &shadow_dir);
        let snap1 = shadow.snapshot_turn("t1", "initial").unwrap().unwrap();
        assert!(!ws.path().join(".git").exists(), "must never touch user .git");

        // No change -> None.
        assert!(shadow.snapshot_turn("t2", "noop").unwrap().is_none());

        std::fs::write(&file, "v2\n").unwrap();
        let snap2 = shadow.snapshot_turn("t3", "updated").unwrap().unwrap();
        assert_ne!(snap1.commit_id, snap2.commit_id);

        let list = shadow.list_snapshots(10).unwrap();
        assert_eq!(list.len(), 2);

        shadow.restore_snapshot(&snap1.commit_id).unwrap();
        assert_eq!(std::fs::read_to_string(&file).unwrap(), "v1\n");
    }

    #[test]
    fn wal_handles_many_steps_and_reloads_after_restart() {
        let ws = tempfile::tempdir().unwrap();
        let store_dir = tempfile::tempdir().unwrap();
        let f = ws.path().join("tracked.txt");
        std::fs::write(&f, "initial\n").unwrap();

        {
            let store = IdempotentCheckpointStore::new(ws.path(), store_dir.path());
            for i in 0..200 {
                store
                    .record_step(
                        "sess-wal",
                        i,
                        &format!("step-{i}"),
                        "write_file",
                        json!({"i": i}),
                        &[],
                    )
                    .unwrap();
            }
            assert_eq!(store.track_files("sess-wal", &["tracked.txt".into()]).unwrap(), 1);
            // Second track with no change is a no-op.
            assert_eq!(store.track_files("sess-wal", &["tracked.txt".into()]).unwrap(), 0);
            assert_eq!(
                store.get_cached_result("sess-wal", "step-150").unwrap(),
                Some(json!({"i": 150}))
            );
        }

        // Fresh instance simulates process restart and replays WAL.
        let reloaded = IdempotentCheckpointStore::new(ws.path(), store_dir.path());
        assert_eq!(
            reloaded.get_cached_result("sess-wal", "step-199").unwrap(),
            Some(json!({"i": 199}))
        );
        assert!(reloaded.verify_resume("sess-wal").unwrap().can_resume);

        std::fs::write(&f, "modified!\n").unwrap();
        let drifted = reloaded.verify_resume("sess-wal").unwrap();
        assert!(drifted.drift_detected);
        assert_eq!(drifted.drifted_files, vec!["tracked.txt"]);
    }
}
