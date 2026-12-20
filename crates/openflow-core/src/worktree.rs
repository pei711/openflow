//! Git worktree isolation for parallel coding tasks: create independent
//! worktree directories and branches, inspect diffs, detect merge conflicts,
//! merge clean work back into the base branch, and remove worktrees cleanly.

use crate::path_util::canonicalize_clean;
use serde::{Deserialize, Serialize};
use std::io;
use std::path::{Path, PathBuf};
use std::process::Command;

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

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorktreeInfo {
    pub task_id: String,
    pub branch: String,
    pub path: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorktreeMergeResult {
    pub merged: bool,
    pub conflict: bool,
    pub branch: String,
    pub message: String,
}

pub struct WorktreeManager {
    repo_root: PathBuf,
    worktrees_dir: PathBuf,
}

impl WorktreeManager {
    pub fn new(repo_root: impl Into<PathBuf>) -> Self {
        let root = repo_root.into();
        let worktrees_dir = root.join(".openflow").join("worktrees");
        Self {
            repo_root: root,
            worktrees_dir,
        }
    }

    pub fn with_worktrees_dir(mut self, dir: impl Into<PathBuf>) -> Self {
        self.worktrees_dir = dir.into();
        self
    }

    fn git_in(&self, dir: &Path, args: &[&str]) -> io::Result<std::process::Output> {
        let cwd = canonicalize_clean(dir)?;
        Command::new("git")
            .current_dir(cwd)
            .args(GIT_IDENT)
            .args(args)
            .output()
    }

    fn sanitize_task_id(task_id: &str) -> io::Result<String> {
        let cleaned: String = task_id
            .chars()
            .filter(|c| c.is_ascii_alphanumeric() || *c == '-' || *c == '_')
            .collect();
        if cleaned.is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "task_id must contain alphanumeric characters",
            ));
        }
        Ok(cleaned)
    }

    /// Create an isolated git worktree and branch `openflow/<task_id>`.
    pub fn create(&self, task_id: &str, base_ref: Option<&str>) -> io::Result<WorktreeInfo> {
        let safe_id = Self::sanitize_task_id(task_id)?;
        let branch = format!("openflow/{safe_id}");
        std::fs::create_dir_all(&self.worktrees_dir)?;
        let wt_path = self.worktrees_dir.join(&safe_id);
        let wt_str = wt_path.to_string_lossy().to_string();

        let base = base_ref.unwrap_or("HEAD");
        let out = self.git_in(
            &self.repo_root,
            &["worktree", "add", "-b", &branch, &wt_str, base],
        )?;
        if !out.status.success() {
            return Err(io::Error::new(
                io::ErrorKind::Other,
                format!("git worktree add failed: {}", String::from_utf8_lossy(&out.stderr)),
            ));
        }

        let clean_path = canonicalize_clean(&wt_path).unwrap_or(wt_path);
        Ok(WorktreeInfo {
            task_id: safe_id,
            branch,
            path: clean_path.to_string_lossy().to_string(),
        })
    }

    /// List managed OpenFlow worktrees parsed from `git worktree list --porcelain`.
    pub fn list(&self) -> io::Result<Vec<WorktreeInfo>> {
        let out = self.git_in(&self.repo_root, &["worktree", "list", "--porcelain"])?;
        if !out.status.success() {
            return Err(io::Error::new(
                io::ErrorKind::Other,
                format!("git worktree list failed: {}", String::from_utf8_lossy(&out.stderr)),
            ));
        }
        let text = String::from_utf8_lossy(&out.stdout);
        let mut results = Vec::new();
        let mut cur_path: Option<String> = None;
        let mut cur_branch: Option<String> = None;

        for line in text.lines().chain(std::iter::once("")) {
            if line.trim().is_empty() {
                if let (Some(p), Some(b)) = (cur_path.take(), cur_branch.take()) {
                    if let Some(task_id) = b.strip_prefix("openflow/") {
                        results.push(WorktreeInfo {
                            task_id: task_id.to_string(),
                            branch: b,
                            path: p,
                        });
                    }
                }
                cur_path = None;
                cur_branch = None;
                continue;
            }
            if let Some(p) = line.strip_prefix("worktree ") {
                cur_path = Some(p.trim().to_string());
            } else if let Some(b) = line.strip_prefix("branch refs/heads/") {
                cur_branch = Some(b.trim().to_string());
            }
        }
        Ok(results)
    }

    /// Return unified diff between base `HEAD` and the task worktree branch.
    pub fn diff(&self, task_id: &str) -> io::Result<String> {
        let safe_id = Self::sanitize_task_id(task_id)?;
        let branch = format!("openflow/{safe_id}");
        let out = self.git_in(&self.repo_root, &["diff", &format!("HEAD...{branch}")])?;
        if !out.status.success() {
            return Err(io::Error::new(
                io::ErrorKind::Other,
                format!("git diff failed: {}", String::from_utf8_lossy(&out.stderr)),
            ));
        }
        Ok(String::from_utf8_lossy(&out.stdout).to_string())
    }

    /// Attempt to merge `openflow/<task_id>` into the current branch of `repo_root`.
    /// On conflict, aborts the merge cleanly and returns `conflict: true`.
    pub fn merge_to_base(&self, task_id: &str) -> io::Result<WorktreeMergeResult> {
        let safe_id = Self::sanitize_task_id(task_id)?;
        let branch = format!("openflow/{safe_id}");
        let msg = format!("Merge OpenFlow worktree {branch}");
        let out = self.git_in(&self.repo_root, &["merge", "--no-ff", "-m", &msg, &branch])?;
        if out.status.success() {
            return Ok(WorktreeMergeResult {
                merged: true,
                conflict: false,
                branch,
                message: String::from_utf8_lossy(&out.stdout).trim().to_string(),
            });
        }

        let stderr = String::from_utf8_lossy(&out.stderr).trim().to_string();
        let stdout = String::from_utf8_lossy(&out.stdout).trim().to_string();
        // Cleanly abort so repo_root is never left in a conflicted half-merged state.
        let _ = self.git_in(&self.repo_root, &["merge", "--abort"]);
        Ok(WorktreeMergeResult {
            merged: false,
            conflict: true,
            branch,
            message: format!("{stdout}\n{stderr}").trim().to_string(),
        })
    }

    /// Remove a managed worktree directory and optionally delete its branch.
    pub fn remove(&self, task_id: &str, delete_branch: bool) -> io::Result<()> {
        let safe_id = Self::sanitize_task_id(task_id)?;
        let branch = format!("openflow/{safe_id}");
        let wt_path = self.worktrees_dir.join(&safe_id);
        let wt_str = wt_path.to_string_lossy().to_string();

        let _ = self.git_in(&self.repo_root, &["worktree", "remove", "--force", &wt_str]);
        let _ = self.git_in(&self.repo_root, &["worktree", "prune"]);
        if delete_branch {
            let _ = self.git_in(&self.repo_root, &["branch", "-D", &branch]);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn init_repo() -> tempfile::TempDir {
        let dir = tempfile::tempdir().unwrap();
        let run = |args: &[&str]| {
            let out = Command::new("git")
                .current_dir(dir.path())
                .args(GIT_IDENT)
                .args(args)
                .output()
                .unwrap();
            assert!(out.status.success(), "git {:?} failed: {}", args, String::from_utf8_lossy(&out.stderr));
        };
        run(&["init", "-b", "main"]);
        std::fs::write(dir.path().join("base.txt"), "line1\nline2\n").unwrap();
        run(&["add", "-A"]);
        run(&["commit", "-m", "init"]);
        dir
    }

    fn commit_in(dir: &Path, file: &str, content: &str, msg: &str) {
        std::fs::write(dir.join(file), content).unwrap();
        let out = Command::new("git")
            .current_dir(dir)
            .args(GIT_IDENT)
            .args(["add", "-A"])
            .output()
            .unwrap();
        assert!(out.status.success());
        let out = Command::new("git")
            .current_dir(dir)
            .args(GIT_IDENT)
            .args(["commit", "-m", msg])
            .output()
            .unwrap();
        assert!(out.status.success());
    }

    #[test]
    fn creates_parallel_worktrees_merges_clean_and_detects_conflict() {
        let repo = init_repo();
        let mgr = WorktreeManager::new(repo.path());

        let wt1 = mgr.create("task-a", None).unwrap();
        let wt2 = mgr.create("task-b", None).unwrap();
        assert_eq!(mgr.list().unwrap().len(), 2);

        commit_in(Path::new(&wt1.path), "a.txt", "hello a\n", "add a");
        commit_in(Path::new(&wt2.path), "base.txt", "conflict b\n", "edit base b");

        assert!(mgr.diff("task-a").unwrap().contains("hello a"));

        let merge_a = mgr.merge_to_base("task-a").unwrap();
        assert!(merge_a.merged && !merge_a.conflict);

        // Create conflicting change on main before merging task-b.
        commit_in(repo.path(), "base.txt", "conflict main\n", "edit base main");
        let merge_b = mgr.merge_to_base("task-b").unwrap();
        assert!(!merge_b.merged && merge_b.conflict);
        assert_eq!(
            std::fs::read_to_string(repo.path().join("base.txt")).unwrap(),
            "conflict main\n"
        );

        mgr.remove("task-a", true).unwrap();
        mgr.remove("task-b", true).unwrap();
        assert!(mgr.list().unwrap().is_empty());
    }
}
