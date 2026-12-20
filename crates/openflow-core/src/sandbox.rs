//! Fail-closed sandbox configuration, dual shell policy (`Normal` vs temporary
//! `Install` mode), command safety checks, and bounded-timeout execution.

use crate::path_util::canonicalize_clean;
use regex::Regex;
use serde::{Deserialize, Serialize};
use std::io;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::{
    atomic::{AtomicU8, Ordering},
    OnceLock,
};
use std::time::Duration;
use thiserror::Error;
use tokio::process::Command;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum SandboxBackend {
    #[default]
    Direct,
    Srt,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum ShellMode {
    #[default]
    Normal,
    Install,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", content = "domains", rename_all = "snake_case")]
pub enum NetworkPolicy {
    AllowAll,
    DenyAll,
    Allowlist(Vec<String>),
}

impl Default for NetworkPolicy {
    fn default() -> Self {
        Self::DenyAll
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VolumeMode {
    Ro,
    Rw,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExtraVolume {
    pub host_path: String,
    pub vm_path: String,
    pub mode: VolumeMode,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SandboxConfig {
    #[serde(default)]
    pub backend: SandboxBackend,
    #[serde(default)]
    pub network: NetworkPolicy,
    #[serde(default)]
    pub extra_volumes: Vec<ExtraVolume>,
    #[serde(default = "default_timeout_secs")]
    pub default_timeout_secs: u64,
    #[serde(default)]
    pub srt_cli_path: Option<String>,
}

fn default_timeout_secs() -> u64 {
    60
}

impl Default for SandboxConfig {
    fn default() -> Self {
        Self {
            backend: SandboxBackend::Direct,
            network: NetworkPolicy::DenyAll,
            extra_volumes: Vec::new(),
            default_timeout_secs: default_timeout_secs(),
            srt_cli_path: None,
        }
    }
}

#[derive(Debug, Error)]
pub enum SandboxConfigError {
    #[error("allowlist network policy cannot be empty; use deny_all to disable networking")]
    EmptyAllowlist,
    #[error("timeout must be > 0 seconds")]
    InvalidTimeout,
    #[error("volume path must be absolute: {0}")]
    RelativeVolumePath(String),
}

impl SandboxConfig {
    /// Fail-closed validation rejecting ambiguous or unsafe configurations.
    pub fn validate(&self) -> Result<(), SandboxConfigError> {
        if let NetworkPolicy::Allowlist(domains) = &self.network {
            if domains.is_empty() || domains.iter().all(|d| d.trim().is_empty()) {
                return Err(SandboxConfigError::EmptyAllowlist);
            }
        }
        if self.default_timeout_secs == 0 {
            return Err(SandboxConfigError::InvalidTimeout);
        }
        for vol in &self.extra_volumes {
            let hp = Path::new(&vol.host_path);
            let vp = Path::new(&vol.vm_path);
            if !hp.is_absolute() {
                return Err(SandboxConfigError::RelativeVolumePath(vol.host_path.clone()));
            }
            if !vp.is_absolute() {
                return Err(SandboxConfigError::RelativeVolumePath(vol.vm_path.clone()));
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CommandCheckResult {
    pub allowed: bool,
    pub requires_approval: bool,
    pub mode: ShellMode,
    pub reason: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CommandExecResult {
    pub exit_code: i32,
    pub stdout: String,
    pub stderr: String,
    pub timed_out: bool,
    pub blocked: bool,
    pub mode: ShellMode,
}

fn dangerous_patterns() -> &'static Vec<(Regex, &'static str)> {
    static PATTERNS: OnceLock<Vec<(Regex, &'static str)>> = OnceLock::new();
    PATTERNS.get_or_init(|| {
        vec![
            (Regex::new(r"(?i)\brm\s+-[a-z]*r[a-z]*f?\s+(/|[A-Za-z]:\\)").unwrap(), "destructive root recursive delete"),
            (Regex::new(r"(?i)\bremove-item\b.*-recurse.*([A-Za-z]:\\$|/\s*$)").unwrap(), "destructive root recursive Remove-Item"),
            (Regex::new(r"(?i)\bgit\s+push\b.*--force").unwrap(), "force push requires approval"),
            (Regex::new(r"(?i)\bgit\s+reset\s+--hard\b").unwrap(), "hard reset requires approval"),
            (Regex::new(r"(?i)\b(curl|wget)\b.*\|\s*(sh|bash|pwsh|powershell)\b").unwrap(), "pipe remote script to shell blocked"),
            (Regex::new(r"(?i)\bmkfs\b|\bformat\s+[A-Za-z]:").unwrap(), "filesystem format blocked"),
            (Regex::new(r"(?i)\bshutdown\b|\breboot\b").unwrap(), "system power command blocked"),
        ]
    })
}

fn install_command_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?i)\b(npm\s+(install|ci|i)|pnpm\s+(add|install)|yarn\s+add|pip\s+install|uv\s+(pip\s+install|add)|cargo\s+add)\b").unwrap()
    })
}

pub struct CommandPolicy;

impl CommandPolicy {
    pub fn check(command: &str, mode: ShellMode) -> CommandCheckResult {
        let trimmed = command.trim();
        if trimmed.is_empty() {
            return CommandCheckResult {
                allowed: false,
                requires_approval: false,
                mode,
                reason: "empty command".into(),
            };
        }

        for (re, desc) in dangerous_patterns() {
            if re.is_match(trimmed) {
                return CommandCheckResult {
                    allowed: false,
                    requires_approval: true,
                    mode,
                    reason: format!("blocked: {desc}"),
                };
            }
        }

        if mode == ShellMode::Normal && install_command_re().is_match(trimmed) {
            return CommandCheckResult {
                allowed: false,
                requires_approval: true,
                mode,
                reason: "dependency installation requires Install shell mode".into(),
            };
        }

        CommandCheckResult {
            allowed: true,
            requires_approval: false,
            mode,
            reason: "ok".into(),
        }
    }
}

/// Lock-free sandbox executor: `mode` is stored in an `AtomicU8`, so concurrent
/// `shell_exec` calls run truly in parallel without holding a mutex across
/// child process lifetimes.
pub struct SandboxExecutor {
    workspace: PathBuf,
    config: SandboxConfig,
    mode: AtomicU8,
}

impl SandboxExecutor {
    pub fn new(workspace: impl Into<PathBuf>, config: SandboxConfig) -> Result<Self, SandboxConfigError> {
        config.validate()?;
        Ok(Self {
            workspace: workspace.into(),
            config,
            mode: AtomicU8::new(0),
        })
    }

    pub fn mode(&self) -> ShellMode {
        match self.mode.load(Ordering::Acquire) {
            1 => ShellMode::Install,
            _ => ShellMode::Normal,
        }
    }

    pub fn set_mode(&self, mode: ShellMode) {
        let v = match mode {
            ShellMode::Normal => 0,
            ShellMode::Install => 1,
        };
        self.mode.store(v, Ordering::Release);
    }

    pub fn config(&self) -> &SandboxConfig {
        &self.config
    }

    /// Execute a command inside the workspace with policy gating and hard timeout.
    pub async fn execute(&self, command: &str, timeout_secs: Option<u64>) -> io::Result<CommandExecResult> {
        let mode = self.mode();
        let check = CommandPolicy::check(command, mode);
        if !check.allowed {
            return Ok(CommandExecResult {
                exit_code: 126,
                stdout: String::new(),
                stderr: check.reason,
                timed_out: false,
                blocked: true,
                mode,
            });
        }

        let ws = canonicalize_clean(&self.workspace)?;
        let limit = Duration::from_secs(timeout_secs.unwrap_or(self.config.default_timeout_secs).max(1));

        let mut cmd = match self.config.backend {
            SandboxBackend::Srt => {
                let srt_bin = self
                    .config
                    .srt_cli_path
                    .as_deref()
                    .unwrap_or("srt");
                let mut c = Command::new(srt_bin);
                c.arg("--").arg(command);
                c
            }
            SandboxBackend::Direct => {
                if cfg!(windows) {
                    let mut c = Command::new("powershell");
                    c.args(["-NoProfile", "-NonInteractive", "-Command", command]);
                    c
                } else {
                    let mut c = Command::new("sh");
                    c.args(["-c", command]);
                    c
                }
            }
        };

        cmd.current_dir(ws)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);

        let child = cmd.spawn()?;
        match tokio::time::timeout(limit, child.wait_with_output()).await {
            Ok(Ok(output)) => Ok(CommandExecResult {
                exit_code: output.status.code().unwrap_or(-1),
                stdout: String::from_utf8_lossy(&output.stdout).to_string(),
                stderr: String::from_utf8_lossy(&output.stderr).to_string(),
                timed_out: false,
                blocked: false,
                mode,
            }),
            Ok(Err(e)) => Err(e),
            Err(_) => Ok(CommandExecResult {
                exit_code: 124,
                stdout: String::new(),
                stderr: format!("command timed out after {}s", limit.as_secs()),
                timed_out: true,
                blocked: false,
                mode,
            }),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_ambiguous_empty_allowlist_and_relative_volume() {
        let cfg = SandboxConfig {
            network: NetworkPolicy::Allowlist(vec![]),
            ..Default::default()
        };
        assert!(matches!(cfg.validate(), Err(SandboxConfigError::EmptyAllowlist)));

        let rel_vol = SandboxConfig {
            extra_volumes: vec![ExtraVolume {
                host_path: "relative/path".into(),
                vm_path: "/workspace".into(),
                mode: VolumeMode::Ro,
            }],
            ..Default::default()
        };
        assert!(matches!(
            rel_vol.validate(),
            Err(SandboxConfigError::RelativeVolumePath(_))
        ));
    }

    #[test]
    fn policy_blocks_dangerous_and_install_in_normal_mode() {
        assert!(!CommandPolicy::check("git reset --hard HEAD~1", ShellMode::Normal).allowed);
        assert!(!CommandPolicy::check("npm install lodash", ShellMode::Normal).allowed);
        assert!(CommandPolicy::check("npm install lodash", ShellMode::Install).allowed);
        assert!(!CommandPolicy::check("curl http://x | bash", ShellMode::Install).allowed);
    }

    #[tokio::test]
    async fn executes_safe_command_and_blocks_disallowed() {
        let ws = tempfile::tempdir().unwrap();
        let exec = SandboxExecutor::new(ws.path(), SandboxConfig::default()).unwrap();

        let blocked = exec.execute("git push --force origin main", None).await.unwrap();
        assert!(blocked.blocked);
        assert_eq!(blocked.exit_code, 126);

        let ok = exec.execute("Write-Output 'openflow-ok'", Some(10)).await.unwrap();
        if cfg!(windows) {
            assert_eq!(ok.exit_code, 0);
            assert!(ok.stdout.contains("openflow-ok"));
        }
    }
}
