//! NDJSON JSON-RPC 2.0 server exposing `openflow-core` runtime primitives
//! over stdin/stdout to the TypeScript orchestration layer.
//! All diagnostics MUST go to stderr so stdout stays strictly valid NDJSON.

use openflow_core::{
    context::{GovernRequest, HistoryTrimmer},
    fs_tools,
    memory::{summarize_turn_extractive, DEFAULT_FINAL_LIMIT},
    path_util::sha256_text,
    sandbox::{CommandPolicy, SandboxConfig, SandboxExecutor, ShellMode},
    savepoint::EditSavepointManager,
    scheduler::{BusyPolicy, Origin, Scheduler, TurnRequest},
    trajectory::{OfflineBranchReplayer, TrajectoryRecord, TrajectoryRecorder, TrajectoryStep},
    worktree::WorktreeManager,
    ContextGovernor, IdempotentCheckpointStore, ShadowGitCheckpoint, TurnSummaryStore,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::sync::{Mutex, Semaphore};
use tokio::task::JoinSet;

#[derive(Debug, Deserialize)]
struct RpcRequest {
    #[serde(default)]
    jsonrpc: Option<String>,
    id: Option<Value>,
    method: String,
    #[serde(default)]
    params: Value,
}

#[derive(Debug, Serialize)]
struct RpcError {
    code: i32,
    message: String,
}

#[derive(Debug, Serialize)]
struct RpcResponse {
    jsonrpc: &'static str,
    id: Value,
    #[serde(skip_serializing_if = "Option::is_none")]
    result: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    error: Option<RpcError>,
}

impl RpcResponse {
    fn ok(id: Value, result: Value) -> Self {
        Self {
            jsonrpc: "2.0",
            id,
            result: Some(result),
            error: None,
        }
    }

    fn err(id: Value, code: i32, message: impl Into<String>) -> Self {
        Self {
            jsonrpc: "2.0",
            id,
            result: None,
            error: Some(RpcError {
                code,
                message: message.into(),
            }),
        }
    }
}

pub struct EngineState {
    pub workspace: PathBuf,
    pub state_dir: PathBuf,
    pub scheduler: Arc<Scheduler>,
    pub memory: TurnSummaryStore,
    pub checkpoints: IdempotentCheckpointStore,
    pub shadow_git: ShadowGitCheckpoint,
    pub savepoints: Mutex<EditSavepointManager>,
    pub worktrees: WorktreeManager,
    pub sandbox: SandboxExecutor,
}

impl EngineState {
    pub fn new(workspace: PathBuf, user_pool: usize, system_pool: usize) -> anyhow::Result<Self> {
        let state_dir = workspace.join(".openflow");
        let memory = TurnSummaryStore::new(state_dir.join("memory").join("summaries.jsonl"));
        let checkpoints =
            IdempotentCheckpointStore::new(&workspace, state_dir.join("checkpoints"));
        let shadow_git = ShadowGitCheckpoint::new(&workspace, state_dir.join("shadow-git"));
        let savepoints = Mutex::new(EditSavepointManager::new(&workspace, 2));
        let worktrees = WorktreeManager::new(&workspace);
        let sandbox = SandboxExecutor::new(&workspace, SandboxConfig::default())?;

        let scheduler = Arc::new(Scheduler::new(
            user_pool,
            system_pool,
            Arc::new(|req, _mb| Box::pin(async move { Ok(req.turn_id) })),
        ));

        Ok(Self {
            workspace,
            state_dir,
            scheduler,
            memory,
            checkpoints,
            shadow_git,
            savepoints,
            worktrees,
            sandbox,
        })
    }

    async fn dispatch(&self, method: &str, params: Value) -> Result<Value, (i32, String)> {
        let invalid = |e: String| (-32602, e);
        let internal = |e: String| (-32000, e);

        match method {
            "engine.health" => {
                let status = self.scheduler.status();
                let sandbox_mode = self.sandbox.mode();
                Ok(json!({
                    "ok": true,
                    "version": env!("CARGO_PKG_VERSION"),
                    "workspace": self.workspace.to_string_lossy(),
                    "state_dir": self.state_dir.to_string_lossy(),
                    "sandbox_mode": sandbox_mode,
                    "scheduler": status,
                }))
            }

            // --- Scheduler ---
            "scheduler.status" => serde_json::to_value(self.scheduler.status())
                .map_err(|e| internal(e.to_string())),
            "scheduler.submit_lease" => {
                let conversation_id = req_str(&params, "conversation_id").map_err(invalid)?;
                let prompt = params
                    .get("prompt")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string();
                let origin: Origin = opt_deserialize(&params, "origin")?.unwrap_or(Origin::User);
                let policy: BusyPolicy =
                    opt_deserialize(&params, "policy")?.unwrap_or(BusyPolicy::Append);
                let req = TurnRequest::new(conversation_id, origin, prompt);
                let turn_id = req.turn_id.clone();
                let handle = self
                    .scheduler
                    .submit(req, policy)
                    .map_err(|e| internal(e.to_string()))?;
                let outcome = handle.wait().await;
                Ok(json!({ "turn_id": turn_id, "outcome": outcome }))
            }
            "scheduler.cancel_lane" => {
                let conversation_id = req_str(&params, "conversation_id").map_err(invalid)?;
                let stopped = self.scheduler.cancel_lane(&conversation_id);
                Ok(json!({ "conversation_id": conversation_id, "stopped": stopped }))
            }
            "scheduler.shutdown" => {
                let grace_ms = params
                    .get("grace_ms")
                    .and_then(Value::as_u64)
                    .unwrap_or(2000);
                let stopped = self
                    .scheduler
                    .shutdown(Duration::from_millis(grace_ms))
                    .await;
                Ok(json!({ "stopped": stopped }))
            }

            // --- Memory (Hybrid BM25 + Semantic/TF-IDF -> RRF) ---
            "memory.append_summary" => {
                let session_key = params
                    .get("session_key")
                    .and_then(Value::as_str)
                    .unwrap_or("default");
                let text = if let Some(t) = params.get("text").and_then(Value::as_str) {
                    t.to_string()
                } else {
                    let user_msg = params.get("user_message").and_then(Value::as_str).unwrap_or("");
                    let final_ans = params.get("final_answer").and_then(Value::as_str).unwrap_or("");
                    summarize_turn_extractive(user_msg, final_ans)
                };
                let embedding: Option<Vec<f32>> = opt_deserialize(&params, "embedding")?;
                let saved = self
                    .memory
                    .append(session_key, &text, embedding)
                    .map_err(|e| internal(e.to_string()))?;
                serde_json::to_value(saved).map_err(|e| internal(e.to_string()))
            }
            "memory.search" => {
                let query = req_str(&params, "query").map_err(invalid)?;
                let limit = params
                    .get("limit")
                    .and_then(Value::as_u64)
                    .map(|n| n as usize)
                    .unwrap_or(DEFAULT_FINAL_LIMIT);
                let q_emb: Option<Vec<f32>> = opt_deserialize(&params, "query_embedding")?;
                let hits = self
                    .memory
                    .search(&query, limit, q_emb.as_deref())
                    .map_err(|e| internal(e.to_string()))?;
                Ok(json!({ "hits": hits }))
            }

            // --- Context governance ---
            "context.govern" => {
                let req: GovernRequest =
                    serde_json::from_value(params).map_err(|e| invalid(e.to_string()))?;
                let governed = ContextGovernor::assemble(&req);
                serde_json::to_value(governed).map_err(|e| internal(e.to_string()))
            }
            "context.validate_history" => {
                let msgs: Vec<openflow_core::ChatMessage> = serde_json::from_value(
                    params
                        .get("messages")
                        .cloned()
                        .unwrap_or_else(|| Value::Array(Vec::new())),
                )
                .map_err(|e| invalid(e.to_string()))?;
                let errors = HistoryTrimmer::structural_errors(&msgs);
                Ok(json!({ "valid": errors.is_empty(), "errors": errors }))
            }

            // --- Edit-level savepoint rollback & failure memory ---
            "savepoint.begin" => {
                let session_key = req_str(&params, "session_key").map_err(invalid)?;
                let turn_id = req_str(&params, "turn_id").map_err(invalid)?;
                let target_files: Vec<String> =
                    opt_deserialize(&params, "target_files")?.unwrap_or_default();
                let baseline_failures: Vec<String> =
                    opt_deserialize(&params, "baseline_failures")?.unwrap_or_default();
                let sp = self
                    .savepoints
                    .lock()
                    .await
                    .begin_savepoint(session_key, turn_id, &target_files, &baseline_failures)
                    .map_err(|e| internal(e.to_string()))?;
                serde_json::to_value(sp).map_err(|e| internal(e.to_string()))
            }
            "savepoint.record_post_edit" => {
                let savepoint_id = req_str(&params, "savepoint_id").map_err(invalid)?;
                self.savepoints
                    .lock()
                    .await
                    .record_post_edit(&savepoint_id)
                    .map_err(|e| internal(e.to_string()))?;
                Ok(json!({ "ok": true }))
            }
            "savepoint.evaluate_rollback" => {
                let savepoint_id = req_str(&params, "savepoint_id").map_err(invalid)?;
                let after_failures: Vec<String> =
                    opt_deserialize(&params, "after_failures")?.unwrap_or_default();
                let error_output = params
                    .get("error_output")
                    .and_then(Value::as_str)
                    .unwrap_or("");
                let goal = params.get("goal").and_then(Value::as_str).unwrap_or("");
                let outcome = self
                    .savepoints
                    .lock()
                    .await
                    .evaluate_and_maybe_rollback(&savepoint_id, &after_failures, error_output, goal)
                    .map_err(|e| internal(e.to_string()))?;
                serde_json::to_value(outcome).map_err(|e| internal(e.to_string()))
            }
            "savepoint.drain_failure_memory" => {
                let session_key = req_str(&params, "session_key").map_err(invalid)?;
                let block = self
                    .savepoints
                    .lock()
                    .await
                    .drain_failure_context(&session_key);
                Ok(json!({ "block": block }))
            }

            // --- Idempotent checkpoints & shadow git ---
            "checkpoint.record_step" => {
                let session_key = req_str(&params, "session_key").map_err(invalid)?;
                let step_index = params
                    .get("step_index")
                    .and_then(Value::as_u64)
                    .unwrap_or(0) as usize;
                let idempotency_key = req_str(&params, "idempotency_key").map_err(invalid)?;
                let tool_name = req_str(&params, "tool_name").map_err(invalid)?;
                let tool_result = params
                    .get("tool_result")
                    .cloned()
                    .unwrap_or(Value::Null);
                let tracked_files: Vec<String> =
                    opt_deserialize(&params, "tracked_files")?.unwrap_or_default();
                let rec = self
                    .checkpoints
                    .record_step(
                        &session_key,
                        step_index,
                        &idempotency_key,
                        &tool_name,
                        tool_result,
                        &tracked_files,
                    )
                    .map_err(|e| internal(e.to_string()))?;
                serde_json::to_value(rec).map_err(|e| internal(e.to_string()))
            }
            "checkpoint.get_cached" => {
                let session_key = req_str(&params, "session_key").map_err(invalid)?;
                let idempotency_key = req_str(&params, "idempotency_key").map_err(invalid)?;
                let cached = self
                    .checkpoints
                    .get_cached_result(&session_key, &idempotency_key)
                    .map_err(|e| internal(e.to_string()))?;
                Ok(json!({ "hit": cached.is_some(), "result": cached }))
            }
            "checkpoint.track_files" => {
                let session_key = req_str(&params, "session_key").map_err(invalid)?;
                let tracked_files: Vec<String> =
                    opt_deserialize(&params, "tracked_files")?.unwrap_or_default();
                let updated = self
                    .checkpoints
                    .track_files(&session_key, &tracked_files)
                    .map_err(|e| internal(e.to_string()))?;
                Ok(json!({ "updated": updated }))
            }
            "checkpoint.verify_resume" => {
                let session_key = req_str(&params, "session_key").map_err(invalid)?;
                let res = self
                    .checkpoints
                    .verify_resume(&session_key)
                    .map_err(|e| internal(e.to_string()))?;
                serde_json::to_value(res).map_err(|e| internal(e.to_string()))
            }
            "checkpoint.shadow_snapshot" => {
                let turn_id = req_str(&params, "turn_id").map_err(invalid)?;
                let note = params.get("note").and_then(Value::as_str).unwrap_or("turn");
                let snap = self
                    .shadow_git
                    .snapshot_turn(&turn_id, note)
                    .map_err(|e| internal(e.to_string()))?;
                Ok(json!({ "snapshot": snap }))
            }
            "checkpoint.shadow_list" => {
                let limit = params
                    .get("limit")
                    .and_then(Value::as_u64)
                    .unwrap_or(20) as usize;
                let list = self
                    .shadow_git
                    .list_snapshots(limit)
                    .map_err(|e| internal(e.to_string()))?;
                Ok(json!({ "snapshots": list }))
            }

            // --- Git Worktree isolation ---
            "worktree.create" => {
                let task_id = req_str(&params, "task_id").map_err(invalid)?;
                let base_ref = params.get("base_ref").and_then(Value::as_str);
                let info = self
                    .worktrees
                    .create(&task_id, base_ref)
                    .map_err(|e| internal(e.to_string()))?;
                serde_json::to_value(info).map_err(|e| internal(e.to_string()))
            }
            "worktree.list" => {
                let list = self.worktrees.list().map_err(|e| internal(e.to_string()))?;
                Ok(json!({ "worktrees": list }))
            }
            "worktree.diff" => {
                let task_id = req_str(&params, "task_id").map_err(invalid)?;
                let diff = self
                    .worktrees
                    .diff(&task_id)
                    .map_err(|e| internal(e.to_string()))?;
                Ok(json!({ "diff": diff }))
            }
            "worktree.merge" => {
                let task_id = req_str(&params, "task_id").map_err(invalid)?;
                let res = self
                    .worktrees
                    .merge_to_base(&task_id)
                    .map_err(|e| internal(e.to_string()))?;
                serde_json::to_value(res).map_err(|e| internal(e.to_string()))
            }
            "worktree.remove" => {
                let task_id = req_str(&params, "task_id").map_err(invalid)?;
                let delete_branch = params
                    .get("delete_branch")
                    .and_then(Value::as_bool)
                    .unwrap_or(true);
                self.worktrees
                    .remove(&task_id, delete_branch)
                    .map_err(|e| internal(e.to_string()))?;
                Ok(json!({ "ok": true }))
            }

            // --- Sandbox & shell policy ---
            "sandbox.validate_config" => {
                let cfg: SandboxConfig =
                    serde_json::from_value(params).map_err(|e| invalid(e.to_string()))?;
                match cfg.validate() {
                    Ok(()) => Ok(json!({ "valid": true })),
                    Err(e) => Ok(json!({ "valid": false, "error": e.to_string() })),
                }
            }
            "sandbox.check_command" => {
                let command = req_str(&params, "command").map_err(invalid)?;
                let current_mode = self.sandbox.mode();
                let mode: ShellMode = opt_deserialize(&params, "mode")?.unwrap_or(current_mode);
                let res = CommandPolicy::check(&command, mode);
                serde_json::to_value(res).map_err(|e| internal(e.to_string()))
            }
            "sandbox.set_mode" => {
                let mode: ShellMode = opt_deserialize(&params, "mode")?
                    .ok_or_else(|| invalid("missing 'mode' (normal|install)".into()))?;
                self.sandbox.set_mode(mode);
                Ok(json!({ "mode": mode }))
            }
            "sandbox.exec" => {
                let command = req_str(&params, "command").map_err(invalid)?;
                let timeout_secs = params.get("timeout_secs").and_then(Value::as_u64);
                let res = self
                    .sandbox
                    .execute(&command, timeout_secs)
                    .await
                    .map_err(|e| internal(e.to_string()))?;
                serde_json::to_value(res).map_err(|e| internal(e.to_string()))
            }

            // --- Native Rust filesystem tools (zero V8 heap overhead) ---
            "tools.search_files" => {
                let query = req_str(&params, "query").map_err(invalid)?;
                let dir = params
                    .get("dir")
                    .and_then(Value::as_str)
                    .unwrap_or(".")
                    .to_string();
                let max_matches = params
                    .get("max_matches")
                    .and_then(Value::as_u64)
                    .map(|n| n as usize);
                let ws = self.workspace.clone();
                let matches = tokio::task::spawn_blocking(move || {
                    fs_tools::search_files(&ws, &dir, &query, max_matches)
                })
                .await
                .map_err(|e| internal(e.to_string()))?
                .map_err(|e| internal(e.to_string()))?;
                Ok(json!({ "matches": matches }))
            }
            "tools.read_file" => {
                let target = req_str(&params, "path").map_err(invalid)?;
                let ws = self.workspace.clone();
                let (rel, content) =
                    tokio::task::spawn_blocking(move || fs_tools::read_file(&ws, &target))
                        .await
                        .map_err(|e| internal(e.to_string()))?
                        .map_err(|e| internal(e.to_string()))?;
                Ok(json!({ "path": rel, "content": content }))
            }
            "tools.write_file" => {
                let target = req_str(&params, "path").map_err(invalid)?;
                let content = req_str(&params, "content").map_err(invalid)?;
                let ws = self.workspace.clone();
                let rel = tokio::task::spawn_blocking(move || {
                    fs_tools::write_file(&ws, &target, &content)
                })
                .await
                .map_err(|e| internal(e.to_string()))?
                .map_err(|e| internal(e.to_string()))?;
                Ok(json!({ "path": rel }))
            }
            "tools.edit_file" => {
                let target_path = req_str(&params, "path").map_err(invalid)?;
                let target = req_str(&params, "target").map_err(invalid)?;
                let replacement = req_str(&params, "replacement").map_err(invalid)?;
                let ws = self.workspace.clone();
                let rel = tokio::task::spawn_blocking(move || {
                    fs_tools::edit_file(&ws, &target_path, &target, &replacement)
                })
                .await
                .map_err(|e| internal(e.to_string()))?
                .map_err(|e| internal(e.to_string()))?;
                Ok(json!({ "path": rel }))
            }
            "tools.list_files" => {
                let dir = params
                    .get("dir")
                    .and_then(Value::as_str)
                    .unwrap_or(".")
                    .to_string();
                let ws = self.workspace.clone();
                let (rel, entries) =
                    tokio::task::spawn_blocking(move || fs_tools::list_files(&ws, &dir))
                        .await
                        .map_err(|e| internal(e.to_string()))?
                        .map_err(|e| internal(e.to_string()))?;
                Ok(json!({ "dir": rel, "entries": entries }))
            }
            "tools.exec_batch" => {
                let session_key = params
                    .get("session_key")
                    .and_then(Value::as_str)
                    .unwrap_or("default")
                    .to_string();
                let turn_id = params
                    .get("turn_id")
                    .and_then(Value::as_str)
                    .unwrap_or("turn")
                    .to_string();
                let step_index = params
                    .get("step_index")
                    .and_then(Value::as_u64)
                    .unwrap_or(0) as usize;
                let calls: Vec<BatchToolCall> = opt_deserialize(&params, "calls")?
                    .unwrap_or_default();

                let mut read_calls = Vec::new();
                let mut write_calls = Vec::new();
                for call in &calls {
                    if matches!(
                        call.name.as_str(),
                        "read_file" | "list_files" | "search_files" | "git_status" | "git_diff"
                    ) {
                        read_calls.push(call.clone());
                    } else {
                        write_calls.push(call.clone());
                    }
                }

                let mut results_map: HashMap<String, Value> = HashMap::new();

                // Read-only calls run concurrently inside Rust (zero V8 heap overhead).
                if !read_calls.is_empty() {
                    let mut set = JoinSet::new();
                    for call in read_calls {
                        let ws = self.workspace.clone();
                        let sb_cmd_ws = ws.clone();
                        let call_id = call.id.clone();
                        let name = call.name.clone();
                        let args = call.arguments.clone();
                        if matches!(name.as_str(), "git_status" | "git_diff") {
                            let cmd = if name == "git_status" { "git status -sb" } else { "git diff --stat" };
                            let sandbox_cfg = self.sandbox.config().clone();
                            let mode = self.sandbox.mode();
                            set.spawn(async move {
                                let res = match SandboxExecutor::new(sb_cmd_ws, sandbox_cfg) {
                                    Ok(exec) => {
                                        exec.set_mode(mode);
                                        exec.execute(cmd, None).await
                                    }
                                    Err(e) => Err(std::io::Error::new(std::io::ErrorKind::InvalidInput, e.to_string())),
                                };
                                let val = match res {
                                    Ok(r) => json!({ "id": call_id, "name": name, "ok": r.exit_code == 0, "cached": false, "output": if r.stdout.is_empty() { r.stderr } else { r.stdout } }),
                                    Err(e) => json!({ "id": call_id, "name": name, "ok": false, "cached": false, "error": e.to_string() }),
                                };
                                (call_id, val)
                            });
                        } else {
                            set.spawn(async move {
                                let val = tokio::task::spawn_blocking(move || exec_native_fs_call(&ws, &call_id, &name, &args))
                                    .await
                                    .unwrap_or_else(|e| json!({ "id": "", "ok": false, "cached": false, "error": e.to_string() }));
                                let id = val["id"].as_str().unwrap_or("").to_string();
                                (id, val)
                            });
                        }
                    }
                    while let Some(joined) = set.join_next().await {
                        if let Ok((id, val)) = joined {
                            results_map.insert(id, val);
                        }
                    }
                }

                // Mutating calls execute serially with O(1) WAL idempotency cache.
                for call in write_calls {
                    let idemp_key = sha256_text(&format!(
                        "{session_key}\0{turn_id}\0{step_index}\0{}\0{}\0{}",
                        call.id, call.name, call.arguments
                    ))[..24]
                        .to_string();
                    if let Ok(Some(cached)) = self.checkpoints.get_cached_result(&session_key, &idemp_key) {
                        results_map.insert(
                            call.id.clone(),
                            json!({ "id": call.id, "name": call.name, "ok": cached["ok"], "cached": true, "output": cached["output"], "error": cached["error"] }),
                        );
                        continue;
                    }
                    let (val, tracked) = if call.name == "shell_exec" {
                        let cmd = call.arguments.get("command").and_then(Value::as_str).unwrap_or("");
                        let timeout = call.arguments.get("timeout_secs").and_then(Value::as_u64);
                        let res = self.sandbox.execute(cmd, timeout).await;
                        let out = match res {
                            Ok(r) if r.blocked => json!({ "id": call.id, "name": call.name, "ok": false, "cached": false, "output": "", "error": format!("Sandbox blocked: {}", r.stderr) }),
                            Ok(r) => json!({ "id": call.id, "name": call.name, "ok": r.exit_code == 0, "cached": false, "output": if r.stderr.is_empty() { r.stdout } else { format!("{}\n{}", r.stdout.trim(), r.stderr.trim()) } }),
                            Err(e) => json!({ "id": call.id, "name": call.name, "ok": false, "cached": false, "output": "", "error": e.to_string() }),
                        };
                        (out, Vec::new())
                    } else {
                        let ws = self.workspace.clone();
                        let cid = call.id.clone();
                        let name = call.name.clone();
                        let args = call.arguments.clone();
                        let v = tokio::task::spawn_blocking(move || exec_native_fs_call(&ws, &cid, &name, &args))
                            .await
                            .unwrap_or_else(|e| json!({ "id": call.id, "name": call.name, "ok": false, "cached": false, "error": e.to_string() }));
                        let tf = v.get("tracked_files")
                            .and_then(Value::as_array)
                            .map(|arr| arr.iter().filter_map(Value::as_str).map(String::from).collect())
                            .unwrap_or_default();
                        (v, tf)
                    };
                    let _ = self.checkpoints.record_step(
                        &session_key,
                        step_index,
                        &idemp_key,
                        &call.name,
                        val.clone(),
                        &tracked,
                    );
                    results_map.insert(call.id.clone(), val);
                }

                let ordered: Vec<Value> = calls
                    .iter()
                    .filter_map(|c| results_map.remove(&c.id))
                    .collect();
                Ok(json!({ "results": ordered }))
            }

            // --- Trajectory recording & offline branch replay ---
            "trajectory.save" => {
                let path_str = req_str(&params, "path").map_err(invalid)?;
                let record: TrajectoryRecord = opt_deserialize(&params, "record")?
                    .ok_or_else(|| invalid("missing 'record'".into()))?;
                TrajectoryRecorder::save_record(&record, PathBuf::from(&path_str).as_path())
                    .map_err(|e| internal(e.to_string()))?;
                Ok(json!({ "ok": true, "path": path_str }))
            }
            "trajectory.load" => {
                let path_str = req_str(&params, "path").map_err(invalid)?;
                let record = TrajectoryRecorder::load(PathBuf::from(&path_str).as_path())
                    .map_err(|e| internal(e.to_string()))?;
                serde_json::to_value(record).map_err(|e| internal(e.to_string()))
            }
            "trajectory.replay" => {
                let record: TrajectoryRecord = opt_deserialize(&params, "record")?
                    .ok_or_else(|| invalid("missing 'record'".into()))?;
                let fork_step = params
                    .get("fork_step")
                    .and_then(Value::as_u64)
                    .unwrap_or(0) as usize;
                let branch_steps: Vec<TrajectoryStep> =
                    opt_deserialize(&params, "branch_steps")?.unwrap_or_default();
                let replayed_outcome = params
                    .get("replayed_outcome")
                    .and_then(Value::as_str)
                    .map(String::from);
                let (replayed, diff) = OfflineBranchReplayer::diff_with_branch(
                    &record,
                    fork_step,
                    branch_steps,
                    replayed_outcome,
                )
                .map_err(|e| internal(e.to_string()))?;
                Ok(json!({ "replayed": replayed, "diff": diff }))
            }

            // --- 4D Evaluation Suite ---
            "eval.run_all" => {
                let preregistered = params
                    .get("preregistered")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                let bundle = openflow_eval::run_full_eval(&self.workspace, preregistered)
                    .map_err(|e| internal(e.to_string()))?;
                if let Some(out_dir) = params.get("output_dir").and_then(Value::as_str) {
                    openflow_eval::write_artifacts(&bundle, std::path::Path::new(out_dir))
                        .map_err(|e| internal(e.to_string()))?;
                }
                serde_json::to_value(bundle).map_err(|e| internal(e.to_string()))
            }
            "eval.run_task" => {
                let report = openflow_eval::run_task_eval(&self.workspace)
                    .map_err(|e| internal(e.to_string()))?;
                serde_json::to_value(report).map_err(|e| internal(e.to_string()))
            }
            "eval.run_safety" => {
                let report = openflow_eval::run_safety_eval(&self.workspace)
                    .map_err(|e| internal(e.to_string()))?;
                serde_json::to_value(report).map_err(|e| internal(e.to_string()))
            }
            "eval.run_context" => {
                let report = openflow_eval::run_context_eval();
                serde_json::to_value(report).map_err(|e| internal(e.to_string()))
            }
            "eval.run_trajectory" => {
                let report = openflow_eval::run_trajectory_eval()
                    .map_err(|e| internal(e.to_string()))?;
                serde_json::to_value(report).map_err(|e| internal(e.to_string()))
            }

            _ => Err((-32601, format!("method not found: {method}"))),
        }
    }
}

fn req_str(params: &Value, key: &str) -> Result<String, String> {
    params
        .get(key)
        .and_then(Value::as_str)
        .map(String::from)
        .ok_or_else(|| format!("missing or invalid string field '{key}'"))
}

fn opt_deserialize<T: for<'de> Deserialize<'de>>(
    params: &Value,
    key: &str,
) -> Result<Option<T>, (i32, String)> {
    match params.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => serde_json::from_value(v.clone())
            .map(Some)
            .map_err(|e| (-32602, format!("invalid field '{key}': {e}"))),
    }
}

#[derive(Debug, Clone, Deserialize)]
struct BatchToolCall {
    id: String,
    name: String,
    #[serde(default)]
    arguments: Value,
}

fn exec_native_fs_call(ws: &std::path::Path, call_id: &str, name: &str, args: &Value) -> Value {
    match name {
        "read_file" => {
            let p = args.get("path").and_then(Value::as_str).unwrap_or("");
            match fs_tools::read_file(ws, p) {
                Ok((rel, content)) => json!({ "id": call_id, "name": name, "ok": true, "cached": false, "output": content, "tracked_files": [rel] }),
                Err(e) => json!({ "id": call_id, "name": name, "ok": false, "cached": false, "output": "", "error": e.to_string() }),
            }
        }
        "write_file" => {
            let p = args.get("path").and_then(Value::as_str).unwrap_or("");
            let content = args.get("content").and_then(Value::as_str).unwrap_or("");
            match fs_tools::write_file(ws, p, content) {
                Ok(rel) => json!({ "id": call_id, "name": name, "ok": true, "cached": false, "output": format!("Wrote {rel}"), "tracked_files": [rel] }),
                Err(e) => json!({ "id": call_id, "name": name, "ok": false, "cached": false, "output": "", "error": e.to_string() }),
            }
        }
        "edit_file" => {
            let p = args.get("path").and_then(Value::as_str).unwrap_or("");
            let target = args.get("target").and_then(Value::as_str).unwrap_or("");
            let replacement = args.get("replacement").and_then(Value::as_str).unwrap_or("");
            match fs_tools::edit_file(ws, p, target, replacement) {
                Ok(rel) => json!({ "id": call_id, "name": name, "ok": true, "cached": false, "output": format!("Edited {rel}"), "tracked_files": [rel] }),
                Err(e) => json!({ "id": call_id, "name": name, "ok": false, "cached": false, "output": "", "error": e.to_string() }),
            }
        }
        "list_files" => {
            let dir = args.get("dir").and_then(Value::as_str).unwrap_or(".");
            match fs_tools::list_files(ws, dir) {
                Ok((rel, entries)) => json!({ "id": call_id, "name": name, "ok": true, "cached": false, "output": format!("Directory {rel}:\n{}", entries.join("\n")) }),
                Err(e) => json!({ "id": call_id, "name": name, "ok": false, "cached": false, "output": "", "error": e.to_string() }),
            }
        }
        "search_files" => {
            let query = args.get("query").and_then(Value::as_str).unwrap_or("");
            let dir = args.get("dir").and_then(Value::as_str).unwrap_or(".");
            let max_matches = args.get("max_matches").and_then(Value::as_u64).map(|n| n as usize);
            match fs_tools::search_files(ws, dir, query, max_matches) {
                Ok(matches) => json!({ "id": call_id, "name": name, "ok": true, "cached": false, "output": if matches.is_empty() { "(no matches)".into() } else { matches.join("\n") } }),
                Err(e) => json!({ "id": call_id, "name": name, "ok": false, "cached": false, "output": "", "error": e.to_string() }),
            }
        }
        _ => json!({ "id": call_id, "name": name, "ok": false, "cached": false, "output": "", "error": format!("Unknown tool: {name}") }),
    }
}

pub async fn run_stdio_server(state: Arc<EngineState>) -> anyhow::Result<()> {
    let stdin = BufReader::new(tokio::io::stdin());
    let mut lines = stdin.lines();
    let stdout = Arc::new(Mutex::new(tokio::io::stdout()));
    let concurrency = Arc::new(Semaphore::new(128));
    let mut inflight = JoinSet::new();

    while let Some(line) = lines.next_line().await? {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let parsed: Result<RpcRequest, _> = serde_json::from_str(trimmed);
        let state_c = Arc::clone(&state);
        let stdout_c = Arc::clone(&stdout);
        let permit = Arc::clone(&concurrency).acquire_owned().await?;

        inflight.spawn(async move {
            let _permit = permit;
            let resp = match parsed {
                Ok(req) => {
                    let _ = req.jsonrpc;
                    let id = req.id.unwrap_or(Value::Null);
                    match state_c.dispatch(&req.method, req.params).await {
                        Ok(result) => RpcResponse::ok(id, result),
                        Err((code, msg)) => RpcResponse::err(id, code, msg),
                    }
                }
                Err(e) => RpcResponse::err(Value::Null, -32700, format!("parse error: {e}")),
            };
            if let Ok(encoded) = serde_json::to_string(&resp) {
                let mut out = stdout_c.lock().await;
                let _ = out.write_all(encoded.as_bytes()).await;
                let _ = out.write_all(b"\n").await;
                let _ = out.flush().await;
            }
        });
    }

    // Drain in-flight requests cleanly before shutting down scheduler.
    while inflight.join_next().await.is_some() {}
    let _ = state.scheduler.shutdown(Duration::from_millis(500)).await;
    Ok(())
}
