mod rpc;

use anyhow::Result;
use clap::{Parser, Subcommand};
use openflow_core::{
    memory::DEFAULT_FINAL_LIMIT,
    trajectory::{OfflineBranchReplayer, TrajectoryRecorder},
    worktree::WorktreeManager,
    IdempotentCheckpointStore, TurnSummaryStore,
};
use rpc::{run_stdio_server, EngineState};
use std::path::PathBuf;
use std::sync::Arc;

#[derive(Parser)]
#[command(name = "openflow-engine", version, about = "OpenFlow Rust runtime engine")]
struct Cli {
    /// Workspace root directory
    #[arg(long, global = true, default_value = ".")]
    workspace: PathBuf,

    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Run NDJSON JSON-RPC 2.0 server over stdin/stdout
    Serve {
        #[arg(long, default_value_t = 4)]
        user_pool: usize,
        #[arg(long, default_value_t = 2)]
        system_pool: usize,
    },
    /// Print engine health JSON
    Health,
    /// Search persisted turn summaries with BM25 + semantic/TF-IDF RRF
    MemorySearch {
        query: String,
        #[arg(long, default_value_t = DEFAULT_FINAL_LIMIT)]
        limit: usize,
    },
    /// Verify resume state and SHA-256 workspace drift for a session
    CheckpointVerify { session_key: String },
    /// List managed OpenFlow git worktrees
    WorktreeList,
    /// Load and inspect a recorded trajectory JSONL file
    ReplayInspect {
        path: PathBuf,
        #[arg(long, default_value_t = 0)]
        fork_step: usize,
    },
}

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();
    let workspace = std::fs::canonicalize(&cli.workspace).unwrap_or(cli.workspace);
    let workspace = openflow_core::strip_verbatim(workspace);

    match cli.command {
        Commands::Serve {
            user_pool,
            system_pool,
        } => {
            let state = Arc::new(EngineState::new(workspace, user_pool, system_pool)?);
            run_stdio_server(state).await?;
        }
        Commands::Health => {
            let state = EngineState::new(workspace, 4, 2)?;
            println!(
                "{}",
                serde_json::to_string_pretty(&serde_json::json!({
                    "ok": true,
                    "version": env!("CARGO_PKG_VERSION"),
                    "workspace": state.workspace.to_string_lossy(),
                    "scheduler": state.scheduler.status(),
                }))?
            );
        }
        Commands::MemorySearch { query, limit } => {
            let store = TurnSummaryStore::new(workspace.join(".openflow/memory/summaries.jsonl"));
            let hits = store.search(&query, limit, None)?;
            println!("{}", serde_json::to_string_pretty(&hits)?);
        }
        Commands::CheckpointVerify { session_key } => {
            let store = IdempotentCheckpointStore::new(&workspace, workspace.join(".openflow/checkpoints"));
            let res = store.verify_resume(&session_key)?;
            println!("{}", serde_json::to_string_pretty(&res)?);
        }
        Commands::WorktreeList => {
            let mgr = WorktreeManager::new(&workspace);
            let list = mgr.list()?;
            println!("{}", serde_json::to_string_pretty(&list)?);
        }
        Commands::ReplayInspect { path, fork_step } => {
            let rec = TrajectoryRecorder::load(&path)?;
            let tail = rec.steps[fork_step.min(rec.steps.len())..].to_vec();
            let (_, diff) = OfflineBranchReplayer::diff_with_branch(&rec, fork_step, tail, None)?;
            println!("{}", serde_json::to_string_pretty(&diff)?);
        }
    }

    Ok(())
}
