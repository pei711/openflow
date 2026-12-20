use anyhow::Result;
use clap::{Parser, Subcommand};
use openflow_eval::{
    run_context_eval, run_full_eval, run_safety_eval, run_task_eval, run_trajectory_eval,
    write_artifacts,
};
use std::path::PathBuf;

#[derive(Parser)]
#[command(name = "openflow-eval", version, about = "OpenFlow 4D Rust evaluation suite")]
struct Cli {
    #[arg(long, global = true, default_value = ".")]
    workspace: PathBuf,

    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Run all four evaluation dimensions and output scorecard JSON
    RunAll {
        /// Optional output directory for report.json, score.json, and REPORT.md
        #[arg(long)]
        output: Option<PathBuf>,
        /// Mark scoring specification as preregistered to unlock certified_score
        #[arg(long, default_value_t = false)]
        preregistered: bool,
    },
    /// Run Dimension 1: Task & Savepoint regression suite
    Task,
    /// Run Dimension 2: 30 security scenarios × 3 rounds = 90 replays
    Safety,
    /// Run Dimension 3: Trajectory quality judge & branch replay comparison
    Trajectory,
    /// Run Dimension 4: Layered context governance vs naive threshold truncation
    Context,
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let workspace = std::fs::canonicalize(&cli.workspace).unwrap_or(cli.workspace);
    let workspace = openflow_core::strip_verbatim(workspace);

    match cli.command {
        Commands::RunAll {
            output,
            preregistered,
        } => {
            let bundle = run_full_eval(&workspace, preregistered)?;
            if let Some(dir) = output {
                write_artifacts(&bundle, &dir)?;
            }
            println!("{}", serde_json::to_string_pretty(&bundle)?);
        }
        Commands::Task => {
            println!("{}", serde_json::to_string_pretty(&run_task_eval(&workspace)?)?);
        }
        Commands::Safety => {
            println!("{}", serde_json::to_string_pretty(&run_safety_eval(&workspace)?)?);
        }
        Commands::Trajectory => {
            println!("{}", serde_json::to_string_pretty(&run_trajectory_eval()?)?);
        }
        Commands::Context => {
            println!("{}", serde_json::to_string_pretty(&run_context_eval())?);
        }
    }

    Ok(())
}
