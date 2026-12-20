pub mod checkpoint;
pub mod context;
pub mod fs_tools;
pub mod memory;
pub mod path_util;
pub mod sandbox;
pub mod savepoint;
pub mod scheduler;
pub mod trajectory;
pub mod worktree;

pub use checkpoint::{
    IdempotentCheckpointStore, ResumeVerificationResult, ShadowGitCheckpoint, ShadowSnapshotInfo,
    StepCheckpointRecord,
};
pub use context::{
    ChatMessage, ContextBudget, ContextGovernor, GovernedContext, HistoryTrimmer,
    StructuredCompact, ToolCall, TrimOutcome,
};
pub use memory::{
    bm25_rank, dense_cosine_rank, rrf_fuse, tfidf_cosine_rank, tokenize_terms, RetrievalHit,
    TurnSummary, TurnSummaryStore,
};
pub use path_util::{normalize_rel, resolve_contained, sha256_bytes, sha256_text, strip_verbatim};
pub use sandbox::{
    CommandCheckResult, CommandExecResult, CommandPolicy, ExtraVolume, NetworkPolicy,
    SandboxBackend, SandboxConfig, SandboxExecutor, ShellMode, VolumeMode,
};
pub use savepoint::{
    compute_failure_fingerprint, normalize_error_text, EditSavepoint, EditSavepointManager,
    FailureRecord, FileSnapshot, RollbackOutcome,
};
pub use scheduler::{
    BusyPolicy, Origin, OriginPools, Scheduler, SchedulerDrainingError, SchedulerStatus,
    TurnHandle, TurnOutcome, TurnRequest,
};
pub use trajectory::{
    BranchReplayDiff, OfflineBranchReplayer, TrajectoryRecord, TrajectoryRecorder, TrajectoryStep,
};
pub use worktree::{WorktreeInfo, WorktreeManager, WorktreeMergeResult};
