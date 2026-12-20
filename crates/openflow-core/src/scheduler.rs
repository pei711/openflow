//! Session-scoped Lane/Worker scheduler with isolated origin concurrency pools,
//! preemption policies (`Append`, `Interrupt`, `Inject`), idle lane reaping,
//! and 4-phase graceful shutdown (`seal -> drain -> grace -> cascade`).

use serde::{Deserialize, Serialize};
use std::collections::{HashMap, VecDeque};
use std::future::Future;
use std::pin::Pin;
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc, Mutex,
};
use std::time::{Duration, Instant};
use thiserror::Error;
use tokio::sync::{oneshot, Notify, Semaphore};
use uuid::Uuid;

const DEPTH_WARN_THRESHOLD: usize = 50;

/// Origin of a turn request. User and runtime origins use separate semaphore pools
/// so background Cron/Subagent jobs never starve interactive user turns.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Origin {
    User,
    Cron,
    Subagent,
}

/// Queue policy when a lane already has an active running turn.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum BusyPolicy {
    #[default]
    Append,
    Interrupt,
    Inject,
}

/// Unit of work submitted to a session lane.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TurnRequest {
    pub turn_id: String,
    pub conversation_id: String,
    pub origin: Origin,
    pub prompt: String,
}

impl TurnRequest {
    pub fn new(
        conversation_id: impl Into<String>,
        origin: Origin,
        prompt: impl Into<String>,
    ) -> Self {
        Self {
            turn_id: format!("turn-{}", &Uuid::new_v4().simple().to_string()[..12]),
            conversation_id: conversation_id.into(),
            origin,
            prompt: prompt.into(),
        }
    }
}

/// Terminal result of a scheduled turn.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TurnOutcome {
    Completed {
        output: String,
        injected_count: usize,
    },
    Cancelled,
    Failed {
        error: String,
    },
}

/// Returned immediately by `Scheduler::submit`. Wait on `wait()` for the
/// worker-owned terminal outcome.
pub struct TurnHandle {
    pub turn_id: String,
    pub conversation_id: String,
    rx: oneshot::Receiver<TurnOutcome>,
}

impl TurnHandle {
    pub async fn wait(self) -> TurnOutcome {
        self.rx.await.unwrap_or(TurnOutcome::Cancelled)
    }

    pub fn try_wait(&mut self) -> Option<TurnOutcome> {
        match self.rx.try_recv() {
            Ok(outcome) => Some(outcome),
            Err(oneshot::error::TryRecvError::Empty) => None,
            Err(oneshot::error::TryRecvError::Closed) => Some(TurnOutcome::Cancelled),
        }
    }
}

#[derive(Debug, Error)]
#[error("scheduler is draining and no longer accepts new turns")]
pub struct SchedulerDrainingError;

/// Snapshot of scheduler health and queue pressure.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SchedulerStatus {
    pub draining: bool,
    pub active_lanes: usize,
    pub running_turns: usize,
    pub pending_turns: usize,
    pub inject_mailbox_turns: usize,
    pub user_permits_available: usize,
    pub system_permits_available: usize,
    pub user_pool_size: usize,
    pub system_pool_size: usize,
}

/// Separate semaphore pools isolating interactive user turns from system work.
pub struct OriginPools {
    user: Arc<Semaphore>,
    system: Arc<Semaphore>,
    user_size: usize,
    system_size: usize,
}

impl OriginPools {
    pub fn new(user: usize, system: usize) -> Self {
        let user_size = user.max(1);
        let system_size = system.max(1);
        Self {
            user: Arc::new(Semaphore::new(user_size)),
            system: Arc::new(Semaphore::new(system_size)),
            user_size,
            system_size,
        }
    }

    pub fn for_origin(&self, origin: Origin) -> Arc<Semaphore> {
        match origin {
            Origin::User => Arc::clone(&self.user),
            Origin::Cron | Origin::Subagent => Arc::clone(&self.system),
        }
    }

    pub fn user_available(&self) -> usize {
        self.user.available_permits()
    }

    pub fn system_available(&self) -> usize {
        self.system.available_permits()
    }
}

/// Mailbox handed to the running turn executor so it can drain `INJECT`
/// requests at tool-loop boundaries.
#[derive(Clone)]
pub struct InjectMailbox {
    lane: Arc<Lane>,
}

impl InjectMailbox {
    pub fn drain(&self) -> Vec<TurnRequest> {
        let mut state = self.lane.state.lock().unwrap();
        let mut drained = Vec::new();
        while let Some(item) = state.inject_mailbox.pop_front() {
            drained.push(item.req);
            state.drained_injects.push(item.tx);
        }
        drained
    }
}

pub type TurnFuture = Pin<Box<dyn Future<Output = Result<String, String>> + Send + 'static>>;
pub type TurnExecutorFn =
    Arc<dyn Fn(TurnRequest, InjectMailbox) -> TurnFuture + Send + Sync + 'static>;

struct QueuedTurn {
    req: TurnRequest,
    tx: oneshot::Sender<TurnOutcome>,
}

struct CancelToken {
    cancelled: AtomicBool,
    notify: Notify,
}

impl CancelToken {
    fn new() -> Self {
        Self {
            cancelled: AtomicBool::new(false),
            notify: Notify::new(),
        }
    }

    fn cancel(&self) {
        self.cancelled.store(true, Ordering::Release);
        self.notify.notify_waiters();
    }

    fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Acquire)
    }

    async fn wait_cancelled(&self) {
        if self.is_cancelled() {
            return;
        }
        let notified = self.notify.notified();
        if self.is_cancelled() {
            return;
        }
        notified.await;
    }
}

struct RunningTurn {
    turn_id: String,
    cancel: Arc<CancelToken>,
}

struct LaneState {
    pending: VecDeque<QueuedTurn>,
    inject_mailbox: VecDeque<QueuedTurn>,
    drained_injects: Vec<oneshot::Sender<TurnOutcome>>,
    running: Option<RunningTurn>,
    worker_active: bool,
    idle_since: Option<Instant>,
    depth_warned: bool,
}

impl Default for LaneState {
    fn default() -> Self {
        Self {
            pending: VecDeque::new(),
            inject_mailbox: VecDeque::new(),
            drained_injects: Vec::new(),
            running: None,
            worker_active: false,
            idle_since: None,
            depth_warned: false,
        }
    }
}

struct Lane {
    conversation_id: String,
    state: Mutex<LaneState>,
    pools: Arc<OriginPools>,
    executor: TurnExecutorFn,
}

impl Lane {
    fn new(conversation_id: String, pools: Arc<OriginPools>, executor: TurnExecutorFn) -> Self {
        Self {
            conversation_id,
            state: Mutex::new(LaneState::default()),
            pools,
            executor,
        }
    }

    fn push_pending(state: &mut LaneState, item: QueuedTurn, front: bool, conv_id: &str) {
        if front {
            state.pending.push_front(item);
        } else {
            state.pending.push_back(item);
        }
        if state.pending.len() >= DEPTH_WARN_THRESHOLD && !state.depth_warned {
            state.depth_warned = true;
            eprintln!(
                "[openflow::scheduler] lane {conv_id} pending queue reached depth {}",
                state.pending.len()
            );
        } else if state.pending.len() < DEPTH_WARN_THRESHOLD {
            state.depth_warned = false;
        }
    }

    fn submit(self: &Arc<Self>, req: TurnRequest, policy: BusyPolicy) -> TurnHandle {
        let turn_id = req.turn_id.clone();
        let conversation_id = req.conversation_id.clone();
        let (tx, rx) = oneshot::channel();
        let item = QueuedTurn { req, tx };

        let should_spawn = {
            let mut state = self.state.lock().unwrap();
            state.idle_since = None;
            let is_running = state.running.is_some();

            match (policy, is_running) {
                (BusyPolicy::Interrupt, true) => {
                    if let Some(running) = state.running.take() {
                        running.cancel.cancel();
                    }
                    Self::push_pending(&mut state, item, true, &self.conversation_id);
                }
                (BusyPolicy::Inject, true) => {
                    state.inject_mailbox.push_back(item);
                    return TurnHandle {
                        turn_id,
                        conversation_id,
                        rx,
                    };
                }
                _ => {
                    Self::push_pending(&mut state, item, false, &self.conversation_id);
                }
            }

            if state.worker_active {
                false
            } else {
                state.worker_active = true;
                true
            }
        };

        if should_spawn {
            let lane = Arc::clone(self);
            tokio::spawn(async move {
                lane.run_worker().await;
            });
        }

        TurnHandle {
            turn_id,
            conversation_id,
            rx,
        }
    }

    fn cancel_turn(&self, turn_id: &str) -> bool {
        let mut state = self.state.lock().unwrap();
        if let Some(pos) = state.pending.iter().position(|q| q.req.turn_id == turn_id) {
            if let Some(item) = state.pending.remove(pos) {
                let _ = item.tx.send(TurnOutcome::Cancelled);
            }
            return true;
        }
        if let Some(pos) = state
            .inject_mailbox
            .iter()
            .position(|q| q.req.turn_id == turn_id)
        {
            if let Some(item) = state.inject_mailbox.remove(pos) {
                let _ = item.tx.send(TurnOutcome::Cancelled);
            }
            return true;
        }
        if state
            .running
            .as_ref()
            .is_some_and(|r| r.turn_id == turn_id)
        {
            if let Some(running) = state.running.take() {
                running.cancel.cancel();
            }
            return true;
        }
        false
    }

    fn cancel_running(&self) -> usize {
        let mut state = self.state.lock().unwrap();
        if let Some(running) = state.running.take() {
            running.cancel.cancel();
            1
        } else {
            0
        }
    }

    fn drain_pending(&self) -> usize {
        let mut state = self.state.lock().unwrap();
        let mut stopped = 0;
        while let Some(item) = state.pending.pop_front() {
            let _ = item.tx.send(TurnOutcome::Cancelled);
            stopped += 1;
        }
        while let Some(item) = state.inject_mailbox.pop_front() {
            let _ = item.tx.send(TurnOutcome::Cancelled);
            stopped += 1;
        }
        stopped
    }

    fn cancel_all(&self) -> usize {
        self.cancel_running() + self.drain_pending()
    }

    fn snapshot(&self) -> (usize, usize, usize) {
        let state = self.state.lock().unwrap();
        (
            usize::from(state.running.is_some()),
            state.pending.len(),
            state.inject_mailbox.len(),
        )
    }

    fn has_work(&self) -> bool {
        let state = self.state.lock().unwrap();
        state.running.is_some()
            || state.worker_active
            || !state.pending.is_empty()
            || !state.inject_mailbox.is_empty()
    }

    fn idle_for(&self, now: Instant) -> Option<Duration> {
        let state = self.state.lock().unwrap();
        if state.worker_active
            || state.running.is_some()
            || !state.pending.is_empty()
            || !state.inject_mailbox.is_empty()
        {
            return None;
        }
        state.idle_since.map(|t| now.saturating_duration_since(t))
    }

    async fn run_worker(self: Arc<Self>) {
        loop {
            let next = {
                let mut state = self.state.lock().unwrap();
                while let Some(leftover) = state.inject_mailbox.pop_front() {
                    Self::push_pending(&mut state, leftover, false, &self.conversation_id);
                }
                if let Some(item) = state.pending.pop_front() {
                    Some(item)
                } else {
                    state.worker_active = false;
                    state.idle_since = Some(Instant::now());
                    None
                }
            };

            let Some(item) = next else {
                break;
            };

            let cancel = Arc::new(CancelToken::new());
            let turn_id = item.req.turn_id.clone();
            {
                let mut state = self.state.lock().unwrap();
                state.drained_injects.clear();
                state.running = Some(RunningTurn {
                    turn_id: turn_id.clone(),
                    cancel: Arc::clone(&cancel),
                });
            }

            let pool = self.pools.for_origin(item.req.origin);
            let permit = tokio::select! {
                biased;
                _ = cancel.wait_cancelled() => None,
                acquired = pool.acquire_owned() => acquired.ok(),
            };

            let outcome = if let Some(_permit) = permit {
                if cancel.is_cancelled() {
                    TurnOutcome::Cancelled
                } else {
                    let mailbox = InjectMailbox {
                        lane: Arc::clone(&self),
                    };
                    let fut = (self.executor)(item.req.clone(), mailbox);
                    tokio::select! {
                        biased;
                        _ = cancel.wait_cancelled() => TurnOutcome::Cancelled,
                        res = fut => match res {
                            Ok(output) => {
                                let injected_count = self.state.lock().unwrap().drained_injects.len();
                                TurnOutcome::Completed {
                                    output,
                                    injected_count,
                                }
                            }
                            Err(error) => TurnOutcome::Failed { error },
                        },
                    }
                }
            } else {
                TurnOutcome::Cancelled
            };

            let drained_senders = {
                let mut state = self.state.lock().unwrap();
                if state.running.as_ref().is_some_and(|r| r.turn_id == turn_id) {
                    state.running = None;
                }
                std::mem::take(&mut state.drained_injects)
            };

            for inject_tx in drained_senders {
                let _ = inject_tx.send(outcome.clone());
            }
            let _ = item.tx.send(outcome);
        }
    }
}

/// Top-level multi-session runtime scheduler.
pub struct Scheduler {
    pools: Arc<OriginPools>,
    executor: TurnExecutorFn,
    lanes: Mutex<HashMap<String, Arc<Lane>>>,
    draining: AtomicBool,
    idle_ttl: Duration,
}

impl Scheduler {
    pub fn new(user_pool: usize, system_pool: usize, executor: TurnExecutorFn) -> Self {
        Self {
            pools: Arc::new(OriginPools::new(user_pool, system_pool)),
            executor,
            lanes: Mutex::new(HashMap::new()),
            draining: AtomicBool::new(false),
            idle_ttl: Duration::from_secs(300),
        }
    }

    pub fn with_idle_ttl(mut self, ttl: Duration) -> Self {
        self.idle_ttl = ttl;
        self
    }

    pub fn submit(
        &self,
        req: TurnRequest,
        policy: BusyPolicy,
    ) -> Result<TurnHandle, SchedulerDrainingError> {
        if self.draining.load(Ordering::Acquire) {
            return Err(SchedulerDrainingError);
        }
        let lane = {
            let mut lanes = self.lanes.lock().unwrap();
            Arc::clone(
                lanes
                    .entry(req.conversation_id.clone())
                    .or_insert_with(|| {
                        Arc::new(Lane::new(
                            req.conversation_id.clone(),
                            Arc::clone(&self.pools),
                            Arc::clone(&self.executor),
                        ))
                    }),
            )
        };
        Ok(lane.submit(req, policy))
    }

    pub fn cancel_turn(&self, conversation_id: &str, turn_id: &str) -> bool {
        let lane = self.lanes.lock().unwrap().get(conversation_id).cloned();
        lane.is_some_and(|l| l.cancel_turn(turn_id))
    }

    pub fn cancel_lane(&self, conversation_id: &str) -> usize {
        let lane = self.lanes.lock().unwrap().get(conversation_id).cloned();
        lane.map_or(0, |l| l.cancel_all())
    }

    pub fn status(&self) -> SchedulerStatus {
        let lanes: Vec<Arc<Lane>> = self.lanes.lock().unwrap().values().cloned().collect();
        let mut running_turns = 0;
        let mut pending_turns = 0;
        let mut inject_mailbox_turns = 0;
        for lane in &lanes {
            let (r, p, i) = lane.snapshot();
            running_turns += r;
            pending_turns += p;
            inject_mailbox_turns += i;
        }
        SchedulerStatus {
            draining: self.draining.load(Ordering::Acquire),
            active_lanes: lanes.len(),
            running_turns,
            pending_turns,
            inject_mailbox_turns,
            user_permits_available: self.pools.user_available(),
            system_permits_available: self.pools.system_available(),
            user_pool_size: self.pools.user_size,
            system_pool_size: self.pools.system_size,
        }
    }

    pub fn reap_idle_lanes(&self, now: Instant) -> usize {
        let mut lanes = self.lanes.lock().unwrap();
        let before = lanes.len();
        lanes.retain(|_, lane| {
            lane.idle_for(now)
                .map_or(true, |elapsed| elapsed < self.idle_ttl)
        });
        before - lanes.len()
    }

    pub async fn shutdown(&self, grace: Duration) -> usize {
        self.draining.store(true, Ordering::Release);
        let lanes: Vec<Arc<Lane>> = self.lanes.lock().unwrap().values().cloned().collect();
        let mut cancelled = 0;
        for lane in &lanes {
            cancelled += lane.drain_pending();
        }
        let deadline = Instant::now() + grace;
        while Instant::now() < deadline {
            if lanes.iter().all(|l| !l.has_work()) {
                return cancelled;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        for lane in &lanes {
            cancelled += lane.cancel_all();
        }
        let hard_deadline = Instant::now() + Duration::from_secs(2);
        while Instant::now() < hard_deadline {
            if lanes.iter().all(|l| !l.has_work()) {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        cancelled
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    #[tokio::test]
    async fn same_session_serializes_and_cross_session_parallelizes() {
        let log = Arc::new(Mutex::new(Vec::<String>::new()));
        let active = Arc::new(AtomicUsize::new(0));
        let max_active = Arc::new(AtomicUsize::new(0));

        let log_c = Arc::clone(&log);
        let active_c = Arc::clone(&active);
        let max_c = Arc::clone(&max_active);

        let scheduler = Scheduler::new(
            4,
            2,
            Arc::new(move |req, _mb| {
                let log = Arc::clone(&log_c);
                let active = Arc::clone(&active_c);
                let max_active = Arc::clone(&max_c);
                Box::pin(async move {
                    let cur = active.fetch_add(1, Ordering::SeqCst) + 1;
                    max_active.fetch_max(cur, Ordering::SeqCst);
                    log.lock().unwrap().push(format!("start:{}", req.prompt));
                    tokio::time::sleep(Duration::from_millis(45)).await;
                    log.lock().unwrap().push(format!("end:{}", req.prompt));
                    active.fetch_sub(1, Ordering::SeqCst);
                    Ok(req.prompt)
                })
            }),
        );

        let a1 = scheduler
            .submit(TurnRequest::new("sess-a", Origin::User, "a1"), BusyPolicy::Append)
            .unwrap();
        let a2 = scheduler
            .submit(TurnRequest::new("sess-a", Origin::User, "a2"), BusyPolicy::Append)
            .unwrap();
        let b1 = scheduler
            .submit(TurnRequest::new("sess-b", Origin::User, "b1"), BusyPolicy::Append)
            .unwrap();

        let (ra1, ra2, rb1) = tokio::join!(a1.wait(), a2.wait(), b1.wait());
        assert!(matches!(ra1, TurnOutcome::Completed { output, .. } if output == "a1"));
        assert!(matches!(ra2, TurnOutcome::Completed { output, .. } if output == "a2"));
        assert!(matches!(rb1, TurnOutcome::Completed { output, .. } if output == "b1"));

        assert!(max_active.load(Ordering::SeqCst) >= 2);

        let events = log.lock().unwrap().clone();
        let end_a1 = events.iter().position(|e| e == "end:a1").unwrap();
        let start_a2 = events.iter().position(|e| e == "start:a2").unwrap();
        assert!(end_a1 < start_a2, "events={events:?}");
    }

    #[tokio::test]
    async fn user_pool_is_isolated_from_saturated_system_pool() {
        let user_finished_while_system_blocked = Arc::new(AtomicBool::new(false));
        let sys_gate = Arc::new(Notify::new());
        let flag = Arc::clone(&user_finished_while_system_blocked);
        let gate = Arc::clone(&sys_gate);

        let scheduler = Scheduler::new(
            1,
            1,
            Arc::new(move |req, _mb| {
                let flag = Arc::clone(&flag);
                let gate = Arc::clone(&gate);
                Box::pin(async move {
                    if req.origin == Origin::Cron {
                        gate.notified().await;
                        Ok("cron-done".into())
                    } else {
                        flag.store(true, Ordering::SeqCst);
                        Ok("user-fast".into())
                    }
                })
            }),
        );

        let cron = scheduler
            .submit(TurnRequest::new("bg", Origin::Cron, "job"), BusyPolicy::Append)
            .unwrap();
        tokio::time::sleep(Duration::from_millis(20)).await;

        let user = scheduler
            .submit(TurnRequest::new("fg", Origin::User, "hi"), BusyPolicy::Append)
            .unwrap();
        let user_res = tokio::time::timeout(Duration::from_millis(200), user.wait())
            .await
            .expect("user turn must not be blocked by saturated system pool");
        assert!(matches!(user_res, TurnOutcome::Completed { output, .. } if output == "user-fast"));
        assert!(user_finished_while_system_blocked.load(Ordering::SeqCst));

        sys_gate.notify_waiters();
        let cron_res = cron.wait().await;
        assert!(matches!(cron_res, TurnOutcome::Completed { output, .. } if output == "cron-done"));
    }

    #[tokio::test]
    async fn interrupt_cancels_running_and_preempts_queue() {
        let scheduler = Scheduler::new(
            2,
            1,
            Arc::new(move |req, _mb| {
                Box::pin(async move {
                    if req.prompt == "slow" {
                        tokio::time::sleep(Duration::from_secs(5)).await;
                    }
                    Ok(format!("ok:{}", req.prompt))
                })
            }),
        );

        let h1 = scheduler
            .submit(TurnRequest::new("s", Origin::User, "slow"), BusyPolicy::Append)
            .unwrap();
        tokio::time::sleep(Duration::from_millis(25)).await;

        let h2 = scheduler
            .submit(TurnRequest::new("s", Origin::User, "queued"), BusyPolicy::Append)
            .unwrap();
        let h3 = scheduler
            .submit(TurnRequest::new("s", Origin::User, "urgent"), BusyPolicy::Interrupt)
            .unwrap();

        assert_eq!(h1.wait().await, TurnOutcome::Cancelled);
        assert!(matches!(h3.wait().await, TurnOutcome::Completed { output, .. } if output == "ok:urgent"));
        assert!(matches!(h2.wait().await, TurnOutcome::Completed { output, .. } if output == "ok:queued"));
    }

    #[tokio::test]
    async fn inject_drains_into_running_turn_and_shares_outcome() {
        let scheduler = Scheduler::new(
            2,
            1,
            Arc::new(move |req, mb| {
                Box::pin(async move {
                    tokio::time::sleep(Duration::from_millis(50)).await;
                    let extra = mb.drain();
                    Ok(format!("{}+{}", req.prompt, extra.len()))
                })
            }),
        );

        let host = scheduler
            .submit(TurnRequest::new("s", Origin::User, "host"), BusyPolicy::Append)
            .unwrap();
        tokio::time::sleep(Duration::from_millis(15)).await;
        let inj = scheduler
            .submit(TurnRequest::new("s", Origin::User, "extra"), BusyPolicy::Inject)
            .unwrap();

        let (hr, ir) = tokio::join!(host.wait(), inj.wait());
        assert_eq!(
            hr,
            TurnOutcome::Completed {
                output: "host+1".into(),
                injected_count: 1
            }
        );
        assert_eq!(ir, hr);
    }

    #[tokio::test]
    async fn shutdown_seals_drains_and_cascades() {
        let scheduler = Scheduler::new(
            1,
            1,
            Arc::new(move |_req, _mb| {
                Box::pin(async move {
                    tokio::time::sleep(Duration::from_secs(10)).await;
                    Ok("never".into())
                })
            }),
        );

        let h1 = scheduler
            .submit(TurnRequest::new("s", Origin::User, "running"), BusyPolicy::Append)
            .unwrap();
        let h2 = scheduler
            .submit(TurnRequest::new("s", Origin::User, "pending"), BusyPolicy::Append)
            .unwrap();
        tokio::time::sleep(Duration::from_millis(20)).await;

        let stopped = scheduler.shutdown(Duration::from_millis(40)).await;
        assert!(stopped >= 1);
        assert_eq!(h1.wait().await, TurnOutcome::Cancelled);
        assert_eq!(h2.wait().await, TurnOutcome::Cancelled);
        assert!(scheduler
            .submit(TurnRequest::new("s", Origin::User, "after"), BusyPolicy::Append)
            .is_err());
    }
}
