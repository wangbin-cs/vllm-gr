// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

//! A single admission queue shared by every replica. The consumer drives
//! grouping independently of engine availability.
mod queue;
mod ready;
mod scheduler;
pub use ready::{BatchExpiry, CleanupPolicy, ReadyBatch};
pub use scheduler::{BatchScheduler, Dispatch, Lifo};
mod config;
mod trigger;
pub use config::BatcherConfig;

use std::collections::HashMap;
use std::hash::Hash;
use std::sync::Arc;

use parking_lot::Mutex;
use tokio::sync::{Notify, oneshot};
use tokio::time::{Instant, sleep_until};
use tokio_util::sync::CancellationToken;
use uuid::Uuid;

use queue::{Action, Entry, GroupKey, RequestQueue};
pub use trigger::{Candidate, Decision, Group, Limits, ThresholdTrigger, Trigger};

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum Error {
    #[error("invalid batcher limits or thresholds")]
    InvalidConfig,
    #[error("empty request ID, empty prompt or token outside vocabulary")]
    InvalidRequest,
    #[error("prompt exceeds hard limits")]
    Oversized,
    #[error("positive cost estimate required")]
    MissingCost,
    #[error("duplicate active caller ID")]
    Duplicate,
    #[error("no free request slots")]
    Full,
    #[error("batcher closed")]
    Closed,
    #[error("request cancelled")]
    Cancelled,
    #[error("request expired")]
    Expired,
    #[error("no supported batch size fits")]
    NoLegalBatch,
    #[error("trigger returned an invalid decision")]
    InvalidDecision,
    #[error("engine returned missing, duplicate or foreign request IDs")]
    InvalidResults,
    #[error("batch dropped before completion")]
    Dropped,
    #[error("engine execution timed out with unknown idle state")]
    EngineTimeout,
    #[error("no usable engine remains")]
    NoEngines,
    #[error("engine failure: {0}")]
    Engine(String),
}

/// The server normalizes all shared model, Beam and output options into K.
/// Member-specific token IDs and trie IDs do not participate in grouping.
#[derive(Debug)]
pub struct Request<K> {
    pub caller_id: String,
    pub key: K,
    pub tokens: Vec<i64>,
    pub trie_id: u32,
    pub cost: Option<u64>,
}

impl Limits {
    fn validate_request<K>(&self, request: &Request<K>) -> Result<(), Error> {
        let n = request.tokens.len();
        if n > self.max_prompt_tokens
            || n > self.max_batch_tokens.saturating_sub(self.batch_sizes[0].saturating_sub(1))
        {
            return Err(Error::Oversized);
        }
        if request.caller_id.is_empty()
            || n == 0
            || request.tokens.iter().any(|&t| t < 0 || t >= i64::from(self.vocab_size))
        {
            return Err(Error::InvalidRequest);
        }
        Ok(())
    }

    /// Validate a fixed batch before direct submission or cache lookup.
    pub fn validate_batch<K: Eq>(&self, requests: &[Request<K>]) -> Result<(), Error> {
        if self.batch_sizes.is_empty()
            || requests.is_empty()
            || !self.batch_sizes.contains(&requests.len())
        {
            return Err(Error::NoLegalBatch);
        }
        let mut budget = self.max_batch_tokens;
        for (i, request) in requests.iter().enumerate() {
            self.validate_request(request)?;
            if request.key != requests[0].key
                || requests[..i].iter().any(|r| r.caller_id == request.caller_id)
            {
                return Err(Error::InvalidRequest);
            }
            budget = budget.checked_sub(request.tokens.len()).ok_or(Error::Oversized)?;
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct RequestId(pub u64);

#[derive(Debug)]
pub struct Member {
    pub id: RequestId,
    pub tokens: Vec<i64>,
    pub trie_id: u32,
}

/// Position in members is the wire item index. Preserve it even if one caller cancels.
#[derive(Debug)]
pub struct Batch<K> {
    pub id: Uuid,
    pub key: K,
    pub members: Vec<Member>,
}

pub type Results<R> = Result<Vec<(RequestId, R)>, Error>;

#[async_trait::async_trait]
pub trait GrEngine<K, R>: Send + Sync {
    /// Resolve only after the replica is idle. Use EngineTimeout for an
    /// ambiguous transport failure. Never retry a submission automatically.
    async fn execute_batch(&self, batch: Batch<K>) -> Results<R>;
    /// Idempotent, scoped to this batch ID. Ok confirms the replica is idle.
    /// A local cancellation acknowledgement alone is insufficient.
    async fn abort_batch(&self, id: Uuid) -> Result<(), Error>;
}

enum Place<K> {
    Queued(GroupKey<K>),
    Fixed(Uuid),
}
struct Slot<K, R> {
    caller: String,
    place: Place<K>,
    tx: oneshot::Sender<Result<R, Error>>,
}
struct LiveBatch {
    remaining: usize,
    cancelled: CancellationToken,
}
struct State<K, R> {
    queue: RequestQueue<K>,
    slots: HashMap<RequestId, Slot<K, R>>,
    callers: HashMap<String, RequestId>,
    fixed: HashMap<Uuid, LiveBatch>,
    fixed_cancelled: bool,
    reserved: usize,
    next_id: u64,
    closed: bool,
}
struct Inner<K, R> {
    limits: Limits,
    trigger: Box<dyn Trigger>,
    state: Mutex<State<K, R>>,
    changed: Notify,
}

impl<K: Eq + Hash + Clone, R> State<K, R> {
    fn take(&mut self, id: RequestId) -> Option<Slot<K, R>> {
        let slot = self.slots.remove(&id)?;
        self.callers.remove(&slot.caller);
        Some(slot)
    }
    fn abort(&mut self, id: RequestId, error: Error) -> bool {
        let Some(slot) = self.take(id) else {
            return false;
        };
        match slot.place {
            Place::Queued(key) => {
                if key.explicit.is_some() {
                    let group = self.queue.groups.remove(&key).unwrap();
                    for entry in group {
                        if let Some(peer) = self.take(entry.meta.id) {
                            self.reserved -= 1;
                            let _ = peer.tx.send(Err(error.clone()));
                        }
                    }
                } else {
                    self.queue.remove(&key, id);
                }
                self.reserved -= 1;
            }
            Place::Fixed(batch) => {
                let live = self.fixed.get_mut(&batch).unwrap();
                live.remaining -= 1;
                if live.remaining == 0 {
                    self.fixed_cancelled = true;
                    live.cancelled.cancel();
                }
            }
        }
        let _ = slot.tx.send(Err(error));
        true
    }
}

/// Clone the admission handle for each RPC handler.
pub struct GrBatcher<K, R>(Arc<Inner<K, R>>);
impl<K, R> Clone for GrBatcher<K, R> {
    fn clone(&self) -> Self {
        Self(self.0.clone())
    }
}

/// Only one consumer owns the flush timer.
pub struct BatchReceiver<K: Clone + Eq + Hash, R>(Arc<Inner<K, R>>);

impl<K: Clone + Eq + Hash, R> GrBatcher<K, R> {
    pub fn limits(&self) -> &Limits {
        &self.0.limits
    }
    pub fn new(
        limits: Limits,
        trigger: impl Trigger + 'static,
    ) -> Result<(Self, BatchReceiver<K, R>), Error> {
        limits.validate()?;
        trigger.validate(&limits)?;
        let inner = Arc::new(Inner {
            limits,
            trigger: Box::new(trigger),
            changed: Notify::new(),
            state: Mutex::new(State {
                queue: RequestQueue {
                    groups: HashMap::new(),
                },
                slots: HashMap::new(),
                callers: HashMap::new(),
                fixed: HashMap::new(),
                fixed_cancelled: false,
                reserved: 0,
                next_id: 0,
                closed: false,
            }),
        });
        Ok((Self(inner.clone()), BatchReceiver(inner)))
    }

    /// Admission is synchronous. Dropping the returned ticket cancels just this caller.
    pub fn generate(&self, request: Request<K>) -> Result<Ticket<K, R>, Error> {
        self.0.limits.validate_request(&request)?;
        self.0.trigger.validate_cost(request.cost)?;
        let mut state = self.0.state.lock();
        self.check_admission(&state, std::slice::from_ref(&request))?;
        let ticket = self.enqueue(&mut state, request, None);
        drop(state);
        self.0.changed.notify_one();
        Ok(ticket)
    }

    /// Singles share the normal trigger. Multiple members are admitted together
    /// and dispatched as one fixed batch through the same scheduler.
    pub fn generate_batch(
        &self,
        mut requests: Vec<Request<K>>,
    ) -> Result<Vec<Ticket<K, R>>, Error> {
        if requests.len() == 1 {
            return self.generate(requests.pop().unwrap()).map(|ticket| vec![ticket]);
        }
        self.0.limits.validate_batch(&requests)?;
        for request in &requests {
            self.0.trigger.validate_cost(request.cost)?;
        }
        let mut state = self.0.state.lock();
        self.check_admission(&state, &requests)?;
        let explicit = Some(RequestId(state.next_id));
        let tickets = requests.into_iter().map(|r| self.enqueue(&mut state, r, explicit)).collect();
        drop(state);
        self.0.changed.notify_one();
        Ok(tickets)
    }

    fn check_admission(&self, state: &State<K, R>, requests: &[Request<K>]) -> Result<(), Error> {
        if state.closed || state.next_id.checked_add(requests.len() as u64).is_none() {
            return Err(Error::Closed);
        }
        if requests.iter().any(|r| state.callers.contains_key(&r.caller_id)) {
            return Err(Error::Duplicate);
        }
        if requests.len() > self.0.limits.capacity - state.reserved {
            return Err(Error::Full);
        }
        Ok(())
    }

    fn enqueue(
        &self,
        state: &mut State<K, R>,
        request: Request<K>,
        explicit: Option<RequestId>,
    ) -> Ticket<K, R> {
        let Request {
            caller_id,
            key,
            tokens,
            trie_id,
            cost,
        } = request;
        let key = GroupKey { key, explicit };
        let n = tokens.len();
        let id = RequestId(state.next_id);
        state.next_id += 1;
        let (tx, rx) = oneshot::channel();
        state.reserved += 1;
        state.callers.insert(caller_id.clone(), id);
        state.slots.insert(
            id,
            Slot {
                caller: caller_id,
                place: Place::Queued(key.clone()),
                tx,
            },
        );
        state.queue.groups.entry(key).or_default().push_back(Entry {
            meta: Candidate {
                id,
                arrived: Instant::now(),
                tokens: n,
                cost,
            },
            member: Member {
                id,
                tokens,
                trie_id,
            },
        });
        Ticket {
            inner: self.0.clone(),
            id,
            rx,
        }
    }

    pub fn abort(&self, caller: &str) -> bool {
        let mut state = self.0.state.lock();
        let Some(&id) = state.callers.get(caller) else {
            return false;
        };
        state.abort(id, Error::Cancelled);
        drop(state);
        self.0.changed.notify_one();
        true
    }

    pub fn outstanding(&self) -> usize {
        self.0.state.lock().reserved
    }

    /// Stop admission and let the receiver drain all legal partial batches.
    pub fn close(&self) {
        self.0.state.lock().closed = true;
        self.0.changed.notify_one();
    }
}

pub struct Ticket<K: Clone + Eq + Hash, R> {
    inner: Arc<Inner<K, R>>,
    id: RequestId,
    rx: oneshot::Receiver<Result<R, Error>>,
}
impl<K: Clone + Eq + Hash, R> Ticket<K, R> {
    pub fn id(&self) -> RequestId {
        self.id
    }
    pub async fn wait(mut self) -> Result<R, Error> {
        (&mut self.rx).await.unwrap_or(Err(Error::Closed))
    }
}
impl<K: Clone + Eq + Hash, R> Drop for Ticket<K, R> {
    fn drop(&mut self) {
        if self.inner.state.lock().abort(self.id, Error::Cancelled) {
            self.inner.changed.notify_one();
        }
    }
}

/// Owns the reservation through dispatch and execution. Dropping it fails
/// every remaining caller, including on task cancellation or engine failure.
pub struct Completion<K: Clone + Eq + Hash, R> {
    inner: Arc<Inner<K, R>>,
    batch: Uuid,
    ids: Vec<RequestId>,
    cancelled: CancellationToken,
}

impl<K: Clone + Eq + Hash, R> Completion<K, R> {
    pub fn is_cancelled(&self) -> bool {
        self.cancelled.is_cancelled()
    }
    pub async fn cancelled(&self) {
        self.cancelled.cancelled().await
    }

    pub fn finish(mut self, result: Results<R>) {
        self.resolve(result)
    }

    fn resolve(&mut self, result: Results<R>) {
        if self.ids.is_empty() {
            return;
        }
        // Validate the complete envelope before resolving any caller.
        let mut result = result.and_then(|rows| {
            let n = rows.len();
            let map: HashMap<_, _> = rows.into_iter().collect();
            if self.ids.len() != n || self.ids.iter().any(|id| !map.contains_key(id)) {
                Err(Error::InvalidResults)
            } else {
                Ok(map)
            }
        });
        let mut state = self.inner.state.lock();
        state.fixed.remove(&self.batch);
        state.reserved -= self.ids.len();
        for id in self.ids.drain(..) {
            if let Some(slot) = state.take(id) {
                let value = match &mut result {
                    Ok(rows) => Ok(rows.remove(&id).unwrap()),
                    Err(e) => Err(e.clone()),
                };
                let _ = slot.tx.send(value);
            }
        }
    }
}
impl<K: Clone + Eq + Hash, R> Drop for Completion<K, R> {
    fn drop(&mut self) {
        self.resolve(Err(Error::Dropped))
    }
}

impl<K: Clone + Eq + Hash, R> BatchReceiver<K, R> {
    // Both the standalone receiver and the scheduler use this transition.
    // The scheduler must also wake for cancellations that produce no batch.
    fn poll_batch(&self) -> (Next<K, R>, bool) {
        let inner = &self.0;
        loop {
            let mut state = inner.state.lock();
            let next = match state.queue.poll(
                &inner.limits,
                inner.trigger.as_ref(),
                Instant::now(),
                state.closed,
            ) {
                Action::Abort(id, reason) => {
                    state.abort(id, reason);
                    continue;
                }
                Action::Wait(None) if state.closed => Next::Closed,
                Action::Wait(deadline) => Next::Wait(deadline),
                Action::Batch(key, ids) => {
                    let batch = Uuid::new_v4();
                    let cancelled = CancellationToken::new();
                    state.fixed.insert(
                        batch,
                        LiveBatch {
                            remaining: ids.len(),
                            cancelled: cancelled.clone(),
                        },
                    );
                    let members = ids
                        .iter()
                        .map(|&id| {
                            state.slots.get_mut(&id).unwrap().place = Place::Fixed(batch);
                            state.queue.remove(&key, id)
                        })
                        .collect();
                    Next::Batch(
                        Batch {
                            id: batch,
                            key: key.key,
                            members,
                        },
                        Completion {
                            inner: inner.clone(),
                            batch,
                            ids,
                            cancelled,
                        },
                    )
                }
            };
            return (next, std::mem::take(&mut state.fixed_cancelled));
        }
    }

    /// Keep polling even while all engines are busy. No lock is held across await.
    pub async fn next_batch(&mut self) -> Option<(Batch<K>, Completion<K, R>)> {
        loop {
            match self.poll_batch().0 {
                Next::Batch(batch, done) => return Some((batch, done)),
                Next::Closed => return None,
                Next::Wait(deadline) => tokio::select! {
                    _=self.0.changed.notified()=>{},
                    _=wait_until(deadline)=>{},
                },
            }
        }
    }
}

enum Next<K: Clone + Eq + Hash, R> {
    Batch(Batch<K>, Completion<K, R>),
    Wait(Option<Instant>),
    Closed,
}

async fn wait_until(deadline: Option<Instant>) {
    match deadline {
        Some(t) => sleep_until(t).await,
        None => std::future::pending().await,
    }
}

impl<K: Clone + Eq + Hash, R> Drop for BatchReceiver<K, R> {
    fn drop(&mut self) {
        let mut state = self.0.state.lock();
        state.closed = true;
        let pending: Vec<_> = state.queue.groups.values().flatten().map(|e| e.meta.id).collect();
        for id in pending {
            state.abort(id, Error::Closed);
        }
    }
}
