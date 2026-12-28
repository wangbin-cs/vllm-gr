// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

use std::hash::Hash;
use std::sync::Arc;
use std::time::Duration;

use tokio::task::JoinSet;
use tokio::time::{Instant, timeout};
use uuid::Uuid;

use crate::ready::{Ready, ReadyQueue};
use crate::{BatchReceiver, CleanupPolicy, Error, GrEngine, Next, ReadyBatch, wait_until};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Dispatch {
    pub batch: Uuid,
    /// Index in the engine list passed to run().
    pub client: usize,
}

/// Called synchronously with nonempty batches (oldest first) and idle clients.
pub trait BatchScheduler: Send {
    fn select(
        &mut self,
        ready: impl DoubleEndedIterator<Item = ReadyBatch>,
        idle: &[usize],
    ) -> Dispatch;
}

#[derive(Default)]
pub struct Lifo;
impl BatchScheduler for Lifo {
    fn select(
        &mut self,
        mut ready: impl DoubleEndedIterator<Item = ReadyBatch>,
        idle: &[usize],
    ) -> Dispatch {
        Dispatch {
            batch: ready.next_back().expect("nonempty ready queue").id,
            client: idle[0],
        }
    }
}

/// One task owns one replica until a terminal reply or confirmed abort.
/// A failed abort cannot make an ambiguous submission safe to replay.
async fn execute<K: Clone + Eq + Hash + Send + 'static, R: Send + 'static>(
    engine: Arc<dyn GrEngine<K, R>>,
    work: Ready<K, R>,
    limit: Duration,
) -> bool {
    let Ready {
        batch,
        done,
        expires,
        ..
    } = work;
    if done.is_cancelled() {
        return true;
    }
    if Instant::now() >= expires {
        done.finish(Err(Error::Expired));
        return true;
    }
    let id = batch.id;
    let request = engine.execute_batch(batch);
    tokio::pin!(request);
    let mut pending = tokio::select! {
        biased;
        reply = &mut request => {
            let uncertain = matches!(reply, Err(Error::EngineTimeout));
            done.finish(reply);
            if !uncertain { return true; }
            false
        }
        _ = done.cancelled() => { drop(done); true }
        _ = tokio::time::sleep(limit) => {
            done.finish(Err(Error::EngineTimeout));
            true
        }
    };
    // Keep polling a pending execution while abort is in flight. An adapter
    // may need to finish registering the batch before it can cancel it.
    let recover = async {
        let abort = engine.abort_batch(id);
        tokio::pin!(abort);
        let mut aborting = true;
        while pending || aborting {
            tokio::select! {
                reply = &mut request, if pending => {
                    if !matches!(reply, Err(Error::EngineTimeout)) { return true; }
                    pending = false;
                }
                result = &mut abort, if aborting => {
                    if result.is_ok() { return true; }
                    aborting = false;
                }
            }
        }
        false
    };
    timeout(limit, recover).await.unwrap_or(false)
}

impl<K: Clone + Eq + Hash + Send + 'static, R: Send + 'static> BatchReceiver<K, R> {
    /// Drive both queues until close and drain. Each adapter represents one
    /// independent replica. An unconfirmed replica is retired for this run.
    pub async fn run(
        self,
        engines: Vec<Arc<dyn GrEngine<K, R>>>,
        mut scheduler: impl BatchScheduler,
        cleanup: impl CleanupPolicy,
        execution_timeout: Duration,
    ) -> Result<(), Error> {
        cleanup.validate()?;
        if engines.is_empty()
            || execution_timeout.is_zero()
            || Instant::now().checked_add(execution_timeout).is_none()
            || engines
                .iter()
                .enumerate()
                .any(|(i, e)| engines[..i].iter().any(|other| Arc::ptr_eq(e, other)))
        {
            return Err(Error::InvalidConfig);
        }
        let mut ready = ReadyQueue::new();
        let mut idle: Vec<_> = (0..engines.len()).collect();
        let mut jobs = JoinSet::new();
        loop {
            let (next, cancelled) = self.poll_batch();
            let added = matches!(next, Next::Batch(..));
            let (deadline, closed) = match next {
                Next::Batch(batch, done) => {
                    ready.push(batch, done, &cleanup, Instant::now());
                    (None, false)
                }
                Next::Wait(t) => (t, false),
                Next::Closed => (None, true),
            };
            let expiry = ready.clean(Instant::now(), cancelled);
            if idle.is_empty() && jobs.is_empty() {
                // No job can return a client. Fail both queues with the same
                // cause before dropping their reservation handles.
                let mut state = self.0.state.lock();
                state.closed = true;
                let pending: Vec<_> = state.slots.keys().copied().collect();
                for id in pending {
                    state.abort(id, Error::NoEngines);
                }
                return Err(Error::NoEngines);
            }
            if !idle.is_empty() && !ready.is_empty() {
                let dispatch = scheduler.select(ready.iter(), &idle);
                let Some(pos) = idle.iter().position(|&c| c == dispatch.client) else {
                    return Err(Error::InvalidDecision);
                };
                let Some(work) = ready.take(dispatch.batch) else {
                    return Err(Error::InvalidDecision);
                };
                let index = idle.remove(pos);
                let engine = engines[index].clone();
                jobs.spawn(async move { (index, execute(engine, work, execution_timeout).await) });
                continue;
            }
            if closed && ready.is_empty() && jobs.is_empty() {
                return Ok(());
            }
            let wake = deadline.into_iter().chain(expiry).min();
            tokio::select! {
                result = jobs.join_next(), if !jobs.is_empty() => {
                    let (index, reusable) = result.unwrap().map_err(|e| Error::Engine(e.to_string()))?;
                    if reusable { idle.push(index); }
                }
                _ = self.0.changed.notified() => {}
                _ = wait_until(wake) => {}
                // A coalesced notification may represent several complete batches.
                _ = std::future::ready(()), if added => {}
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn lifo_uses_insertion_order_and_only_the_supplied_idle_set() {
        let now = Instant::now();
        let mut items = Vec::new();
        for i in 1..=64 {
            let id = Uuid::from_u128(65 - i);
            items.push(ReadyBatch {
                id,
                entered: now,
                samples: 1,
                tokens: 3,
            });
            for idle in [&[5][..], &[3, 7], &[0, 2, 6]] {
                assert_eq!(
                    Lifo.select(items.iter().copied(), idle),
                    Dispatch {
                        batch: id,
                        client: idle[0]
                    }
                );
            }
        }
    }

    #[tokio::test(start_paused = true)]
    async fn recheck_cancel_and_expiry_after_selection_before_engine_submission() {
        use crate::{Batch, BatchExpiry, GrBatcher, Limits, Request, Results, ThresholdTrigger};
        struct NeverRun;
        #[async_trait::async_trait]
        impl GrEngine<(), u32> for NeverRun {
            async fn execute_batch(&self, _: Batch<()>) -> Results<u32> {
                panic!("stale submission")
            }
            async fn abort_batch(&self, _: Uuid) -> Result<(), Error> {
                panic!("unsent batch")
            }
        }
        let limits = Limits {
            batch_sizes: vec![1],
            max_prompt_tokens: 1,
            max_batch_tokens: 1,
            vocab_size: 2,
            capacity: 1,
        };
        let (b, mut rx) = GrBatcher::new(limits, ThresholdTrigger::default()).unwrap();
        let mut ready = ReadyQueue::new();
        let ttl = Duration::from_millis(5);
        for cancel in [true, false] {
            let t = b
                .generate(Request {
                    key: (),
                    caller_id: "caller".into(),
                    tokens: vec![0],
                    trie_id: 0,
                    cost: None,
                })
                .unwrap();
            let (batch, done) = rx.next_batch().await.unwrap();
            let id = batch.id;
            ready.push(batch, done, &BatchExpiry(ttl), Instant::now());
            let work = ready.take(id).unwrap();
            let expected = if cancel {
                assert!(b.abort("caller"));
                Error::Cancelled
            } else {
                tokio::time::advance(ttl).await;
                Error::Expired
            };
            assert!(execute(Arc::new(NeverRun), work, ttl).await);
            assert_eq!(t.wait().await, Err(expected));
            assert_eq!(b.outstanding(), 0);
        }
    }
}
