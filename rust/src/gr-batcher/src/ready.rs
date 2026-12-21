// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

use std::hash::Hash;
use std::time::Duration;

use tokio::time::Instant;
use uuid::Uuid;

use crate::{Batch, Completion, Error};

/// Read-only policy input, ordered by entry into the ready queue.
#[derive(Debug, Clone, Copy)]
pub struct ReadyBatch {
    pub id: Uuid,
    pub entered: Instant,
    pub samples: usize,
    pub tokens: usize,
}

/// Assign the last permissible queue wait when a batch becomes ready.
pub trait CleanupPolicy: Send + Sync {
    fn validate(&self) -> Result<(), Error> {
        Ok(())
    }
    fn lifetime(&self, batch: &ReadyBatch) -> Duration;
}

#[derive(Debug, Clone, Copy)]
pub struct BatchExpiry(pub Duration);

impl CleanupPolicy for BatchExpiry {
    fn validate(&self) -> Result<(), Error> {
        if self.0.is_zero() || Instant::now().checked_add(self.0).is_none() {
            return Err(Error::InvalidConfig);
        }
        Ok(())
    }
    fn lifetime(&self, _: &ReadyBatch) -> Duration {
        self.0
    }
}

pub(crate) struct Ready<K: Clone + Eq + Hash, R> {
    pub meta: ReadyBatch,
    pub expires: Instant,
    pub batch: Batch<K>,
    pub done: Completion<K, R>,
}

pub(crate) struct ReadyQueue<K: Clone + Eq + Hash, R> {
    entries: Vec<Ready<K, R>>,
    next_expiry: Option<Instant>,
}

impl<K: Clone + Eq + Hash, R> ReadyQueue<K, R> {
    pub fn new() -> Self {
        Self {
            entries: Vec::new(),
            next_expiry: None,
        }
    }
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
    pub fn iter(&self) -> impl DoubleEndedIterator<Item = ReadyBatch> + '_ {
        self.entries.iter().map(|e| e.meta)
    }
    pub fn push(
        &mut self,
        batch: Batch<K>,
        done: Completion<K, R>,
        policy: &dyn CleanupPolicy,
        now: Instant,
    ) {
        let meta = ReadyBatch {
            id: batch.id,
            entered: now,
            samples: batch.members.len(),
            tokens: batch.members.iter().map(|m| m.tokens.len()).sum(),
        };
        let ttl = policy.lifetime(&meta);
        let Some(expires) = now.checked_add(ttl).filter(|t| *t > now) else {
            done.finish(Err(Error::InvalidConfig));
            return;
        };
        self.next_expiry = Some(self.next_expiry.map_or(expires, |at| at.min(expires)));
        self.entries.push(Ready {
            meta,
            expires,
            batch,
            done,
        });
    }
    /// Remove cancelled and expired batches even when no replica is available.
    pub fn clean(&mut self, now: Instant, cancelled: bool) -> Option<Instant> {
        // Avoid a full scan per arrival while the entire pool is busy.
        if !cancelled && self.next_expiry.is_none_or(|t| t > now) {
            return self.next_expiry;
        }
        let mut next: Option<Instant> = None;
        self.entries.retain_mut(|entry| {
            if entry.done.is_cancelled() {
                return false;
            }
            if entry.expires <= now {
                entry.done.resolve(Err(Error::Expired));
                return false;
            }
            next = Some(next.map_or(entry.expires, |at| at.min(entry.expires)));
            true
        });
        self.next_expiry = next;
        next
    }
    pub fn take(&mut self, id: Uuid) -> Option<Ready<K, R>> {
        let i = self.entries.iter().rposition(|e| e.meta.id == id)?;
        let item = self.entries.remove(i);
        // An early wakeup is harmless when the minimum was removed.
        if self.entries.is_empty() {
            self.next_expiry = None;
        }
        Some(item)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{BatchReceiver, GrBatcher, Limits, Request, ThresholdTrigger, Ticket};

    type Batcher = GrBatcher<(), u32>;
    type Queue = ReadyQueue<(), u32>;
    fn setup() -> (Batcher, BatchReceiver<(), u32>, Queue) {
        let (b, rx) = Batcher::new(
            Limits {
                batch_sizes: vec![1],
                capacity: 16,
                vocab_size: 32,
                max_batch_tokens: 32,
                max_prompt_tokens: 16,
            },
            ThresholdTrigger::default(),
        )
        .unwrap();
        (b, rx, Queue::new())
    }
    fn add(b: &Batcher, i: usize) -> Ticket<(), u32> {
        b.generate(Request {
            caller_id: i.to_string(),
            key: (),
            tokens: vec![1; i],
            trie_id: 0,
            cost: None,
        })
        .unwrap()
    }
    async fn enqueue(rx: &mut BatchReceiver<(), u32>, queue: &mut Queue, ms: u64) -> Uuid {
        let (batch, done) = rx.next_batch().await.unwrap();
        let id = batch.id;
        queue.push(
            batch,
            done,
            &BatchExpiry(Duration::from_millis(ms)),
            Instant::now(),
        );
        id
    }
    #[test]
    fn validate_lifetime() {
        for d in [Duration::ZERO, Duration::MAX] {
            assert_eq!(BatchExpiry(d).validate(), Err(Error::InvalidConfig))
        }
        assert!(BatchExpiry(Duration::from_millis(1)).validate().is_ok());
    }
    #[tokio::test(start_paused = true)]
    async fn lifetime_starts_at_ready_entry_and_expires_at_equality() {
        let (b, mut rx, mut q) = setup();
        let t = add(&b, 1);
        tokio::time::advance(Duration::from_secs(1)).await;
        let start = Instant::now();
        enqueue(&mut rx, &mut q, 5).await;
        let end = start + Duration::from_millis(5);
        assert_eq!(q.clean(end - Duration::from_nanos(1), false), Some(end));
        assert_eq!(q.clean(end, false), None);
        assert_eq!(t.wait().await, Err(Error::Expired));
        assert_eq!(b.outstanding(), 0);
    }
    #[tokio::test(start_paused = true)]
    async fn arbitrary_deadlines_preserve_survivor_order_and_reservations() {
        let (b, mut rx, mut q) = setup();
        let a = add(&b, 1);
        let mid = add(&b, 2);
        let c = add(&b, 3);
        let x = enqueue(&mut rx, &mut q, 50).await;
        let y = enqueue(&mut rx, &mut q, 10).await;
        let z = enqueue(&mut rx, &mut q, 40).await;
        let now = Instant::now();
        assert_eq!(q.clean(now, false), Some(now + Duration::from_millis(10)));
        assert_eq!(
            q.clean(now + Duration::from_millis(10), false),
            Some(now + Duration::from_millis(40))
        );
        assert_eq!(mid.wait().await, Err(Error::Expired));
        assert!(q.take(y).is_none());
        assert_eq!(
            q.iter().map(|m| (m.id, m.tokens)).collect::<Vec<_>>(),
            [(x, 1), (z, 3)]
        );
        assert_eq!(b.outstanding(), 2);
        drop(c);
        q.clean(now, true);
        assert_eq!(b.outstanding(), 1);
        assert_eq!(q.iter().next().unwrap().id, x);
        drop(q);
        assert_eq!(a.wait().await, Err(Error::Dropped));
        assert_eq!(b.outstanding(), 0);
    }
    #[tokio::test(start_paused = true)]
    async fn remove_by_id_is_exactly_once() {
        let (b, mut rx, mut q) = setup();
        let t = add(&b, 1);
        let id = enqueue(&mut rx, &mut q, 5).await;
        assert!(q.take(Uuid::nil()).is_none());
        let item = q.take(id).unwrap();
        assert!(q.take(id).is_none());
        assert_eq!(
            q.clean(Instant::now() + Duration::from_secs(1), false),
            None
        );
        item.done.finish(Ok(vec![(t.id(), 12)]));
        assert_eq!(t.wait().await, Ok(12));
        assert_eq!(b.outstanding(), 0);
    }

    #[tokio::test(start_paused = true)]
    async fn invalid_dynamic_policy_fails_only_the_affected_batch() {
        struct BySize;
        impl CleanupPolicy for BySize {
            fn lifetime(&self, meta: &ReadyBatch) -> Duration {
                if meta.tokens == 1 {
                    Duration::MAX
                } else {
                    Duration::from_millis(20)
                }
            }
        }
        let (b, mut rx, mut q) = setup();
        let rejected = add(&b, 1);
        let accepted = add(&b, 2);
        for _ in 0..2 {
            let (batch, done) = rx.next_batch().await.unwrap();
            q.push(batch, done, &BySize, Instant::now());
        }
        assert_eq!(rejected.wait().await, Err(Error::InvalidConfig));
        assert_eq!(q.iter().count(), 1);
        assert_eq!(b.outstanding(), 1);
        let id = q.iter().next().unwrap().id;
        q.take(id).unwrap().done.finish(Ok(vec![(accepted.id(), 9)]));
        assert_eq!(accepted.wait().await, Ok(9));
        assert_eq!(b.outstanding(), 0);
    }
}
