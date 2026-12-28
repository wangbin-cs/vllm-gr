// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

use std::sync::Arc;
use std::time::Duration;

use gr_batcher::*;
use tokio::sync::{mpsc, oneshot};
use tokio::task::JoinHandle;
use tokio::time::{Instant, advance, timeout};
use uuid::Uuid;

type Batcher = GrBatcher<u32, u32>;
type Caller = Ticket<u32, u32>;
type Client = Arc<dyn GrEngine<u32, u32>>;

fn ms(n: u64) -> Duration {
    Duration::from_millis(n)
}
fn setup(capacity: usize) -> (Batcher, BatchReceiver<u32, u32>) {
    Batcher::new(
        Limits {
            batch_sizes: vec![1, 2, 4],
            max_prompt_tokens: 4,
            max_batch_tokens: 16,
            vocab_size: 100_000,
            capacity,
        },
        ThresholdTrigger::default(),
    )
    .unwrap()
}
fn request(i: u32) -> Request<u32> {
    Request {
        caller_id: i.to_string(),
        key: 0,
        tokens: vec![i.into()],
        trie_id: 0,
        cost: None,
    }
}
fn submit(b: &Batcher, start: u32, n: u32) -> Vec<Caller> {
    (start..start + n).map(|i| b.generate(request(i)).unwrap()).collect()
}
async fn check(tickets: Vec<Caller>, start: u32) {
    for (i, t) in tickets.into_iter().enumerate() {
        assert_eq!(t.wait().await, Ok(start + i as u32));
    }
}

struct Call {
    client: usize,
    batch: Batch<u32>,
    reply: oneshot::Sender<Results<u32>>,
}
impl Call {
    fn values(&self) -> Vec<u32> {
        self.batch.members.iter().map(|m| m.tokens[0] as u32).collect()
    }
    fn finish(self) {
        let rows = self
            .batch
            .members
            .into_iter()
            .rev()
            .map(|m| (m.id, m.tokens[0] as u32))
            .collect();
        self.reply.send(Ok(rows)).unwrap();
    }
}
struct Abort {
    client: usize,
    id: Uuid,
    reply: oneshot::Sender<Result<(), Error>>,
}
struct Controlled {
    client: usize,
    calls: mpsc::UnboundedSender<Call>,
    aborts: mpsc::UnboundedSender<Abort>,
}
#[async_trait::async_trait]
impl GrEngine<u32, u32> for Controlled {
    async fn execute_batch(&self, batch: Batch<u32>) -> Results<u32> {
        let (reply, rx) = oneshot::channel();
        self.calls
            .send(Call {
                client: self.client,
                batch,
                reply,
            })
            .unwrap();
        rx.await.unwrap_or(Err(Error::EngineTimeout))
    }
    async fn abort_batch(&self, id: Uuid) -> Result<(), Error> {
        let (reply, rx) = oneshot::channel();
        self.aborts
            .send(Abort {
                client: self.client,
                id,
                reply,
            })
            .unwrap();
        rx.await.unwrap_or(Err(Error::EngineTimeout))
    }
}
struct Observe {
    ttl: Duration,
    tx: mpsc::UnboundedSender<ReadyBatch>,
}
impl CleanupPolicy for Observe {
    fn lifetime(&self, m: &ReadyBatch) -> Duration {
        self.tx.send(*m).unwrap();
        self.ttl
    }
}
struct Harness {
    b: Batcher,
    ready: mpsc::UnboundedReceiver<ReadyBatch>,
    calls: mpsc::UnboundedReceiver<Call>,
    aborts: mpsc::UnboundedReceiver<Abort>,
    driver: JoinHandle<Result<(), Error>>,
}
impl Harness {
    fn new(count: usize, capacity: usize, ttl: u64, limit: u64) -> Self {
        let (b, rx) = setup(capacity);
        let (tx, ready) = mpsc::unbounded_channel();
        let (calls, events) = mpsc::unbounded_channel();
        let (aborts, cancellations) = mpsc::unbounded_channel();
        let engines = (0..count)
            .map(|client| {
                Arc::new(Controlled {
                    client,
                    calls: calls.clone(),
                    aborts: aborts.clone(),
                }) as Client
            })
            .collect();
        let driver = tokio::spawn(rx.run(engines, Lifo, Observe { ttl: ms(ttl), tx }, ms(limit)));
        Self {
            b,
            ready,
            calls: events,
            aborts: cancellations,
            driver,
        }
    }
    async fn ready(&mut self) -> ReadyBatch {
        timeout(ms(20), self.ready.recv()).await.unwrap().unwrap()
    }
    async fn call(&mut self) -> Call {
        timeout(ms(20), self.calls.recv()).await.unwrap().unwrap()
    }
    async fn abort(&mut self) -> Abort {
        timeout(ms(100), self.aborts.recv()).await.unwrap().unwrap()
    }
    async fn close(self) {
        self.b.close();
        timeout(ms(20), self.driver).await.unwrap().unwrap().unwrap();
        assert_eq!(self.b.outstanding(), 0);
    }
}

#[tokio::test(start_paused = true)]
async fn eight_busy_replicas_only_five_freed_then_older_batch_expires() {
    let mut h = Harness::new(8, 40, 50, 500);
    let first = submit(&h.b, 0, 32);
    let mut running = std::collections::HashMap::new();
    for _ in 0..8 {
        let call = h.call().await;
        let start = call.client as u32 * 4;
        assert_eq!(call.values(), (start..start + 4).collect::<Vec<_>>());
        assert!(running.insert(call.client, call).is_none());
        h.ready().await;
    }
    let older = submit(&h.b, 32, 4);
    let old = h.ready().await;
    advance(ms(5)).await;
    let newer = submit(&h.b, 36, 4);
    let new = h.ready().await;
    assert_ne!(new.id, old.id);
    assert_eq!(h.b.outstanding(), 40);
    assert!(matches!(h.b.generate(request(40)), Err(Error::Full)));
    assert!(h.calls.try_recv().is_err());
    running.remove(&5).unwrap().finish();
    let next = h.call().await;
    assert_eq!(next.client, 5);
    assert_eq!(next.batch.id, new.id);
    assert_eq!(next.values(), [36, 37, 38, 39]);
    for t in older {
        assert_eq!(t.wait().await, Err(Error::Expired))
    }
    assert_eq!(old.entered.elapsed(), ms(50));
    assert_eq!(h.b.outstanding(), 32);
    assert!(h.calls.try_recv().is_err());
    assert!(h.aborts.try_recv().is_err());
    for (_, call) in running {
        call.finish()
    }
    next.finish();
    check(first, 0).await;
    check(newer, 36).await;
    h.close().await;
}

#[tokio::test(start_paused = true)]
async fn flush_while_busy_then_start_expiry_clock() {
    let mut h = Harness::new(1, 5, 30, 500);
    let first = submit(&h.b, 0, 4);
    let active = h.call().await;
    h.ready().await;
    let start = Instant::now();
    let tail = h.b.generate(request(4)).unwrap();
    let meta = h.ready().await;
    assert_eq!(meta.entered - start, ms(10));
    assert_eq!(meta.samples, 1);
    assert_eq!(tail.wait().await, Err(Error::Expired));
    assert_eq!(start.elapsed(), ms(40));
    active.finish();
    check(first, 0).await;
    h.close().await;
}

#[tokio::test(start_paused = true)]
async fn ready_cancellation_reclaims_slots_without_backend_abort() {
    let mut h = Harness::new(1, 8, 100, 500);
    let first = submit(&h.b, 0, 4);
    let active = h.call().await;
    h.ready().await;
    let queued = submit(&h.b, 4, 4);
    h.ready().await;
    drop(queued);
    advance(ms(1)).await;
    tokio::task::yield_now().await;
    assert_eq!(h.b.outstanding(), 4);
    assert!(h.aborts.try_recv().is_err());
    let replacement = submit(&h.b, 4, 4);
    h.ready().await;
    active.finish();
    h.call().await.finish();
    check(first, 0).await;
    check(replacement, 4).await;
    h.close().await;
}

#[tokio::test(start_paused = true)]
async fn partial_ready_and_running_cancellation_preserve_siblings() {
    let mut h = Harness::new(1, 8, 100, 500);
    let first = submit(&h.b, 0, 4);
    let active = h.call().await;
    h.ready().await;
    let mut queued = submit(&h.b, 4, 4);
    h.ready().await;
    assert!(h.b.abort("7"));
    active.finish();
    let second = h.call().await;
    assert_eq!(second.values(), [4, 5, 6, 7]);
    assert!(h.b.abort("6"));
    assert!(!h.b.abort("6"));
    for _ in 0..2 {
        assert_eq!(queued.pop().unwrap().wait().await, Err(Error::Cancelled))
    }
    second.finish();
    check(first, 0).await;
    check(queued, 4).await;
    assert!(h.aborts.try_recv().is_err());
    h.close().await;
}

#[tokio::test(start_paused = true)]
async fn abort_only_after_last_caller_and_wait_for_confirmation() {
    let mut h = Harness::new(1, 8, 100, 500);
    let mut first = submit(&h.b, 0, 4);
    let active = h.call().await;
    let last = first.pop().unwrap();
    drop(first);
    advance(ms(1)).await;
    assert!(h.aborts.try_recv().is_err());
    drop(last);
    let cancel = h.abort().await;
    assert_eq!((cancel.client, cancel.id), (0, active.batch.id));
    let second = submit(&h.b, 0, 4);
    assert!(timeout(ms(3), h.calls.recv()).await.is_err());
    cancel.reply.send(Ok(())).unwrap();
    let replacement = h.call().await;
    assert_ne!(replacement.batch.id, active.batch.id);
    assert!(active.reply.send(Ok(vec![])).is_err());
    replacement.finish();
    check(second, 0).await;
    assert!(h.aborts.try_recv().is_err());
    h.close().await;
}

#[tokio::test(start_paused = true)]
async fn failed_abort_quarantines_until_late_terminal_and_never_replays() {
    let mut h = Harness::new(1, 8, 100, 20);
    let first = submit(&h.b, 0, 4);
    let active = h.call().await;
    for t in first {
        assert_eq!(t.wait().await, Err(Error::EngineTimeout))
    }
    let cancel = h.abort().await;
    assert_eq!(cancel.id, active.batch.id);
    cancel.reply.send(Err(Error::Engine("abort failed".into()))).unwrap();
    let second = submit(&h.b, 0, 4);
    assert!(timeout(ms(5), h.calls.recv()).await.is_err());
    let old = active.batch.id;
    active.finish();
    let next = h.call().await;
    assert_ne!(next.batch.id, old);
    next.finish();
    check(second, 0).await;
    assert!(h.calls.try_recv().is_err());
    h.close().await;
}

#[tokio::test(start_paused = true)]
async fn ambiguous_engine_error_does_not_block_other_replicas() {
    let mut h = Harness::new(2, 8, 100, 50);
    let first = submit(&h.b, 0, 4);
    let active = h.call().await;
    active.reply.send(Err(Error::EngineTimeout)).unwrap();
    let abort = h.abort().await;
    for t in first {
        assert_eq!(t.wait().await, Err(Error::EngineTimeout))
    }
    let second = submit(&h.b, 4, 4);
    let other = h.call().await;
    assert_ne!(other.client, abort.client);
    abort.reply.send(Err(Error::EngineTimeout)).unwrap();
    other.finish();
    check(second, 4).await;
    let third = submit(&h.b, 8, 4);
    let reused = h.call().await;
    assert_ne!(reused.client, abort.client);
    reused.finish();
    check(third, 8).await;
    h.close().await;
}

#[tokio::test(start_paused = true)]
async fn hung_execution_and_abort_retire_last_replica_and_stop_admission() {
    let mut h = Harness::new(1, 8, 100, 10);
    let tickets = submit(&h.b, 0, 4);
    let _active = h.call().await;
    let _abort = h.abort().await;
    let queued = submit(&h.b, 4, 4);
    assert_eq!(h.driver.await.unwrap(), Err(Error::NoEngines));
    for t in tickets {
        assert_eq!(t.wait().await, Err(Error::EngineTimeout))
    }
    for t in queued {
        assert_eq!(t.wait().await, Err(Error::NoEngines))
    }
    assert!(matches!(h.b.generate(request(10)), Err(Error::Closed)));
    assert_eq!(h.b.outstanding(), 0);
}

#[tokio::test(start_paused = true)]
async fn definite_failure_releases_replica_without_retry() {
    let mut h = Harness::new(1, 8, 100, 500);
    let tickets = submit(&h.b, 0, 8);
    let err = Error::Engine("rejected".into());
    h.call().await.reply.send(Err(err.clone())).unwrap();
    let second = h.call().await;
    assert_eq!(second.values(), [4, 5, 6, 7]);
    second.finish();
    for (i, t) in tickets.into_iter().enumerate() {
        assert_eq!(
            t.wait().await,
            if i < 4 {
                Err(err.clone())
            } else {
                Ok(i as u32)
            }
        );
    }
    assert!(h.aborts.try_recv().is_err());
    h.close().await;
}

#[tokio::test(start_paused = true)]
async fn close_drains_inflight_ready_and_partial_work() {
    let mut h = Harness::new(1, 9, 100, 500);
    let tickets = submit(&h.b, 0, 9);
    let initial = h.call().await;
    h.ready().await;
    h.ready().await;
    h.b.close();
    assert!(matches!(h.b.generate(request(9)), Err(Error::Closed)));
    assert_eq!(h.ready().await.samples, 1);
    initial.finish();
    let partial = h.call().await;
    assert_eq!(partial.values(), [8]);
    partial.finish();
    h.call().await.finish();
    check(tickets, 0).await;
    h.close().await;
}

struct Immediate;
#[async_trait::async_trait]
impl GrEngine<u32, u32> for Immediate {
    async fn execute_batch(&self, batch: Batch<u32>) -> Results<u32> {
        Ok(batch.members.into_iter().map(|m| (m.id, m.tokens[0] as u32)).collect())
    }
    async fn abort_batch(&self, _: Uuid) -> Result<(), Error> {
        Ok(())
    }
}

#[tokio::test(start_paused = true)]
async fn invalid_topology_or_timeout_closes_admission() {
    let one = Arc::new(Immediate) as Client;
    for (engines, ttl, limit) in [
        (vec![], ms(10), ms(10)),
        (vec![one.clone(), one.clone()], ms(10), ms(10)),
        (vec![one.clone()], ms(0), ms(10)),
        (vec![one.clone()], ms(10), ms(0)),
        (vec![one.clone()], ms(10), Duration::MAX),
    ] {
        let (b, rx) = setup(4);
        let t = b.generate(request(0)).unwrap();
        assert_eq!(
            rx.run(engines, Lifo, BatchExpiry(ttl), limit).await,
            Err(Error::InvalidConfig)
        );
        assert_eq!(t.wait().await, Err(Error::Closed));
        assert_eq!(b.outstanding(), 0);
    }
}

struct BadDecision(bool);
impl BatchScheduler for BadDecision {
    fn select(
        &mut self,
        mut ready: impl DoubleEndedIterator<Item = ReadyBatch>,
        idle: &[usize],
    ) -> Dispatch {
        if self.0 {
            Dispatch {
                client: idle[0],
                batch: Uuid::nil(),
            }
        } else {
            Dispatch {
                client: usize::MAX,
                batch: ready.next().unwrap().id,
            }
        }
    }
}
#[tokio::test(start_paused = true)]
async fn invalid_policy_cannot_route_to_unknown_batch_or_client() {
    for bad in [true, false] {
        let (b, rx) = setup(4);
        let callers = submit(&b, 0, 4);
        assert_eq!(
            rx.run(
                vec![Arc::new(Immediate)],
                BadDecision(bad),
                BatchExpiry(ms(10)),
                ms(10)
            )
            .await,
            Err(Error::InvalidDecision)
        );
        for t in callers {
            assert_eq!(t.wait().await, Err(Error::Dropped))
        }
        assert_eq!(b.outstanding(), 0);
    }
}

#[tokio::test(start_paused = true)]
async fn close_empty_driver_and_forced_drop_release_all_callers() {
    Harness::new(1, 10, 100, 500).close().await;
    let mut h = Harness::new(1, 10, 100, 500);
    let callers = submit(&h.b, 0, 9);
    let _running = h.call().await;
    h.ready().await;
    h.ready().await;
    h.driver.abort();
    assert!(h.driver.await.unwrap_err().is_cancelled());
    for t in callers {
        assert!(matches!(
            timeout(ms(5), t.wait()).await.unwrap(),
            Err(Error::Closed | Error::Dropped)
        ))
    }
    assert_eq!(h.b.outstanding(), 0);
}

#[tokio::test(start_paused = true)]
async fn timeout_recovery_confirmation_reuses_the_correct_replica() {
    let mut h = Harness::new(1, 8, 100, 20);
    let tickets = submit(&h.b, 0, 8);
    let stalled = h.call().await;
    let start = Instant::now();
    let abort = h.abort().await;
    assert_eq!(start.elapsed(), ms(20));
    assert_eq!(abort.id, stalled.batch.id);
    assert!(h.calls.try_recv().is_err());
    abort.reply.send(Ok(())).unwrap();
    let next = h.call().await;
    assert_eq!(next.values(), [4, 5, 6, 7]);
    assert!(stalled.reply.send(Err(Error::EngineTimeout)).is_err());
    next.finish();
    for (i, t) in tickets.into_iter().enumerate() {
        assert_eq!(
            t.wait().await,
            if i < 4 {
                Err(Error::EngineTimeout)
            } else {
                Ok(i as u32)
            }
        );
    }
    h.close().await;
}

#[tokio::test(start_paused = true)]
async fn expiry_at_client_release_never_submits_stale_work() {
    let mut h = Harness::new(1, 8, 20, 500);
    let first = submit(&h.b, 0, 4);
    let active = h.call().await;
    h.ready().await;
    let queued = submit(&h.b, 4, 4);
    h.ready().await;
    advance(ms(20)).await;
    active.finish();
    check(first, 0).await;
    for t in queued {
        assert_eq!(t.wait().await, Err(Error::Expired))
    }
    assert!(h.calls.try_recv().is_err());
    h.close().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn concurrent_dispatch_has_no_duplicate_work_or_replica_overlap() {
    use parking_lot::Mutex;
    use std::collections::HashSet;
    use std::sync::atomic::{AtomicBool, Ordering};
    #[derive(Default)]
    struct Seen {
        batches: HashSet<Uuid>,
        ids: HashSet<RequestId>,
    }
    struct Guarded {
        busy: AtomicBool,
        seen: Arc<Mutex<Seen>>,
    }
    #[async_trait::async_trait]
    impl GrEngine<u32, u32> for Guarded {
        async fn execute_batch(&self, batch: Batch<u32>) -> Results<u32> {
            assert!(!self.busy.swap(true, Ordering::SeqCst));
            {
                let mut seen = self.seen.lock();
                assert!(seen.batches.insert(batch.id));
                assert!([1, 2, 4].contains(&batch.members.len()));
                for member in &batch.members {
                    assert_eq!(member.tokens[0] as u32 % 3, batch.key);
                    assert!(seen.ids.insert(member.id));
                }
            }
            tokio::task::yield_now().await;
            self.busy.store(false, Ordering::SeqCst);
            Ok(batch.members.into_iter().rev().map(|m| (m.id, m.tokens[0] as u32)).collect())
        }
        async fn abort_batch(&self, _: Uuid) -> Result<(), Error> {
            Err(Error::EngineTimeout)
        }
    }
    timeout(Duration::from_secs(15), async {
        let (b, rx) = setup(512);
        let seen = Arc::new(Mutex::new(Seen::default()));
        let engines = (0..8)
            .map(|_| {
                Arc::new(Guarded {
                    busy: AtomicBool::new(false),
                    seen: seen.clone(),
                }) as Client
            })
            .collect();
        let driver = tokio::spawn(rx.run(engines, Lifo, BatchExpiry(ms(5000)), ms(5000)));
        let mut producers = tokio::task::JoinSet::new();
        for worker in 0..16 {
            let b = b.clone();
            producers.spawn(async move {
                let mut count = 0;
                for round in 0..16 {
                    let mut tickets = Vec::new();
                    for i in 0..16 {
                        let n = worker * 256 + round * 16 + i;
                        let t = b
                            .generate(Request {
                                key: n % 3,
                                ..request(n)
                            })
                            .unwrap();
                        if n % 7 == 0 {
                            drop(t);
                            continue;
                        }
                        let cancelled = n % 11 == 0 && b.abort(&n.to_string());
                        tickets.push((n, t, cancelled));
                    }
                    for (n, t, cancelled) in tickets {
                        let result = t.wait().await;
                        if cancelled {
                            assert_eq!(result, Err(Error::Cancelled))
                        } else {
                            assert_eq!(result, Ok(n));
                            count += 1;
                        }
                    }
                }
                count
            });
        }
        let mut count = 0;
        while let Some(done) = producers.join_next().await {
            count += done.unwrap()
        }
        b.close();
        driver.await.unwrap().unwrap();
        let checked = seen.lock();
        assert!(count > 3000 && count <= checked.ids.len() && checked.ids.len() <= 4096);
        assert_eq!(b.outstanding(), 0);
    })
    .await
    .expect("dispatcher stalled");
}

#[tokio::test(start_paused = true)]
async fn ambiguous_late_reply_cannot_clear_quarantine() {
    let mut h = Harness::new(1, 8, 100, 10);
    let callers = submit(&h.b, 0, 4);
    let running = h.call().await;
    let abort = h.abort().await;
    let waiting = submit(&h.b, 4, 4);
    running.reply.send(Err(Error::EngineTimeout)).unwrap();
    assert!(timeout(ms(2), h.calls.recv()).await.is_err());
    abort.reply.send(Err(Error::Engine("unconfirmed".into()))).unwrap();
    assert_eq!(h.driver.await.unwrap(), Err(Error::NoEngines));
    for t in callers {
        assert_eq!(t.wait().await, Err(Error::EngineTimeout))
    }
    for t in waiting {
        assert_eq!(t.wait().await, Err(Error::NoEngines))
    }
    assert_eq!(h.b.outstanding(), 0);
}
