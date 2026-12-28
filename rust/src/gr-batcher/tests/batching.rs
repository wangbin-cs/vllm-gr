// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

use gr_batcher::*;
use std::time::Duration;
use tokio::time::{Instant, advance, timeout};
use uuid::Uuid;

type Batcher = GrBatcher<u32, i64>;
type Receiver = BatchReceiver<u32, i64>;

fn ms(n: u64) -> Duration {
    Duration::from_millis(n)
}
fn limits() -> Limits {
    Limits {
        batch_sizes: vec![1, 2, 4],
        max_prompt_tokens: 16,
        max_batch_tokens: 32,
        vocab_size: 65536,
        capacity: 128,
    }
}
fn setup() -> (Batcher, Receiver) {
    Batcher::new(limits(), ThresholdTrigger::default()).unwrap()
}
fn req(i: u32) -> Request<u32> {
    Request {
        caller_id: i.to_string(),
        key: 0,
        tokens: vec![i.into()],
        cost: None,
        trie_id: i,
    }
}
fn submit(b: &Batcher, n: u32) -> Vec<Ticket<u32, i64>> {
    (0..n).map(|i| b.generate(req(i)).unwrap()).collect()
}
fn ids(b: &Batch<u32>) -> Vec<i64> {
    b.members.iter().map(|m| m.tokens[0]).collect()
}
struct Fake;
#[async_trait::async_trait]
impl GrEngine<u32, i64> for Fake {
    async fn execute_batch(&self, batch: Batch<u32>) -> Results<i64> {
        Ok(batch.members.into_iter().rev().map(|m| (m.id, m.tokens[0])).collect())
    }
    async fn abort_batch(&self, _: Uuid) -> Result<(), Error> {
        Ok(())
    }
}
async fn complete(rx: &mut Receiver, expected: &[i64]) {
    let (batch, done) = timeout(ms(50), rx.next_batch()).await.unwrap().unwrap();
    assert_eq!(ids(&batch), expected);
    done.finish(Fake.execute_batch(batch).await);
}

#[test]
fn invalid_config_is_rejected() {
    for sizes in [vec![], vec![0], vec![9], vec![2, 1], vec![1, 1]] {
        assert!(matches!(
            Batcher::new(
                Limits {
                    batch_sizes: sizes,
                    ..limits()
                },
                ThresholdTrigger::default()
            ),
            Err(Error::InvalidConfig)
        ));
    }
    for invalid in [
        Limits {
            capacity: 0,
            ..limits()
        },
        Limits {
            vocab_size: 0,
            ..limits()
        },
        Limits {
            max_prompt_tokens: 0,
            ..limits()
        },
        Limits {
            max_batch_tokens: 1,
            batch_sizes: vec![2, 4],
            ..limits()
        },
    ] {
        assert!(Batcher::new(invalid, ThresholdTrigger::default()).is_err())
    }
    for trigger in [
        ThresholdTrigger {
            samples: 0,
            ..Default::default()
        },
        ThresholdTrigger {
            cost: Some(0),
            ..Default::default()
        },
        ThresholdTrigger {
            tokens: Some(0),
            ..Default::default()
        },
        ThresholdTrigger {
            expiry: Some(Duration::ZERO),
            ..Default::default()
        },
        ThresholdTrigger {
            max_wait: Duration::MAX,
            ..Default::default()
        },
    ] {
        assert!(Batcher::new(limits(), trigger).is_err())
    }
}

#[test]
fn invalid_prompts_do_not_consume_capacity() {
    let (b, _rx) = setup();
    for tokens in [vec![], vec![-1], vec![65536], vec![0, i64::MAX]] {
        assert!(matches!(
            b.generate(Request { tokens, ..req(1) }),
            Err(Error::InvalidRequest)
        ));
    }
    assert!(matches!(
        b.generate(Request {
            caller_id: String::new(),
            ..req(1)
        }),
        Err(Error::InvalidRequest)
    ));
    assert!(matches!(
        b.generate(Request {
            tokens: vec![1; 17],
            ..req(1)
        }),
        Err(Error::Oversized)
    ));
    assert_eq!(b.outstanding(), 0);
    let ticket = b
        .generate(Request {
            tokens: vec![65535; 16],
            ..req(0)
        })
        .unwrap();
    assert!(matches!(b.generate(req(0)), Err(Error::Duplicate)));
    drop(ticket);
    assert_eq!(b.outstanding(), 0);
}

#[tokio::test(start_paused = true)]
async fn full_batch_no_wait_and_reverse_results() {
    let (b, mut rx) = setup();
    let tickets = submit(&b, 4);
    let start = Instant::now();
    let (batch, done) = rx.next_batch().await.unwrap();
    assert_eq!(start, Instant::now());
    assert_eq!(ids(&batch), [0, 1, 2, 3]);
    assert!(batch.members.iter().all(|m| m.trie_id as i64 == m.tokens[0]));
    done.finish(Fake.execute_batch(batch).await);
    for (i, t) in tickets.into_iter().enumerate() {
        assert_eq!(t.wait().await, Ok(i as i64))
    }
    assert_eq!(b.outstanding(), 0);
}

#[tokio::test(start_paused = true)]
async fn oldest_deadline_is_not_reset_by_new_arrivals() {
    let (b, mut rx) = setup();
    let start = Instant::now();
    let a = b.generate(req(1)).unwrap();
    assert!(timeout(ms(9), rx.next_batch()).await.is_err());
    let c = b.generate(req(2)).unwrap();
    complete(&mut rx, &[1, 2]).await;
    assert_eq!(start.elapsed(), ms(10));
    assert_eq!(a.wait().await, Ok(1));
    assert_eq!(c.wait().await, Ok(2));
}

#[tokio::test(start_paused = true)]
async fn cancelled_head_resets_deadline_and_removes_its_tokens() {
    let (b, mut rx) = Batcher::new(
        limits(),
        ThresholdTrigger {
            tokens: Some(4),
            ..Default::default()
        },
    )
    .unwrap();
    let a = b
        .generate(Request {
            tokens: vec![1; 3],
            ..req(1)
        })
        .unwrap();
    advance(ms(8)).await;
    let c = b.generate(req(2)).unwrap();
    assert!(b.abort("1"));
    assert!(!b.abort("1"));
    assert_eq!(a.wait().await, Err(Error::Cancelled));
    let start = Instant::now();
    complete(&mut rx, &[2]).await;
    assert_eq!(start.elapsed(), ms(10));
    assert_eq!(c.wait().await, Ok(2));
}

#[tokio::test(start_paused = true)]
async fn compatible_groups_have_independent_deadlines() {
    let (b, mut rx) = setup();
    let old = b.generate(Request { key: 99, ..req(9) }).unwrap();
    advance(ms(4)).await;
    let _tickets = submit(&b, 5);
    complete(&mut rx, &[0, 1, 2, 3]).await;
    let start = Instant::now();
    complete(&mut rx, &[9]).await;
    assert_eq!(start.elapsed(), ms(6));
    assert_eq!(old.wait().await, Ok(9));
    complete(&mut rx, &[4]).await;
    assert_eq!(start.elapsed(), ms(10));
}

#[tokio::test(start_paused = true)]
async fn hard_token_budget_splits_before_soft_threshold() {
    let (b, mut rx) = Batcher::new(
        Limits {
            max_batch_tokens: 5,
            ..limits()
        },
        ThresholdTrigger {
            tokens: Some(99),
            ..Default::default()
        },
    )
    .unwrap();
    let _tickets: Vec<_> = [3, 2, 4, 2]
        .into_iter()
        .enumerate()
        .map(|(i, n)| {
            b.generate(Request {
                tokens: vec![i as i64; n],
                ..req(i as u32)
            })
            .unwrap()
        })
        .collect();
    let start = Instant::now();
    complete(&mut rx, &[0, 1]).await;
    complete(&mut rx, &[2]).await;
    assert_eq!(start.elapsed(), Duration::ZERO);
    complete(&mut rx, &[3]).await;
    assert_eq!(start.elapsed(), ms(10));
}

#[tokio::test(start_paused = true)]
async fn cost_must_be_supplied_when_enabled() {
    let (b, mut rx) = Batcher::new(
        limits(),
        ThresholdTrigger {
            cost: Some(10),
            ..Default::default()
        },
    )
    .unwrap();
    for cost in [None, Some(0)] {
        assert!(matches!(
            b.generate(Request { cost, ..req(0) }),
            Err(Error::MissingCost)
        ))
    }
    let _a = b
        .generate(Request {
            cost: Some(4),
            ..req(1)
        })
        .unwrap();
    let _c = b
        .generate(Request {
            cost: Some(6),
            ..req(2)
        })
        .unwrap();
    let start = Instant::now();
    complete(&mut rx, &[1, 2]).await;
    assert_eq!(start.elapsed(), Duration::ZERO);
}

#[tokio::test(start_paused = true)]
async fn sparse_sizes_do_not_produce_an_unsupported_partial() {
    let (b, mut rx) = Batcher::new(
        Limits {
            batch_sizes: vec![2, 4],
            max_batch_tokens: 8,
            ..limits()
        },
        ThresholdTrigger::default(),
    )
    .unwrap();
    assert!(matches!(
        b.generate(Request {
            tokens: vec![1; 8],
            ..req(0)
        }),
        Err(Error::Oversized)
    ));
    let mut tickets = submit(&b, 3);
    complete(&mut rx, &[0, 1]).await;
    let last = tickets.pop().unwrap();
    tokio::select! {
        _=rx.next_batch()=>panic!("illegal singleton"),
        result=last.wait()=>assert_eq!(result,Err(Error::NoLegalBatch)),
        _=tokio::time::sleep(ms(20))=>panic!("stranded tail"),
    }
    assert_eq!(b.outstanding(), 0);
}

#[tokio::test(start_paused = true)]
async fn expiry_wakes_without_a_new_request() {
    let (b, mut rx) = Batcher::new(
        limits(),
        ThresholdTrigger {
            expiry: Some(ms(3)),
            ..Default::default()
        },
    )
    .unwrap();
    let t = b.generate(req(1)).unwrap();
    let start = Instant::now();
    tokio::select! {
        _=rx.next_batch()=>panic!("expired request dispatched"),
        result=t.wait()=>assert_eq!(result,Err(Error::Expired)),
        _=tokio::time::sleep(ms(15))=>panic!("expiry missed"),
    }
    assert_eq!(start.elapsed(), ms(3));
    assert_eq!(b.outstanding(), 0);
}

#[tokio::test(start_paused = true)]
async fn abort_one_fixed_member_then_reuse_caller_id() {
    let (b, mut rx) = setup();
    let mut tickets = submit(&b, 4);
    let (batch, done) = rx.next_batch().await.unwrap();
    assert!(b.abort("3"));
    let replacement = b.generate(req(3)).unwrap();
    assert_ne!(tickets[3].id(), replacement.id());
    assert_eq!(tickets.pop().unwrap().wait().await, Err(Error::Cancelled));
    assert!(!done.is_cancelled());
    assert_eq!(b.outstanding(), 5);
    done.finish(Fake.execute_batch(batch).await);
    for (i, ticket) in tickets.into_iter().enumerate() {
        assert_eq!(ticket.wait().await, Ok(i as i64))
    }
    assert_eq!(b.outstanding(), 1);
    complete(&mut rx, &[3]).await;
    assert_eq!(replacement.wait().await, Ok(3));
    assert_eq!(b.outstanding(), 0);
}

#[tokio::test(start_paused = true)]
async fn only_last_disconnect_signals_engine_abort() {
    let (b, mut rx) = setup();
    let mut callers = submit(&b, 4);
    let (_batch, done) = rx.next_batch().await.unwrap();
    let last = callers.pop().unwrap();
    drop(callers);
    assert!(!done.is_cancelled());
    let task = tokio::spawn(last.wait());
    tokio::task::yield_now().await;
    task.abort();
    assert!(task.await.unwrap_err().is_cancelled());
    timeout(ms(1), done.cancelled()).await.unwrap();
    assert_eq!(b.outstanding(), 4);
    drop(done);
    assert_eq!(b.outstanding(), 0);
}

#[tokio::test(start_paused = true)]
async fn reservations_cover_partial_and_fixed_batches_until_release() {
    let (b, mut rx) = Batcher::new(
        Limits {
            capacity: 5,
            ..limits()
        },
        ThresholdTrigger::default(),
    )
    .unwrap();
    let mut tickets = submit(&b, 5);
    let (_, done) = rx.next_batch().await.unwrap();
    assert!(matches!(b.generate(req(8)), Err(Error::Full)));
    b.abort("0");
    assert!(matches!(b.generate(req(8)), Err(Error::Full)));
    drop(tickets.pop());
    let new = b.generate(req(8)).unwrap();
    drop(done);
    assert_eq!(tickets.remove(0).wait().await, Err(Error::Cancelled));
    for t in tickets {
        assert_eq!(t.wait().await, Err(Error::Dropped))
    }
    assert_eq!(b.outstanding(), 1);
    drop(new);
    assert_eq!(b.outstanding(), 0);
}

#[tokio::test(start_paused = true)]
async fn fail_whole_batch_before_publishing_malformed_results() {
    let (b, mut rx) = setup();
    for fault in 0..4 {
        let tickets = submit(&b, 4);
        let (batch, done) = rx.next_batch().await.unwrap();
        let mut rows = Fake.execute_batch(batch).await.unwrap();
        let mut error = Error::InvalidResults;
        match fault {
            0 => {
                rows.pop();
            }
            1 => rows[3].0 = rows[0].0,
            2 => rows[3].0 = RequestId(u64::MAX),
            _ => error = Error::Engine("unavailable".into()),
        }
        done.finish(if fault == 3 {
            Err(error.clone())
        } else {
            Ok(rows)
        });
        for t in tickets {
            assert_eq!(t.wait().await, Err(error.clone()))
        }
        assert_eq!(b.outstanding(), 0);
    }
}

#[tokio::test(start_paused = true)]
async fn close_drains_legal_prefixes_and_rejects_admission() {
    let (b, mut rx) = setup();
    let tickets = submit(&b, 7);
    b.close();
    b.close();
    assert!(matches!(b.generate(req(8)), Err(Error::Closed)));
    let start = Instant::now();
    complete(&mut rx, &[0, 1, 2, 3]).await;
    complete(&mut rx, &[4, 5]).await;
    complete(&mut rx, &[6]).await;
    assert!(rx.next_batch().await.is_none());
    assert_eq!(start.elapsed(), Duration::ZERO);
    for t in tickets {
        t.wait().await.unwrap();
    }
    assert_eq!(b.outstanding(), 0);
}

#[tokio::test(start_paused = true)]
async fn lost_consumer_fails_only_queued_calls() {
    let (b, mut rx) = setup();
    let mut tickets = submit(&b, 5);
    let (batch, done) = rx.next_batch().await.unwrap();
    drop(rx);
    assert_eq!(tickets.pop().unwrap().wait().await, Err(Error::Closed));
    assert!(matches!(b.generate(req(9)), Err(Error::Closed)));
    done.finish(Fake.execute_batch(batch).await);
    for t in tickets {
        t.wait().await.unwrap();
    }
    assert_eq!(b.outstanding(), 0);
}

struct Select;
impl Trigger for Select {
    fn decide(&self, g: Group<'_>) -> Decision {
        match g.candidates {
            [a, _, c, ..] => Decision::Batch(vec![c.id, a.id]),
            [a, ..] => Decision::Abort(a.id, Error::Expired),
            [] => unreachable!(),
        }
    }
}

#[tokio::test(start_paused = true)]
async fn custom_policy_selects_members_and_marks_abort() {
    let (b, mut rx) = Batcher::new(limits(), Select).unwrap();
    let mut tickets = submit(&b, 3);
    complete(&mut rx, &[2, 0]).await;
    b.close();
    assert!(rx.next_batch().await.is_none());
    assert_eq!(tickets.pop().unwrap().wait().await, Ok(2));
    assert_eq!(tickets.pop().unwrap().wait().await, Err(Error::Expired));
    assert_eq!(tickets.pop().unwrap().wait().await, Ok(0));
}

struct Broken(u8);
impl Trigger for Broken {
    fn decide(&self, g: Group<'_>) -> Decision {
        let id = g.candidates[0].id;
        match self.0 {
            0 => Decision::Batch(vec![id, id]),
            1 => Decision::Batch(vec![RequestId(99)]),
            2 => Decision::Batch(vec![]),
            3 => Decision::Abort(RequestId(99), Error::Expired),
            4 => Decision::WaitUntil(g.now),
            _ => Decision::WaitUntil(g.now + ms(3)),
        }
    }
}

#[tokio::test(start_paused = true)]
async fn bad_policies_cannot_duplicate_strand_or_steal_requests() {
    for mode in 0..6 {
        let (b, mut rx) = Batcher::new(limits(), Broken(mode)).unwrap();
        let tickets = submit(&b, 2);
        b.close();
        assert!(rx.next_batch().await.is_none());
        for t in tickets {
            assert_eq!(t.wait().await, Err(Error::InvalidDecision))
        }
        assert_eq!(b.outstanding(), 0);
    }
}

#[tokio::test(start_paused = true)]
async fn waiting_receiver_wakes_on_threshold_without_advancing_time() {
    let (b, mut rx) = setup();
    let start = Instant::now();
    let task = tokio::spawn(async move {
        complete(&mut rx, &[0, 1, 2, 3]).await;
    });
    tokio::task::yield_now().await;
    let mut tickets = submit(&b, 3);
    tokio::task::yield_now().await;
    assert!(!task.is_finished());
    tickets.push(b.generate(req(3)).unwrap());
    task.await.unwrap();
    assert_eq!(start.elapsed(), Duration::ZERO);
    for t in tickets {
        t.wait().await.unwrap();
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn concurrent_producers_cancellation_and_out_of_order_completion() {
    timeout(Duration::from_secs(15), async {
        let (b, mut rx) = Batcher::new(
            Limits {
                capacity: 256,
                ..limits()
            },
            ThresholdTrigger::default(),
        )
        .unwrap();
        let consumer = tokio::spawn(async move {
            let mut jobs = tokio::task::JoinSet::new();
            let mut seen = std::collections::HashSet::new();
            while let Some((batch, done)) = rx.next_batch().await {
                assert!([1, 2, 4].contains(&batch.members.len()));
                for m in &batch.members {
                    assert_eq!(m.tokens[0] % 5, batch.key as i64);
                    assert!(seen.insert(m.id));
                }
                jobs.spawn(async move {
                    tokio::task::yield_now().await;
                    done.finish(Fake.execute_batch(batch).await);
                });
            }
            while let Some(job) = jobs.join_next().await {
                job.unwrap();
            }
            seen.len()
        });
        let mut producers = tokio::task::JoinSet::new();
        for worker in 0..16 {
            let b = b.clone();
            producers.spawn(async move {
                let mut ok = 0;
                for round in 0..32 {
                    let mut waiting = Vec::new();
                    for j in 0..8 {
                        let i = worker * 256 + round * 8 + j;
                        let t = b
                            .generate(Request {
                                key: i % 5,
                                ..req(i)
                            })
                            .unwrap();
                        if i % 7 == 0 {
                            drop(t);
                            continue;
                        }
                        let aborted = i % 11 == 0 && b.abort(&i.to_string());
                        waiting.push((i, t, aborted));
                    }
                    for (i, t, aborted) in waiting {
                        if aborted {
                            assert_eq!(t.wait().await, Err(Error::Cancelled))
                        } else {
                            assert_eq!(t.wait().await, Ok(i as i64));
                            ok += 1;
                        }
                    }
                }
                ok
            });
        }
        let mut ok = 0;
        while let Some(job) = producers.join_next().await {
            ok += job.unwrap();
        }
        b.close();
        let dispatched = consumer.await.unwrap();
        assert!(ok > 3000 && dispatched >= ok && dispatched <= 4096);
        assert_eq!(b.outstanding(), 0);
    })
    .await
    .expect("batching stalled");
}

#[tokio::test(start_paused = true)]
async fn explicit_batches_stay_intact_while_singletons_coalesce() {
    let (b, mut rx) = setup();
    let one = b.generate_batch(vec![req(1)]).unwrap();
    let pair = b.generate_batch(vec![req(3), req(2)]).unwrap();
    let second = b.generate_batch(vec![req(4), req(5)]).unwrap();
    let start = Instant::now();
    complete(&mut rx, &[3, 2]).await;
    complete(&mut rx, &[4, 5]).await;
    assert_eq!(Instant::now(), start);
    let others: Vec<_> = (6..9).map(|i| b.generate(req(i)).unwrap()).collect();
    complete(&mut rx, &[1, 6, 7, 8]).await;
    for (ticket, expected) in one
        .into_iter()
        .chain(pair)
        .chain(second)
        .chain(others)
        .zip([1, 3, 2, 4, 5, 6, 7, 8])
    {
        assert_eq!(ticket.wait().await.unwrap(), expected);
    }
    assert_eq!(b.outstanding(), 0);
}

#[test]
fn explicit_batch_rejections_leave_no_partial_reservations() {
    let (b, _rx) = Batcher::new(
        Limits {
            capacity: 4,
            ..limits()
        },
        ThresholdTrigger::default(),
    )
    .unwrap();
    let existing = b.generate(req(9)).unwrap();
    let mut other = req(2);
    other.key = 1;
    let mut invalid = req(2);
    invalid.tokens = vec![-1];
    let oversized = (0..4)
        .map(|i| Request {
            tokens: vec![1; 9],
            ..req(i)
        })
        .collect();
    for (requests, expected) in [
        (vec![], Error::NoLegalBatch),
        (vec![req(1), req(2), req(3)], Error::NoLegalBatch),
        (vec![req(1), req(1)], Error::InvalidRequest),
        (vec![req(1), invalid], Error::InvalidRequest),
        (vec![req(1), other], Error::InvalidRequest),
        (vec![req(1), req(9)], Error::Duplicate),
        (oversized, Error::Oversized),
        ((0..4).map(req).collect(), Error::Full),
    ] {
        assert_eq!(b.generate_batch(requests).err(), Some(expected));
        assert_eq!(b.outstanding(), 1);
    }
    drop(existing);
    assert_eq!(b.outstanding(), 0);
}

#[tokio::test]
async fn queued_explicit_batch_cancellation_and_shutdown_release_all_members() {
    let (b, rx) = setup();
    let mut pair = b.generate_batch(vec![req(1), req(2)]).unwrap();
    drop(pair.pop());
    assert_eq!(pair.pop().unwrap().wait().await, Err(Error::Cancelled));
    assert_eq!(b.outstanding(), 0);
    let retry = b.generate_batch(vec![req(1), req(2)]).unwrap();
    drop(rx);
    for ticket in retry {
        assert_eq!(ticket.wait().await, Err(Error::Closed));
    }
    assert_eq!(b.outstanding(), 0);
}
