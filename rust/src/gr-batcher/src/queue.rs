// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

use std::collections::{HashMap, VecDeque};
use std::hash::Hash;
use tokio::time::Instant;

use crate::{Candidate, Decision, Error, Group, Limits, Member, RequestId, Trigger};

pub(crate) struct Entry {
    pub meta: Candidate,
    pub member: Member,
}

pub(crate) struct RequestQueue<K> {
    pub groups: HashMap<K, VecDeque<Entry>>,
}

pub(crate) enum Action<K> {
    Batch(K, Vec<RequestId>),
    Abort(RequestId, Error),
    Wait(Option<Instant>),
}

impl<K: Eq + Hash + Clone> RequestQueue<K> {
    pub fn remove(&mut self, key: &K, id: RequestId) -> Member {
        let group = self.groups.get_mut(key).expect("queued key");
        let pos = group.iter().position(|e| e.meta.id == id).expect("queued request");
        let item = group.remove(pos).unwrap();
        if group.is_empty() {
            self.groups.remove(key);
        }
        item.member
    }

    // Each group contributes at most eight candidates. Across groups pick
    // the oldest actionable head; an incompatible partial group cannot block it.
    pub fn poll(
        &self,
        limits: &Limits,
        trigger: &dyn Trigger,
        now: Instant,
        closing: bool,
    ) -> Action<K> {
        let max = limits.batch_sizes.last().copied().unwrap().min(limits.capacity);
        let mut deadline: Option<Instant> = None;
        let mut best = None;
        let mut action = Action::Wait(None);
        for (key, entries) in &self.groups {
            let first = entries[0].meta.id;
            if best.is_some_and(|id| first > id) {
                continue;
            }
            let mut budget = limits.max_batch_tokens;
            let candidates: Vec<_> = entries
                .iter()
                .take(max)
                .map(|e| e.meta)
                .take_while(|e| {
                    if e.tokens > budget {
                        return false;
                    }
                    budget -= e.tokens;
                    true
                })
                .collect();
            let at_limit =
                candidates.len() == max || entries.len() > candidates.len() || budget == 0;
            let decision = trigger.decide(Group {
                candidates: &candidates,
                batch_sizes: &limits.batch_sizes,
                now,
                at_limit,
                closing,
            });
            let contains = |id| candidates.iter().any(|c| c.id == id);
            action = match decision {
                Decision::WaitUntil(t) if t > now && !closing => {
                    deadline = Some(deadline.map_or(t, |old| old.min(t)));
                    continue;
                }
                Decision::Batch(ids)
                    if limits.batch_sizes.contains(&ids.len())
                        && ids
                            .iter()
                            .enumerate()
                            .all(|(i, &id)| contains(id) && !ids[..i].contains(&id)) =>
                {
                    Action::Batch(key.clone(), ids)
                }
                Decision::Abort(id, reason) if contains(id) => Action::Abort(id, reason),
                _ => Action::Abort(first, Error::InvalidDecision),
            };
            best = Some(first);
        }
        if best.is_none() {
            Action::Wait(deadline)
        } else {
            action
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ThresholdTrigger;
    use std::time::Duration;

    fn entry(id: u64, tokens: usize, arrived: Instant) -> Entry {
        let id = RequestId(id);
        Entry {
            meta: Candidate {
                id,
                arrived,
                tokens,
                cost: None,
            },
            member: Member {
                id,
                tokens: vec![1; tokens],
                trie_id: 0,
            },
        }
    }

    #[test]
    fn deadline_is_the_earliest_across_all_groups() {
        let now = Instant::now();
        let q = RequestQueue {
            groups: HashMap::from([
                (1, VecDeque::from([entry(0, 1, now)])),
                (
                    2,
                    VecDeque::from([entry(1, 1, now + Duration::from_millis(1))]),
                ),
            ]),
        };
        let limits = Limits {
            batch_sizes: vec![1, 2, 4],
            max_batch_tokens: 8,
            max_prompt_tokens: 8,
            vocab_size: 2,
            capacity: 8,
        };
        let trigger = ThresholdTrigger::default();
        assert!(
            matches!(q.poll(&limits,&trigger,now+Duration::from_millis(5),false),Action::Wait(Some(t)) if t==now+trigger.max_wait)
        );
        assert!(
            matches!(q.poll(&limits,&trigger,now+Duration::from_millis(20),false),Action::Batch(1,ids) if ids==[RequestId(0)])
        );
    }

    #[test]
    fn every_nonempty_engine_size_mask_respects_budget_and_progresses() {
        let now = Instant::now();
        let trigger = ThresholdTrigger {
            samples: 9,
            ..Default::default()
        };
        for mask in 1..256 {
            let sizes: Vec<_> = (1..=8).filter(|n| mask & (1 << (n - 1)) != 0).collect();
            for count in 1..=8 {
                for budget in 1..=8 {
                    let q = RequestQueue {
                        groups: HashMap::from([(
                            (),
                            (0..count).map(|i| entry(i as u64, 8, now)).collect(),
                        )]),
                    };
                    let limits = Limits {
                        batch_sizes: sizes.clone(),
                        max_batch_tokens: budget * 8,
                        max_prompt_tokens: 8,
                        vocab_size: 2,
                        capacity: 8,
                    };
                    let expected = sizes.iter().copied().filter(|&n| n <= count.min(budget)).max();
                    match q.poll(&limits, &trigger, now + trigger.max_wait, false) {
                        Action::Batch((), ids) => {
                            assert_eq!(Some(ids.len()), expected);
                            assert!(ids.iter().enumerate().all(|(i, id)| id.0 == i as u64));
                        }
                        Action::Abort(RequestId(0), Error::NoLegalBatch) => {
                            assert_eq!(expected, None)
                        }
                        _ => panic!(
                            "no progress for sizes={sizes:?}, count={count}, budget={budget}"
                        ),
                    }
                }
            }
        }
    }
}
