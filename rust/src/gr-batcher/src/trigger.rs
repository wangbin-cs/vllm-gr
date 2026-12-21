// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

use std::time::Duration;
use tokio::time::Instant;

use crate::{Error, RequestId};

/// Hard deployment limits. Reserve the decode budget when setting max_prompt_tokens.
#[derive(Clone, Debug)]
pub struct Limits {
    pub batch_sizes: Vec<usize>,
    pub max_prompt_tokens: usize,
    pub max_batch_tokens: usize,
    pub vocab_size: u32,
    /// Total slots, including fixed batches that have not yet completed.
    pub capacity: usize,
}

impl Limits {
    pub(crate) fn validate(&self) -> Result<(), Error> {
        if self.batch_sizes.is_empty()
            || self.batch_sizes.iter().any(|n| !(1..=8).contains(n))
            || self.batch_sizes.windows(2).any(|w| w[0] >= w[1])
            || self.capacity < self.batch_sizes[0]
            || self.max_prompt_tokens == 0
            || self.max_batch_tokens < self.batch_sizes[0]
            || self.vocab_size == 0
        {
            return Err(Error::InvalidConfig);
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Candidate {
    pub id: RequestId,
    pub arrived: Instant,
    pub tokens: usize,
    pub cost: Option<u64>,
}

/// Oldest compatible prefix that fits the engine's token and sample budgets.
pub struct Group<'a> {
    pub candidates: &'a [Candidate],
    pub batch_sizes: &'a [usize],
    pub at_limit: bool,
    pub closing: bool,
    pub now: Instant,
}

#[derive(Debug, PartialEq, Eq)]
pub enum Decision {
    WaitUntil(Instant),
    Batch(Vec<RequestId>),
    Abort(RequestId, Error),
}

/// Runs under the queue lock. Policies must be synchronous and nonblocking.
pub trait Trigger: Send + Sync {
    fn validate(&self, _limits: &Limits) -> Result<(), Error> {
        Ok(())
    }
    fn validate_cost(&self, _cost: Option<u64>) -> Result<(), Error> {
        Ok(())
    }
    fn decide(&self, group: Group<'_>) -> Decision;
}

#[derive(Clone, Debug)]
pub struct ThresholdTrigger {
    pub samples: usize,
    pub tokens: Option<usize>,
    /// Sum of positive per-prompt estimates supplied by the caller in one unit.
    pub cost: Option<u64>,
    pub max_wait: Duration,
    /// Optional queue lifetime, independent of the flush deadline.
    pub expiry: Option<Duration>,
}

impl Default for ThresholdTrigger {
    fn default() -> Self {
        Self {
            samples: 4,
            tokens: None,
            cost: None,
            max_wait: Duration::from_millis(10),
            expiry: None,
        }
    }
}

impl Trigger for ThresholdTrigger {
    fn validate(&self, _: &Limits) -> Result<(), Error> {
        if self.samples == 0
            || self.tokens == Some(0)
            || self.cost == Some(0)
            || Instant::now().checked_add(self.max_wait).is_none()
            || self
                .expiry
                .is_some_and(|d| d.is_zero() || Instant::now().checked_add(d).is_none())
        {
            return Err(Error::InvalidConfig);
        }
        Ok(())
    }
    fn validate_cost(&self, cost: Option<u64>) -> Result<(), Error> {
        if self.cost.is_some() && !matches!(cost, Some(1..)) {
            return Err(Error::MissingCost);
        }
        Ok(())
    }
    fn decide(&self, g: Group<'_>) -> Decision {
        let first = g.candidates[0];
        let flush = first.arrived + self.max_wait;
        let expiry = self.expiry.map(|d| first.arrived + d);
        if expiry.is_some_and(|t| g.now >= t) {
            return Decision::Abort(first.id, Error::Expired);
        }
        let mut tokens = 0;
        let mut cost = 0_u64;
        let mut legal = 0;
        let mut reached = false;
        for (i, c) in g.candidates.iter().enumerate() {
            tokens += c.tokens;
            cost = cost.saturating_add(c.cost.unwrap_or(0));
            if g.batch_sizes.contains(&(i + 1)) {
                legal = i + 1;
            }
            reached |= i + 1 >= self.samples
                || self.tokens.is_some_and(|t| tokens >= t)
                || self.cost.is_some_and(|k| cost >= k);
            if reached && legal > 0 {
                break;
            }
        }
        if legal > 0 && (reached || g.at_limit || g.closing || g.now >= flush) {
            return Decision::Batch(g.candidates[..legal].iter().map(|c| c.id).collect());
        }
        if g.now >= flush || g.closing || g.at_limit {
            return Decision::Abort(first.id, Error::NoLegalBatch);
        }
        Decision::WaitUntil(expiry.map_or(flush, |t| t.min(flush)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn decide(t: ThresholdTrigger, rows: &[(usize, u64)], age: u64) -> Decision {
        let start = Instant::now();
        let candidates: Vec<_> = rows
            .iter()
            .enumerate()
            .map(|(i, &(tokens, cost))| Candidate {
                id: RequestId(i as u64),
                arrived: start,
                tokens,
                cost: Some(cost),
            })
            .collect();
        t.decide(Group {
            candidates: &candidates,
            batch_sizes: &[1, 2, 4, 8],
            at_limit: false,
            closing: false,
            now: start + Duration::from_millis(age),
        })
    }

    fn batch(n: u64) -> Decision {
        Decision::Batch((0..n).map(RequestId).collect())
    }

    #[test]
    fn sample_threshold_stops_at_first_batch() {
        let trigger = ThresholdTrigger::default();
        assert!(matches!(
            decide(trigger.clone(), &[(1, 1); 3], 9),
            Decision::WaitUntil(_)
        ));
        assert_eq!(decide(trigger.clone(), &[(1, 1); 4], 0), batch(4));
        assert_eq!(decide(trigger, &[(1, 1); 8], 0), batch(4));
    }
    #[test]
    fn flush_at_exact_deadline_chooses_largest_legal_prefix() {
        assert_eq!(
            decide(ThresholdTrigger::default(), &[(1, 1); 3], 10),
            batch(2)
        );
        assert_eq!(decide(ThresholdTrigger::default(), &[(1, 1)], 11), batch(1));
    }
    #[test]
    fn token_threshold_is_inclusive_and_allows_overshoot() {
        let trigger = ThresholdTrigger {
            tokens: Some(7),
            ..Default::default()
        };
        assert!(matches!(
            decide(trigger.clone(), &[(3, 1); 2], 0),
            Decision::WaitUntil(_)
        ));
        assert_eq!(decide(trigger.clone(), &[(3, 1), (4, 1)], 0), batch(2));
        assert_eq!(decide(trigger, &[(8, 1)], 0), batch(1));
    }
    #[test]
    fn cost_trigger_is_independent_of_token_count_and_saturates() {
        let trigger = ThresholdTrigger {
            cost: Some(u64::MAX),
            tokens: Some(500),
            ..Default::default()
        };
        assert!(matches!(
            decide(trigger.clone(), &[(1, 9)], 0),
            Decision::WaitUntil(_)
        ));
        assert_eq!(decide(trigger, &[(1, u64::MAX - 1), (1, 99)], 0), batch(2));
    }
    #[test]
    fn expiry_precedes_full_batch_and_flush() {
        let trigger = ThresholdTrigger {
            expiry: Some(Duration::from_millis(10)),
            ..Default::default()
        };
        assert_eq!(
            decide(trigger, &[(1, 1); 4], 10),
            Decision::Abort(RequestId(0), Error::Expired)
        );
    }
    #[test]
    fn zero_wait_flushes_immediately() {
        let trigger = ThresholdTrigger {
            max_wait: Duration::ZERO,
            ..Default::default()
        };
        assert_eq!(decide(trigger, &[(1, 1)], 0), batch(1));
    }
}
