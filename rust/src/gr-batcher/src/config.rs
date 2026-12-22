// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

use crate::{BatchExpiry, Error, Lifo, ThresholdTrigger};
use serde::Deserialize;
use std::time::Duration;

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct BatcherConfig {
    pub capacity: usize,
    pub execution_timeout_ms: u64,
    trigger: TriggerConfig,
    batch_scheduler: SchedulerConfig,
    cleanup: CleanupConfig,
}

#[derive(Debug, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
enum TriggerConfig {
    Threshold { batch_size: usize, flush_ms: u64 },
}
#[derive(Debug, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
enum SchedulerConfig {
    Lifo,
}
#[derive(Debug, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
enum CleanupConfig {
    BatchExpiry { ttl_ms: u64 },
}

impl Default for BatcherConfig {
    fn default() -> Self {
        Self {
            capacity: 100,
            execution_timeout_ms: 90_000,
            trigger: TriggerConfig::Threshold {
                batch_size: 4,
                flush_ms: 10,
            },
            batch_scheduler: SchedulerConfig::Lifo,
            cleanup: CleanupConfig::BatchExpiry { ttl_ms: 110 },
        }
    }
}

impl BatcherConfig {
    pub fn policies(&self) -> Result<(ThresholdTrigger, Lifo, BatchExpiry), Error> {
        let TriggerConfig::Threshold {
            batch_size,
            flush_ms,
        } = self.trigger;
        let SchedulerConfig::Lifo = self.batch_scheduler;
        let CleanupConfig::BatchExpiry { ttl_ms } = self.cleanup;
        if self.capacity == 0 || batch_size == 0 || self.execution_timeout_ms == 0 || ttl_ms == 0 {
            return Err(Error::InvalidConfig);
        }
        Ok((
            ThresholdTrigger {
                samples: batch_size,
                max_wait: Duration::from_millis(flush_ms),
                ..Default::default()
            },
            Lifo,
            BatchExpiry(Duration::from_millis(ttl_ms)),
        ))
    }
}
