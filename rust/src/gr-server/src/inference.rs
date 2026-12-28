// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

use crate::engine::Replica;
use gr_batcher::{Error, GrBatcher, Limits, Request};
use gr_result_cache::{Lease, ResultCache};
use std::{sync::Arc, time::Duration};
use vllm_engine_core_client::gr::{GrBeamOutput, GrPrompt};

pub type Batcher = GrBatcher<u64, GrBeamOutput>;
type Rows = Vec<GrBeamOutput>;
// Ordered inputs, including length penalty bits and trie selector. The beam
// profile is immutable for this server. Caller IDs are response metadata.
type Key = Vec<(u64, u32, Vec<i64>)>;
pub type Cache = ResultCache<Key, Rows>;

pub enum Inference {
    Direct(Arc<Replica>, Limits),
    Batched(Batcher),
}

impl Inference {
    pub async fn run(
        &self,
        requests: Vec<Request<u64>>,
        cache: Option<&Cache>,
    ) -> Result<(Rows, Option<Lease<Key, Rows>>), Error> {
        let lease = match cache {
            Some(cache) => Some(cache.acquire().await),
            None => None,
        };
        let caching = lease.as_ref().is_some_and(Lease::enabled);
        match self {
            Self::Direct(_, limits) => limits.validate_batch(&requests)?,
            Self::Batched(b) if caching => b.limits().validate_batch(&requests)?,
            _ => {}
        }
        let key: Option<Key> = caching
            .then(|| requests.iter().map(|r| (r.key, r.trie_id, r.tokens.clone())).collect());
        if let (Some(view), Some(k)) = (&lease, &key)
            && let Some(hit) = view.get(k)
        {
            return Ok(((*hit).clone(), lease));
        }
        let rows = match self {
            Self::Batched(b) => {
                let tickets = b.generate_batch(requests)?;
                futures::future::try_join_all(tickets.into_iter().map(|t| t.wait())).await?
            }
            Self::Direct(replica, _) => {
                let penalty = requests[0].key;
                let prompts = requests
                    .into_iter()
                    .map(|r| GrPrompt {
                        request_id: r.caller_id,
                        token_ids: r.tokens,
                        trie_id: r.trie_id,
                    })
                    .collect();
                tokio::time::timeout(Duration::from_secs(90), replica.submit(penalty, prompts))
                    .await
                    .map_err(|_| Error::EngineTimeout)??
            }
        };
        if let (Some(view), Some(key)) = (&lease, key) {
            view.insert(key, rows.clone());
        }
        Ok((rows, lease))
    }
}
