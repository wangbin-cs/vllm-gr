// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

use crate::{
    config::Config,
    grpc::{Service, VllmEngineServer},
    inference::{Batcher, Inference},
};
use anyhow::{Context, Result, ensure};
use gr_batcher::{Batch, Error, GrEngine, Limits, RequestId, Results};
use std::{sync::Arc, time::Duration};
use tokio_util::sync::CancellationToken;
use tracing::info;
use uuid::Uuid;
use vllm_engine_core_client::gr::{GrBeamOutput, GrBeamParams, GrPrompt};
use vllm_engine_core_client::{EngineCoreClient, EngineCoreClientConfig, TransportMode};

pub struct Replica {
    index: usize,
    client: EngineCoreClient,
    params: GrBeamParams,
}

impl Replica {
    pub async fn submit(
        &self,
        key: u64,
        prompts: Vec<GrPrompt>,
    ) -> Result<Vec<GrBeamOutput>, Error> {
        let mut params = self.params.clone();
        params.length_penalty = f64::from_bits(key);
        let samples = prompts.len();
        let handle = self.client.submit_gr_batch(prompts, params).await.map_err(|e| {
            tracing::error!(%e,"GR submission failed");
            Error::EngineTimeout
        })?;
        tracing::debug!(replica=self.index,engine_batch=%handle.batch_id(),samples,"GR batch submitted");
        let outputs = handle.wait().await.map_err(|e| match e {
            vllm_engine_core_client::Error::GrBatch { message } => Error::Engine(message),
            _ => Error::EngineTimeout,
        })?;
        Ok(outputs)
    }
}
#[tonic::async_trait]
impl GrEngine<u64, GrBeamOutput> for Replica {
    async fn execute_batch(&self, batch: Batch<u64>) -> Results<GrBeamOutput> {
        let prompts: Vec<_> = batch
            .members
            .into_iter()
            .map(|m| GrPrompt {
                request_id: m.id.0.to_string(),
                token_ids: m.tokens,
                trie_id: m.trie_id,
            })
            .collect();
        let outputs = self.submit(batch.key, prompts).await?;
        outputs
            .into_iter()
            .map(|row| {
                let id = row.request_id.parse().map_err(|_| Error::InvalidResults)?;
                Ok((RequestId(id), row))
            })
            .collect()
    }
    async fn abort_batch(&self, _: Uuid) -> Result<(), Error> {
        // Client::abort closes its local stream before the core is idle.
        // Keep polling the original terminal response during quarantine.
        Err(Error::EngineTimeout)
    }
}

async fn connect(args: &Config) -> Result<(Vec<Arc<Replica>>, Limits)> {
    let params = &args.params;
    let connect =
        futures::future::try_join_all(args.handshake_addresses.iter().map(|address| async move {
            let mut config = EngineCoreClientConfig::new_single(address);
            if let TransportMode::HandshakeOwner { ready_timeout, .. } = &mut config.transport_mode
            {
                *ready_timeout = Duration::from_secs(args.ready_secs);
            }
            EngineCoreClient::connect(config)
                .await
                .with_context(|| format!("GR replica {address}"))
        }));
    let clients = connect.await?;
    // A ready batch is eligible for every replica. Use their common limits.
    let mut max_prompt_tokens = usize::MAX;
    let mut max_batch_tokens = usize::MAX;
    for (index, client) in clients.iter().enumerate() {
        let ready = client.ready_response();
        ensure!(
            args.batch_sizes.iter().all(|n| *n as u64 <= ready.max_num_seqs),
            "batch size exceeds replica {index} capacity"
        );
        max_prompt_tokens = max_prompt_tokens
            .min(client.max_model_len().saturating_sub(params.max_tokens) as usize);
        max_batch_tokens = max_batch_tokens.min(ready.max_num_batched_tokens as usize);
    }
    let limits = Limits {
        batch_sizes: args.batch_sizes.clone(),
        max_prompt_tokens,
        max_batch_tokens,
        vocab_size: args.vocab_size,
        capacity: args.batcher.as_ref().map_or(8, |b| b.capacity),
    };

    limits.validate()?;

    let replicas: Vec<_> = clients
        .into_iter()
        .enumerate()
        .map(|(index, client)| {
            Arc::new(Replica {
                index,
                client,
                params: params.clone(),
            })
        })
        .collect();

    Ok((replicas, limits))
}

pub async fn serve(args: Config, shutdown: CancellationToken) -> Result<()> {
    let (replicas, limits) = tokio::select! {
        result=connect(&args) => result?,
        _=shutdown.cancelled()=>return Ok(()),
    };
    let params = args.params;
    let health = replicas.iter().map(|replica| replica.client.subscribe_health()).collect();
    let (inference, mut driver) = if let Some(config) = args.batcher {
        let (trigger, scheduler, cleanup) = config.policies()?;
        let (batcher, rx) = Batcher::new(limits, trigger)?;
        let engines: Vec<Arc<dyn GrEngine<u64, GrBeamOutput>>> =
            replicas.iter().map(|r| r.clone() as _).collect();
        let task = tokio::spawn(rx.run(
            engines,
            scheduler,
            cleanup,
            Duration::from_millis(config.execution_timeout_ms),
        ));
        (Inference::Batched(batcher.clone()), Some((batcher, task)))
    } else {
        (Inference::Direct(replicas[0].clone(), limits), None)
    };
    let cache = args
        .cache
        .map(|(path, cfg)| crate::management::start_cache(path, cfg, shutdown.clone()))
        .transpose()?;
    let svc = Service {
        inference,
        params,
        health,
        cache: cache.clone(),
    };
    info!(
        listen = %args.listen,
        replicas = replicas.len(),
        batcher = driver.is_some(),
        cache = cache.is_some(),
        "starting GR gRPC frontend"
    );
    let server = tonic::transport::Server::builder()
        .add_service(VllmEngineServer::new(svc))
        .serve_with_shutdown(args.listen, shutdown.cancelled());
    let outcome = if let Some((batcher, task)) = &mut driver {
        tokio::select! {
            result=server=>{
                batcher.close();
                task.await??;
                result
            }
            stopped=&mut *task=>{stopped??;anyhow::bail!("batcher stopped unexpectedly")}
        }
    } else {
        server.await
    };
    if let Some(cache) = cache {
        let (hits, misses) = cache.acquire().await.counts();
        info!(hits, misses, "GR result cache");
    }
    let shutdowns = replicas
        .into_iter()
        .filter_map(|r| Arc::try_unwrap(r).ok())
        .map(|r| r.client.shutdown());
    for result in futures::future::join_all(shutdowns).await {
        result?;
    }
    outcome.map_err(Into::into)
}
