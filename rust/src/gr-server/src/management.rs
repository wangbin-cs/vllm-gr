// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

use crate::{config::cache_config, inference::Cache};
use gr_result_cache::CacheConfig;
use std::{path::PathBuf, sync::Arc};
use tokio::signal::unix::{SignalKind, signal};
use tokio_util::sync::CancellationToken;

/// The deployment controller publishes the file and signals only after all
/// replicas have switched. A failed read must never leave the old cache live.
pub fn start_cache(
    path: PathBuf,
    config: CacheConfig,
    shutdown: CancellationToken,
) -> anyhow::Result<Arc<Cache>> {
    let mut reload = signal(SignalKind::hangup())?;
    let cache = Arc::new(Cache::new(config));
    let active = cache.clone();
    tokio::spawn(async move {
        loop {
            tokio::select! {
                _ = shutdown.cancelled() => break,
                _ = reload.recv() => {}
            }
            match cache_config(&path) {
                Ok(config) => {
                    let model = config.model_version.clone();
                    let trie = config.trie_version.clone();
                    active.replace(Some(config)).await;
                    tracing::info!(model, trie, "GR result cache rotated");
                }
                Err(error) => {
                    active.replace(None).await;
                    tracing::error!(%error,"GR result cache disabled");
                }
            }
        }
    });
    Ok(cache)
}
