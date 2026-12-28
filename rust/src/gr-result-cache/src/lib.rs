// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

//! A bounded LRU per deployment generation. A lease pins the generation until
//! the caller has handed its response to the transport.
use lru::LruCache;
use parking_lot::Mutex;
use serde::Deserialize;
use std::{hash::Hash, num::NonZeroUsize, sync::Arc};
use tokio::sync::{OwnedRwLockReadGuard, RwLock};

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CacheConfig {
    pub capacity: NonZeroUsize,
    pub model_version: String,
    pub trie_version: String,
}

impl CacheConfig {
    pub fn valid(&self) -> bool {
        !self.model_version.trim().is_empty() && !self.trie_version.trim().is_empty()
    }
}

struct Generation<K, V> {
    entries: LruCache<K, Arc<V>>,
    hits: u64,
    misses: u64,
}
impl<K: Hash + Eq, V> Generation<K, V> {
    fn new(config: CacheConfig) -> Self {
        Self {
            entries: LruCache::new(config.capacity),
            hits: 0,
            misses: 0,
        }
    }
}

type State<K, V> = Option<Mutex<Generation<K, V>>>;
pub struct ResultCache<K, V>(Arc<RwLock<State<K, V>>>);
pub struct Lease<K, V>(OwnedRwLockReadGuard<State<K, V>>);

impl<K: Hash + Eq, V> ResultCache<K, V> {
    pub fn new(config: CacheConfig) -> Self {
        Self(Arc::new(RwLock::new(
            config.valid().then(|| Mutex::new(Generation::new(config))),
        )))
    }

    pub async fn acquire(&self) -> Lease<K, V> {
        Lease(self.0.clone().read_owned().await)
    }

    /// Wait for outstanding leases, including misses. Always rotate, even if
    /// version labels are reused. Unknown versions disable caching.
    pub async fn replace(&self, config: Option<CacheConfig>) {
        let next = config.filter(CacheConfig::valid).map(Generation::new).map(Mutex::new);
        *self.0.write().await = next;
    }
}

impl<K: Hash + Eq, V> Lease<K, V> {
    pub fn enabled(&self) -> bool {
        self.0.is_some()
    }
    pub fn get(&self, key: &K) -> Option<Arc<V>> {
        let mut state = self.0.as_ref()?.lock();
        let value = state.entries.get(key).cloned();
        if value.is_some() {
            state.hits += 1;
        } else {
            state.misses += 1;
        }
        value
    }
    pub fn insert(&self, key: K, value: V) {
        if let Some(state) = self.0.as_ref() {
            state.lock().entries.put(key, Arc::new(value));
        }
    }
    pub fn counts(&self) -> (u64, u64) {
        self.0.as_ref().map_or((0, 0), |s| {
            let s = s.lock();
            (s.hits, s.misses)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn config() -> CacheConfig {
        CacheConfig {
            capacity: NonZeroUsize::new(2).unwrap(),
            model_version: "m".into(),
            trie_version: "t".into(),
        }
    }
    #[tokio::test]
    async fn hit_refreshes_lru() {
        let cache = ResultCache::new(config());
        let view = cache.acquire().await;
        view.insert(1, 1);
        view.insert(2, 2);
        assert_eq!(*view.get(&1).unwrap(), 1);
        view.insert(3, 3);
        assert!(view.get(&2).is_none());
        assert_eq!(view.counts(), (1, 1));
    }
    #[tokio::test]
    async fn reload_drains_late_fills_and_clears_even_on_rollback() {
        let cache = ResultCache::new(config());
        let old = cache.acquire().await;
        let rotate = cache.replace(Some(config()));
        tokio::pin!(rotate);
        tokio::select! {
            biased;
            _ = &mut rotate => panic!("generation still in use"),
            _ = std::future::ready(()) => {}
        }
        old.insert(1, 1);
        drop(old);
        rotate.await;
        assert!(cache.acquire().await.get(&1).is_none());
        cache.replace(None).await;
        let bypass = cache.acquire().await;
        bypass.insert(2, 2);
        assert!(!bypass.enabled());
        assert!(bypass.get(&2).is_none());
    }
}
