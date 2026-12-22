// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

use crate::cli::Serve;
use anyhow::{Context, Result, ensure};
use gr_batcher::BatcherConfig;
use gr_result_cache::CacheConfig;
use serde::{Deserialize, de::DeserializeOwned};
use std::{
    net::SocketAddr,
    path::{Path, PathBuf},
};
use vllm_engine_core_client::gr::GrBeamParams;

pub struct Config {
    pub listen: SocketAddr,
    pub handshake_addresses: Vec<String>,
    pub ready_secs: u64,
    pub vocab_size: u32,
    pub params: GrBeamParams,
    pub batch_sizes: Vec<usize>,
    pub batcher: Option<BatcherConfig>,
    pub cache: Option<(PathBuf, CacheConfig)>,
}

#[derive(Deserialize)]
struct Model {
    vocab_size: u32,
}

#[derive(Deserialize)]
struct FileConfig {
    gr: Profile,
}

#[derive(Deserialize)]
struct Profile {
    beam_width: Vec<u32>,
    candidate_width: Vec<u32>,
    max_decode_steps: Option<usize>,
    result_width: Option<u32>,
    beam_batch_sizes: Vec<usize>,
}

impl Profile {
    fn params(self) -> Result<GrBeamParams> {
        let steps = self.beam_width.len();
        ensure!(
            (1..=3).contains(&steps) && steps <= self.max_decode_steps.unwrap_or(3),
            "invalid beam schedule length"
        );
        let params = GrBeamParams {
            beam_width: *self.beam_width.iter().max().unwrap(),
            max_tokens: steps as u32,
            result_width: self.result_width.unwrap_or(self.beam_width[steps - 1]),
            length_penalty: 1.,
            dynamic_beam_widths: Some(self.beam_width),
            candidate_width: self.candidate_width.first().copied(),
            per_parent_beam_widths: Some(self.candidate_width),
        };
        params.validate()?;
        Ok(params)
    }
}

fn yaml<T: DeserializeOwned>(path: &Path) -> Result<T> {
    serde_yaml_ng::from_reader(
        std::fs::File::open(path).with_context(|| path.display().to_string())?,
    )
    .with_context(|| path.display().to_string())
}

pub fn cache_config(path: &Path) -> Result<CacheConfig> {
    let config: CacheConfig = yaml(path)?;
    ensure!(
        config.valid(),
        "model_version and trie_version must be nonempty"
    );
    Ok(config)
}

impl Serve {
    pub fn load(self) -> Result<Config> {
        validate_addresses(&self.engine_addresses)?;
        ensure!(
            self.enable_batcher || self.engine_addresses.len() == 1,
            "multiple engines require --enable-batcher"
        );
        ensure!(self.engine_ready_timeout_secs > 0, "invalid engine timeout");
        let path = self.model.join("config.json");
        let model: Model = serde_json::from_reader(
            std::fs::File::open(&path).with_context(|| path.display().to_string())?,
        )?;
        let FileConfig { gr } = yaml(&self.config)?;
        let batch_sizes = gr.beam_batch_sizes.clone();
        ensure!(model.vocab_size > 0, "vocab_size must be positive");
        ensure!(
            batch_sizes.first() == Some(&1)
                && batch_sizes.windows(2).all(|pair| pair[0] < pair[1])
                && batch_sizes.last().is_some_and(|&n| n <= 8),
            "beam_batch_sizes must be strictly increasing from 1 and at most 8"
        );
        let batcher = if self.enable_batcher {
            let config: BatcherConfig =
                self.batcher_config.as_deref().map(yaml).transpose()?.unwrap_or_default();
            config.policies()?;
            Some(config)
        } else {
            None
        };
        let cache = self
            .result_cache_config
            .map(|path| {
                let config = cache_config(&path)?;
                Ok::<_, anyhow::Error>((path, config))
            })
            .transpose()?;
        Ok(Config {
            listen: (self.host, self.grpc_port).into(),
            handshake_addresses: self.engine_addresses,
            ready_secs: self.engine_ready_timeout_secs,
            vocab_size: model.vocab_size,
            params: gr.params()?,
            batch_sizes,
            batcher,
            cache,
        })
    }
}
pub(crate) fn validate_addresses(addresses: &[String]) -> Result<()> {
    ensure!(!addresses.is_empty(), "at least one GR replica is required");
    for (i, address) in addresses.iter().enumerate() {
        ensure!(!address.trim().is_empty(), "empty GR handshake address");
        ensure!(
            !addresses[..i].contains(address),
            "duplicate GR handshake address {address}"
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cli::Cli;
    use clap::Parser;

    fn parse(extra: &[&str]) -> Result<Serve> {
        let args = [
            "vllm-gr-rs",
            "serve",
            "model",
            "--config",
            "gr.yaml",
            "--engine-addresses",
            "tcp://127.0.0.1:28170",
        ];
        let Cli::Serve(cmd) = Cli::try_parse_from(args.into_iter().chain(extra.iter().copied()))?;
        Ok(cmd)
    }

    #[test]
    fn independent_switches_and_default_direct() {
        let base = parse(&[]).unwrap();
        assert!(!base.enable_batcher && !base.enable_result_cache);
        assert_eq!(base.grpc_port, 50051);
        assert!(parse(&["--batcher-config", "b.yaml"]).is_err());
        assert!(parse(&["--enable-result-cache"]).is_err());
        assert!(parse(&["--result-cache-config", "c.yaml"]).is_err());
        let c = parse(&["--enable-result-cache", "--result-cache-config", "c.yaml"]).unwrap();
        assert!(c.enable_result_cache && !c.enable_batcher);
        let b = parse(&["--enable-batcher"]).unwrap();
        assert!(b.enable_batcher && !b.enable_result_cache);
    }

    #[test]
    fn direct_rejects_multiple_replicas_before_connecting() {
        let mut args = parse(&[]).unwrap();
        args.engine_addresses.push("tcp://127.0.0.1:28171".into());
        assert!(args.load().err().unwrap().to_string().contains("--enable-batcher"));
    }

    #[test]
    fn reject_mismatched_profile() {
        let profile = |candidates| Profile {
            beam_width: vec![4, 8],
            candidate_width: candidates,
            result_width: None,
            max_decode_steps: Some(3),
            beam_batch_sizes: vec![1, 2, 4],
        };
        assert!(profile(vec![4]).params().is_err());
        assert_eq!(profile(vec![4, 2]).params().unwrap().result_width, 8);
    }

    #[test]
    fn batcher_policy_config() {
        let config: BatcherConfig =
            serde_yaml_ng::from_str(include_str!("../../../examples/batcher.yaml")).unwrap();
        let (t, _, cleanup) = config.policies().unwrap();
        assert_eq!(t.samples, 4);
        assert_eq!(t.max_wait.as_millis(), 10);
        assert_eq!(cleanup.0.as_millis(), 110);
        assert!(serde_yaml_ng::from_str::<BatcherConfig>("batch_scheduler: {type: fifo}").is_err());
        assert!(serde_yaml_ng::from_str::<BatcherConfig>("typo: true").is_err());
        assert!(
            serde_yaml_ng::from_str::<BatcherConfig>("capacity: 0")
                .unwrap()
                .policies()
                .is_err()
        );
    }
}
