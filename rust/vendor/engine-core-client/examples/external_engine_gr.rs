// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

//! Exercise a two-prompt batch, cancellation and resubmission against a GR core.
use std::fs;
use std::path::PathBuf;
use std::time::Duration;

use anyhow::{Result, ensure};
use clap::Parser;
use vllm_engine_core_client::gr::{GrBeamParams, GrPrompt};
use vllm_engine_core_client::{EngineCoreClient, EngineCoreClientConfig, Error, TransportMode};

#[derive(Parser)]
struct Args {
    #[arg(long)]
    handshake_address: String,
    #[arg(long)]
    output_dir: PathBuf,
    /// One file of little-endian int64 token IDs per prompt.
    #[arg(required=true,num_args=2..=8)]
    inputs: Vec<PathBuf>,
}

#[tokio::main]
async fn main() -> Result<()> {
    let args = Args::parse();
    let prompts = args
        .inputs
        .iter()
        .enumerate()
        .map(|(i, path)| -> Result<_> {
            let bytes = fs::read(path)?;
            ensure!(bytes.len() % 8 == 0, "partial int64 input");
            let token_ids = bytes
                .chunks_exact(8)
                .map(|x| i64::from_le_bytes(x.try_into().unwrap()))
                .collect();
            Ok(GrPrompt {
                request_id: format!("item-{i}"),
                token_ids,
                trie_id: 0,
            })
        })
        .collect::<Result<Vec<_>>>()?;
    let params = GrBeamParams {
        beam_width: 1024,
        max_tokens: 3,
        result_width: 1000,
        length_penalty: 0.,
        dynamic_beam_widths: Some(vec![256, 512, 1024]),
        candidate_width: Some(256),
        per_parent_beam_widths: Some(vec![256, 128, 64]),
    };
    let mut config = EngineCoreClientConfig::new_single(args.handshake_address);
    if let TransportMode::HandshakeOwner { ready_timeout, .. } = &mut config.transport_mode {
        *ready_timeout = Duration::from_secs(240);
    }
    let client = EngineCoreClient::connect(config).await?;
    println!(
        "Connected to vLLM {}, max_model_len={}",
        client.vllm_version(),
        client.max_model_len()
    );
    let test = async {
        let first = client.submit_gr_batch(prompts[..2].to_vec(), params.clone()).await?;
        println!("Submitted pair {}", first.batch_id());
        let pair = first.wait().await?;
        ensure!(pair.len() == 2);
        let cancel = client.submit_gr_batch(prompts[..2].to_vec(), params.clone()).await?;
        let id = cancel.batch_id().to_owned();
        client.abort(std::slice::from_ref(&id)).await?;
        ensure!(matches!(cancel.wait().await,Err(Error::GrAborted{batch_id}) if batch_id==id));
        println!("Aborted {id}");
        let retry = client.submit_gr_batch(prompts[..2].to_vec(), params.clone()).await?;
        ensure!(retry.batch_id() != id && retry.wait().await? == pair);
        println!("Recovered with identical pair");
        let results = client.submit_gr_batch(prompts, params).await?.wait().await?;
        fs::create_dir_all(&args.output_dir)?;
        for (i, out) in results.into_iter().enumerate() {
            ensure!(out.request_id == format!("item-{i}") && out.count == 1000 && out.steps == 3);
            fs::write(
                args.output_dir.join(format!("rust.{i}.token_ids")),
                out.token_ids,
            )?;
            fs::write(
                args.output_dir.join(format!("rust.{i}.cumulative_logprobs")),
                out.cumulative_logprobs,
            )?;
            println!("{}: {} x {}", out.request_id, out.count, out.steps);
        }
        Ok::<_, anyhow::Error>(())
    };
    let result = tokio::time::timeout(Duration::from_secs(180), test).await;
    client.shutdown().await?;
    result?
}
