// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

mod cli;
mod config;
mod engine;
mod grpc;
mod inference;
mod management;

use clap::Parser;
use tokio_util::sync::CancellationToken;

#[global_allocator]
static ALLOC: mimalloc::MiMalloc = mimalloc::MiMalloc;

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| "info".into()),
        )
        .init();
    let cli::Cli::Serve(args) = cli::Cli::parse();
    let config = args.load()?;
    let shutdown = CancellationToken::new();
    let mut term = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())?;
    let server = engine::serve(config, shutdown.clone());
    tokio::pin!(server);
    tokio::select! {
        result = &mut server => return result,
        _ = tokio::signal::ctrl_c() => {},
        _ = term.recv() => {},
    }
    shutdown.cancel();
    tokio::time::timeout(std::time::Duration::from_secs(100), server).await?
}
