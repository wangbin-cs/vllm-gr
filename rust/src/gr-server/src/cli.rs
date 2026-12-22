// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

use clap::{Args, Parser};
use std::{net::IpAddr, path::PathBuf};

#[derive(Parser)]
#[command(version)]
pub enum Cli {
    /// Serve GR gRPC requests against external headless Engine Cores.
    Serve(Serve),
}

#[derive(Args)]
pub struct Serve {
    /// Local model directory containing config.json.
    pub model: PathBuf,
    /// Shared vLLM-GR YAML with a gr section.
    #[arg(long)]
    pub config: PathBuf,
    #[arg(long, default_value = "127.0.0.1")]
    pub host: IpAddr,
    #[arg(long, default_value_t = 50051)]
    pub grpc_port: u16,
    /// One handshake endpoint per independent replica.
    #[arg(long, value_delimiter = ',', required = true)]
    pub engine_addresses: Vec<String>,
    #[arg(long, default_value_t = 240)]
    pub engine_ready_timeout_secs: u64,
    #[arg(long)]
    pub enable_batcher: bool,
    #[arg(long, requires = "enable_batcher")]
    pub batcher_config: Option<PathBuf>,
    #[arg(long, requires = "result_cache_config")]
    pub enable_result_cache: bool,
    #[arg(long, requires = "enable_result_cache")]
    pub result_cache_config: Option<PathBuf>,
}
