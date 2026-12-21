// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

use anyhow::{Context, Result, ensure};
use clap::Args;
use vllm_server::gr::Config;

use super::ServeArgs;

#[derive(Clone, Debug, Args, PartialEq, Eq)]
pub struct GrArgs {
    /// Serve only GR Beam gRPC against already running, independent replicas.
    #[arg(long, requires_all = ["grpc_port", "gr_handshake_addresses", "gr_vocab_size",
        "gr_beam_widths", "gr_candidate_widths", "gr_result_width"],
        conflicts_with_all = ["headless", "port", "uds", "python_args", "data_parallel_size",
        "data_parallel_size_local", "handshake_host", "handshake_port", "data_parallel_rank",
        "data_parallel_start_rank", "data_parallel_hybrid_lb", "data_parallel_external_lb",
        "api_key", "ssl_keyfile", "ssl_certfile", "ssl_ca_certs", "ssl_cert_reqs", "ssl_ciphers"])]
    pub enable_gr_batcher: bool,
    /// One handshake address per replica. Repeat or separate with commas.
    #[arg(long, value_delimiter = ',', requires = "enable_gr_batcher")]
    gr_handshake_addresses: Vec<String>,
    #[arg(long, requires = "enable_gr_batcher", value_parser = clap::value_parser!(u32).range(1..))]
    gr_vocab_size: Option<u32>,
    /// Retained Beam widths per decode step, matching the engine.
    #[arg(long, value_delimiter = ',', requires = "enable_gr_batcher")]
    gr_beam_widths: Vec<u32>,
    #[arg(long, value_delimiter = ',', requires = "enable_gr_batcher")]
    gr_candidate_widths: Vec<u32>,
    #[arg(long, requires = "enable_gr_batcher")]
    gr_result_width: Option<u32>,
    /// Batch sizes supported by all engines.
    #[arg(
        long,
        value_delimiter = ',',
        default_value = "1,2,4",
        requires = "enable_gr_batcher"
    )]
    gr_batch_sizes: Vec<usize>,
    /// Number of compatible requests that triggers batching.
    #[arg(long, default_value_t = 4, requires = "enable_gr_batcher")]
    gr_batch_size: usize,
    /// Flush pending requests after this many milliseconds.
    #[arg(long, default_value_t = 10, requires = "enable_gr_batcher")]
    gr_flush_ms: u64,
    /// Expire ready batches after this many milliseconds in the ready queue.
    #[arg(long, default_value_t = 110, requires = "enable_gr_batcher")]
    gr_ready_ttl_ms: u64,
    #[arg(long, default_value_t = 100, requires = "enable_gr_batcher")]
    gr_capacity: usize,
}

impl ServeArgs {
    pub fn into_gr_config(self) -> Result<Config> {
        let gr = self.gr;
        ensure!(
            gr.gr_batch_size > 0 && gr.gr_capacity > 0,
            "GR batch size and capacity must be positive"
        );
        Ok(Config {
            listen: (
                self.host
                    .parse::<std::net::IpAddr>()
                    .context("GR requires an IP address for --host")?,
                self.grpc_port.context("missing --grpc-port")?,
            )
                .into(),
            handshake_addresses: gr.gr_handshake_addresses,
            vocab_size: gr.gr_vocab_size.context("missing --gr-vocab-size")?,
            beam_widths: gr.gr_beam_widths,
            candidate_widths: gr.gr_candidate_widths,
            result_width: gr.gr_result_width.context("missing --gr-result-width")?,
            batch_sizes: gr.gr_batch_sizes,
            trigger_size: gr.gr_batch_size,
            flush_ms: gr.gr_flush_ms,
            ready_ttl_ms: gr.gr_ready_ttl_ms,
            capacity: gr.gr_capacity,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::super::{Cli, Command};

    const GR: &[&str] = &[
        "vllm-rs",
        "serve",
        "sid",
        "--enable-gr-batcher",
        "--grpc-port",
        "50051",
        "--gr-handshake-addresses",
        "tcp://127.0.0.1:9001,tcp://127.0.0.1:9002",
        "--gr-vocab-size",
        "24576",
        "--gr-beam-widths",
        "256,512,1024",
        "--gr-candidate-widths",
        "256,128,64",
        "--gr-result-width",
        "1000",
    ];

    #[test]
    fn gr_uses_serve_listener_and_external_replicas() {
        let Command::Serve(args) = Cli::try_parse_from(GR).unwrap().command else {
            panic!()
        };
        assert!(args.gr.enable_gr_batcher);
        assert!(args.managed_engine.python_args.is_empty());
        let cfg = args.into_gr_config().unwrap();
        assert_eq!(cfg.listen.to_string(), "127.0.0.1:50051");
        assert_eq!(
            cfg.handshake_addresses,
            ["tcp://127.0.0.1:9001", "tcp://127.0.0.1:9002"]
        );
        assert_eq!(cfg.beam_widths, [256, 512, 1024]);
        assert_eq!(cfg.candidate_widths, [256, 128, 64]);
        assert_eq!((cfg.vocab_size, cfg.result_width), (24576, 1000));
        assert_eq!(cfg.batch_sizes, [1, 2, 4]);
        assert_eq!(
            (
                cfg.trigger_size,
                cfg.flush_ms,
                cfg.ready_ttl_ms,
                cfg.capacity
            ),
            (4, 10, 110, 100)
        );
    }

    #[test]
    fn gr_overrides_stay_in_rust() {
        let argv = [
            GR,
            &[
                "--host",
                "::1",
                "--gr-handshake-addresses",
                "tcp://127.0.0.1:9003",
                "--gr-batch-sizes",
                "1,2",
                "--gr-batch-size",
                "2",
                "--gr-flush-ms",
                "6",
                "--gr-ready-ttl-ms",
                "80",
                "--gr-capacity",
                "64",
            ],
        ]
        .concat();
        let Command::Serve(args) = Cli::try_parse_from(argv).unwrap().command else {
            panic!()
        };
        assert!(args.managed_engine.python_args.is_empty());
        let cfg = args.into_gr_config().unwrap();
        assert_eq!(cfg.listen.to_string(), "[::1]:50051");
        assert_eq!(cfg.handshake_addresses.len(), 3);
        assert_eq!(cfg.batch_sizes, [1, 2]);
        assert_eq!(
            (
                cfg.trigger_size,
                cfg.flush_ms,
                cfg.ready_ttl_ms,
                cfg.capacity
            ),
            (2, 6, 80, 64)
        );
    }

    #[test]
    fn reject_incomplete_or_conflicting_gr_serve() {
        for idx in (4..GR.len()).step_by(2) {
            assert!(
                Cli::try_parse_from([&GR[..idx], &GR[idx + 2..]].concat()).is_err(),
                "{}",
                GR[idx]
            );
        }
        for extra in [
            "--headless",
            "--port 7000",
            "--uds /tmp/sock",
            "--data-parallel-size 2",
            "--data-parallel-external-lb",
            "--api-key test",
            "--ssl-certfile cert.pem",
            "-- --enforce-eager",
        ] {
            assert!(
                Cli::try_parse_from(GR.iter().copied().chain(extra.split_whitespace())).is_err(),
                "{extra}"
            );
        }
        assert!(Cli::try_parse_from(["vllm-rs", "serve", "sid", "--gr-flush-ms", "2"]).is_err());
        assert!(Cli::try_parse_from(["vllm-rs", "gr-frontend"]).is_err());
    }

    #[test]
    fn grpc_port_alone_preserves_llm_serve() {
        let Command::Serve(args) =
            Cli::try_parse_from(["vllm-rs", "serve", "llm", "--grpc-port", "50051"])
                .unwrap()
                .command
        else {
            panic!()
        };
        assert!(!args.gr.enable_gr_batcher);
        assert_eq!(args.grpc_port, Some(50051));
    }
}
