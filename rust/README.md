# Rust frontend workspace

This opt-in workspace builds the upstream `vllm-rs` CLI. The [development
plan](../RUST_BATCHER_PLAN.md) tracks the GR path. The Python installation
does not invoke Cargo.

## Build and check

Run from this directory with rustup, a C/C++ toolchain, pkg-config and OpenSSL
development headers. Rustup reads the pinned toolchain from
[rust-toolchain.toml](rust-toolchain.toml). The first build fetches Git and
crates.io dependencies. The client compatibility test also needs `uv` on PATH.

```bash
cargo build --locked -p vllm-cmd
cargo run --locked -p vllm-cmd -- --help
target/debug/vllm-rs serve --help
cargo test --locked --workspace --lib --bins
cargo test --locked -p gr-batcher
```

The CLI help checks require no running Engine Core. To lower disk and linker
memory usage, set `CARGO_PROFILE_DEV_DEBUG=0` for both builds and tests.

## Dependency boundary

The [workspace manifest](Cargo.toml) pins unmodified vLLM crates to
[v0.34.0](https://github.com/vllm-project/vllm/tree/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/rust).
The local cmd package is the binary entry point. Root Cargo patches replace
server and engine-core-client for both direct and transitive Git dependencies.
In particular, the upstream llm crate must use the same client as the local
server. An unused patch warning or duplicate client means the graph is wrong.

```bash
cargo metadata --locked --format-version 1 > /dev/null
cargo tree --locked -p vllm-cmd --prefix none | grep '^vllm-' | sort -u
cargo tree --locked --workspace -i vllm-engine-core-client
```

Check that only cmd, server and engine-core-client resolve under `patches/`.
All other upstream vLLM packages must show the same Git revision. Repeated
tree lines marked with an asterisk refer to the same package.

## Refresh the upstream baseline

1. Check out the intended vLLM revision separately. Check it against the
   [Python runtime pin](../vllm_gr/platforms/compat.py).
2. Diff upstream `rust/src/{cmd,server,engine-core-client}` between the old
   and new revisions. Apply those changes to the matching `patches/`
   directories, preserving local changes. Keep the [license](patches/LICENSE)
   and the original source headers. Track the Python compatibility fixture in
   [the attribution policy](../tools/pre_commit/spdx_policy.json).
3. Compare upstream workspace dependencies, profiles, lint settings and the
   root Rust toolchain. Update all vLLM Git revisions together. Keep the local
   workspace members and both patches. Resolve from the new upstream lockfile,
   review the resulting lockfile diff and commit it.
4. Repeat the build, dependency and test checks above. Keep the upstream
   refresh separate from GR behavior changes.

## Shared request batching

[gr-batcher](src/gr-batcher/src/lib.rs) is independent of the transport and
engine client. Clone the admission handle across RPC handlers. Start one
`BatchReceiver::run` task with all replica adapters. This task drives the
request queue, the ready queue and both timers even when all clients are busy.
Use `next_batch` only when driving the request queue separately.

- `generate` accepts one tokenized request and returns a ticket. The caller
  supplies a normalized compatibility key covering the model, Beam settings
  and output options. Set the prompt limit after reserving decode space.
- The [default trigger](src/gr-batcher/src/trigger.rs) groups compatible
  requests in arrival order. It flushes at four prompts or 10 ms from the
  oldest arrival. Optional token and cost thresholds also trigger a flush.
  Cost requires a positive estimate per request in consistent units.
- Only configured sizes are emitted. With sizes 1, 2 and 4, three requests
  at the deadline produce a pair, and the third keeps its own deadline.
  If no size fits at the deadline, the oldest request gets `NoLegalBatch`.
- `abort` or dropping a ticket cancels one caller. A fixed batch keeps its
  member positions and capacity until completion. Watch `Completion::cancelled`
  to detect when all members have left. Finish with one result per internal
  request ID or one batch error. Dropping the handle fails remaining callers.

### Dispatch and recovery

The [scheduler](src/gr-batcher/src/scheduler.rs) takes a complete batch and
one idle client. `Lifo` selects the most recently queued batch. Each client
owns at most one running batch. [BatchExpiry](src/gr-batcher/src/ready.rs)
starts at ready queue entry. The driver removes expired batches on a timer
and before dispatch. Queue capacity counts individual requests across both
queues and running batches.

```rust
let (batcher, receiver) = GrBatcher::new(limits, ThresholdTrigger::default())?;
let driver = tokio::spawn(receiver.run(engines, Lifo, BatchExpiry(ready_ttl), execution_timeout));
// Share batcher with request handlers. Stop admission before draining.
batcher.close();
driver.await??;
```

An adapter must map each batch UUID to the corresponding engine request ID.
Return `EngineTimeout` if an execution error leaves the engine state unknown.
After timeout or cancellation of every caller, the driver waits up to one
more execution timeout for a definitive terminal reply or confirmed abort.
A local stream closure alone cannot confirm that the engine is idle.
Unconfirmed replicas stay out of rotation for the rest of the run. The driver
never retries a batch. If no replica remains, it closes admission and fails
pending requests with `NoEngines`.

## GR Beam client smoke test

`EngineCoreClient::submit_gr_batch` sends one fixed-length Beam batch to one
independent GR core. The caller supplies token IDs validated against the model
vocabulary and resolved beam widths. Use `handle.wait().await` for ordered
binary results or `client.abort(&[handle.batch_id().to_owned()]).await` to
cancel the whole batch. A new submission gets a fresh internal ID.

The [example](patches/engine-core-client/examples/external_engine_gr.rs)
expects a CUDA GR model with a 4100-token context, two or four little-endian
int64 prompt files (up to 4097 tokens each), and the following smoke config.

```yaml
attention-config:
  backend: CUSTOM
gr:
  constraint_mode: none
  beam_width: [256, 512, 1024]
  candidate_width: [256, 128, 64]
  max_decode_steps: 3
  result_width: 1000
  worker_decision: true
  beam_batch_sizes: [2, 4]
  beam_graph_enabled: true
  prefill_graph_enabled: false
  prefix_policy: "off"
```

Build the example first. Launch the headless core and run the Rust executable
in another terminal using the same handshake port.

```bash
cargo build --locked -p vllm-engine-core-client --example external_engine_gr
python -m vllm_gr.entrypoints.cli.main serve "$MODEL" --gr --config "$CONFIG" \
  --headless --data-parallel-address 127.0.0.1 --data-parallel-rpc-port 27945 \
  --max-model-len 4100 --max-num-seqs 4 --max-num-batched-tokens 16388 \
  --max-logprobs 1024 --async-scheduling --no-enable-chunked-prefill \
  --no-enable-prefix-caching
```

```bash
target/debug/examples/external_engine_gr --handshake-address tcp://127.0.0.1:27945 \
  --output-dir results prompt0.i64 prompt1.i64
```

The example checks cancellation and resubmission of the first pair, then
writes one int32 token file and one float32 score file per input. Stop the
headless core separately after the client exits.
