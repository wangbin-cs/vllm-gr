# Standalone Rust GR frontend

`vllm-gr-rs serve` accepts the existing [GR gRPC protocol](../vllm_gr/entrypoints/grpc/proto/vllm_engine.proto).
The Python package and CLI remain independent of Cargo.

```text
gRPC -> validation -> optional result cache -> direct -> Client -> Engine Core
                               |                  or
                               +-> shared GrBatcher -> one of N Clients -> Engine Core
```

## Build and test

Run from this directory with rustup, a C/C++ compiler, pkg-config, OpenSSL
development headers and protoc. The client compatibility tests use uv.
The CPU smoke test uses the vLLM-GR gRPC Python environment with grpcio,
pyzmq and msgspec. It launches the release binary and checks all four
combinations of batching and caching with independent ZMQ peers.

```bash
cargo build --release --locked
cargo fmt --all --check
cargo clippy --locked --workspace --all-targets -- -D warnings
cargo test --locked --workspace -- --test-threads=1
PYTHONPATH="..:$PYTHONPATH" python tests/grpc_smoke.py
```

### Python and Rust gRPC parity

Run the [CPU parity suite](../tests/entrypoints/grpc/test_rust_grpc_parity_cpu.py)
from the repository root in the matching vLLM 0.34.0 environment with the
`dev` and `grpc` extras. Build the binary from the same checkout first.

```bash
(cd rust && cargo build --locked --release -p gr-server)
export VLLM_GR_RUST_FRONTEND_BIN="$PWD/rust/target/release/vllm-gr-rs"
python -m pytest -q --strict-test-levels -rsx -m 'l3 and cpu_test' \
    tests/entrypoints/grpc/test_rust_grpc_parity_cpu.py
```

Without the override, pytest looks for the default release binary and skips
these cases if it is absent. An explicitly supplied path must be executable.
The suite starts both gRPC servers on loopback in direct mode with caching
disabled. Each accepted call must produce exactly one submission per server.
The Python fixture records the submitted request. A ZMQ peer decodes Rust
submissions with the production Python GR decoder and returns vLLM-encoded
terminal outputs. Both adapters use the same deterministic results and
simulate a two-trie table. No weights, table files or accelerators are needed.

The suite compares effective Beam options, caller IDs, trie IDs, token arrays,
native sampling fields and complete protobuf replies. Internal session IDs and
arrival times vary by process. Keep batching and cache routing checks in the
separate smoke test above.

#### Known differences from Python

| Category | Input or terminal result | Python contract | Current Rust behavior |
| --- | --- | --- | --- |
| Result decoding | Ordinary sequences in a valid GR result | `Generate` streams complete candidates. Binary `GenerateBatch` can return `beams` per member. | `INTERNAL` while decoding a non-columnar member |
| Engine status | `admission_rejected` | `INVALID_ARGUMENT` | `INTERNAL` |
| Engine status | `prefill_budget_exceeded` | `INVALID_ARGUMENT` | `INTERNAL` |
| Engine status | `engine_paused` with a retryable native error | `UNAVAILABLE` | `INTERNAL` |
| Generate validation | `Generate` without `beam_search` | `UNIMPLEMENTED` | `INVALID_ARGUMENT` |

The result fixtures exercise both methods at configured `result_width=8`.
At width 64 they supply actual counts of 63 and 64 and mixed batches of
64 + 1 and 64 + 63. The 64-only case must pass. The fixtures supply both
[legal wire representations](../docs/serving/grpc.md#binary-beam-results)
directly, without running a worker. A client that **disables** binary output
tests a separate, documented Rust capability limit and expects `UNIMPLEMENTED`.

A missing `beam_search` on one batch member must yield `INVALID_ARGUMENT`
on both servers with zero submissions. After an injected terminal failure,
both servers must accept the same batch and caller IDs on the same channels
and produce a second submission and a complete matching response. The suite
checks recovery before reporting an expected status difference. It injects
the Prefill rejection at the terminal boundary without exercising scheduling.

Run with `-m xfail --runxfail` in place of the marker filter above to expose
the differences. Each strict mark accepts only its own exception type.
Timeouts, partial streams, failed recovery and unexpected passes fail the
suite. Remove the affected mark and its exception guard when a fix lands.

## Run

Start a headless DP=1 Engine Core per replica. Use a separate GPU and
handshake port for each instance. For the [example](examples/gr.yaml),
set MODEL to a local model directory containing config.json with vocab_size.
Run this command from a vLLM-GR environment.

```bash
export CONFIG="$PWD/examples/gr.yaml"
python -m vllm_gr.entrypoints.cli.main serve "$MODEL" --gr --config "$CONFIG" \
  --headless --data-parallel-address 127.0.0.1 --data-parallel-rpc-port 28170 \
  --data-parallel-size 1 --max-model-len 4100 --max-num-seqs 4 \
  --max-num-batched-tokens 16388 --max-logprobs 1024 --async-scheduling \
  --no-enable-chunked-prefill --no-enable-prefix-caching
```

In another terminal, use the same MODEL and choose one frontend invocation.
The Rust process owns the handshake sockets. It waits for every replica
before accepting requests. Manage the Python processes separately.

```bash
# Direct mode. One RPC maps to one engine submission.
target/release/vllm-gr-rs serve "$MODEL" --config examples/gr.yaml \
  --grpc-port 50051 --engine-addresses tcp://127.0.0.1:28170

# One shared batcher. Start the second core on 28171 as well.
target/release/vllm-gr-rs serve "$MODEL" --config examples/gr.yaml \
  --grpc-port 50051 --engine-addresses tcp://127.0.0.1:28170,tcp://127.0.0.1:28171 \
  --enable-batcher --batcher-config examples/batcher.yaml
```

Use an explicit GR profile with lists for beam_width, candidate_width and
beam_batch_sizes. Include size 1 for single-item RPCs. The frontend reads
those values, max_decode_steps and result_width directly from the gr section.
Resolve any Python configuration imports or overrides before sharing the file.
All replicas must have identical models, vocabularies, tries and Beam settings.
HealthCheck combines all connected client health signals. The listener defaults
to 127.0.0.1. Use a trusted network for any other bind address as gRPC is plaintext.

## Optional result cache

Append `--enable-result-cache --result-cache-config examples/result-cache.yaml`
to either invocation. Replace the example version labels with deployment
identifiers. Use "none" for a model without a trie. Both components default
to disabled. The [cache](src/gr-result-cache/src/lib.rs) stores successful
responses in a bounded process-local LRU. Capacity counts RPCs. A multi-item
RPC matches as one ordered unit. A match requires identical token values,
trie IDs and penalty bits within the same model, trie and fixed Beam profile.
The frontend rebuilds external IDs for every response. Cache-disabled requests
avoid key construction and result cloning.

A singleton may have run in a dynamic batch. Its cache hit replays that
exact result. GPU execution with another batch size can change scores and
beam ordering. Use the same execution shape for byte-for-byte comparisons,
and leave caching off if every request needs fresh inference.

The deployment controller owns replica version verification. The current
Engine Core protocol does not report model or trie versions. For rolling updates:

1. Before changing replicas, temporarily remove the cache config file and
   send `kill -HUP "$FRONTEND_PID"`. Wait for `GR result cache disabled`.
   Requests bypass the cache while the versions are mixed.
2. Confirm every backend has loaded the target model and trie. Atomically
   publish the new config and send SIGHUP again.
3. Wait for `GR result cache rotated` with both expected labels before
   marking the rollout complete. Enable info logging for this acknowledgement.

Rotation waits for active requests to hand off their responses, including
terminal streams, and replaces the entire LRU. This prevents old writes from
surviving rotation even on rollback. An unreadable or invalid reload disables
the cache. Without notification the frontend cannot detect an update.
Restart the frontend for changes to Beam settings or vocabulary.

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

## gRPC contract

Use `vllm.grpc.engine.VllmEngine/GenerateBatch` with
`binary_beam_output=true`. The request wraps the existing tokenized
`GenerateRequest`. For example, with the Python gRPC stub and a prepared
`GenerateRequest` named `req`:

```python
from vllm_gr.entrypoints.grpc.generated import vllm_engine_pb2 as pb

reply = stub.GenerateBatch(pb.BatchGenerateRequest(
    batch_id="batch-1", requests=[req], binary_beam_output=True,
))
beams = reply.items[0].binary_beams
assert (beams.count, beams.steps) == (1000, 3)
assert len(beams.output_ids_i32_le) == 1000 * 3 * 4
assert len(beams.cumulative_logprobs_f32_le) == 1000 * 4
```

For this profile, set temperature 0, ignore_eos true, max_tokens 3,
beam_width 1024 and result_width 1000. Use distinct request IDs and the
same length penalty. With batching enabled and RUST_LOG=debug, send four concurrent single-item RPCs. Expect one
`GR batch submitted` log with `samples=4` and one binary response per RPC.
Repeat with two concurrent calls and one call to exercise timed flushes.

A multi-item RPC must match an allowed batch size and have compatible
Beam parameters. It stays together as one engine submission. Results follow
input order and preserve external IDs. Compare the two little-endian columns
against Python `GenerateBatch` with the same inputs and batch size.

`Generate` retains its terminal stream for existing clients. `HealthCheck`
is available. Nonbinary `GenerateBatch`, explicit `Abort` and other RPCs
return `UNIMPLEMENTED`. Dropping an RPC releases its logical tickets.
Already dispatched work can finish on the GPU.

## Maintenance

- [gr-server](src/gr-server/src) owns the CLI, gRPC conversion, routing,
  replica lifecycle and cache notifications.
- [gr-batcher](src/gr-batcher) depends on a GrEngine adapter and owns policy
  configuration. [batcher.yaml](examples/batcher.yaml) shows the defaults.
- [gr-result-cache](src/gr-result-cache) owns generation leases and eviction.
- [engine-core-client](vendor/engine-core-client) is a local source fork of
  [vLLM v0.34.0](https://github.com/vllm-project/vllm/tree/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/rust).
  Its registry module includes the client metrics from that revision.
  Preserve the [license](vendor/LICENSE) and GR wire extensions when
  bringing over upstream changes. Run the Python compatibility tests and
  [external engine example](vendor/engine-core-client/examples/external_engine_gr.rs)
  when upgrading the transport.

The workspace imports no upstream vLLM Rust packages and has no Cargo patch
table. Cargo.lock also pins the separate ZeroMQ dependency.
