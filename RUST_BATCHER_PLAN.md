# Phase 1 | Rust batcher for vLLM-GR

Planning baseline: vLLM-GR main at `2270043`, [vLLM 0.34.0](vllm_gr/platforms/compat.py).
The milestone is one opt-in Rust frontend serving eight independent Engine Cores.
Keep the current Python serving path available. Phase 2 covers the internal rebase
and SID integration. No internal schemas, deployment dependencies or model data
belong in Phase 1.

## Architecture

```text
GR gRPC -> GrBatcher -> RequestQueue -> Trigger -> ReadyQueue
               ^                                      |
               |                                BatchScheduler
               |                                      |
               +---- split results by ID <---- one idle Client (0..7)
                                                      |
                                               Engine Core (DP=1)
```

All replicas share both queues. Never select a replica before batching.
The frontend batch scheduler (`BatchScheduler`) selects one idle client per
batch. The Engine Core scheduler still controls model execution on that replica.
No per-client backlog or dedicated sender is needed. The ordinary LLM path stays unchanged.

## Workspace and ownership

Base the three local packages on the same immutable [vLLM v0.34.0 revision](https://github.com/vllm-project/vllm/tree/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/rust).
Keep the upstream names, licenses and original source import separate from functional changes.

```text
rust/
  Cargo.toml                    Workspace, shared dependencies and Git source patches
  Cargo.lock                    Reproducible dependency graph
  patches/cmd/                  Local vllm-cmd builds vllm-rs
  patches/server/               GR service setup, request conversion and routing
  patches/engine-core-client/   Batch submission, output decoding and abort
  src/gr-batcher/               Queues, policies and request lifecycle
```

Build cmd directly as a workspace member. Use path dependencies for local
packages and root Cargo [patch] entries for transitive references from the
same upstream Git source. Pin unmodified crates, including chat, text and llm,
to the same revision. Keep Python installation independent of the Rust build.

The batcher owns the GrEngine trait and depends on no concrete client.
The server supplies a small adapter around EngineCoreClient. This keeps the
dependency graph acyclic and lets policy tests run without network or devices.
Upstream generic hooks can replace local patches individually when available.

## Delivery order

| Change | Scope | Acceptance |
| --- | --- | --- |
| P0 | Workspace and upstream import | Build the original vllm-rs, run --help, and verify the resolved dependencies come from the intended sources. |
| P1 | Client: one real batch | A Rust caller sends two prompts together to one GR Engine Core and receives one ordered batch result. Verify abort and the next request. |
| P2 | Batcher: RequestQueue and Trigger | Select compatible requests by size, tokens, cost or timeout. Verify results and ID mapping with a fake client. |
| P3 | Batcher: ReadyQueue, BatchScheduler and CleanupPolicy | Verify batch LIFO, expiry, cancellation and eight-way dispatch under contention. |
| P4 | Server and cmd | Explicitly enable the GR path. Serve the existing GR gRPC protocol with one shared batcher. Check the default LLM path separately. |
| P5 | End-to-end release checks | Verify real one- and eight-replica runs, correctness, overload and recovery. Ship launch instructions, metrics and Rust CI. |
| P6 | Optional result cache | Require version-aware reads, writes and invalidation. Keep disabled if the version contract is unavailable. |

See the [workspace instructions](rust/README.md) for P0. P1 and P2-P3 can proceed independently after P0. P4 needs
both. P5 closes the core serving milestone. P6 is a separate review.

### P0: prove the partial source import

- Prepare a compatible Rust toolchain. Record the upstream commit, import
  paths and reproducible refresh procedure. Resolve inherited workspace
  dependencies, lints, build scripts, generated files and relative paths.
- From rust/, run `cargo metadata --locked`, `cargo tree -p vllm-cmd`,
  `cargo build --locked -p vllm-cmd` and `cargo run --locked -p vllm-cmd -- --help`.
  Check for unused patches and duplicate server/client identities across the
  full graph. Verify unmodified crates resolve from the pinned upstream source.
- If an upstream build script needs files outside a crate, document the
  smallest extra inputs before enlarging the import. Keep this change free
  of new GR runtime behavior.

### P1: prove direct communication before integrating the server

- Start one GR-enabled core with the existing plugin and model configuration.
  Check handshake, model limits, tokenizer-dependent preprocessing and shutdown.
  Verify how a Rust process can own the connection without a Python frontend.
- Send two compatible prompts in **one** [BeamBatchRequest](vllm_gr/v1/beam/batch_contracts.py)
  using protocol v2, request type [0x0a](vllm_gr/v1/engine/wire.py).
  Check int64 input frames, internal IDs, terminal
  [gr_batch_result](vllm_gr/v1/engine/beam_session_client.py), ordering and abort.
  Repeated single-request submissions do not meet this condition.
- Extend the local client inside its crate. Reuse handshake, ZMQ and
  registration machinery. Check both the outbound request type and inbound
  binary decoder. On failed submission, release registrations. A late reply
  must never satisfy a different batch. No Python gRPC hop in this path.

### P2-P3: batcher contracts

- `GrBatcher.generate` and `abort` operate on logical requests.
  `GrEngine.execute_batch` and `abort_batch` operate on fixed batches.
  Map caller IDs to internal request, batch and item IDs. Complete each caller once.
- `RequestQueue` holds pending requests. `Trigger` returns selected IDs and
  abort reasons. Default to four samples or 10 ms for the oldest compatible
  request, subject to engine limits. Support optional token and cost thresholds.
  Define the cost source before enabling it. Separate trigger thresholds from
  hard capacity limits. Reject invalid or oversized inputs before admission.
- `ReadyQueue` holds complete batches even while every client is busy.
  `BatchScheduler` selects the newest valid batch and an idle client.
  LIFO applies to **batches**. `CleanupPolicy` initially supports batch expiry
  measured from entry into ReadyQueue. Run cleanup on a timer and before dispatch.
  Bound total outstanding queue capacity across both queues, including partial batches.
- `GrBatcher` applies abort decisions and reports errors centrally. Cancelling
  one caller must not cancel unrelated callers merged into the same batch.
  Discard its late result. Abort the backend only when all callers have left.
  On ambiguous timeout, quarantine the client until idle is confirmed. Avoid
  duplicate execution. Stop admission before draining at shutdown.
- Deterministic scenario: hold 32 compatible single requests in eight batches
  of four. Queue two more full batches, then free only client 5. It must receive
  the newer batch. Expire the other while all clients are busy. Check IDs,
  completion counts and zero leaked reservations.

### P4-P5: serving contracts

- Use `vllm-rs serve MODEL --enable-gr-batcher --grpc-port PORT` with
  `--gr-handshake-addresses` for external replicas. See the
  [launch example](rust/README.md#gr-grpc-smoke-test). Branch before managed
  engine startup and ordinary Chat/Text/Llm initialization. In GR mode,
  create a single shared batcher plus one client per configured endpoint. Bind every
  GR handler to the same batcher. Reject invalid limits or duplicate endpoints.
- Use the existing [gRPC schema](vllm_gr/entrypoints/grpc/proto/vllm_engine.proto).
  Compare against [Python serving](vllm_gr/entrypoints/grpc/serving.py) and
  its [gRPC fixtures](tests/entrypoints/grpc/test_grpc_entry.py). Match
  tokenized inputs, normalized beam and output options, errors and binary output.
  Preserve Generate's terminal stream. Keep an explicit GenerateBatch atomic,
  including its member cancellation semantics. Support HealthCheck. Return UNIMPLEMENTED for explicit Abort.
- Proposed configuration: enable switch, replica endpoints, sample/token/cost
  triggers, maximum batch wait, ready batch expiry, queue capacity and RPC timeout.
  Use one client per [independent replica](vllm_gr/config/execution.py).
  Report queue depths, both wait times, batch sizes, per-client utilization,
  expirations, rejections and latency.
- Compare fixed batches with the Python path on the same model and inputs.
  Check ordered results and scores, then measure throughput, p50/p95/p99 and
  rejected requests under matched offered load. Include low traffic, saturation,
  a failed replica and restart. Report single-device results separately from
  eight-device results. Add Rust format, lint and test checks to opt-in CI.

### P6: optional result cache

Keep this as a separate, disabled-by-default change after the serving path.
Require a trustworthy model version and update-completion signal first.
Use an LRU shared by all clients, compare full inference input bytes and
options, and store only successful results. On rollout completion invalidate
old entries and reject stale writes. Without a reliable version source, bypass
the cache. The existing batch response carries no model version.
