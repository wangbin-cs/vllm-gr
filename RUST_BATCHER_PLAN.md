# Standalone GR frontend delivery plan

The [Rust workspace](rust/README.md) provides an independent gRPC binary.
Keep the existing Python entrypoint and GR proto compatible. One external
Engine Core is the default. Enable shared batching for one to many replicas.
Enable the result cache independently in either mode.

| Work | Initial scope | Follow-up |
| --- | --- | --- |
| Base code | Local client fork, CLI, direct and batched inference, packed I/O, CPU smoke test | Real multi-GPU deployment and sustained load validation |
| Frontend | Tokenized Generate, binary GenerateBatch, HealthCheck, explicit unsupported RPCs | Python parameter and error parity, CI coverage and management integration |
| Batcher | Admission, trigger, ready queue, LIFO dispatch, expiry and replica isolation | More trigger policies, benchmarks and operational metrics |
| Result cache | Per-process LRU, whole-batch matching and explicit version rotation | Automate replica version confirmation and rollout notifications |

Keep the internal SID adaptation and deployment-specific metrics exporter in
the downstream integration phase. See the [run instructions](rust/README.md#run)
for the independent component switches.
