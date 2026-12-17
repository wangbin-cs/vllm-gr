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
