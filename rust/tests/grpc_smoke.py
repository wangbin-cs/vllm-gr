# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Exercise the release binary with real gRPC and two CPU-only ZMQ peers."""

import asyncio
import json
import socket
import struct
import tempfile
import time
from contextlib import ExitStack, asynccontextmanager
from functools import partial
from pathlib import Path

import grpc
import msgspec
import zmq.asyncio

from vllm_gr.entrypoints.grpc.generated import vllm_engine_pb2 as pb

ROOT = Path(__file__).resolve().parents[1]
BINARY = ROOT / "target/release/vllm-gr-rs"
RPC = "/vllm.grpc.engine.VllmEngine/GenerateBatch"
MAX_MODEL_LEN = 4100


def free_ports(count):
    # Allocate all ports together so a peer cannot reuse the gRPC port.
    with ExitStack() as stack:
        sockets = [stack.enter_context(socket.socket()) for _ in range(count)]
        for sock in sockets:
            sock.bind(("127.0.0.1", 0))
        return [sock.getsockname()[1] for sock in sockets]


async def peer(ctx, address, handle):
    encode, decode = msgspec.msgpack.encode, msgspec.msgpack.decode
    hello = ctx.socket(zmq.DEALER)
    inputs = ctx.socket(zmq.DEALER)
    outputs = ctx.socket(zmq.PUSH)
    for sock in (hello, inputs):
        sock.setsockopt(zmq.IDENTITY, bytes(2))
    hello.connect(address)
    await hello.send(encode({"status": "HELLO", "local": False, "headless": True}))
    init = decode(await hello.recv())["addresses"]
    inputs.connect(init["inputs"][0])
    outputs.connect(init["outputs"][0])
    ready = {
        "max_model_len": MAX_MODEL_LEN,
        "num_gpu_blocks": 1024,
        "block_size": 16,
        "dtype": "bfloat16",
        "vllm_version": "0.34.0",
        "world_size": 1,
        "data_parallel_size": 1,
        "tensor_parallel_size": 1,
        "pipeline_parallel_size": 1,
        "decode_context_parallel_size": 1,
        "data_parallel_rank": 0,
        "max_num_seqs": 4,
        "max_num_batched_tokens": 16388,
        "instance_id": address,
        "supports_lora": False,
        "max_loras": 0,
    }
    await inputs.send(encode(ready))
    await hello.send(encode({"status": "READY", "local": False, "headless": True}))
    await handle(inputs, outputs)


async def smoke_replies(batches, inputs, outputs):
    encode, decode = msgspec.msgpack.encode, msgspec.msgpack.decode
    while True:
        opcode, payload, *frames = await inputs.recv_multipart()
        version, batch_id, items, _, options = decode(payload)
        assert opcode == b"\x0a" and version == 2 and options[0] == 1000
        assert len(frames) == len(items)
        batches.append(len(items))
        results = []
        for index, request, trie in items:
            (tag,) = struct.unpack("<q", frames[index])
            columns = {
                "type": "complete_beams_v1",
                "count": 1000,
                "steps": 3,
                "token_ids": struct.pack("<iii", tag, trie, 0) * 1000,
                "cumulative_logprobs": struct.pack("<f", -float(tag)) * 1000,
                "parent_beam_indices": None,
            }
            results.append([index, request[0], columns])
        # Terminal EngineCoreOutput with the GR v2 binary result extension.
        ext = {"gr_batch_result": [2, batch_id, [results], None]}
        row = [
            batch_id,
            [],
            None,
            None,
            None,
            1,
            None,
            None,
            ext,
            None,
            None,
            None,
            None,
            0,
            None,
            None,
            None,
            None,
            None,
            None,
        ]
        await asyncio.sleep(0.01)
        await outputs.send(
            encode([0, [row], None, time.monotonic(), None, [batch_id], None, None, "default"])
        )


async def generate(call, tag, prefix):
    request = pb.GenerateRequest(
        request_id=f"{prefix}-{tag}",
        trie_id=1,
        tokenized=pb.TokenizedInput(input_ids_i64_le=struct.pack("<q", tag)),
        sampling_params=pb.SamplingParams(max_tokens=3, ignore_eos=True, temperature=0),
        beam_search=pb.BeamSearchOptions(beam_width=1024, result_width=1000),
    )
    msg = pb.BatchGenerateRequest(
        batch_id=request.request_id, requests=[request], binary_beam_output=True
    )
    reply = pb.BatchGenerateResponse.FromString(await call(msg.SerializeToString(), timeout=5))
    assert reply.batch_id == msg.batch_id and len(reply.items) == 1
    item = reply.items[0]
    assert item.request_id == request.request_id
    assert item.binary_beams.output_ids_i32_le == struct.pack("<iii", tag, 1, 0) * 1000
    assert item.binary_beams.cumulative_logprobs_f32_le == struct.pack("<f", -float(tag)) * 1000


@asynccontextmanager
async def frontend(model, config, handlers, *flags, binary=BINARY):
    """Run the real Rust server with one independent ZMQ peer per handler."""
    port, *peer_ports = free_ports(1 + len(handlers))
    endpoints = [f"tcp://127.0.0.1:{p}" for p in peer_ports]
    args = [
        binary,
        "serve",
        model,
        "--config",
        config,
        "--engine-addresses",
        ",".join(endpoints),
        "--grpc-port",
        str(port),
        *flags,
    ]
    proc = await asyncio.create_subprocess_exec(*args)
    ctx = zmq.asyncio.Context()
    peers = [asyncio.create_task(peer(ctx, addr, fn)) for addr, fn in zip(endpoints, handlers)]
    try:
        async with grpc.aio.insecure_channel(
            f"127.0.0.1:{port}", options=(("grpc.enable_http_proxy", 0),)
        ) as channel:
            await asyncio.wait_for(channel.channel_ready(), 10)
            yield channel
    finally:
        for task in peers:
            task.cancel()
        try:
            await asyncio.gather(*peers, return_exceptions=True)
            for task in peers:
                if not task.cancelled():
                    task.result()
        finally:
            try:
                if proc.returncode is None:
                    proc.terminate()
                await asyncio.wait_for(proc.wait(), 10)
            except TimeoutError:
                proc.kill()
                await proc.wait()
                raise
            finally:
                ctx.destroy(linger=0)
    assert proc.returncode == 0


async def check(model, batching, cache):
    flags = []
    if batching:
        flags.extend(["--enable-batcher", "--batcher-config", ROOT / "examples/batcher.yaml"])
    if cache:
        flags.extend(
            ["--enable-result-cache", "--result-cache-config", ROOT / "examples/result-cache.yaml"]
        )
    batches = [[], []] if batching else [[]]
    handlers = [partial(smoke_replies, seen) for seen in batches]
    async with frontend(model, ROOT / "examples/gr.yaml", handlers, *flags) as channel:
        call = channel.unary_unary(RPC)
        for prefix in ("a", "b"):
            await asyncio.gather(*(generate(call, i, prefix) for i in range(8)))
    assert all(batches)
    assert sum(map(sum, batches)) == (8 if cache else 16)
    assert max(map(max, batches)) == (4 if batching else 1)
    print(f"PASS batching={batching} cache={cache} batches={batches}")


async def main():
    with tempfile.TemporaryDirectory() as tmp:
        model = Path(tmp)
        (model / "config.json").write_text(json.dumps({"vocab_size": 24576}))
        for batching in (False, True):
            for cache in (False, True):
                await check(model, batching, cache)


if __name__ == "__main__":
    asyncio.run(main())
