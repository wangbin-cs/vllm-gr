# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
# ruff: noqa: E402 -- Check optional gRPC dependencies before importing the stubs.
"""Compare the two real gRPC frontends at the client and EngineCore boundaries."""

import json
import os
import struct
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from queue import SimpleQueue
from types import SimpleNamespace
from typing import Any, NoReturn

import numpy as np
import pytest
import pytest_asyncio

grpc = pytest.importorskip("grpc", minversion="1.84.0", reason="install vllm-gr[grpc]")
pytest.importorskip("google.protobuf", minversion="7.35.1", reason="install vllm-gr[grpc]")
pytest.importorskip("smg_grpc_servicer", reason="install vllm-gr[grpc]")

from vllm.outputs import RequestError
from vllm.v1.engine import EngineCoreOutput, EngineCoreOutputs, FinishReason
from vllm.v1.serial_utils import MsgpackEncoder

from rust.tests.grpc_smoke import BINARY, MAX_MODEL_LEN, frontend
from tests.entrypoints.grpc.test_grpc_entry import connection, message
from tests.helpers.gr_config import publish_test_limits, stepped_table_mapping
from vllm_gr.entrypoints.grpc.generated import vllm_engine_pb2 as pb
from vllm_gr.entrypoints.grpc.generated import vllm_engine_pb2_grpc as rpc
from vllm_gr.v1.beam import batch_contracts as beam
from vllm_gr.v1.engine.beam_admission import validate_gr_request
from vllm_gr.v1.engine.beam_session_client import _terminal_result
from vllm_gr.v1.engine.codec import build_engine_core_decoders
from vllm_gr.v1.engine.core import send_gr_rejection
from vllm_gr.v1.engine.wire import SUBMIT_GR_SESSION_WIRE_VALUE

pytestmark = [pytest.mark.l3, pytest.mark.cpu_test, pytest.mark.asyncio]

WIDTHS = [64, 32, 64]


class ResultDecodingGap(AssertionError):
    """Rust cannot decode ordinary sequences from a valid GR terminal result."""


class TerminalStatusGap(AssertionError):
    """Rust loses the engine rejection code before mapping the gRPC status."""


class GenerateStatusGap(AssertionError):
    """Generate treats a non-Beam request as a malformed Beam request."""


result_gap = pytest.mark.xfail(
    raises=ResultDecodingGap,
    strict=True,
    reason="Result decoding: Rust only accepts complete_beams_v1",
)
terminal_gap = pytest.mark.xfail(
    raises=TerminalStatusGap,
    strict=True,
    reason="Engine status: Rust maps a confirmed rejection to INTERNAL",
)


def member(index: int, *, binary: bool) -> Any:
    request = message(index, binary=binary)
    request.sampling_params.n = request.beam_search.beam_width = max(WIDTHS)
    request.trie_id = index % 2
    tokens = (np.arange((3, 513, 5, 517)[index], dtype="<i8") + 11 + index) % 128
    if binary:
        request.tokenized.input_ids_i64_le = tokens.tobytes()
    else:
        request.tokenized.input_ids[:] = tokens.tolist()
    return request


def batch(size: int) -> Any:
    return pb.BatchGenerateRequest(
        batch_id="external-batch",
        requests=[member(i, binary=i % 2 == 1) for i in range(size)],
        binary_beam_output=True,
    )


def row(item: beam.BeamBatchItem, *, count: int) -> beam.BeamRequestOutput:
    # Different tokens and scores for every member and rank expose misrouting.
    tag = int(item.request.prompt_token_ids[0])
    ranks = np.arange(count)
    tokens = np.column_stack((np.full(count, tag), ranks // 2, ranks % 2)).astype("<i4")
    scores = (-tag - ranks * 0.25).astype("<f4")
    # Mirror the two legal wire representations of complete dynamic Beam results.
    # The worker uses the actual count of each member, even within a single RPC.
    sequences: beam.BeamSequenceColumns | tuple[beam.BeamOutputSequence, ...]
    if count < 64:
        sequences = tuple(
            beam.BeamOutputSequence(tuple(ids), score, (), "length", None)
            for ids, score in zip(tokens.tolist(), scores.tolist(), strict=True)
        )
    else:
        sequences = beam.BeamSequenceColumns(count, 3, tokens.tobytes(), scores.tobytes(), None)
    return beam.BeamRequestOutput(item.item_index, item.request.request_id, sequences)


@dataclass
class Engine:
    """One terminal-result policy, with an in-process and a ZMQ adapter."""

    config: Any
    make_row: Callable[[beam.BeamBatchItem], beam.BeamRequestOutput]
    received: list[beam.BeamBatchRequest] = field(default_factory=list)
    failure: str | None = None

    def terminal(self, request: beam.BeamBatchRequest) -> EngineCoreOutputs:
        validate_gr_request(request, config=self.config, trie_count=2)
        if self.failure in (beam.ADMISSION_REJECTED_CODE, "engine_paused"):
            # The paused envelope carries both RequestError and the GR extension.
            core = SimpleNamespace(output_queue=SimpleQueue())
            error = None
            if self.failure == "engine_paused":
                error = RequestError(code=self.failure, message="injected failure", retryable=True)
            send_gr_rejection(core, request.items[0].request, "injected failure", error=error)
            _, envelope = core.output_queue.get_nowait()
            return envelope
        result = beam.BeamBatchResult(
            protocol_version=request.protocol_version,
            batch_id=request.batch_id,
            output=None
            if self.failure
            else beam.BeamBatchOutput(tuple(map(self.make_row, request.items))),
            failure=beam.BeamBatchFailure(self.failure, "injected failure", None)
            if self.failure
            else None,
        )
        output = EngineCoreOutput(
            request_id=request.batch_id,
            new_token_ids=[],
            finish_reason=FinishReason.ERROR if result.failure else FinishReason.LENGTH,
            kv_transfer_params={beam.GR_BATCH_RESULT_PARAM: result},
        )
        return EngineCoreOutputs(outputs=[output], finished_requests={request.batch_id})

    async def wait(self, session_id: str, request: beam.BeamBatchRequest) -> beam.BeamBatchResult:
        assert session_id == request.batch_id
        return _terminal_result(request, self.terminal(request).outputs[0])

    async def respond(self, inputs: Any, outputs: Any) -> None:
        decoder = build_engine_core_decoders(None).submit_gr_session
        encoder = MsgpackEncoder()
        while True:
            opcode, *frames = await inputs.recv_multipart()
            assert opcode == SUBMIT_GR_SESSION_WIRE_VALUE
            request = decoder.decode(frames)
            self.received.append(request)
            await outputs.send_multipart(encoder.encode(self.terminal(request)))


@dataclass
class Pair:
    python: Any
    rust: Any
    submitted: list[beam.BeamBatchRequest]
    engine: Engine

    def check_submission(self, *, index: int = 0) -> None:
        assert len(self.submitted) == len(self.engine.received) == index + 1
        # Internal UUIDs and arrival times are allocated independently.
        expected = self.submitted[index]
        actual = self.engine.received[index]
        assert actual.protocol_version == expected.protocol_version
        assert actual.beam_params == expected.beam_params
        assert actual.output_options == expected.output_options
        for left, right in zip(expected.items, actual.items, strict=True):
            assert (left.item_index, left.trie_id) == (right.item_index, right.trie_id)
            a, b = left.request, right.request
            assert a.external_req_id == b.external_req_id
            assert a.client_index == b.client_index
            assert a.current_wave == b.current_wave
            assert a.data_parallel_rank == b.data_parallel_rank
            np.testing.assert_array_equal(
                b.prompt_token_ids, a.prompt_token_ids, strict=True, err_msg=a.external_req_id
            )
            for name in (
                "n",
                "temperature",
                "max_tokens",
                "ignore_eos",
                "detokenize",
                "output_kind",
            ):
                assert getattr(a.sampling_params, name) == getattr(b.sampling_params, name), name

    def check_decode_error(self, error: Any) -> NoReturn:
        self.check_submission()
        if error.code() == grpc.StatusCode.INTERNAL and error.details() == (
            "engine failure: error while decoding value: invalid type: sequence, expected a string"
        ):
            raise ResultDecodingGap(error.details()) from error
        raise error


@pytest.fixture  # type: ignore[misc]
def result_width() -> int:
    """Deployment limit shared by both servers. Individual members can return fewer paths."""
    return WIDTHS[-1]


@pytest_asyncio.fixture  # type: ignore[misc]
async def pair(tmp_path: Path, result_width: int) -> AsyncIterator[Pair]:
    binary = os.environ.get("VLLM_GR_RUST_FRONTEND_BIN")
    if binary is None and not BINARY.is_file():
        pytest.skip("build gr-server --release or set VLLM_GR_RUST_FRONTEND_BIN")
    profile = stepped_table_mapping()
    profile["gr"].update(
        beam_graph_enabled=True,
        beam_width=WIDTHS,
        candidate_width=[64, 32, 2],
        max_decode_steps=3,
        beam_batch_sizes=[1, 2, 4],
        result_width=result_width,
    )
    async with connection() as (python, backend, submitted, _):
        backend.model_config.max_model_len = MAX_MODEL_LEN
        backend.vllm_config = SimpleNamespace(
            additional_config={"vllm_gr": profile}, device_config=SimpleNamespace(device="cuda")
        )
        publish_test_limits(backend.vllm_config, "cuda")
        engine = Engine(backend.vllm_config, partial(row, count=result_width))
        backend.wait_gr_session = engine.wait
        vocab = backend.model_config.get_vocab_size()
        (tmp_path / "config.json").write_text(json.dumps({"vocab_size": vocab}))
        config = tmp_path / "gr.yaml"
        config.write_text(json.dumps(profile))
        async with frontend(
            tmp_path, config, [engine.respond], binary=BINARY if binary is None else binary
        ) as channel:
            yield Pair(python, rpc.VllmEngineStub(channel), submitted, engine)


@pytest.mark.parametrize(  # type: ignore[misc]
    ("binary", "result_width"),
    [(False, 64), (True, 64), pytest.param(True, 8, marks=result_gap, id="width-8")],
)
async def test_generate(pair: Pair, binary: bool, result_width: int) -> None:
    request = member(0, binary=binary)
    expected = [reply async for reply in pair.python.Generate(request, timeout=5)]
    assert [part.complete.index for part in expected] == list(range(result_width))
    assert pair.submitted[0].output_options.num_return_sequences == result_width
    actual = []
    try:
        async for reply in pair.rust.Generate(request, timeout=5):
            actual.append(reply)
    except grpc.aio.AioRpcError as error:
        assert not actual, "Rust emitted a partial stream before failing"
        pair.check_decode_error(error)
    pair.check_submission()
    assert actual == expected


@pytest.mark.parametrize("size", [1, 2, 4])  # type: ignore[misc]
async def test_generate_batch(pair: Pair, size: int) -> None:
    request = batch(size)
    for item in request.requests:
        item.beam_search.length_penalty = 0.75
        item.beam_search.dynamic_beam_widths.extend(WIDTHS)
        item.beam_search.result_width = WIDTHS[-1]
    await check_successful_batch(pair, request)


async def check_successful_batch(pair: Pair, request: Any, *, index: int = 0) -> None:
    expected = await pair.python.GenerateBatch(request, timeout=5)
    actual = await pair.rust.GenerateBatch(request, timeout=5)
    pair.check_submission(index=index)
    assert expected.batch_id == request.batch_id
    assert [item.request_id for item in expected.items] == [r.request_id for r in request.requests]
    for left, right in zip(expected.items, actual.items, strict=True):
        assert right.request_id == left.request_id
        assert (left.binary_beams.count, left.binary_beams.steps) == (WIDTHS[-1], 3)
        # Report the member and column before pytest prints a long protobuf diff.
        for column, dtype in (("output_ids_i32_le", "<i4"), ("cumulative_logprobs_f32_le", "<f4")):
            np.testing.assert_array_equal(
                np.frombuffer(getattr(right.binary_beams, column), dtype=dtype),
                np.frombuffer(getattr(left.binary_beams, column), dtype=dtype),
                err_msg=f"{left.request_id} {column}",
            )
    assert actual == expected


@pytest.mark.parametrize(  # type: ignore[misc]
    "fault",
    [
        "mixed_tokens",
        "unaligned",
        "oov",
        "stream",
        "duplicate_id",
        "mixed_penalty",
        "size",
        "missing_beam_search",
    ],
)
async def test_local_rejection(pair: Pair, fault: str) -> None:
    request = batch(3 if fault == "size" else 2)
    last = request.requests[-1]
    if fault == "mixed_tokens":
        last.tokenized.input_ids.append(1)
    elif fault == "unaligned":
        last.tokenized.input_ids_i64_le = b"\x01"
    elif fault == "oov":
        last.tokenized.input_ids_i64_le = struct.pack("<q", 128)
    elif fault == "stream":
        last.stream = True
    elif fault == "duplicate_id":
        last.request_id = request.requests[0].request_id
    elif fault == "mixed_penalty":
        last.beam_search.length_penalty = 0.5
    elif fault == "missing_beam_search":
        # GenerateBatch treats one malformed member as an invalid whole batch.
        last.ClearField("beam_search")

    for stub in (pair.python, pair.rust):
        with pytest.raises(grpc.aio.AioRpcError) as error:
            await stub.GenerateBatch(request, timeout=5)
        assert error.value.code() == grpc.StatusCode.INVALID_ARGUMENT
    assert not pair.submitted and not pair.engine.received
    # Reuse the same caller IDs. Any stray submission also fails the count check.
    await check_successful_batch(pair, batch(2))


@pytest.mark.parametrize(  # type: ignore[misc]
    ("failure", "status"),
    [
        ("model_failure", grpc.StatusCode.INTERNAL),
        pytest.param(
            beam.ADMISSION_REJECTED_CODE, grpc.StatusCode.INVALID_ARGUMENT, marks=terminal_gap
        ),
        pytest.param(
            beam.PREFILL_BUDGET_EXCEEDED_CODE, grpc.StatusCode.INVALID_ARGUMENT, marks=terminal_gap
        ),
        pytest.param("engine_paused", grpc.StatusCode.UNAVAILABLE, marks=terminal_gap),
    ],
)
async def test_terminal_failure(pair: Pair, failure: str, status: Any) -> None:
    """Exercise status translation after submission, including the native pause error."""
    pair.engine.failure = failure
    request = batch(2)
    codes = []
    for stub in (pair.python, pair.rust):
        with pytest.raises(grpc.aio.AioRpcError) as error:
            await stub.GenerateBatch(request, timeout=5)
        assert "injected failure" in error.value.details()
        codes.append(error.value.code())
    pair.check_submission()
    assert codes[0] == status
    # A known status mismatch must never hide stale caller IDs or a broken next RPC.
    # Keep the connections, request, and both submission histories intact.
    pair.engine.failure = None
    await check_successful_batch(pair, request, index=1)
    if codes[1] == grpc.StatusCode.INTERNAL and status != codes[1]:
        raise TerminalStatusGap(f"{failure}: Python {status}, Rust {codes[1]}")
    assert codes[1] == status


@pytest.mark.xfail(  # type: ignore[misc]
    raises=GenerateStatusGap,
    strict=True,
    reason="Generate validation: Python classifies non-Beam generation as UNIMPLEMENTED",
)
async def test_missing_beam_options(pair: Pair) -> None:
    """Only the standalone Generate method treats missing options as a non-GR call."""
    request = member(0, binary=True)
    request.ClearField("beam_search")
    errors = []
    for stub in (pair.python, pair.rust):
        with pytest.raises(grpc.aio.AioRpcError) as error:
            await stub.Generate(request, timeout=5).read()
        errors.append(error.value)
    assert not pair.submitted and not pair.engine.received
    python, rust = errors
    assert python.code() == grpc.StatusCode.UNIMPLEMENTED
    if rust.code() == grpc.StatusCode.INVALID_ARGUMENT and rust.details() == "beam_search required":
        raise GenerateStatusGap(f"missing beam_search: Python {python.code()}, Rust {rust.code()}")
    assert rust.code() == python.code()


async def test_nonbinary_batch_capability(pair: Pair) -> None:
    """The Rust API explicitly requires binary output even for a singleton."""
    request = batch(1)
    request.binary_beam_output = False
    expected = await pair.python.GenerateBatch(request, timeout=5)
    assert expected.items[0].HasField("beams")
    with pytest.raises(grpc.aio.AioRpcError) as error:
        await pair.rust.GenerateBatch(request, timeout=5)
    assert error.value.code() == grpc.StatusCode.UNIMPLEMENTED
    assert len(pair.submitted) == 1 and not pair.engine.received


@pytest.mark.parametrize(  # type: ignore[misc]
    ("result_width", "counts"),
    [
        pytest.param(8, (8,), marks=result_gap, id="width-8"),
        pytest.param(64, (63,), marks=result_gap, id="count-63"),
        pytest.param(64, (64,), id="count-64"),
        pytest.param(64, (64, 1), marks=result_gap, id="mixed-64-1"),
        pytest.param(64, (64, 63), marks=result_gap, id="mixed-64-63"),
    ],
)
async def test_small_result_fallback(
    pair: Pair, result_width: int, counts: tuple[int, ...]
) -> None:
    """Binary opt-in still allows each member to fall back to ordinary sequences."""
    pair.engine.make_row = lambda item: row(item, count=counts[item.item_index])
    request = batch(len(counts))
    for member_request in request.requests:
        member_request.beam_search.result_width = result_width
    expected = await pair.python.GenerateBatch(request, timeout=5)
    assert pair.submitted[0].output_options.num_return_sequences == result_width
    assert expected.batch_id == request.batch_id
    for source, item, count in zip(request.requests, expected.items, counts, strict=True):
        assert item.request_id == source.request_id
        assert item.HasField("binary_beams") == (count >= 64)
        assert item.HasField("beams") == (count < 64)
        if count < 64:
            assert list(item.beams.output_offsets) == list(range(0, 3 * count + 1, 3))
            assert len(item.beams.cumulative_logprobs) == count
        else:
            assert (item.binary_beams.count, item.binary_beams.steps) == (count, 3)
    try:
        actual = await pair.rust.GenerateBatch(request, timeout=5)
    except grpc.aio.AioRpcError as error:
        pair.check_decode_error(error)
    pair.check_submission()
    assert actual == expected
