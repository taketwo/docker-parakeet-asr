"""Unit tests for the transcription engine's lifecycle and chunking.

These stub out the model and VAD entirely: the engine's own logic (lazy load, idle
unload, padding bounds, text joining) is what is under test, not onnx-asr. Nothing here
downloads or runs a real model.
"""

from __future__ import annotations

import asyncio
import logging
import threading
from types import SimpleNamespace
from typing import TYPE_CHECKING, cast

import numpy as np
import pytest

from parakeet_asr.audio import SAMPLE_RATE
from parakeet_asr.engine import TranscriptionEngine

if TYPE_CHECKING:
    from collections.abc import Callable

    from onnx_asr.adapters import TextResultsAsrAdapter
    from onnx_asr.models.silero import SileroVad

SR = SAMPLE_RATE


class FakeModel:
    """Stand-in for the ASR adapter, recording the chunk offsets it was handed.

    The engine slices the source waveform, and a numpy slice is a view, so the exact
    sample offsets can be recovered from each segment's base pointer rather than
    inferred from its length.
    """

    def __init__(self, audio: np.ndarray, text: str | None = None) -> None:
        self.chunks: list[tuple[int, int]] = []
        self._base = audio.__array_interface__["data"][0]
        self._text = text
        # Set once inference is under way; released to let it finish. Lets a test
        # synchronise on the worker thread instead of racing it with sleeps.
        self.started = threading.Event()
        self.may_finish = threading.Event()
        self.may_finish.set()

    def recognize(self, segment: np.ndarray, *, sample_rate: int) -> str:
        assert sample_rate == SR
        start = (
            segment.__array_interface__["data"][0] - self._base
        ) // segment.itemsize
        self.chunks.append((start, start + len(segment)))
        self.started.set()
        assert self.may_finish.wait(timeout=5), "test never released the fake model"
        return self._text if self._text is not None else f"chunk{len(self.chunks)}"


@pytest.fixture
def make_engine(
    monkeypatch: pytest.MonkeyPatch,
) -> Callable[..., tuple[TranscriptionEngine, FakeModel]]:
    """Build a preloaded engine whose VAD returns fixed regions and model is a fake.

    Returns the engine plus the fake, whose ``chunks`` lists the (start, end) offsets
    the engine actually asked to transcribe.
    """

    def build(
        audio: np.ndarray,
        regions: list[tuple[int, int]],
        *,
        text: str | None = None,
        **settings: float,
    ) -> tuple[TranscriptionEngine, FakeModel]:
        engine = TranscriptionEngine(
            **{
                "unload_after_seconds": 0,
                "chunk_target_seconds": 35.0,
                "chunk_max_seconds": 50.0,
                "chunk_join_gap_seconds": 3.0,
                "speech_pad_seconds": 0.2,
                "vad_threshold": 0.5,
                "device": "cpu",
                **settings,
            },  # ty: ignore[invalid-argument-type]
        )
        model = FakeModel(audio, text=text)
        monkeypatch.setattr(
            "parakeet_asr.engine.find_speech_regions",
            lambda *_args, **_kwargs: regions,
        )
        # The engine only calls .recognize on the model and passes the VAD straight
        # through, so structurally compatible stand-ins suffice; ty needs the casts.
        engine._model = cast("TextResultsAsrAdapter", model)  # noqa: SLF001
        engine._vad = cast("SileroVad", object())  # noqa: SLF001
        return engine, model

    return build


def silence(seconds: float) -> np.ndarray:
    """A silent waveform; contents are irrelevant since the model is faked."""
    return np.zeros(int(seconds * SR), dtype=np.float32)


async def test_no_speech_returns_empty_string_without_calling_the_model(
    make_engine,
) -> None:
    # VAD found nothing, so the model must not be invoked at all: an empty transcript
    # is the truthful answer for silence, and running inference on it would only risk
    # the model inventing text.
    audio = silence(1)
    engine, model = make_engine(audio, [])
    assert await engine.transcribe(audio) == ""
    assert model.chunks == []


async def test_chunk_texts_are_joined(make_engine) -> None:
    audio = silence(70)
    engine, _ = make_engine(audio, [(0, 5 * SR), (60 * SR, 65 * SR)])
    assert await engine.transcribe(audio) == "chunk1 chunk2"


async def test_empty_chunk_text_is_skipped(make_engine) -> None:
    audio = silence(70)
    engine, _ = make_engine(audio, [(0, 5 * SR), (60 * SR, 65 * SR)], text="")
    assert await engine.transcribe(audio) == ""


async def test_padding_does_not_overlap_neighbouring_chunks(make_engine) -> None:
    # Two regions 0.2s apart. A 0.2s pad on each side would make both chunks cover the
    # whole gap, transcribing the join twice; the pad must be clamped to the midpoint.
    audio = silence(20)
    gap_start, gap_end = 5 * SR, 5 * SR + SR // 5
    engine, model = make_engine(
        audio,
        [(0, gap_start), (gap_end, 10 * SR)],
        chunk_target_seconds=5.0,
        chunk_join_gap_seconds=0.05,
    )
    await engine.transcribe(audio)

    (_, first_end), (second_start, _) = model.chunks
    assert first_end == second_start
    assert gap_start <= first_end <= gap_end


async def test_padded_chunk_never_exceeds_max(make_engine) -> None:
    # A single region exactly at max: padding must not push it over the cliff.
    audio = silence(60)
    engine, model = make_engine(
        audio,
        [(0, 50 * SR)],
        chunk_target_seconds=50.0,
        chunk_max_seconds=50.0,
    )
    await engine.transcribe(audio)
    assert all(end - start <= 50 * SR for start, end in model.chunks)


async def test_idle_unload_drops_the_model(make_engine) -> None:
    audio = silence(10)
    engine, _ = make_engine(audio, [(0, 5 * SR)], unload_after_seconds=1)
    await engine.transcribe(audio)
    assert engine._model is not None  # noqa: SLF001

    # Fire the timer without waiting out the real delay.
    engine._cancel_unload()  # noqa: SLF001
    await engine._unload()  # noqa: SLF001
    assert engine._model is None  # noqa: SLF001
    assert engine._vad is None  # noqa: SLF001


async def test_unload_disabled_keeps_model_resident(make_engine) -> None:
    audio = silence(10)
    engine, _ = make_engine(audio, [(0, 5 * SR)], unload_after_seconds=0)
    await engine.transcribe(audio)
    # With unloading disabled no timer is ever armed.
    assert engine._unload_handle is None  # noqa: SLF001
    assert engine._model is not None  # noqa: SLF001


def test_reading_providers_degrades_when_internals_move(make_engine) -> None:
    # The provider read walks private onnx-asr attributes. If a future release renames
    # them it must return None, not raise: this is diagnostics, not load-bearing.
    engine, _ = make_engine(silence(1), [])
    assert engine._read_encoder_providers() is None  # noqa: SLF001


def test_cpu_fallback_is_warned_about(
    make_engine,
    caplog: pytest.LogCaptureFixture,
) -> None:
    # onnxruntime reports CUDA as "available" even when its libraries fail to load and
    # it silently runs on CPU, so a mismatch between requested and realized providers
    # is the only signal the user gets.
    engine, _ = make_engine(silence(1), [])
    engine._providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]  # noqa: SLF001
    engine._model = SimpleNamespace(  # noqa: SLF001
        asr=SimpleNamespace(
            _encoder=SimpleNamespace(get_providers=lambda: ["CPUExecutionProvider"]),
        ),
    )

    with caplog.at_level(logging.WARNING):
        engine._report_active_provider()  # noqa: SLF001

    assert "running on CPU" in caplog.text


async def test_new_request_cancels_the_pending_unload(make_engine) -> None:
    # Without cancelling, the first request's timer would still fire on its original
    # deadline and unload the model out from under a steadily-used engine.
    audio = silence(10)
    engine, _ = make_engine(audio, [(0, 5 * SR)], unload_after_seconds=1)

    await engine.transcribe(audio)
    first_handle = engine._unload_handle  # noqa: SLF001
    assert first_handle is not None

    await engine.transcribe(audio)
    assert first_handle.cancelled()
    # The second request armed a fresh timer rather than reusing the stale one.
    assert engine._unload_handle is not first_handle  # noqa: SLF001
    assert engine._model is not None  # noqa: SLF001


async def test_unload_waits_for_an_in_flight_request(make_engine) -> None:
    # Inference runs in a worker thread, but transcribe holds the lock across that
    # await. An idle unload firing mid-request must block until the request finishes,
    # never drop the model out from under it.
    audio = silence(10)
    engine, model = make_engine(audio, [(0, 5 * SR)], unload_after_seconds=1)
    model.may_finish.clear()  # hold the worker thread inside recognize

    request = asyncio.create_task(engine.transcribe(audio))
    await asyncio.to_thread(model.started.wait, 5)  # inference is now in flight
    unloading = asyncio.create_task(engine._unload())  # noqa: SLF001
    await asyncio.sleep(0)  # give the unload a chance to acquire the lock

    # The unload is queued behind the lock; the model is still there for the request.
    assert engine._model is not None  # noqa: SLF001

    model.may_finish.set()
    assert await request == "chunk1"

    await unloading
    assert engine._model is None  # noqa: SLF001
