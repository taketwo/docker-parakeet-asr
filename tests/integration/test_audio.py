"""Integration tests for ffmpeg-backed audio decoding.

These require the ffmpeg binary (present in CI and in the container image).
"""

import io

import numpy as np
import pytest

from parakeet_asr.audio import (
    SAMPLE_RATE,
    AudioDecodeError,
    AudioTooLargeError,
    decode_stream,
)

pytestmark = pytest.mark.ffmpeg


def test_decode_stream_returns_expected_samples(sine_wav: bytes) -> None:
    audio = decode_stream(io.BytesIO(sine_wav), ".wav")
    assert audio.dtype == np.float32
    # ~1 second at 16kHz, allow a small tolerance for encoder padding.
    assert abs(len(audio) - SAMPLE_RATE) < SAMPLE_RATE // 10


def test_decode_stream_rejects_garbage() -> None:
    with pytest.raises(AudioDecodeError):
        decode_stream(io.BytesIO(b"this is not audio"), ".wav")


def test_decode_stream_rejects_oversized_upload(sine_wav: bytes) -> None:
    with pytest.raises(AudioTooLargeError):
        decode_stream(io.BytesIO(sine_wav), ".wav", max_bytes=len(sine_wav) - 1)


def test_decode_stream_accepts_upload_at_the_limit(sine_wav: bytes) -> None:
    audio = decode_stream(io.BytesIO(sine_wav), ".wav", max_bytes=len(sine_wav))
    assert len(audio) > 0
