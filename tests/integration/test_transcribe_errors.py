"""Integration tests for the transcription endpoint's error handling.

These exercise the request path up to (but not including) model inference, so they need
neither the model nor a GPU.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from parakeet_asr.settings import settings

if TYPE_CHECKING:
    from fastapi.testclient import TestClient

ENVELOPE_KEYS = {"message", "type", "code"}


def post_audio(client: TestClient, data: bytes) -> tuple[int, dict]:
    """POST raw bytes as a .wav upload; return the status and the error payload."""
    response = client.post(
        "/v1/audio/transcriptions",
        files={"file": ("clip.wav", data, "audio/wav")},
    )
    return response.status_code, response.json()["error"]


def test_missing_file_field_returns_422_envelope(client: TestClient) -> None:
    response = client.post("/v1/audio/transcriptions")
    assert response.status_code == 422
    error = response.json()["error"]
    assert set(error) == ENVELOPE_KEYS
    assert error["type"] == "invalid_request_error"


def test_oversized_upload_returns_413_envelope(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "max_upload_bytes", 8)
    status, error = post_audio(client, b"x" * 1024)
    assert status == 413
    assert set(error) == ENVELOPE_KEYS
    assert error["code"] == "audio_too_large"
    # The limit is reported so a caller knows what it exceeded.
    assert "8" in error["message"]


@pytest.mark.ffmpeg
def test_undecodable_audio_returns_400_envelope(client: TestClient) -> None:
    status, error = post_audio(client, b"not audio at all")
    assert status == 400
    assert set(error) == ENVELOPE_KEYS
    assert error["type"] == "invalid_request_error"
    assert error["code"] == "audio_decode_failed"
