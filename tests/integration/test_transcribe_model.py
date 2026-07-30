"""End-to-end transcription test against the real model.

Marked ``model``: it downloads (~2.4 GB) and runs the actual ASR model, so it is
skipped unless ``PARAKEET_TEST_MODEL`` is set. Run with:

    PARAKEET_TEST_MODEL=1 uv run pytest -m model
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from fastapi.testclient import TestClient

# The endpoint decodes the upload with ffmpeg before reaching the model.
pytestmark = [pytest.mark.model, pytest.mark.ffmpeg]


def test_transcription_endpoint_returns_text_field(
    client: TestClient,
    sine_wav: bytes,
) -> None:
    # A tone yields no words; the test asserts the response shape, not content.
    response = client.post(
        "/v1/audio/transcriptions",
        files={"file": ("clip.wav", sine_wav, "audio/wav")},
    )
    assert response.status_code == 200
    assert isinstance(response.json()["text"], str)
