"""Shared fixtures and marker-driven skipping."""

from __future__ import annotations

import os
import shutil
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from parakeet_asr.server import app


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Skip tests whose marked prerequisites are missing from this environment.

    Keeps the condition in one place: a test declares what it needs with a marker
    (``@pytest.mark.ffmpeg``, ``@pytest.mark.model``) and never repeats the reason.
    """
    unmet = {
        "ffmpeg": "ffmpeg not on PATH" if shutil.which("ffmpeg") is None else None,
        "model": None
        if os.environ.get("PARAKEET_TEST_MODEL")
        else "set PARAKEET_TEST_MODEL=1 to run",
    }
    for item in items:
        for marker, reason in unmet.items():
            if reason is not None and marker in item.keywords:
                item.add_marker(pytest.mark.skip(reason=reason))


@pytest.fixture(scope="session")
def client() -> TestClient:
    """HTTP client bound to the real app.

    Session-scoped: the app holds one engine, and no test here loads a model into it.
    """
    return TestClient(app)


DATA_DIR = Path(__file__).parent / "data"


@pytest.fixture(scope="session")
def sine_wav() -> bytes:
    """Raw bytes of a valid one-second 440Hz mono 16kHz WAV container.

    Bundled rather than generated per test: it never changes, and shipping it keeps
    tests that only need a valid audio container from depending on the ffmpeg binary.
    """
    return (DATA_DIR / "sine.wav").read_bytes()
