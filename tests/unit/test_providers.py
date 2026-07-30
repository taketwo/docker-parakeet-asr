"""Unit tests for execution-provider resolution."""

from __future__ import annotations

from typing import TYPE_CHECKING

import onnxruntime as rt

from parakeet_asr.engine import _resolve_providers

if TYPE_CHECKING:
    import pytest


def test_cpu_device_forces_cpu_only() -> None:
    assert _resolve_providers("cpu") == ["CPUExecutionProvider"]


def test_auto_prefers_cuda_when_available(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        rt,
        "get_available_providers",
        lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"],
    )
    assert _resolve_providers("auto") == [
        "CUDAExecutionProvider",
        "CPUExecutionProvider",
    ]


def test_auto_falls_back_to_cpu_without_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        rt,
        "get_available_providers",
        lambda: ["CPUExecutionProvider"],
    )
    assert _resolve_providers("auto") == ["CPUExecutionProvider"]
