"""Raw VAD speech regions via onnx-asr's silero VAD.

Thin glue over onnx-asr's private VAD internals (`_encode`, `_find_segments`) to get
*raw* speech regions, bypassing its `_merge_segments` merger (which over-segments). We
feed these regions to our own packer instead.

This deliberately depends on private onnx-asr methods; onnx-asr is pinned to an exact
version for that reason.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from parakeet_asr.audio import SAMPLE_RATE

if TYPE_CHECKING:
    # Concrete type (not the public Vad protocol) so the private _encode /
    # _find_segments methods we rely on are visible. See the onnx-asr pin in
    # pyproject.toml.
    from onnx_asr.models.silero import SileroVad

# Silero at 16kHz uses a 512-sample hop and 64 samples of left context.
_HOP = 512
_CONTEXT = 64


def find_speech_regions(
    vad: SileroVad,
    waveform: np.ndarray,
    *,
    threshold: float = 0.5,
) -> list[tuple[int, int]]:
    """Return raw ``(start, end)`` speech regions in samples (unmerged)."""
    batch = waveform.reshape(1, -1)
    probs = np.fromiter(
        (p[0] for p in vad._encode(batch, SAMPLE_RATE, _HOP, _CONTEXT)),  # noqa: SLF001
        dtype=np.float32,
    )
    return list(vad._find_segments(iter(probs), _HOP, threshold=threshold))  # noqa: SLF001
