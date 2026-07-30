"""Transcription engine: model lifecycle, VAD, chunking, and inference.

Owns the ONNX model and silero VAD, loaded lazily on first use and unloaded after idle.
Uses onnx-asr's public API for the ASR model; for raw VAD regions it uses onnx-asr's
private VAD internals. All access is serialized: one transcription at a time, and load
/ unload / in-flight are mutually exclusive by holding the same lock. Inference runs in
a worker thread, but the lock is held across that await, so an idle unload that fires
mid-request waits rather than dropping the model.
"""

from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING, cast

import onnx_asr
import onnxruntime as rt

from parakeet_asr.audio import SAMPLE_RATE
from parakeet_asr.packer import pack_regions
from parakeet_asr.vad import find_speech_regions

if TYPE_CHECKING:
    import numpy as np
    from onnx_asr.adapters import TextResultsAsrAdapter
    from onnx_asr.models.silero import SileroVad

    from parakeet_asr.settings import Device

logger = logging.getLogger(__name__)

_MODEL_NAME = "nemo-parakeet-tdt-0.6b-v3"

_CUDA = "CUDAExecutionProvider"
_CPU = "CPUExecutionProvider"


def _resolve_providers(device: Device) -> list[str]:
    """Pick ONNX Runtime execution providers for the requested device.

    "cpu" forces CPU. "auto" prefers CUDA when the runtime offers it (the GPU image),
    otherwise CPU (the CPU image never has the CUDA provider).
    """
    if device == "cpu":
        return [_CPU]
    available = rt.get_available_providers()
    if _CUDA in available:
        return [_CUDA, _CPU]
    return [_CPU]


class TranscriptionEngine:
    """Lazily-loaded, idle-unloading Parakeet transcription engine.

    Parameters
    ----------
    unload_after_seconds : int
        Unload the model after this many seconds of inactivity. 0 disables unloading.
    chunk_target_seconds, chunk_max_seconds, chunk_join_gap_seconds : float
        Packer parameters (converted to samples internally).
    speech_pad_seconds : float
        Padding added to each side of a packed chunk before transcription.
    vad_threshold : float
        Silero speech-probability threshold.
    """

    def __init__(  # noqa: PLR0913
        self,
        *,
        unload_after_seconds: int,
        chunk_target_seconds: float,
        chunk_max_seconds: float,
        chunk_join_gap_seconds: float,
        speech_pad_seconds: float,
        vad_threshold: float,
        device: Device = "auto",
    ) -> None:
        self._unload_after_seconds = unload_after_seconds
        self._target_samples = int(chunk_target_seconds * SAMPLE_RATE)
        self._max_samples = int(chunk_max_seconds * SAMPLE_RATE)
        self._join_gap_samples = int(chunk_join_gap_seconds * SAMPLE_RATE)
        self._pad_samples = int(speech_pad_seconds * SAMPLE_RATE)
        self._vad_threshold = vad_threshold
        self._providers = _resolve_providers(device)

        self._lock = asyncio.Lock()
        # Model and VAD references are None while unloaded.
        self._model: TextResultsAsrAdapter | None = None
        self._vad: SileroVad | None = None
        self._unload_handle: asyncio.TimerHandle | None = None
        # Unload tasks are held in a set (not a single slot) so two overlapping unloads
        # cannot leave the first eligible for GC mid-flight.
        self._unload_tasks: set[asyncio.Task[None]] = set()

    async def transcribe(self, audio: np.ndarray) -> str:
        """Transcribe a decoded 16kHz mono float32 waveform to text.

        Loads the model if needed, runs VAD + packing + per-chunk inference, and joins
        the chunk texts into a single string. Returns an empty string when no speech is
        detected.
        """
        async with self._lock:
            self._cancel_unload()
            model, vad = self._ensure_loaded()
            # Run the (blocking, CPU/GPU-bound) work off the event loop. The lock is
            # held across this await, so a concurrently-fired idle unload waits for us
            # rather than dropping the model mid-inference.
            text = await asyncio.to_thread(self._transcribe_chunks, model, vad, audio)
            self._schedule_unload()
            return text

    def _transcribe_chunks(
        self,
        model: TextResultsAsrAdapter,
        vad: SileroVad,
        audio: np.ndarray,
    ) -> str:
        """Do VAD -> pack -> per-chunk recognize.

        Runs under the lock, in a thread.
        """
        regions = find_speech_regions(vad, audio, threshold=self._vad_threshold)
        chunks = pack_regions(
            regions,
            target_samples=self._target_samples,
            max_samples=self._max_samples,
            join_gap_samples=self._join_gap_samples,
        )

        texts: list[str] = []
        for index, (start, end) in enumerate(chunks):
            # Pad each side to give the model a little run-up, but never past the
            # length cliff the packer exists to avoid. Split the silence between
            # neighbours down the middle so adjacent chunks meet without ever covering
            # the same samples twice (which would transcribe the words at a join twice).
            prev_bound = (chunks[index - 1][1] + start) // 2 if index else 0
            next_bound = (
                (end + chunks[index + 1][0]) // 2
                if index + 1 < len(chunks)
                else len(audio)
            )
            padded_start = max(start - self._pad_samples, prev_bound, 0)
            padded_end = min(end + self._pad_samples, next_bound, len(audio))
            padded_end = min(padded_end, padded_start + self._max_samples)
            segment = audio[padded_start:padded_end]
            text = model.recognize(segment, sample_rate=SAMPLE_RATE).strip()
            if not text:
                # Defensive: a chunk VAD marked as speech should not transcribe empty.
                # Empty means we may have exceeded the model length cliff.
                logger.warning(
                    "empty transcription for speech chunk %.1f-%.1fs (length limit?)",
                    padded_start / SAMPLE_RATE,
                    padded_end / SAMPLE_RATE,
                )
                continue
            texts.append(text)

        return " ".join(texts)

    def _ensure_loaded(self) -> tuple[TextResultsAsrAdapter, SileroVad]:
        """Load the model and VAD if not resident, and return them.

        Caller holds the lock.
        """
        if self._model is None or self._vad is None:
            logger.info(
                "loading model %s (requested providers=%s)",
                _MODEL_NAME,
                self._providers,
            )
            self._model = onnx_asr.load_model(_MODEL_NAME, providers=self._providers)
            # load_vad returns the Vad protocol; "silero" is concretely SileroVad,
            # whose private methods our VAD glue needs.
            self._vad = cast(
                "SileroVad",
                onnx_asr.load_vad("silero", providers=self._providers),
            )
            self._report_active_provider()
        return self._model, self._vad

    def _report_active_provider(self) -> None:
        """Log the provider the model actually got, and warn on silent CPU fallback.

        onnxruntime lists a provider as "available" even when its shared libraries fail
        to load, then silently runs on CPU. So we read the realized providers from the
        loaded encoder session (a private onnx-asr attribute; degrade gracefully if it
        ever moves) rather than trust the request.
        """
        active = self._read_encoder_providers()
        if active is None:
            logger.info("model loaded (could not determine active provider)")
            return
        logger.info("model loaded (active providers=%s)", active)
        if _CUDA in self._providers and _CUDA not in active:
            logger.warning(
                "CUDA was requested but the model is running on CPU. The CUDA "
                "libraries likely failed to load; check the onnxruntime warnings "
                "above. Set PARAKEET_DEVICE=cpu to silence this.",
            )

    def _read_encoder_providers(self) -> list[str] | None:
        """Best-effort read of the encoder session's realized providers.

        Walks ``model.asr._encoder`` dynamically (private onnx-asr internals) so a
        future rename degrades to ``None`` rather than crashing.
        """
        asr = getattr(self._model, "asr", None)
        encoder = getattr(asr, "_encoder", None)
        get_providers = getattr(encoder, "get_providers", None)
        if get_providers is None:
            return None
        result = get_providers()
        return list(result) if result is not None else None

    def _cancel_unload(self) -> None:
        """Cancel any pending idle-unload timer."""
        if self._unload_handle is not None:
            self._unload_handle.cancel()
            self._unload_handle = None

    def _schedule_unload(self) -> None:
        """Arm the idle-unload timer, unless unloading is disabled."""
        if self._unload_after_seconds <= 0:
            return
        loop = asyncio.get_running_loop()
        self._unload_handle = loop.call_later(
            self._unload_after_seconds, self._start_unload
        )

    def _start_unload(self) -> None:
        """Kick off the unload coroutine, retaining the task so it is not GC'd."""
        task = asyncio.ensure_future(self._unload())
        self._unload_tasks.add(task)
        task.add_done_callback(self._unload_tasks.discard)

    async def _unload(self) -> None:
        """Drop the model and VAD references so their resources are released."""
        async with self._lock:
            if self._model is None:
                return
            logger.info("unloading model after %ds idle", self._unload_after_seconds)
            self._model = None
            self._vad = None
