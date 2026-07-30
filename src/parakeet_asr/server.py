"""FastAPI application: OpenAI-compatible transcription endpoint and health."""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, File, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from parakeet_asr.audio import AudioDecodeError, AudioTooLargeError, decode_stream
from parakeet_asr.engine import TranscriptionEngine
from parakeet_asr.errors import INVALID_REQUEST_ERROR, ApiError
from parakeet_asr.settings import settings

_HTTP_BAD_REQUEST = 400
_HTTP_UNPROCESSABLE = 422
_HTTP_PAYLOAD_TOO_LARGE = 413

logger = logging.getLogger(__name__)

app = FastAPI(title="Parakeet ASR")

engine = TranscriptionEngine(
    unload_after_seconds=settings.model_unload_after_seconds,
    chunk_target_seconds=settings.chunk_target_seconds,
    chunk_max_seconds=settings.chunk_max_seconds,
    chunk_join_gap_seconds=settings.chunk_join_gap_seconds,
    speech_pad_seconds=settings.speech_pad_seconds,
    vad_threshold=settings.vad_threshold,
    device=settings.device,
)


@app.exception_handler(ApiError)
async def _render_api_error(_: Request, exc: ApiError) -> JSONResponse:
    """Render ApiError as an OpenAI-style ``{"error": {...}}`` envelope."""
    return JSONResponse(status_code=exc.status_code, content={"error": exc.detail})


@app.exception_handler(RequestValidationError)
async def _render_validation_error(
    _: Request,
    exc: RequestValidationError,
) -> JSONResponse:
    """Render request-validation failures in the same OpenAI-style envelope."""
    message = exc.errors()[0]["msg"] if exc.errors() else "invalid request"
    return JSONResponse(
        status_code=_HTTP_UNPROCESSABLE,
        content={
            "error": {
                "message": message,
                "type": INVALID_REQUEST_ERROR,
                "code": None,
            },
        },
    )


@app.get("/health")
async def health() -> dict[str, str]:
    """Liveness probe.

    Returns 200 whenever the app process is up and able to serve. Does not reflect
    whether the model is currently loaded — the model is transient by design (lazy load,
    idle unload).
    """
    return {"status": "ok"}


@app.post("/v1/audio/transcriptions")
async def transcribe(file: Annotated[UploadFile, File()]) -> dict[str, str]:
    """Transcribe an uploaded audio file.

    OpenAI-compatible: ``multipart/form-data`` with a ``file`` field. Returns
    ``{"text": "..."}`` — a single joined transcript. No ``language`` field; the
    model auto-detects and cannot be hinted.
    """
    suffix = Path(file.filename).suffix if file.filename else ""
    max_bytes = settings.max_upload_bytes or None

    try:
        # Streamed to a temp file (not read whole into memory) off the event loop:
        # uploads here are long recordings, and decoding blocks.
        audio = await asyncio.to_thread(
            decode_stream,
            file.file,
            suffix,
            max_bytes=max_bytes,
        )
    except AudioTooLargeError as exc:
        raise ApiError(
            status_code=_HTTP_PAYLOAD_TOO_LARGE,
            message=str(exc),
            error_type=INVALID_REQUEST_ERROR,
            code="audio_too_large",
        ) from exc
    except AudioDecodeError as exc:
        raise ApiError(
            status_code=_HTTP_BAD_REQUEST,
            message=str(exc),
            error_type=INVALID_REQUEST_ERROR,
            code="audio_decode_failed",
        ) from exc

    text = await engine.transcribe(audio)
    return {"text": text}
