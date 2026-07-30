"""Audio decoding: arbitrary uploaded formats to 16kHz mono float32.

Uses ffmpeg (a system binary) to decode any container/codec the caller sends. The upload
is written to a temporary file, decoded, and the temp file removed.
"""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path
from typing import IO

import numpy as np

SAMPLE_RATE = 16000

# Read size when streaming an upload to disk.
_COPY_CHUNK_BYTES = 1024 * 1024


class AudioDecodeError(Exception):
    """Raised when ffmpeg cannot decode the provided audio."""


class AudioTooLargeError(Exception):
    """Raised when an upload exceeds the configured size limit."""


def _run_ffmpeg(source: Path) -> bytes:
    """Decode ``source`` to raw little-endian float32 PCM bytes via ffmpeg."""
    command = [
        "ffmpeg",
        "-nostdin",
        "-i",
        str(source),
        "-f",
        "f32le",  # raw 32-bit float PCM
        "-ac",
        "1",  # mono
        "-ar",
        str(SAMPLE_RATE),  # 16kHz
        "-",  # write to stdout
    ]
    try:
        result = subprocess.run(  # noqa: S603
            command,
            capture_output=True,
            check=True,
        )
    except FileNotFoundError as exc:  # ffmpeg binary missing
        msg = "ffmpeg executable not found"
        raise AudioDecodeError(msg) from exc
    except subprocess.CalledProcessError as exc:
        detail = exc.stderr.decode("utf-8", "replace").strip().splitlines()
        tail = detail[-1] if detail else "unknown ffmpeg error"
        msg = f"ffmpeg failed to decode audio: {tail}"
        raise AudioDecodeError(msg) from exc
    return result.stdout


def decode_to_mono_16k(source: Path) -> np.ndarray:
    """Decode an audio file to a 16kHz mono float32 waveform.

    Parameters
    ----------
    source : Path
        Path to an audio file in any ffmpeg-decodable format.

    Returns
    -------
    numpy.ndarray
        1-D float32 array of samples at 16kHz.

    Raises
    ------
    AudioDecodeError
        If ffmpeg is missing or the input cannot be decoded.
    """
    raw = _run_ffmpeg(source)
    # Copy so the array owns its data and is writable: np.frombuffer returns a
    # read-only view over the transient bytes object.
    return np.frombuffer(raw, dtype=np.float32).copy()


def decode_stream(
    source: IO[bytes],
    suffix: str = "",
    *,
    max_bytes: int | None = None,
) -> np.ndarray:
    """Decode an uploaded audio stream to a 16kHz mono float32 waveform.

    Reads ``source`` to exhaustion. Blocking: decoding shells out to ffmpeg.

    Parameters
    ----------
    source : IO[bytes]
        A readable binary stream positioned at the start of the audio.
    suffix : str
        Optional filename suffix (e.g. ``.m4a``) to help ffmpeg with format detection.
        Not required, but harmless.
    max_bytes : int | None
        Reject the upload once it exceeds this many bytes. ``None`` disables the limit.

    Returns
    -------
    numpy.ndarray
        1-D float32 array of samples at 16kHz.

    Raises
    ------
    AudioTooLargeError
        If the stream exceeds ``max_bytes``.
    AudioDecodeError
        If ffmpeg is missing or the input cannot be decoded.
    """
    # ffmpeg needs a seekable input, so the upload goes to a temp file. Copy it in
    # chunks rather than reading it whole into memory: the target workload is
    # hour-scale recordings, and the size limit is only enforced as we go.
    tmp = tempfile.NamedTemporaryFile(suffix=suffix, delete=False)  # noqa: SIM115
    try:
        copied = 0
        while chunk := source.read(_COPY_CHUNK_BYTES):
            copied += len(chunk)
            if max_bytes is not None and copied > max_bytes:
                msg = f"audio upload exceeds the {max_bytes} byte limit"
                raise AudioTooLargeError(msg)
            tmp.write(chunk)
        tmp.close()
        return decode_to_mono_16k(Path(tmp.name))
    finally:
        tmp.close()
        Path(tmp.name).unlink(missing_ok=True)
