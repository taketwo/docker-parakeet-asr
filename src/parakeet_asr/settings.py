"""Application settings loaded from environment variables."""

from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

Device = Literal["auto", "cpu"]
LogLevel = Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]


class Settings(BaseSettings):
    """Application configuration.

    All settings can be overridden via environment variables prefixed with
    ``PARAKEET_``. For example, ``PARAKEET_MODEL_UNLOAD_AFTER_SECONDS=0`` disables idle
    unloading.
    """

    model_config = SettingsConfigDict(env_prefix="PARAKEET_")

    # Server
    host: str = "0.0.0.0"  # noqa: S104
    port: int = 8000

    # Root log level. The engine reports model load/unload and the active execution
    # provider at INFO, so the default keeps those visible in container logs.
    log_level: LogLevel = "INFO"

    # Execution device. "auto" tries the GPU (CUDA) and falls back to CPU; "cpu" forces
    # CPU even on the GPU image. The CPU image has no CUDA provider, so "auto" resolves
    # to CPU there anyway. An invalid value is rejected at startup rather than silently
    # treated as "auto".
    device: Device = "auto"

    # Model lifecycle: unload the model after this many seconds of inactivity. Zero
    # disables unloading (the model stays resident once loaded).
    model_unload_after_seconds: int = 300

    # Chunk packer (values measured empirically).
    chunk_target_seconds: float = 35.0
    chunk_max_seconds: float = 50.0
    chunk_join_gap_seconds: float = 3.0
    speech_pad_seconds: float = 0.2

    # VAD
    vad_threshold: float = 0.5

    # Reject uploads larger than this. Generous by design: the target workload is
    # hour-scale recordings, and lossless formats are bulky. Zero disables the limit.
    max_upload_bytes: int = 2 * 1024 * 1024 * 1024


settings = Settings()
