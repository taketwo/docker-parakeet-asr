"""Command-line entry point: run the FastAPI server with uvicorn."""

import logging

import uvicorn

from parakeet_asr.settings import settings


def main() -> None:
    """Configure root logging and serve until the process is signalled."""
    # uvicorn.run() configures only its own `uvicorn.*` loggers, leaving the root
    # logger at the default WARNING with no handler. Without this, the engine's
    # load/unload INFO lines are dropped and its CUDA-fallback warning prints bare
    # via logging's lastResort handler. Configure the root logger ourselves so our
    # own diagnostics are emitted and formatted.
    logging.basicConfig(
        level=settings.log_level,
        format="%(asctime)s %(levelname)-8s %(name)s: %(message)s",
    )
    uvicorn.run(
        "parakeet_asr.server:app",
        host=settings.host,
        port=settings.port,
    )
