# One Dockerfile, two variants selected by ONNX_VARIANT:
#   cpu  -> installs onnxruntime (tiny; the default, published as :latest)
#   cuda -> installs onnxruntime-gpu + CUDA/cuDNN pip wheels (published as :cuda)
# Both use the same slim base: the CUDA libraries arrive as pip wheels, so no
# CUDA base image is needed. onnxruntime-gpu also carries the CPU provider, so
# the cuda image still runs on hosts without a GPU.
ARG ONNX_VARIANT=cpu

FROM ghcr.io/astral-sh/uv:python3.14-trixie-slim

# ffmpeg is required to decode arbitrary uploaded audio formats.
RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Build the environment outside /app: the dev profile bind-mounts the source tree
# over /app, which would shadow a venv at the default /app/.venv and leave `uv run`
# with nothing to run. Set here rather than per-variant so the path is identical
# whether or not the source is mounted over it.
ENV UV_PROJECT_ENVIRONMENT=/opt/venv

# Install exactly one ONNX Runtime backend, chosen by the build arg.
ARG ONNX_VARIANT

# Install the dependencies in their own layer, keyed only on the manifests. Copying
# the whole tree first would tie this to every file in the repo, so editing a test
# or the README would re-run the install -- which for the cuda variant means
# re-downloading the CUDA wheels. README.md is mounted because pyproject.toml
# declares it as the project readme and the build backend reads it.
RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,source=uv.lock,target=uv.lock \
    --mount=type=bind,source=pyproject.toml,target=pyproject.toml \
    --mount=type=bind,source=README.md,target=README.md \
    uv sync --frozen --no-dev --no-install-project --extra "${ONNX_VARIANT}"

COPY . .

# Add the project itself; the dependencies above are already in place.
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --extra "${ONNX_VARIANT}"

# The CUDA/cuDNN libraries ship as pip wheels under site-packages/nvidia/*/lib,
# which are not on the dynamic loader path. Without this, onnxruntime-gpu fails
# to create the CUDA provider (missing libcublasLt.so.12 etc.) and silently
# falls back to CPU. Register the wheel lib dirs with ldconfig. No-op on the CPU
# image, where the nvidia/ directory does not exist.
RUN set -e; \
    nvidia_dir="$(find "$UV_PROJECT_ENVIRONMENT" -type d -path '*/site-packages/nvidia' 2>/dev/null | head -1)"; \
    if [ -n "$nvidia_dir" ]; then \
        find "$nvidia_dir" -mindepth 2 -maxdepth 2 -type d -name lib \
            > /etc/ld.so.conf.d/nvidia-wheels.conf; \
        ldconfig; \
    fi

# Use the environment installed above as-is: `uv run` must not re-sync (which
# would pull dev tools over the network) at container start or in the healthcheck.
ENV UV_NO_SYNC=1

EXPOSE 8000

# Model weights are downloaded on first run into the HuggingFace cache. Mount a
# volume at this path to persist them across container restarts.
ENV HF_HOME=/app/data/hf-cache

HEALTHCHECK --start-period=10s --interval=1m --timeout=3s \
    CMD uv run /app/docker/healthcheck.py

ENTRYPOINT ["/app/docker/entrypoint.sh"]
