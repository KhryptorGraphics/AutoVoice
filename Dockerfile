# Multi-stage build for AutoVoice (Jetson Thor or x86_64 + RTX 50-series)
#
# NVIDIA's current Thor Docker docs use the generic PyTorch NGC container
# rather than the older l4t-pytorch tags. Keep this overridable for future
# JetPack/container revisions and local testing.
#
# The pinned digest below is the multi-arch index of pytorch:25.08-py3 (CUDA 13.0), so
# Docker pulls the manifest for the build host: linux/arm64 on a Jetson Thor
# (sha256:d724ba5b68075cd3b96eefbc510a45d36e60dd16fd70b217708625f1f4b37bc1) and
# linux/amd64 elsewhere (sha256:b70bc3ff73fae58e7ec326849b4726eac04200d9ec1da2b385f94c9f7775971f,
# includes Blackwell sm_120). x86_64 hosts normally use Dockerfile.x86 instead.
# Thor builds also pass --build-arg AUTOVOICE_TORCH_CUDA_ARCH_LIST=11.0.
ARG AUTOVOICE_BASE_IMAGE=nvcr.io/nvidia/pytorch:25.08-py3@sha256:ace9a848c0ae543317e3c4763b6b4248961c47902625abfe3c77a0fb931c50fb

# Base stage: CUDA-enabled PyTorch runtime
FROM ${AUTOVOICE_BASE_IMAGE} AS base

LABEL maintainer="AutoVoice Team"
LABEL version="0.1.0"
LABEL description="AutoVoice - GPU-accelerated singing voice conversion"

WORKDIR /app

# System dependencies (minimal layer). libportaudio2 backs the sounddevice module.
RUN apt-get update && apt-get install -y --no-install-recommends \
    libsndfile1 \
    libportaudio2 \
    ffmpeg \
    sox \
    curl \
    && rm -rf /var/lib/apt/lists/* \
    && apt-get clean

# Python dependencies (cached layer). setup.py reads requirements-runtime.txt, so
# it stays in /app for the `pip install -e .` in the production stage.
COPY requirements-runtime.txt requirements-models.txt requirements-compat-caps.txt ./
# The base image's torch is NVIDIA's own build (pytorch:25.08 ships torch
# 2.8.0a0+34c6371d24.nv25.8 and torchvision 0.23.0a0, but no torchaudio), so:
# - Every package of the base image is frozen into a pip constraints file. No install
#   below can replace torch, torchvision, numpy or anything else NGC ships; a
#   requirement that needs another version fails the build instead.
# - torch/torchaudio are dropped from the runtime list. PyPI torchaudio >= 2.9
#   declares no torch pin, so pip would otherwise install it next to an
#   incompatible torch.
# - torchcrepe, speechbrain and torch-stoi hard-require torchaudio: they go in with
#   --no-deps, and their other deps are listed explicitly. descript-audiotools/-codec
#   also go in with --no-deps (audiotools pins protobuf<3.20; see
#   requirements-models.txt). Versions match requirements-x86_64.lock.txt.
# - pyworld/pystoi/pesq are required by scripts/verify_dependencies.py; the x86
#   setup script installs them the same way.
# - requirements-compat-caps.txt caps huggingface-hub/transformers/librosa.
# The image therefore has no torchaudio: code paths that import it (Seed-VC,
# speechbrain, torchcrepe, torch-stoi, resampling helpers) fail in the container.
# See the Docker section of docs/deployment-x86.md.
RUN set -eux; \
    mkdir -p /opt/autovoice; \
    python -m pip list --format=freeze > /tmp/base-packages.unsorted; \
    LC_ALL=C sort /tmp/base-packages.unsorted > /opt/autovoice/base-packages.txt; \
    grep -Ev '^(torch|torchaudio)([<>=!~ ].*)?$' requirements-runtime.txt \
        > /tmp/requirements-runtime.docker.txt; \
    grep -Ev '^(torchcrepe|speechbrain|torch-stoi)([^A-Za-z0-9._-].*)?$' requirements-models.txt \
        > /tmp/requirements-models.docker.txt; \
    python -m pip install --no-cache-dir \
        -c /opt/autovoice/base-packages.txt \
        -c requirements-compat-caps.txt \
        -r /tmp/requirements-runtime.docker.txt \
        -r /tmp/requirements-models.docker.txt \
        "pyworld==0.3.5" pystoi pesq \
        resampy "hyperpyyaml>=0.0.1" "joblib>=0.14.1" "sentencepiece>=0.1.91" tqdm; \
    python -m pip install --no-cache-dir --no-deps \
        "descript-audiotools==0.7.2" "descript-audio-codec==1.0.0" \
        "torchcrepe==0.0.24" "speechbrain==1.1.2" "torch-stoi==0.2.3"; \
    python -m pip list --format=freeze > /tmp/after-packages.unsorted; \
    LC_ALL=C sort /tmp/after-packages.unsorted > /tmp/after-packages.txt; \
    changed="$(LC_ALL=C comm -23 /opt/autovoice/base-packages.txt /tmp/after-packages.txt)"; \
    if [ -n "$changed" ]; then \
        echo "Dependency install replaced or removed base-image packages:" >&2; \
        echo "$changed" >&2; \
        exit 1; \
    fi; \
    added_torch="$(LC_ALL=C comm -13 /opt/autovoice/base-packages.txt /tmp/after-packages.txt \
        | grep -iE '^(torch|torchaudio|torchvision|torchcodec|triton|pytorch[-_]triton)==|^nvidia-[a-z0-9-]+-cu[0-9]+==' \
        || true)"; \
    if [ -n "$added_torch" ]; then \
        echo "Dependency install added torch/CUDA packages next to the base image's torch:" >&2; \
        echo "$added_torch" >&2; \
        exit 1; \
    fi; \
    python -c "import torch; print('base torch', torch.__version__, 'CUDA', torch.version.cuda)"; \
    rm -f /tmp/base-packages.unsorted /tmp/after-packages.unsorted /tmp/after-packages.txt \
        /tmp/requirements-runtime.docker.txt /tmp/requirements-models.docker.txt

# Frontend build stage
FROM node:20-slim@sha256:3d0f05455dea2c82e2f76e7e2543964c30f6b7d673fc1a83286736d44fe4c41c AS frontend
WORKDIR /app/frontend
COPY frontend/package.json frontend/package-lock.json* ./
RUN npm ci
COPY frontend/ .
RUN npm run build

# Production stage
FROM base AS production
# CUDA arch for any extension compiled at runtime: 12.0 = RTX 50-series, 11.0 = Thor.
ARG AUTOVOICE_TORCH_CUDA_ARCH_LIST=12.0

# Copy built frontend assets
COPY --from=frontend /app/frontend/dist /app/static

# Copy application source
COPY src/ src/
COPY config/ config/
COPY main.py .
COPY pyproject.toml setup.py ./
# Seed-VC code (git submodule; `git submodule update --init` first). Its checkpoints
# are excluded by .dockerignore and mounted at runtime (docker-compose.yaml). It cannot
# run in this image, which has no torchaudio; the copy keeps both images' layout equal.
COPY models/seed-vc/ models/seed-vc/
RUN test -f models/seed-vc/seed_vc_wrapper.py \
    || { echo "models/seed-vc is empty: run 'git submodule update --init models/seed-vc'" >&2; exit 1; }

# Install package (editable for development flexibility) without re-resolving
# dependencies; the image already installed the curated dependency set above.
# setup.py reads /app/requirements-runtime.txt, copied in the base stage.
RUN pip install --no-cache-dir --no-deps -e .

# Create necessary directories
RUN mkdir -p /app/models/pretrained \
    /app/data/voice_profiles \
    /app/data/uploads \
    /app/data/outputs \
    /app/logs

# Non-root user for security. Use a system account so we do not collide with
# pre-existing UIDs in NVIDIA's base image. ~/.cache holds Hugging Face and torch hub
# downloads; compose mounts a volume there.
RUN if ! getent group autovoice >/dev/null; then groupadd --system autovoice; fi && \
    if ! id -u autovoice >/dev/null 2>&1; then useradd --system --create-home --gid autovoice autovoice; fi && \
    install -d -o autovoice -g autovoice /home/autovoice/.cache && \
    chown -R autovoice:autovoice /app
USER autovoice

# Environment configuration
ENV PYTHONPATH=/app/src \
    PYTHONUNBUFFERED=1 \
    PYTHONNOUSERSITE=1 \
    LOG_LEVEL=info \
    CUDA_HOME=/usr/local/cuda-13.0 \
    TORCH_CUDA_ARCH_LIST="${AUTOVOICE_TORCH_CUDA_ARCH_LIST}"

# Expose ports
EXPOSE 5000

# Health check (readiness probe)
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD curl -f http://localhost:5000/ready || exit 1

# Graceful shutdown timeout
STOPSIGNAL SIGTERM

# Default command
CMD ["autovoice", "serve", "--host", "0.0.0.0", "--port", "5000"]
