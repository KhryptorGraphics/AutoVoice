#!/bin/bash
# Create the AutoVoice conda env for x86_64 Linux / WSL2 + NVIDIA RTX 50-series
# (Blackwell, sm_120). Jetson Thor (aarch64) uses scripts/setup_pytorch_env.sh.
#
# Usage:
#   scripts/setup_x86_env.sh                 # resolve from the version specs
#   scripts/setup_x86_env.sh --from-lock     # reproduce the committed locks exactly
#   scripts/setup_x86_env.sh --write-locks   # resolve, then refresh the lock files
#   scripts/setup_x86_env.sh --no-accel      # skip the GPU acceleration stack
#                                            # (requirements-accel-x86_64.txt; alias --no-tensorrt)
#
# Env name: $AUTOVOICE_ENV_NAME (default autovoice-x86). Idempotent: an existing env
# is reused and only missing pieces are installed.
#
# Version sources:
#   environment.autovoice-x86.yml              python + native audio libs (conda-forge)
#   requirements-torch-x86_64-cu130.txt        pinned CUDA torch stack (also PIP_CONSTRAINT)
#   requirements-torch-x86_64-cu130.txt        also caps hf-hub/transformers/librosa majors
#   requirements.txt                           project + test deps
#   requirements-models.txt                    Seed-VC + feature deps not in the runtime contract
#   requirements-accel-x86_64.txt              onnxruntime-gpu, TensorRT 10.15, torch-tensorrt,
#                                              bitsandbytes, accelerate
# Locks (written by --write-locks, consumed by --from-lock):
#   environment.autovoice-x86-linux-64.lock    conda explicit spec
#   requirements-x86_64.lock.txt               full pip freeze of the env

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

ENV_FILE="$PROJECT_ROOT/environment.autovoice-x86.yml"
ACCEL_REQS="$PROJECT_ROOT/requirements-accel-x86_64.txt"
MODEL_REQS="$PROJECT_ROOT/requirements-models.txt"
TORCH_REQS="$PROJECT_ROOT/requirements-torch-x86_64-cu130.txt"
CONDA_LOCK="$PROJECT_ROOT/environment.autovoice-x86-linux-64.lock"
PIP_LOCK="$PROJECT_ROOT/requirements-x86_64.lock.txt"
TORCH_INDEX="${AUTOVOICE_TORCH_INDEX:-https://download.pytorch.org/whl/cu130}"
ENV_NAME="${AUTOVOICE_ENV_NAME:-autovoice-x86}"

MODE="resolve"
WRITE_LOCKS=0
WITH_ACCEL=1
for arg in "$@"; do
    case "$arg" in
        --from-lock) MODE="lock" ;;
        --write-locks) WRITE_LOCKS=1 ;;
        --no-accel|--no-tensorrt) WITH_ACCEL=0 ;;
        -h|--help) sed -n '2,27p' "$0"; exit 0 ;;
        *) echo "Unknown argument: $arg" >&2; exit 2 ;;
    esac
done

if [[ "$(uname -m)" != "x86_64" ]]; then
    echo "This script targets x86_64; on Jetson Thor use scripts/setup_pytorch_env.sh" >&2
    exit 1
fi
if ! command -v nvidia-smi >/dev/null 2>&1; then
    echo "nvidia-smi not found: install the NVIDIA driver (on WSL2, the Windows driver)" >&2
    exit 1
fi
DRIVER_CUDA="$(nvidia-smi | sed -n 's/.*CUDA Version: *\([0-9]*\)\.\([0-9]*\).*/\1\2/p' | head -1)"
if [[ -z "$DRIVER_CUDA" || "$DRIVER_CUDA" -lt 130 ]]; then
    echo "The NVIDIA driver must support CUDA >= 13.0 for cu130 wheels (nvidia-smi reports: ${DRIVER_CUDA:-unknown})" >&2
    exit 1
fi

CONDA_ROOT="$(conda info --base)"
ENV_PREFIX="$CONDA_ROOT/envs/$ENV_NAME"
PY="$ENV_PREFIX/bin/python"
export PYTHONNOUSERSITE=1
PIP=("$PY" -m pip install --no-user --progress-bar off)

echo "=== AutoVoice x86_64 environment: $ENV_NAME ($MODE) ==="

if [[ ! -x "$PY" ]]; then
    if [[ "$MODE" == "lock" ]]; then
        conda create -y -n "$ENV_NAME" --file "$CONDA_LOCK"
    else
        conda env create -y -n "$ENV_NAME" -f "$ENV_FILE"
    fi
else
    echo "Reusing existing env at $ENV_PREFIX"
fi

if [[ "$MODE" == "lock" ]]; then
    # The lock is a complete freeze, so install it without re-resolving (--no-deps):
    # descript-audiotools' stale protobuf<3.20 pin would otherwise make it
    # unsatisfiable. +cu130 local versions come from the PyTorch index.
    # pip itself is pip-owned (upgraded in resolve mode), so the conda lock lacks it:
    # bootstrap it here; the pip lock then pins the exact version.
    if ! "$PY" -m pip --version >/dev/null 2>&1; then
        "$PY" -m ensurepip --upgrade
    fi
    LOCK_REQS="$PIP_LOCK"
    if [[ "$WITH_ACCEL" == 0 ]]; then
        LOCK_REQS="$(mktemp)"
        grep -viE '^(onnxruntime-gpu|tensorrt|tensorrt[-_]cu13[-_a-z]*|torch[-_]tensorrt|bitsandbytes|accelerate|dllist)==' \
            "$PIP_LOCK" > "$LOCK_REQS"
    fi
    "${PIP[@]}" --no-deps --extra-index-url "$TORCH_INDEX" -r "$LOCK_REQS"
    "${PIP[@]}" --no-deps -e "$PROJECT_ROOT"
else
    # 1. CUDA torch first, from the PyTorch index only (PyPI also hosts 2.11.0 builds,
    #    so mixing indexes here would make the CUDA variant a coin toss).
    "${PIP[@]}" --index-url "$TORCH_INDEX" "$(grep -E '^torch==' "$TORCH_REQS")" "$(grep -E '^torchaudio==' "$TORCH_REQS")"
    "${PIP[@]}" "$(grep -E '^torchcodec==' "$TORCH_REQS")"

    # 2. Everything else under the torch pin.
    export PIP_CONSTRAINT="$TORCH_REQS"
    "${PIP[@]}" --upgrade pip setuptools wheel
    "${PIP[@]}" -r "$PROJECT_ROOT/requirements.txt"
    "${PIP[@]}" flask-swagger-ui pyworld==0.3.5 pystoi pesq local-attention black isort
    "${PIP[@]}" -r "$MODEL_REQS"
    "${PIP[@]}" --no-deps "descript-audiotools==0.7.2" "descript-audio-codec==1.0.0"
    "${PIP[@]}" -e "$PROJECT_ROOT"
    if [[ "$WITH_ACCEL" == 1 ]]; then
        # onnxruntime-gpu and CPU onnxruntime install the same module; keep only the GPU one.
        "$PY" -m pip uninstall -y -q onnxruntime 2>/dev/null || true
        "${PIP[@]}" --extra-index-url "$TORCH_INDEX" -r "$ACCEL_REQS"
    fi
    unset PIP_CONSTRAINT
fi

echo "=== Verifying GPU execution of torch and every installed accelerator ==="
ACCEL_ARGS=()
if [[ "$WITH_ACCEL" == 0 ]]; then
    ACCEL_ARGS+=(--core)
fi
# PATH: torch.compile/triton and pydub need the env's compilers and ffmpeg.
PATH="$ENV_PREFIX/bin:$PATH" "$PY" "$SCRIPT_DIR/verify_gpu_acceleration.py" "${ACCEL_ARGS[@]}"

VERIFY_ARGS=(--require-env)
if [[ "$WITH_ACCEL" == 1 ]]; then
    VERIFY_ARGS+=(--require-tensorrt)
fi
AUTOVOICE_ENV_NAME="$ENV_NAME" "$PY" "$SCRIPT_DIR/verify_dependencies.py" "${VERIFY_ARGS[@]}"

if [[ "$WRITE_LOCKS" == 1 ]]; then
    echo "=== Writing lock files ==="
    conda list -n "$ENV_NAME" --explicit > "$CONDA_LOCK"
    # Pip lock = pip-owned packages only, as name==version. Conda-owned Python
    # packages come from the conda lock; `pip freeze` would record them as
    # `@ file:///home/conda/feedstock_root/...` build paths that exist nowhere else.
    CONDA_OWNED="$(mktemp)"
    conda list -n "$ENV_NAME" --json | "$PY" -c '
import json, sys
for pkg in json.load(sys.stdin):
    if pkg.get("channel") != "pypi":
        print(pkg["name"].lower().replace("_", "-"))' > "$CONDA_OWNED"
    {
        echo "# pip-owned packages of the $ENV_NAME env (x86_64, CUDA 13.0); conda-owned ones"
        echo "# are in environment.autovoice-x86-linux-64.lock. Regenerate with"
        echo "# scripts/setup_x86_env.sh --write-locks; install with --from-lock."
        "$PY" -m pip list --format=freeze --exclude-editable | "$PY" -c '
import sys
owned = set(open(sys.argv[1]).read().split())
for line in sys.stdin:
    if line.split("==")[0].strip().lower().replace("_", "-") not in owned:
        sys.stdout.write(line)' "$CONDA_OWNED"
    } > "$PIP_LOCK"
    rm -f "$CONDA_OWNED"
    if grep -q ' @ ' "$PIP_LOCK"; then
        echo "pip lock contains direct-reference lines; refusing to write a non-portable lock" >&2
        exit 1
    fi
    echo "Wrote $CONDA_LOCK and $PIP_LOCK"
fi

echo "=== Done. Activate with: conda activate $ENV_NAME ==="
