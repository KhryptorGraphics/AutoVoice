#!/bin/bash
# Shared AutoVoice environment bootstrap. Picks per-architecture defaults:
#   aarch64 (Jetson Thor):           env autovoice-thor, CUDA_HOME=/usr/local/cuda-13.0, sm_110
#   x86_64  (RTX 50-series/Blackwell): env autovoice-x86, CUDA from the torch wheels, sm_120
# Every default can be overridden through the matching environment variable.

# Resolve paths before enabling nounset; shell startup hooks such as RVM can
# assume unset variables during `cd` and otherwise poison command substitution.
AUTOVOICE_SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
AUTOVOICE_PROJECT_ROOT="$(cd "$AUTOVOICE_SCRIPT_DIR/.." && pwd)"

set -euo pipefail
AUTOVOICE_ARCH="$(uname -m)"
case "$AUTOVOICE_ARCH" in
    aarch64|arm64)
        AUTOVOICE_PLATFORM_ENV_NAME="autovoice-thor"
        AUTOVOICE_PLATFORM_CUDA_HOME="/usr/local/cuda-13.0"
        AUTOVOICE_PLATFORM_CUDA_ARCH="11.0"
        ;;
    x86_64|amd64)
        AUTOVOICE_PLATFORM_ENV_NAME="autovoice-x86"
        # The cu130 torch wheels bundle the CUDA runtime; a system toolkit is only
        # needed to compile extensions, so use one only if it is installed.
        AUTOVOICE_PLATFORM_CUDA_HOME=""
        for _autovoice_cuda in /usr/local/cuda-13.0 /usr/local/cuda; do
            if [[ -d "$_autovoice_cuda" ]]; then
                AUTOVOICE_PLATFORM_CUDA_HOME="$_autovoice_cuda"
                break
            fi
        done
        AUTOVOICE_PLATFORM_CUDA_ARCH="12.0"
        ;;
    *)
        echo "Unsupported architecture for AutoVoice: $AUTOVOICE_ARCH" >&2
        return 1 2>/dev/null || exit 1
        ;;
esac
AUTOVOICE_ENV_NAME="${AUTOVOICE_ENV_NAME:-$AUTOVOICE_PLATFORM_ENV_NAME}"
if [[ -z "${AUTOVOICE_ENV_PREFIX:-}" ]]; then
    if [[ -n "${AUTOVOICE_PYTHON:-}" && -x "${AUTOVOICE_PYTHON}" ]]; then
        AUTOVOICE_ENV_PREFIX="$(cd "$(dirname "${AUTOVOICE_PYTHON}")/.." && pwd)"
    elif [[ -n "${CONDA_PREFIX:-}" && "${CONDA_DEFAULT_ENV:-}" == "$AUTOVOICE_ENV_NAME" ]]; then
        AUTOVOICE_ENV_PREFIX="${CONDA_PREFIX}"
    else
        AUTOVOICE_ENV_PREFIX="${HOME}/anaconda3/envs/${AUTOVOICE_ENV_NAME}"
    fi
fi
AUTOVOICE_PYTHON_DEFAULT="${AUTOVOICE_ENV_PREFIX}/bin/python"
AUTOVOICE_DATA_DIR="${AUTOVOICE_DATA_DIR:-${DATA_DIR:-${AUTOVOICE_PROJECT_ROOT}/data}}"

autovoice_activate_env() {
    local requested_python="${AUTOVOICE_PYTHON:-$AUTOVOICE_PYTHON_DEFAULT}"

    if [[ -x "$requested_python" ]]; then
        export PYTHON="$requested_python"
    elif command -v conda >/dev/null 2>&1; then
        eval "$(conda shell.bash hook)"
        conda activate "$AUTOVOICE_ENV_NAME"
        export PYTHON="$(command -v python)"
    else
        echo "AutoVoice Python interpreter not found: $requested_python" >&2
        return 1
    fi

    # Env tools (ffmpeg for pydub/torchcodec, sox) must resolve like under `conda activate`.
    export PATH="$(dirname "$PYTHON"):${PATH}"
    export PYTHONNOUSERSITE=1
    export PYTHONPATH="${AUTOVOICE_PROJECT_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"
    local cuda_home="${CUDA_HOME:-$AUTOVOICE_PLATFORM_CUDA_HOME}"
    if [[ -n "$cuda_home" ]]; then
        export CUDA_HOME="$cuda_home"
        export PATH="${CUDA_HOME}/bin:${PATH}"
        export LD_LIBRARY_PATH="${CUDA_HOME}/lib64${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
    fi
    export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-$AUTOVOICE_PLATFORM_CUDA_ARCH}"
}
