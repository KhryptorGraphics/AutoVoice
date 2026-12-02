#!/bin/bash
# AutoVoice test runner
# Usage: ./run_tests.sh [mode]
# Modes: smoke, fast, all, coverage, coverage_remaining, cuda

# Interpreter: $AUTOVOICE_PYTHON, else the canonical env for this architecture
# (autovoice-thor on aarch64, autovoice-x86 on x86_64; see scripts/common_env.sh).
# Fails instead of falling back to whatever python is on PATH.

set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

source "$SCRIPT_DIR/scripts/common_env.sh"
if ! autovoice_activate_env; then
    echo "AutoVoice env '$AUTOVOICE_ENV_NAME' not found; create it (scripts/setup_x86_env.sh" \
         "on x86_64, scripts/setup_pytorch_env.sh on Jetson) or set AUTOVOICE_PYTHON." >&2
    exit 1
fi
echo "Using $PYTHON"

export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1

MODE="${1:-fast}"

case "$MODE" in
    smoke)
        echo "Running smoke tests..."
        python -m pytest tests/ -m smoke -v --tb=short
        ;;
    fast)
        echo "Running fast tests (excluding slow)..."
        python -m pytest tests/ -m "not slow and not very_slow" -v --tb=short
        ;;
    all)
        echo "Running all tests..."
        python -m pytest tests/ -v --tb=short
        ;;
    coverage)
        echo "Running tests with coverage..."
        python -m coverage erase
        python -m coverage run -m pytest -p no:cov tests/ -v
        python -m coverage report -m
        python -m coverage html
        echo "Coverage report: htmlcov/index.html"
        ;;
    coverage_remaining)
        echo "Running remaining-module coverage gate..."
        python scripts/run_remaining_module_coverage.py
        ;;
    cuda)
        echo "Running CUDA tests..."
        python -m pytest tests/ -m cuda -v --tb=short
        ;;
    *)
        echo "Usage: $0 {smoke|fast|all|coverage|coverage_remaining|cuda}"
        exit 1
        ;;
esac
