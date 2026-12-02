#!/usr/bin/env bash
# Start the AutoVoice server with a persisted Flask secret.
#
# create_app() requires the Flask secret via the AUTOVOICE_SECRET_FLASK_SECRET_KEY
# env var (it is not read from any repo file). Launching main.py directly without
# it aborts with SecretError. This wrapper persists a key to
# $AUTOVOICE_DATA_DIR/flask_secret.key (common_env.sh: AUTOVOICE_DATA_DIR, else
# DATA_DIR, else the gitignored repo data/) and exports it, so restarts are
# reliable. Rotating the key only resets Flask sessions; JWT auth uses the
# separate data/jwt.secret.
#
# Usage:  scripts/start_autovoice.sh            # foreground
#         nohup scripts/start_autovoice.sh &    # background
# Overrides: AUTOVOICE_PYTHON / AUTOVOICE_ENV_NAME, AUTOVOICE_HOST, AUTOVOICE_PORT,
#            AUTOVOICE_DATA_DIR / DATA_DIR
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck source=common_env.sh
source "$REPO/scripts/common_env.sh"   # per-arch env: autovoice-thor / autovoice-x86
autovoice_activate_env
PY="$PYTHON"
HOST="${AUTOVOICE_HOST:-0.0.0.0}"
PORT="${AUTOVOICE_PORT:-10600}"
# Same data dir the rest of the tooling uses; a relative DATA_DIR resolves from $REPO (cd below).
KEYFILE="$AUTOVOICE_DATA_DIR/flask_secret.key"

cd "$REPO"
mkdir -p "$(dirname "$KEYFILE")"
if [ ! -s "$KEYFILE" ]; then
  # Path via argv (any characters are safe); umask keeps the key private from creation.
  (umask 077 && PYTHONNOUSERSITE=1 "$PY" -c \
    "import secrets, sys; open(sys.argv[1], 'w').write(secrets.token_urlsafe(48))" "$KEYFILE")
  chmod 600 "$KEYFILE"
  echo "start_autovoice: generated new Flask secret at $KEYFILE"
fi

export AUTOVOICE_SECRET_FLASK_SECRET_KEY="$(cat "$KEYFILE")"
export PYTHONNOUSERSITE=1
echo "start_autovoice: launching on ${HOST}:${PORT} (python: ${PY})"
exec "$PY" main.py --host "$HOST" --port "$PORT"
