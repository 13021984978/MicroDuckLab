#!/usr/bin/env bash
# Runs the lab in the foreground on 0.0.0.0:8788. Ctrl-C stops it.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
cd "$PROJ"
exec "$PY" -u -m microduck_local.viz_server --host 0.0.0.0 --port "$LAB_PORT"
