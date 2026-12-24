#!/usr/bin/env bash
# Stops the lab and the tunnel started by start-public.sh.
set -uo pipefail
RUN="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/run"
for name in tunnel ssh studio frpc lab; do
  pid="$RUN/$name.pid"
  if [ -f "$pid" ] && kill -0 "$(cat "$pid")" 2>/dev/null; then
    kill "$(cat "$pid")" && echo "$name: stopped (pid $(cat "$pid"))"
  fi
  rm -f "$pid"
done
