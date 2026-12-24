#!/usr/bin/env bash
# Keeps the lab + the frp tunnel alive. Run with: nohup bash watch-relay.sh &
#
# Judged on two DNS-free signals, for the same reason watch-cf.sh is: the lab
# answers on 127.0.0.1 and the frpc process is alive. A public probe through
# the ECS is logged, never acted on — restarting frpc cannot fix an ECS that is
# down, and it would flap on a transient upstream blip.
set -uo pipefail
OPS="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$OPS/env.sh"
RUN="$OPS/run"
LOG="$RUN/watch-relay.log"
[ -f "$RUN/relay.env" ] && source "$RUN/relay.env"

log() { printf '%s %s\n' "$(date '+%F %T')" "$*" >> "$LOG"; }
lab_up() { ss -lnt 2>/dev/null | grep -q ":$LAB_PORT "; }
studio_up() { ss -lnt 2>/dev/null | grep -q ":${STUDIO_PORT:-80} "; }

start_lab() {
  cd "$PROJ"
  nohup "$PY" -u -m microduck_local.viz_server --host 0.0.0.0 --port "$LAB_PORT" \
    >> "$RUN/lab.log" 2>&1 &
  echo $! > "$RUN/lab.pid"
  echo -500 > "/proc/$(cat "$RUN/lab.pid")/oom_score_adj" 2>/dev/null || true
  log "lab started pid $(cat "$RUN/lab.pid")"
  sleep 8
}

start_frpc() {
  nohup /usr/local/bin/frpc -c "$RUN/frpc.toml" > "$RUN/frpc.log" 2>&1 &
  echo $! > "$RUN/frpc.pid"
  log "frpc started pid $(cat "$RUN/frpc.pid")"
}

log "watchdog (relay) started host=${RELAY_HOST:-unset}"
if [ -z "${RELAY_HOST:-}" ] || [ ! -s "$RUN/frpc.toml" ]; then
  log "no RELAY_HOST or no rendered frpc.toml — run start-relay.sh first"
  exit 1
fi

while true; do
  lab_up || { log "lab down"; start_lab; }
  # 公网入口现在是训练台（:80，它再把 /labapi 转给 lab）—— 它挂了同样等于全班离线。
  studio_up || { log "studio down"; bash "$OPS/start-studio.sh" >> "$LOG" 2>&1; }
  if [ -f "$RUN/frpc.pid" ] && kill -0 "$(cat "$RUN/frpc.pid")" 2>/dev/null; then
    :
  else
    log "frpc not running, restarting"
    start_frpc
  fi
  curl -sf -o /dev/null -m 15 "http://${RELAY_HOST}:${RELAY_REMOTE_PORT}/lab/" 2>/dev/null || \
    log "public probe failed via ${RELAY_HOST}:${RELAY_REMOTE_PORT} (frpc alive, left alone)"
  sleep 20
done
