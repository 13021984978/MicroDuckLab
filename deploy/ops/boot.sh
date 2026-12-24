#!/usr/bin/env bash
# 开机引导：DSW 实例启动后把 鸭子实验室 + 训练台 + frp 隧道 拉起来，并挂上看护。
#
# 由 supervisord 调用（见 ops/install-autostart.sh）。要求幂等：重复执行只会
# 把已经在跑的东西跳过去，不会起第二份。
set -uo pipefail
OPS="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUN="$OPS/run"
LOG="$RUN/boot.log"
mkdir -p "$RUN"
log() { printf '%s %s\n' "$(date '+%F %T')" "$*" >> "$LOG"; }

log "boot: start"

# DSW 起来时网络可能还没通；最多等 60 秒再连 frp，避免开局就把 frpc 判死。
[ -f "$RUN/relay.env" ] && source "$RUN/relay.env"
for _ in $(seq 1 30); do
  if [ -n "${RELAY_HOST:-}" ] && timeout 3 bash -c "cat < /dev/null > /dev/tcp/${RELAY_HOST}/${RELAY_PORT:-443}" 2>/dev/null; then
    log "boot: 中继 ${RELAY_HOST}:${RELAY_PORT:-443} 可达"
    break
  fi
  sleep 2
done

bash "$OPS/start-relay.sh" >> "$LOG" 2>&1
log "boot: start-relay 返回 $?"

# 看护：每 20 秒自检 lab / 训练台 / frpc，挂了自动拉起。
if ! pgrep -f "ops/watch-relay.sh" > /dev/null 2>&1; then
  setsid nohup bash "$OPS/watch-relay.sh" > /dev/null 2>&1 &
  log "boot: watchdog started"
else
  log "boot: watchdog already running"
fi

log "boot: done"
