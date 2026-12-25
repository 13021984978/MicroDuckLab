#!/usr/bin/env bash
# Starts the lab (if needed) and the frp client that publishes 8788 on the ECS.
#
# Why frp and not an inbound rule: this container has no inbound public path at
# all (the public gateway is SNAT-only, measured 2026-12-18 — every port on the
# egress IP times out and eth1 sees no inbound SYN). frp uses the one thing the
# pod DOES have, an outbound connection, and reverses the direction: the ECS
# dials back through the tunnel it established.
#
# Config lives in ops/run/relay.env (host + token); the rendered client config
# is written fresh on every start so the file on disk never disagrees with the
# env that produced it.
set -uo pipefail
OPS="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$OPS/env.sh"
RUN="$OPS/run"
mkdir -p "$RUN"
[ -f "$RUN/relay.env" ] && source "$RUN/relay.env"
# 浏览器发来的 Origin 是公网 IP，lab 自己的白名单必须认识它，否则 /labapi 与
# /ws 一律 403（页面能开、数据全空）。IP 换过一次，所以这里跟着 relay.env 走。
if [ -n "${RELAY_HOST:-}" ]; then
  case ",$DUCK_LAB_ALLOWED_ORIGINS," in
    *",$RELAY_HOST,"*) ;;
    *) export DUCK_LAB_ALLOWED_ORIGINS="$DUCK_LAB_ALLOWED_ORIGINS,$RELAY_HOST" ;;
  esac
fi

if [ -z "${RELAY_HOST:-}" ]; then
  echo "relay: RELAY_HOST is empty — put the ECS public IP in $RUN/relay.env" >&2
  exit 1
fi
if [ -z "${RELAY_TOKEN:-}" ]; then
  echo "relay: RELAY_TOKEN is empty in $RUN/relay.env" >&2
  exit 1
fi

if ! ss -lnt 2>/dev/null | grep -q ":$LAB_PORT "; then
  cd "$PROJ"
  nohup "$PY" -u -m microduck_local.viz_server --host 0.0.0.0 --port "$LAB_PORT" \
    >> "$RUN/lab.log" 2>&1 &
  echo $! > "$RUN/lab.pid"
  echo "lab: started on 0.0.0.0:$LAB_PORT (pid $(cat "$RUN/lab.pid"))"
  # 内存不够时让内核先杀训练子进程，别杀整个实验室（lab 的 RSS 最大，最容易被挑中）。
  echo -500 > "/proc/$(cat "$RUN/lab.pid")/oom_score_adj" 2>/dev/null || true
else
  echo "lab: already listening on $LAB_PORT"
fi

# The tunnel's local port is the training studio when a studio is installed
# (it serves /lab/ itself and proxies /labapi to the lab above), and the lab
# directly on a bare checkout. Start whichever one the tunnel points at.
if [ "${RELAY_LOCAL_PORT:-$LAB_PORT}" != "$LAB_PORT" ]; then
  bash "$OPS/start-studio.sh" || echo "studio: 未启动；公网 / 会打不开" >&2
fi

cat > "$RUN/frpc.toml" <<EOF
serverAddr = "$RELAY_HOST"
serverPort = $RELAY_PORT
auth.method = "token"
auth.token = "$RELAY_TOKEN"
log.to = "$RUN/frpc.log"
log.level = "info"
log.maxDays = 3

[[proxies]]
name = "ducklab"
type = "tcp"
localIP = "127.0.0.1"
localPort = $RELAY_LOCAL_PORT
remotePort = $RELAY_REMOTE_PORT
EOF
chmod 600 "$RUN/frpc.toml"

# 去重看"有没有进程在用这个配置文件"，不是 pid 文件：pid 文件被删/残留时会再起
# 一个 frpc，两个客户端抢同一个代理名，服务端只回 `proxy [ducklab] already exists`，
# 浏览器侧表现就是"连不上"（2026-12-25 现场出现过 8 个 frpc 抢一个名字）。
_dup=""
for _p in /proc/[0-9]*; do
  [ -r "$_p/cmdline" ] || continue
  if tr '\0' ' ' < "$_p/cmdline" 2>/dev/null | grep -q "frpc .*$RUN/frpc.toml"; then
    _dup="${_p#/proc/}"
  fi
done
if [ -n "$_dup" ]; then
  echo "$_dup" > "$RUN/frpc.pid"
  echo "frpc: already running (pid $_dup)"
else
  nohup /usr/local/bin/frpc -c "$RUN/frpc.toml" > "$RUN/frpc.log" 2>&1 &
  echo $! > "$RUN/frpc.pid"
  echo "frpc: started (pid $(cat "$RUN/frpc.pid")) -> $RELAY_HOST:$RELAY_PORT"
fi

for _ in $(seq 1 20); do
  if grep -q "start proxy success" "$RUN/frpc.log" 2>/dev/null; then
    echo "relay: tunnel up"
    echo
    echo "public page: http://$RELAY_HOST/       训练台"
    echo "             http://$RELAY_HOST/lab/   鸭子实验室"
    if [ -n "${DUCK_LAB_PUBLIC_HOST:-}" ]; then
      echo "       also: http://$DUCK_LAB_PUBLIC_HOST/   (域名，备用)"
    fi
    exit 0
  fi
  sleep 1
done

echo "relay: no 'start proxy success' yet — see $RUN/frpc.log" >&2
exit 1
