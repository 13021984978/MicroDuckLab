#!/usr/bin/env bash
# 训练台（training-stack 的 training-studio）：公网主入口。
#
# 监听 127.0.0.1:80 —— ECS 的 frps 把 80 原样转进来，请求带的 Host 是域名，
# 而训练台的 Host 白名单默认只认回环；STUDIO_ALLOWED_HOSTS 把域名和 ECS IP
# 补进去（training_studio/server.py 读它）。它同时把 /lab/ 的查看器静态文件和
# /labapi/* （含 WebSocket）转发给本机的 duck-lab（8788），所以学生只需要一个
# 域名：/ 是训练台，/lab/ 是鸭子实验室。
set -uo pipefail
OPS="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$OPS/env.sh"
RUN="$OPS/run"
STUDIO="$APP_ROOT/training-stack/software/training-studio"
PORT="${STUDIO_PORT:-80}"
# 训练位：14 个座位同时按「开始训练」。每个任务是独立进程，显存按任务数分配，
# 所以教室里每人的并行环境数由 stress/driver 侧传小值（默认 2048 是单任务用的）。
MAX_PARALLEL="${STUDIO_MAX_PARALLEL_RUNS:-14}"
mkdir -p "$RUN"

[ -f "$RUN/relay.env" ] && source "$RUN/relay.env"
# relay.env 先读：它同时决定 Host 白名单和 PY312。DSW 自带的 python3.12 是定制
# glibc 构建，import torch 时找不到系统 libstdc++ —— PY312 写进 relay.env，开机
# 自启（boot.sh 不经过交互 shell）才不会退回那份坏的。
PY312="${PY312:-/etc/dsw/runtime/python_3_12/bin/python3.12}"
export STUDIO_ALLOWED_HOSTS="${DUCK_LAB_PUBLIC_HOST:-},${RELAY_HOST:-}${STUDIO_EXTRA_HOSTS:+,$STUDIO_EXTRA_HOSTS}"
export LAB_BASE="${LAB_BASE:-http://127.0.0.1:$LAB_PORT}"
# 训练子进程靠 `uv run --frozen` 起引擎；uv 装在 ~/.local/bin，而 nohup 继承的
# PATH 里没有它。少了这一行，点「开始训练」直接 409（[Errno 2] 'uv'）。
export PATH="$HOME/.local/bin:$PATH"

if ss -lnt 2>/dev/null | grep -q ":$PORT "; then
  echo "studio: already listening on $PORT"
  exit 0
fi

cd "$STUDIO"
nohup "$PY312" -u run.py --port "$PORT" --max-parallel "$MAX_PARALLEL" >> "$RUN/studio.log" 2>&1 &
echo $! > "$RUN/studio.pid"
# 启动时先跑一次环境探测（要 import torch，约 10 秒）才 bind，2 秒就判死会误报。
for _ in $(seq 1 30); do
  if ss -lnt 2>/dev/null | grep -q ":$PORT "; then
    echo "studio: started on 127.0.0.1:$PORT (pid $(cat "$RUN/studio.pid"))"
    exit 0
  fi
  sleep 1
done
echo "studio: failed to bind :$PORT — see $RUN/studio.log" >&2
exit 1
