#!/usr/bin/env bash
# Shared environment for the Microduck lab deployment (GitHub repo layout).
# 本文件放在 <仓库>/deploy/ops/ —— 仓库位置由脚本自身推导，不写死机器路径。
OPS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
APP_ROOT="$(cd "$OPS_DIR/../.." && pwd)"
PROJ="$APP_ROOT/microduck_local"
PY="$PROJ/.venv/bin/python"

export MICRODUCK_RUNS_DIR="$PROJ/runs"
export MICRODUCK_RL_DIR="$APP_ROOT/microduck_rl"
export MICRODUCK_TRAIN_DEVICE=cuda
# Public tunnel host (any *.trycloudflare.com subdomain).
export DUCK_LAB_ALLOWED_ORIGINS=trycloudflare.com,lhr.life,serveousercontent.com,serveo.net
export DUCK_LAB_ALLOW_LAN=1
# Fixed host of the named Cloudflare tunnel (`lab.microducklab.xin`). Empty
# until the tunnel exists. When set it joins the CORS allow-list above: the
# browser sends that Origin and ORIGIN_PATTERN is built at import time, so the
# backend has to be restarted for a change here to take effect.
DUCK_LAB_PUBLIC_HOST="${DUCK_LAB_PUBLIC_HOST:-}"     # 域名；留空则只用 IP
if [ -n "$DUCK_LAB_PUBLIC_HOST" ]; then
  DUCK_LAB_ALLOWED_ORIGINS="$DUCK_LAB_ALLOWED_ORIGINS,$DUCK_LAB_PUBLIC_HOST"
  export DUCK_LAB_ALLOWED_ORIGINS
fi

# The ECS relay serves the same lab on a bare IP (port 80) for the window where
# the domain still points at Cloudflare, and as the classroom entry if the
# domain is ever unavailable. An IP origin has to be named literally — no
# suffix match reaches it.
DUCK_LAB_RELAY_ORIGIN="${DUCK_LAB_RELAY_ORIGIN:-}"   # 留空：由 relay.env 的 RELAY_HOST 补进白名单
if [ -n "$DUCK_LAB_RELAY_ORIGIN" ]; then
  DUCK_LAB_ALLOWED_ORIGINS="$DUCK_LAB_ALLOWED_ORIGINS,$DUCK_LAB_RELAY_ORIGIN"
  export DUCK_LAB_ALLOWED_ORIGINS
fi

# 中继配置只写一份：run/relay.env（RELAY_HOST / RELAY_TOKEN / 端口）。在这里就
# source 进来，是因为白名单必须认识公网 host —— 浏览器给 WebSocket 握手总会带
# Origin，lab 的 origin_allowed() 不认就 close(1008)，页面左上角直接显示「离线」
# （而 HTTP 同源 GET 不带 Origin，所以数据看着还是好的）。
#
# 之前这段追加只写在 start-relay.sh 里：一旦 watch-relay.sh 把 lab 重启（崩溃、
# 内存压力、手动 kill），新进程的白名单就少了公网 IP，全班立刻「离线」。
RELAY_ENV="$OPS_DIR/run/relay.env"
if [ -f "$RELAY_ENV" ]; then
  # shellcheck disable=SC1090
  . "$RELAY_ENV"
fi
if [ -n "${RELAY_HOST:-}" ]; then
  case ",$DUCK_LAB_ALLOWED_ORIGINS," in
    *",$RELAY_HOST,"*) ;;
    *) DUCK_LAB_ALLOWED_ORIGINS="$DUCK_LAB_ALLOWED_ORIGINS,$RELAY_HOST"
       export DUCK_LAB_ALLOWED_ORIGINS ;;
  esac
fi

export LAB_PORT=8788

# 课堂并发策略。默认值 = 每个任务吃满 32 env（一次只能跑 1 个任务）。
# 想让 14 个座位都同时持有训练任务，必须把单任务 env 压小：
#   MICRODUCK_FAIR_DIV=8   → 新任务只拿 free//8，给还没按下按钮的座位留位置
#   MICRODUCK_MIN_JOB_ENVS=2 → 允许最小 2 env 的任务（8 是出厂下限）
# 代价是每个任务慢 16 倍左右：总计算量不变，只是分法不同。
export MICRODUCK_FAIR_DIV="${MICRODUCK_FAIR_DIV:-8}"
# 单任务 env 上限。env 预算按核数算（32 核 → 149 env），FAIR_DIV 只表示"假设几个
# 座位在平分"，不设上限时扩容后每个任务反而分到 10-18 env：实测 0.30 核/env，
# 14 个座位 ≈ 116 env ≈ 35 核 > 32 核 —— 50 Hz 主循环被饿死，页面 98% CPU 卡住。
# BASE_ENVS 就是 /teach 里 min(BASE_ENVS, free//FAIR_DIV) 那一层的上限。
export MICRODUCK_BASE_ENVS="${MICRODUCK_BASE_ENVS:-2}"
export MICRODUCK_MIN_JOB_ENVS="${MICRODUCK_MIN_JOB_ENVS:-2}"

# The Cloudflare dashboard shows a whole command line (`cloudflared.exe service
# install <token>` or `... tunnel run --token <token>`), not a bare token, and
# copying that line is what an operator actually does. Accept either form: take
# whatever follows `--token ` / `service install `, else the file as-is. Trailing
# whitespace and CRLF from a Windows copy must not reach argv.
cf_token_from() {
  local raw
  raw="$(tr -d '\r\n' < "$1" 2>/dev/null)"
  [ -n "$raw" ] || return 1
  raw="${raw##*--token }"
  raw="${raw##*service install }"
  printf '%s' "${raw%% *}"
}
