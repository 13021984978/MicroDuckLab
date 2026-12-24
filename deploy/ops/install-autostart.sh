#!/usr/bin/env bash
# 把 boot.sh 注册成 DSW supervisord 的一个程序：实例每次启动都会跑它。
#
# 为什么是 supervisor 而不是 systemd/cron：这个容器 PID 1 是 tini，没有 systemd，
# 也没有 cron；DSW 自己就是靠 supervisord 拉起 jupyter/dsw-agent 的，conf.d 是
# 它留给我们的唯一可靠入口。
set -uo pipefail
OPS="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONF_DIR=/etc/dsw/sys_configs/supervisor/conf.d
CONF="$CONF_DIR/supervisor-microducklab.conf"
mkdir -p "$CONF_DIR"
cat > "$CONF" <<CONF_EOF
; 鸭子实验室：开机自动把 lab(8788) + 训练台(80) + frp 隧道拉起来，并挂上看护。
; boot.sh 幂等（已在跑就跳过），所以 autostart 是安全的；它跑完就退出，
; 之后的存活由 watch-relay.sh 负责，所以 autorestart=false。
[program:microducklab]
command=$OPS/boot.sh
directory=$OPS
autostart=true
autorestart=false
startsecs=0
startretries=3
exitcodes=0
redirect_stderr=true
stdout_logfile=$OPS/run/boot.log
stopasgroup=true
killasgroup=true
CONF_EOF
echo "已写入 $CONF"
SC=/etc/dsw/runtime/bin/supervisorctl
if [ -x "$SC" ]; then
  "$SC" -c /etc/dsw/sys_configs/supervisor.conf reread 2>&1 | tail -2
  "$SC" -c /etc/dsw/sys_configs/supervisor.conf update 2>&1 | tail -2
else
  echo "没有 supervisorctl；配置会在下次 supervisord 启动时生效" >&2
fi
