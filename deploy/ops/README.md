# deploy/ops — 课堂部署脚本

一套把 **鸭子实验室（microduck_local, :8788）**、**训练台（training-stack, :80）** 和
**公网中继（frpc → ECS）** 拉起来并看护住的脚本。全部只用 bash + 常见系统工具，
没有 Python 依赖；`uv` / `python3.12` 只被它们拉起的服务用到。

## 目录

| 文件 | 作用 |
| --- | --- |
| `env.sh` | 共享环境：仓库路径（按脚本位置推导）、端口、跨域白名单 |
| `start-lab.sh` | 前台起实验室（调试用，Ctrl-C 停） |
| `start-studio.sh` | 起训练台（`path` 里带上 `uv`、Host 白名单、30 秒绑定等待） |
| `start-relay.sh` | 依次起 lab → 训练台 → frpc，打印公网地址 |
| `stop-public.sh` | 停 studio / frpc / lab |
| `watch-relay.sh` | 每 20 秒自检三层，挂了自动拉起，记 `run/watch-relay.log` |
| `boot.sh` | 开机引导：等网络 → `start-relay.sh` → 挂看护（幂等） |
| `install-autostart.sh` | 把 `boot.sh` 注册进 **DSW 的 supervisord**（见下） |
| `relay.env.example` | 中继配置模板（复制成 `run/relay.env` 再填） |

## 首次部署

```bash
# 1) 依赖（两个组件各自的 venv，详见仓库根 README / 部署说明）
#    microduck_local: python3.12 -m venv .venv && pip install mujoco sb3 torch fastapi ...
#    training-stack:  curl -fsSL https://astral.sh/uv/install.sh | sh
#                     cd training-stack/software/training && uv sync --frozen --python 3.12

# 2) 中继配置
mkdir -p deploy/ops/run               # 运行时目录（pid/日志/relay.env），不入库
cp deploy/ops/relay.env.example deploy/ops/run/relay.env
chmod 600 deploy/ops/run/relay.env
$EDITOR deploy/ops/run/relay.env      # 填 RELAY_HOST（ECS 公网 IP）与 RELAY_TOKEN

# 3) 起服务
bash deploy/ops/start-relay.sh
#   public page: http://<ECS IP>/       训练台
#                http://<ECS IP>/lab/   鸭子实验室

# 4) 挂看护（挂了自动拉起）
setsid nohup bash deploy/ops/watch-relay.sh > /dev/null 2>&1 &
```

`RELAY_HOST` 会在 `start-relay.sh` 里被自动追加进 `DUCK_LAB_ALLOWED_ORIGINS`——
浏览器发来的 `Origin` 是公网 IP，lab 的白名单不认识它就会对 `/labapi`、`/ws`
一律回 403（页面能开、数据全空）。

## 开机自启

容器 PID 1 是 `tini`，没有 systemd 也没有 cron；DSW 自己用 supervisord 拉起
jupyter/dsw-agent。所以「开机自启」要分两层看。

### ⚠️ 关键事实：`/etc/dsw/sys_configs` 每次实例重启都会被 DSW 重置

`install-autostart.sh` 写的
`/etc/dsw/sys_configs/supervisor/conf.d/supervisor-microducklab.conf`
**不在**持久层里。实例一重启，这个文件连同登记一起消失，服务不会自己起来
（2026-12-25 实测：重启后 `supervisorctl status | grep microduck` 无输出、
`ss -lnt` 里 8788/80 都没有、frpc 没在跑，而仓库和 `/usr/local/bin/frpc` 都还在）。
换 systemd 也一样不行——这个容器里根本没有 systemd。

可靠程度排序：

| 方案 | 谁在什么时候触发 | 持久性 |
| --- | --- | --- |
| **DSW 控制台「启动命令」**（推荐，唯一真正「开机即跑」的） | 实例启动时由 DSW 执行 | 存在实例配置里，重启不丢 |
| `install-autostart.sh` 注册进 supervisord | 下次 supervisord 启动时 | 只到本次实例生命周期 |
| `/etc/profile.d/ducklab-boot.sh`（登录自愈钩子） | 任意登录 shell（开终端、ssh、JupyterLab terminal） | rootfs 持久（与 `/usr/local/bin/frpc` 同级），但**没人登录就不会触发** |

### 推荐：控制台「启动命令」填一行

```bash
bash /mnt/workspace/MicroDuckLab-git/deploy/ops/install-autostart.sh && bash /mnt/workspace/MicroDuckLab-git/deploy/ops/boot.sh
```

前半句顺手把 supervisor 登记补回来（这样即使 `watch-relay.sh` 被杀了，
supervisord 也认得这个程序）；后半句等网络 → 起三层服务 → 挂看护。
`boot.sh` 幂等，多触发几次不会起重复进程。

### 手工/兜底

```bash
bash deploy/ops/install-autostart.sh   # 写 conf.d（并自动补 profile.d 钩子）
bash deploy/ops/boot.sh                # 立刻拉起
```

`install-autostart.sh` 会检查 `/etc/profile.d/ducklab-boot.sh`，没有就补一份：
任何登录 shell 发现 8788 没在听时，后台重新登记并跑 `boot.sh`。

### 验证

```bash
# 1) supervisord 认不认这个程序。EXITED 是正常的：boot.sh 是一次性任务，跑完
#    就退出，存活由 watch-relay.sh 负责；exitcodes=0 所以不算失败。
/etc/dsw/runtime/bin/supervisorctl -c /etc/dsw/sys_configs/supervisor.conf status microducklab

# 2) 三层都在？（两行：0.0.0.0:8788 和 127.0.0.1:80）
ss -lnt | grep -E ':8788|:80 '
pgrep -fa 'watch-relay|frpc|viz_server'

# 3) 公网
curl -o /dev/null -w '%{http_code}\n' http://<RELAY_HOST>/
curl -o /dev/null -w '%{http_code}\n' http://<RELAY_HOST>/lab/

# 4) 引导日志
tail -20 deploy/ops/run/boot.log
```

### 普通 Linux 服务器

用 systemd 即可（`boot.sh` 幂等，重复执行只会跳过已在跑的组件）：

```ini
# /etc/systemd/system/microducklab.service
[Unit]
Description=Microduck Lab (lab + training studio + frp relay)
After=network-online.target
Wants=network-online.target

[Service]
Type=oneshot
RemainAfterExit=yes
ExecStart=/opt/MicroDuckLab/deploy/ops/boot.sh

[Install]
WantedBy=multi-user.target
```

```bash
sudo systemctl daemon-reload && sudo systemctl enable --now microducklab
```

## 运行时目录 `deploy/ops/run/`

pid、日志、渲染出的 `frpc.toml`、`relay.env` 全在这里（`.gitignore` 的
`deploy/ops/run/`）。路径都由脚本位置推导，**仓库搬到哪里都直接能跑**，
只要 `relay.env` 里填好中继地址：

```bash
mkdir -p deploy/ops/run
cp deploy/ops/relay.env.example deploy/ops/run/relay.env && chmod 600 deploy/ops/run/relay.env
$EDITOR deploy/ops/run/relay.env
```

`run/` 必须存在——supervisord 拒绝 `stdout_logfile` 指向不存在的目录
（`CANT_REREAD: The directory named as part of the path ... does not exist`），
`install-autostart.sh` 已自动 `mkdir -p`。

## 换机器 / 换 IP 时只改一处

所有地址都从 `deploy/ops/run/relay.env` 的 `RELAY_HOST` 来（frpc 配置由
`start-relay.sh` 每次现渲染，白名单同步追加）。ECS 的公网 IP 变了：

```bash
sed -i 's/^RELAY_HOST=.*/RELAY_HOST=<新 IP>/' deploy/ops/run/relay.env
bash deploy/ops/start-relay.sh
```

## 排障

| 症状 | 看这里 |
| --- | --- |
| 页面能开、数据全空 / `/labapi` 403 | `DUCK_LAB_ALLOWED_ORIGINS` 少了自己的 IP 或域名 |
| 左上角一直「离线」，鸭子却在动 | WebSocket 握手被 lab 判 403（`close(1008)`）：握手一定带 `Origin`，白名单不认就关。`env.sh` 现在会从 `run/relay.env` 自动补 `RELAY_HOST`，改完要**连看护一起重启**（`pkill -f watch-relay` 后 `bash deploy/ops/boot.sh`），否则旧看护用老环境重启 lab |
| 训练台 403 `Host 不被允许` | `STUDIO_ALLOWED_HOSTS`（`start-studio.sh` 自动带 `RELAY_HOST`，临时域名用 `STUDIO_EXTRA_HOSTS`） |
| 训练台 `ready:false` | `curl 127.0.0.1/api/environment`，多半是没 `uv sync` 或 CUDA 不可见 |
| 点「开始训练」报 `[Errno 2] 'uv'` | 训练台的 PATH 里没有 `~/.local/bin`（`start-studio.sh` 已处理） |
| 全班突然「离线」 | `deploy/ops/run/watch-relay.log` + `lab.log` 尾部的 traceback |
| 实例重启后全班连不上 | 开机自启没生效，见上「⚠️ 关键事实」；`bash deploy/ops/boot.sh` 立刻恢复 |
| frpc `login to server failed` | ECS 挂了或安全组没放行 443；看护只记日志、不重启 ECS |

日志都在 `deploy/ops/run/`：`lab.log`、`studio.log`、`frpc.log`、`watch-relay.log`、`boot.log`。
