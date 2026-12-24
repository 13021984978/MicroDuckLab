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
mkdir -p ops/run                      # 运行时目录（pid/日志），不入库
cp deploy/ops/relay.env.example ops/run/relay.env
$EDITOR ops/run/relay.env             # 填 RELAY_HOST（ECS 公网 IP）与 RELAY_TOKEN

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

### DSW 实例（当前用法）

容器 PID 1 是 `tini`，没有 systemd 也没有 cron；DSW 自己用 supervisord 拉起
jupyter/dsw-agent。`install-autostart.sh` 往
`/etc/dsw/sys_configs/supervisor/conf.d/` 写一个 `[program:microducklab]`，
实例每次启动都会执行 `boot.sh`：

```bash
bash deploy/ops/install-autostart.sh
/etc/dsw/runtime/bin/supervisorctl -c /etc/dsw/sys_configs/supervisor.conf status | grep microduck
```

### 普通 Linux 服务器

用 systemd 即可（`boot.sh` 是幂等的，重复执行只会跳过已在跑的组件）：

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

## 换机器 / 换 IP 时只改一处

所有地址都从 `ops/run/relay.env` 的 `RELAY_HOST` 来（frpc 配置由
`start-relay.sh` 每次现渲染，白名单同步追加）。ECS 的公网 IP 变了：

```bash
sed -i 's/^RELAY_HOST=.*/RELAY_HOST=<新 IP>/' ops/run/relay.env
bash deploy/ops/start-relay.sh
```

## 排障

| 症状 | 看这里 |
| --- | --- |
| 页面能开、数据全空 / `/labapi` 403 | `DUCK_LAB_ALLOWED_ORIGINS` 少了自己的 IP 或域名 |
| 训练台 403 `Host 不被允许` | `STUDIO_ALLOWED_HOSTS`（`start-studio.sh` 自动带 `RELAY_HOST`，临时域名用 `STUDIO_EXTRA_HOSTS`） |
| 训练台 `ready:false` | `curl 127.0.0.1/api/environment`，多半是没 `uv sync` 或 CUDA 不可见 |
| 点「开始训练」报 `[Errno 2] 'uv'` | 训练台的 PATH 里没有 `~/.local/bin`（`start-studio.sh` 已处理） |
| 全班突然「离线」 | `ops/run/watch-relay.log` + `ops/run/lab.log` 尾部的 traceback |
| frpc `login to server failed` | ECS 挂了或安全组没放行 443；看护只记日志、不重启 ECS |

日志都在 `ops/run/`：`lab.log`、`studio.log`、`frpc.log`、`watch-relay.log`、`boot.log`。
