# Training Stack · GPU 批量训练栈

本目录是 Microduck 的 **GPU 并行强化学习训练栈**（mujoco_warp + rsl_rl / mjlab 1.3.0），
与仓库根目录的 `microduck_local/`（CPU-MuJoCo + Stable Baselines3 实验室）相互独立：

- `microduck_local/`：浏览器查看鸭子、加载已训练 ONNX 策略、旧版 SB3 小训练；普通机器可跑。
- `training-stack/`：从头批量训练策略，**必须有 NVIDIA CUDA GPU**；产出的 ONNX 再放回
  `microduck/policies/` 供实验室加载。

## 目录结构

```
training-stack/
├── LICENSE                 # 上游许可（Apache-2.0 代码；网格模型另见 NOTICE.md）
├── NOTICE.md               # 第三方来源与 CC BY-NC-SA 模型署名
└── software/
    ├── training/           # 训练引擎源码 + 依赖锁
    │   ├── pyproject.toml  # mjlab-microduck 包声明、依赖、torch CUDA 源配置
    │   ├── uv.lock         # 锁定依赖版本（uv sync --frozen 复现）
    │   └── src/mjlab_microduck/
    │       ├── tasks/      # 各任务环境与奖励配置（含闭环磕头 microduck_bow_env_cfg.py）
    │       ├── robot/      # Microduck / HD1910 / XL330 模型几何、MJCF、舵机参数
    │       ├── actuator/   # BAM 执行器适配
    │       ├── train_cli.py# train 入口（含 --hf-jobs 云端提交）
    │       └── hf_jobs.py  # Hugging Face Jobs 提交
    ├── studio/web/         # 训练台复用的三维查看器静态资源（模型网格、vendor 库）
    └── training-studio/    # 训练台服务（后端 + 网页，无构建步骤、不依赖 CDN）
        ├── run.py           # 标准库 HTTP 入口（8094/8093）
        ├── training_studio/ # 配方校验、子进程管理、指标解析、检查点/导出、HTTP 路由
        ├── web/             # 训练台页面与内嵌实验室静态导出
        ├── tests/           # 行为与子进程测试
        ├── docs/            # 设计与验证记录
        ├── scripts/win/     # Windows 启动脚本
        └── state-real/      # 部署/清单模板（runs/ 运行记录不入库）
```

`sibling 约定保持不变`：`training-studio/run.py` 默认从相邻的 `../training` 取引擎根目录，
从 `../studio/web` 取查看器资源；所以 `software/` 下三个目录的相对位置不要拆开。

## 环境要求

- Python **3.12**（`<3.13`，BAM 依赖上限）
- NVIDIA GPU + CUDA 12.9 匹配的驱动；torch 2.9.1+cu128
- Git、[uv](https://docs.astral.sh/uv/)
- 纯 CPU 机器只能跑训练台 `-Demo` 演示模式，不能跑真实批量训练（Warp CPU 后端 1024 环境会极慢）。

## 快速开始（真实训练，Linux / WSL2 / Windows GPU）

```bash
cd software/training
uv sync --frozen --python 3.12

# 先短试跑：64 环境、5 轮迭代，只验证加载/步进/保存链路
uv run --frozen train <任务名> \
  --env.scene.num-envs 64 --agent.max-iterations 5 \
  --agent.logger tensorboard
```

启动训练台（默认 8094）：

```bash
cd software/training-studio
python run.py --port 8094
# 无 GPU 时用演示模式：python run.py --demo --port 8093
```

Windows 一键脚本：`software/training-studio/scripts/win/start-studio.ps1`
（`-Demo` 演示、`-LAN` 教室局域网模式、`-NoLab` 不自动拉起 duck-lab）。

## 不入库的运行时产物

以下内容在本机生成、体积很大，已在根目录 `.gitignore` 中排除，clone 后需要自行重建：

- `software/training/.venv/`：uv 虚拟环境（约 5 GB）
- `software/training/logs/`：rsl_rl 训练日志、PT 检查点、tensorboard 事件
- `software/training-studio/state/`、`state-real/runs/`：训练台运行记录
- `**/__pycache__/`、`node_modules/`、`*.log`

已训练好的策略产物不在这里；实验室加载的 ONNX 存放在仓库根的 `microduck/policies/`。

## 许可与署名

- 代码与配置：Apache-2.0，保留第三方署名。
- 机器人 3D 模型与网格沿用上游 **CC BY-NC-SA** 声明，不因并入本仓库改为 Apache-2.0；
  详见 `NOTICE.md` 与 `software/studio/web/model/NOTICE.md`。
- 上游框架：mjlab 1.3.0、mujoco_warp 3.8.1、Warp 1.12.0、rsl_rl 5.0.1；执行器模型来自 Rhoban/BAM。
