# 在没有独立显卡的 Windows 上运行

这份说明覆盖 `microduck-win` 分支的目标：一台**没有独显的 Windows 机器**能把两套界面跑起来，并用 CPU 完成训练与导出。

## 能做什么、不能做什么

| 能力 | 无独显 Windows | 说明 |
|---|---|---|
| 训练台界面（工作台、动作实验室、模型与成果、鸭子实验室） | 可以 | `start-studio.ps1 -Demo`，只依赖 Python 标准库 |
| 模型包导出 / DLC 打包 / 动作编辑器（MuJoCo 物理） | 可以 | MuJoCo 有 CPU 后端 |
| **duck-lab 的 PPO 训练** | **可以（CPU）** | `--update-device cpu`；2 环境 × 256 步实测通过，产出 `policy.onnx` + `manifest.json` + `deployment-contract.json` |
| duck-viewer 三维界面 | 可以 | Node 20+；WebGL 需要浏览器开启硬件加速（或换 Chrome/Edge） |
| 训练台的**真实训练**（mjlab / mujoco-warp） | **不可以** | 依赖 CUDA；脚本会提前拒绝并提示改用演示模式 + lab 的 CPU 训练 |

实测证据（Linux 上隐藏 CUDA，等价于无 GPU）：

```
CUDA_VISIBLE_DEVICES="" python -m microduck_local.train_behavior stand \
    --run-name cpu-smoke --envs 2 --steps 256 --update-device cpu
→ done: runs/cpu-smoke
→ runs/cpu-smoke/{policy.onnx, manifest.json, deployment-contract.json}
→ 板端导入器校验通过
```

## 一次性准备

1. 安装 [uv](https://docs.astral.sh/uv/) 与 Node 20+。
2. 两个仓库放在**同一层目录**（程序会自动找兄弟目录里的引擎，不再依赖 `/mnt/workspace`）：

```
C:\work\microduck-lab\
C:\work\microduck-replica\
```

3. 部署合同模板：把板端导出的 `deployment-contract.json` 放到
   `microduck-replica\software\training-studio\state-real\deployment-template.json`
   （或用环境变量 `DUCK_DEPLOY_TEMPLATE` 指到别处）。没有模板时导出会明确报错，不会写出半成品。

## 启动

```powershell
# 1) 训练台（无独显就用演示模式）
powershell -ExecutionPolicy Bypass -File software\training-studio\scripts\win\start-studio.ps1 -Demo

# 2) duck-lab（Python 服务，8788）
powershell -ExecutionPolicy Bypass -File scripts\win\start-lab.ps1

# 3) duck-viewer（三维界面，63317）
powershell -ExecutionPolicy Bypass -File scripts\win\start-viewer.ps1
```

训练台左侧「鸭子实验室」会自动读取 lab 与 viewer 的地址；本机直连时也可直接开
`http://127.0.0.1:63317/?lab=127.0.0.1:8788`。

## 这条分支改了什么

- **路径**：训练台的隧道日志、lab 的共享设备文件、MuJoCo 场景 XML、引擎目录、部署模板
  全部改为「环境变量优先，其次相对仓库定位」，去掉了写死的 `/mnt/workspace/...`。
- **设备**：lab 在 `torch.cuda.is_available()` 为假时把 `cuda` 自动降级为 `cpu`，
  界面不会再谎报 GPU；训练台真实模式在启动前就检查 CUDA 并给出可操作的提示。
- **平台**：新增 `scripts\win\*.ps1`；lab 里只有一处 `os.kill(SIGTERM)`，Windows 下等价可用。
- **导出**：lab 训练结束自动产出板端三件套（与训练台同一套模板继承规则）。

## 已知限制

- Windows 下未实测（本分支的开发机是 Linux）；上面三条路径改动都是静态可验证的，但 PowerShell 脚本与 `uv sync` 在 Windows 的首次安装仍需在你机器上跑一遍。
- 真实训练（mjlab）仍需要 NVIDIA GPU；这是上游 `mujoco-warp` 的限制，不是封装问题。
- lab 训练产出的 `task` 默认沿用模板里的任务名，需要正确槽位时用
  `python -m microduck_local.deploy_bundle <run_dir> --task Mjlab-StandUp-Flat-MicroDuck --slot stand`。