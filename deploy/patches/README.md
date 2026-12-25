# 2026-12-25 渲染修复：4 只顺、5 只卡死

`git apply deploy/patches/2026-12-25-classroom-fixes.patch` 即可。5 个文件、184 行，
没有任何机器相关的绝对路径。

> 模型包下载那批 bug（导出传 label、`Content-Disposition` 中文名 500、部署合同模板
> 路径）已由上游 `b341b5c` / `b6aa94e` 修掉，本补丁**不含**那部分，只带渲染与运维。

## 1. 现象与实测

| 任务数 | 鸭子数 | `/seats` 延迟 | 座位帧率 | 实验室 CPU |
| --- | --- | --- | --- | --- |
| 0 | 1 | 0.6 ms | 25.0 fps | ~0% |
| 4 | 5 | 0.7 ms | 12.5 fps | 12% |
| 5 | 9 | **1723 ms** | **2.2 fps** | **115%** |
| 停止后 | 1 | 1557 ms | 62 fps | 99%（仍在空转） |

分界线正好在"第 5 只鸭子"，与核数无关（8 核和 32 核表现一致）。

## 2. 根因

`Duck.pose_payload()` 每帧、每只鸭子都要调 `_scene_to_env()` 把身体顺序映射到
`GET /scene` 的 body 顺序；而 `_scene_to_env` 是 `@lru_cache(maxsize=4)`，
**key 是鸭子各自的 `MjModel`**。第 5 只鸭子进来就把缓存挤爆，于是每帧每只鸭子都
重新 `MjSpec.from_file()` + `compile()` 整个 MJCF（单次 163 ms）。

第二个坑：循环收尾是 `next_t += 1/50; await sleep(max(0, next_t - now))`。某轮一旦
超时，`next_t` 永远落在 `now` 之后，`sleep` 变 0 —— 空转追帧，CPU 打满、帧更慢，
任务停了也回不来。

## 3. 改动

| 文件 | 改动 |
| --- | --- |
| `world/compose.py` | `scene_model()` 加 `@functools.lru_cache(maxsize=1)`：编译结果全进程共享（所有调用方只读模型，`MjData` 各自分配）。163 ms → 0.0002 ms/次 |
| `viz_server.py` | `_scene_to_env` 的 `lru_cache(maxsize=4)` → `32`，14 只鸭子不再互相驱逐 |
| `viz_server.py` | lab_loop 里鸭子 > 4 时按序号错峰（`(tick + _slot) & 1`）：每 tick 只步进一半，单轮同步耗时减半；广播本来就是 25 Hz |
| `viz_server.py` | lab_loop 落后超过一整帧就把 `next_t` 重置为 `now`，丢欠账而不空转追帧 |
| `viz_server.py` | 训练子进程 spawn 后 `nice 10`（`MICRODUCK_TRAINER_NICE`）：实验室循环与推帧优先 |
| `deploy/ops/env.sh` | 钉住 `MICRODUCK_BASE_ENVS=2`：env 预算按核数算（32 核 → 149 env），不设上限时单任务会分到 10–18 env，14 座位 ≈ 116 env ≈ 35 核 > 32 核 |
| `deploy/ops/start-studio.sh` | `PY312` 改为 `source relay.env` 之后再取（否则开机自启会退回 DSW 那份缺 libstdc++ 的 python） |
| `deploy/ops/start-relay.sh` | frpc 去重按 `/proc/*/cmdline`，不再只看 pid 文件（pid 文件丢失时会起多个 frpc 抢同一个代理名，浏览器侧表现为"连不上"） |

## 4. 另一台服务器上的操作

```bash
cd <仓库根>
git apply deploy/patches/2026-12-25-classroom-fixes.patch
# 前端若要一起更新（导出按钮的修复在上游，这里只是重建产物）
cd duck-viewer && DUCK_VIEWER_BASE_PATH=/lab npm run build && cd ..
rm -rf training-stack/software/training-studio/web/lab
cp -a duck-viewer/out training-stack/software/training-studio/web/lab
bash deploy/ops/stop-public.sh && bash deploy/ops/boot.sh
```

验证：`curl -s -o /dev/null -w '%{http_code}\n' http://<IP>/lab/` 应为 200；
起 5 个任务后 `/seats` 仍是毫秒级、座位帧率 ~12.5 fps。

## 5. 仍然没解决的

`lab_loop` 是单线程，`d.tick()`（ONNX 推理 + `mj_step` + 拼 payload）全在一个线程里，
受 GIL 限制 —— 这是"加核也没用"的根。错峰只是把成本摊开。要按核数真正扩展，得把
受训鸭子的预览推理挪回训练子进程，或用 `mujoco_warp`/MJX 批处理。
