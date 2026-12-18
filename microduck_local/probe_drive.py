"""物理遥控的最小闭环测试（不开服务）：造一只鸭子 → 遥控 → 走 10 秒 → 交还。"""
import numpy as np

from microduck_local import viz_server as V

d = V.Duck("t0", "test", lambda o: np.zeros(14, np.float32), seed=0)
print("env:", type(d.env).__name__, "steers:", d.steers())
err = d.drive_begin()
print("drive_begin ->", err)
if err:
    raise SystemExit(1)
print("physics:", d._physics_drive, "| label:", d.label, "| env:", type(d.env).__name__)

start = np.array(d.env.data.qpos[:2], copy=True)
for i in range(500):
    d.drive_step(np.array([0.3, 0.0, 0.0], np.float32))
    if d.falls:
        print(f"fell at step {i}")
        break
q = d.env.data.qpos
print("xy moved:", np.round(np.array(q[:2]) - start, 3), "z:", round(float(q[2]), 3),
      "falls:", d.falls, "speed:", d.forward_speed())

d.drive_step(np.array([0.0, 0.0, 0.0], np.float32))
d.drive_end()
print("after drive_end: physics:", d._physics_drive, "| env:", type(d.env).__name__,
      "| label:", d.label)
