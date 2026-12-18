"""转身刻度：命令 yaw 速率 → 实际转了多少度，会不会摔。"""
import math
import numpy as np

from microduck_local import viz_server as V

for wz in (-1.0, -0.5, 0.5, 1.0):
    d = V.Duck(f"y{int(abs(wz)*10)}", "cal", lambda o: np.zeros(14, np.float32), seed=3)
    if d.drive_begin():
        print("no walker")
        break
    q = d.env.data.qpos
    yaw0 = math.atan2(2 * (q[3] * q[6] + q[4] * q[5]), 1 - 2 * (q[5] ** 2 + q[6] ** 2))
    falls = 0
    for i in range(250):                      # 5 s
        d.drive_step(np.array([0.3, 0.0, wz], np.float32))
        falls = d.falls
    q = d.env.data.qpos
    yaw1 = math.atan2(2 * (q[3] * q[6] + q[4] * q[5]), 1 - 2 * (q[5] ** 2 + q[6] ** 2))
    dyaw = math.degrees(math.atan2(math.sin(yaw1 - yaw0), math.cos(yaw1 - yaw0)))
    print(f"wz={wz:+.1f} rad/s  →  5 s 转了 {dyaw:+.0f}°（{dyaw/5:+.2f} °/s）  z={float(q[2]):.3f}  摔={falls}")
    d.drive_end()
