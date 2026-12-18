"""摇杆刻度标定：命令速度 → 实际前进速度 / 摔倒。"""
import numpy as np

from microduck_local import viz_server as V

for cmd in (0.2, 0.3, 0.45, 0.6, 0.8):
    d = V.Duck(f"t{int(cmd*100)}", "cal", lambda o: np.zeros(14, np.float32), seed=1)
    err = d.drive_begin()
    if err:
        print(err)
        break
    start = np.array(d.env.data.qpos[:2], copy=True)
    falls = 0
    for i in range(500):                     # 10 s
        d.drive_step(np.array([cmd, 0.0, 0.0], np.float32))
        falls = d.falls
    q = d.env.data.qpos
    dist = float(np.linalg.norm(np.array(q[:2]) - start))
    print(f"cmd={cmd:.2f}  实际 {dist/10.0:.2f} m/s  偏航 {np.degrees(np.arctan2(*(np.array(q[:2])-start)[::-1])):+.0f}°  "
          f"z={float(q[2]):.3f}  摔={falls}")
    d.drive_end()
