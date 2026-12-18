"""能不能用 replica 的 velocity 策略在走 env 里真物理走路？

twist_cmd 直接当摇杆：给定前进速度，看 10 秒走出多少米、有没有摔。
"""
import sys
import numpy as np

from microduck_local.walk_env import MicroduckWalkEnv
from microduck_local.viz_server import _onnx_infer

path = sys.argv[1]
vx = float(sys.argv[2]) if len(sys.argv) > 2 else 0.3
infer = _onnx_infer(path)
print("infer obs_dim", getattr(infer, "obs_dim", None))

env = MicroduckWalkEnv()
ends = []
for ep in range(4):
    obs, _ = env.reset(seed=ep)
    start = np.array(env.data.qpos[:2], copy=True)
    fall = False
    for i in range(500):
        env.twist_cmd[:] = (vx, 0.0, 0.0)
        action = infer(obs)
        obs, r, term, trunc, info = env.step(action)
        if term:
            fall = True
            break
    d = np.linalg.norm(np.array(env.data.qpos[:2]) - start)
    z = float(env.data.qpos[2])
    ends.append((i + 1, d, z, fall))
    print(f"ep{ep}: steps={i+1} dist={d:.3f} m  z={z:.3f}  fell={fall}")
