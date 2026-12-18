# -*- coding: utf-8 -*-
"""回放一个不依赖时钟的摇头策略：只喂感知，不喂相位，量摆幅/周期/腿/漂移。

用法： python replay_free.py runs/teach-shake_free-xxxx 30
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort

from microduck_local.behaviors.env import BehaviorEnv

run_dir = Path(sys.argv[1])
seconds = float(sys.argv[2]) if len(sys.argv) > 2 else 30.0
noisy = len(sys.argv) > 3 and sys.argv[3] == "noisy"

sess = ort.InferenceSession(str(run_dir / "policy.onnx"), providers=["CPUExecutionProvider"])
inp = sess.get_inputs()[0].name

env = BehaviorEnv("shake_free",
                  obs_noise=noisy, domain_rand=noisy,
                  action_delay=noisy, seed=0)
obs, _ = env.reset(seed=0)

steps = int(seconds * 50)
yaw, vels, legs, heights, xy = [], [], [], [], []
falls = 0

for _ in range(steps):
    o = np.asarray(obs, dtype=np.float32).reshape(1, -1)
    a = sess.run(None, {inp: o})[0].reshape(-1)
    obs, r, term, trunc, info = env.step(a)
    yaw.append(float(env._joint_pos_rel()[7]))
    vels.append(float(env._joint_vel()[7]))
    legs.append(np.abs(env._joint_pos_rel()[[0, 1, 2, 3, 4, 9, 10, 11, 12, 13]]))
    heights.append(float(env._trunk_xpos[2]))
    xy.append((float(env._trunk_xpos[0]), float(env._trunk_xpos[1])))
    if term:
        falls += 1
        obs, _ = env.reset(seed=0)

yaw = np.array(yaw)
legs = np.array(legs)
h = np.array(heights)
xy = np.array(xy)

p2p = float(yaw.max() - yaw.min())
# 过零点与半周期
sign = np.sign(yaw)
cross = np.where((sign[:-1] * sign[1:]) < 0)[0]
periods = np.diff(cross) / 50.0 if len(cross) > 1 else np.array([])
amp = float(np.median([np.abs(yaw).max()]))

print(json.dumps({
    "run": run_dir.name,
    "seconds": seconds,
    "falls": falls,
    "yaw_p2p": round(p2p, 3),
    "yaw_std": round(float(yaw.std()), 3),
    "yaw_mean": round(float(yaw.mean()), 3),
    "zero_crossings": int(len(cross)),
    "period_median_s": round(float(np.median(periods)), 2) if len(periods) else None,
    "period_min_max_s": [round(float(periods.min()), 2), round(float(periods.max()), 2)] if len(periods) else None,
    "leg_q_max": round(float(legs.max()), 3),
    "leg_q_mean": round(float(legs.mean()), 3),
    "height_range_mm": round(float((h.max() - h.min()) * 1000), 2),
    "drift_mm": round(float(np.linalg.norm(xy[-1] - xy[0]) * 1000), 1),
}, ensure_ascii=False, indent=2))
