"""Score a shake policy the way the classroom sees it.

    python probe_shake_metrics.py runs/<run>/policy.onnx --behavior shake_free

Reports, per episode and pooled: falls, head-yaw swing, how far the BODY moved
(yaw + xy), how fast the planted feet slid, and the worst tilt. A shake that
falls, or walks its trunk around while the head swings, fails here even if its
head tracking looks fine.
"""
from __future__ import annotations

import argparse
import math

import mujoco
import numpy as np
import onnxruntime as ort


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("onnx")
    ap.add_argument("--behavior", default="shake_free")
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--noise", action="store_true",
                    help="train-time noise on (default: clean playback)")
    args = ap.parse_args()

    from microduck_local.behaviors import BEHAVIORS, BehaviorEnv

    b = BEHAVIORS[args.behavior]
    env = BehaviorEnv(args.behavior, obs_noise=args.noise,
                      domain_rand=args.noise, action_delay=args.noise,
                      random_yaw=args.noise, seed=args.seed,
                      max_episode_s=b.episode_s)
    sess = ort.InferenceSession(args.onnx)
    in_name = sess.get_inputs()[0].name

    HEAD_YAW = 7
    falls = 0
    lengths: list[int] = []
    head_pp: list[float] = []
    yaw_drift: list[float] = []
    xy_drift: list[float] = []
    slip_max: list[float] = []
    tilt_max: list[float] = []
    v6 = np.zeros(6)

    for ep in range(args.episodes):
        obs, _ = env.reset(seed=args.seed + ep)
        hy: list[float] = []
        yaws: list[float] = []
        xy: list[tuple[float, float]] = []
        slip = 0.0
        tilt = 0.0
        terminated = truncated = False
        while not (terminated or truncated):
            act = sess.run(None, {in_name: obs[None]})[0][0].astype(np.float32)
            obs, _r, terminated, truncated, _i = env.step(act)
            hy.append(float(env._joint_pos_rel()[HEAD_YAW]))
            yaws.append(float(math.atan2(
                2.0 * (env._trunk_xquat[0] * env._trunk_xquat[3]
                       + env._trunk_xquat[1] * env._trunk_xquat[2]),
                1.0 - 2.0 * (env._trunk_xquat[2] ** 2 + env._trunk_xquat[3] ** 2))))
            xy.append((float(env._trunk_xpos[0]), float(env._trunk_xpos[1])))
            g = env._projected_gravity()
            tilt = max(tilt, math.degrees(math.acos(
                max(-1.0, min(1.0, -float(g[2]))))))
            for side, gid in env.foot_geoms.items():
                if not env.foot_contact_state[side]:
                    continue
                mujoco.mj_objectVelocity(env.model, env.data,
                                         mujoco.mjtObj.mjOBJ_GEOM, gid, v6, 0)
                slip = max(slip, math.hypot(float(v6[3]), float(v6[4])))
        falls += int(terminated)
        lengths.append(env.step_count)
        head_pp.append(max(hy) - min(hy))
        # yaw wrap: take the worst excursion either way
        yaws = [y - yaws[0] for y in yaws]
        yaw_drift.append(max(abs(y) for y in yaws))
        x0, y0 = xy[0]
        xy_drift.append(max(math.dist(p, (x0, y0)) for p in xy))
        slip_max.append(slip)
        tilt_max.append(tilt)

    print(f"behavior: {args.behavior}  noise: {args.noise}  "
          f"episodes: {args.episodes}")
    print(f"falls               : {falls}/{args.episodes}")
    print(f"mean length steps   : {np.mean(lengths):.0f} / 1000")
    print(f"head yaw swing      : mean {np.mean(head_pp):.3f} rad "
          f"(pp), min {min(head_pp):.3f}, max {max(head_pp):.3f}")
    print(f"BODY yaw drift      : mean {math.degrees(np.mean(yaw_drift)):.1f} deg, "
          f"max {math.degrees(max(yaw_drift)):.1f}")
    print(f"BODY xy drift       : mean {np.mean(xy_drift) * 100:.1f} cm, "
          f"max {max(xy_drift) * 100:.1f}")
    print(f"foot slip peak      : mean {np.mean(slip_max):.2f} m/s, "
          f"max {max(slip_max):.2f}")
    print(f"body tilt peak      : mean {np.mean(tilt_max):.1f} deg, "
          f"max {max(tilt_max):.1f}")


if __name__ == "__main__":
    main()
