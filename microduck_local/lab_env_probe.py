"""复刻 lab 的 assign 路径：env_kwargs_for_policy_path -> env -> ONNX -> step。

只看三件事：env 到底绑没绑 behavior、每步 reward 是不是 0、trunk 有没有在动。
"""
import sys
import numpy as np

from microduck_local import viz_server as V

run = sys.argv[1] if len(sys.argv) > 1 else "teach-shake-f6565b"
path = V.RUNS_DIR / run / "policy.onnx"
kw = dict(V.env_kwargs_for_policy_path(str(path)))
print("env_kwargs:", {k: v for k, v in kw.items() if k != "__robot_swap__"})

infer = V.load_policy_infer(f"run:{run}")
print("infer:", type(infer).__name__, "obs_dim:", getattr(infer, "obs_dim", None))

from microduck_local.behaviors import BEHAVIORS          # noqa: E402
env = BEHAVIORS[kw["behavior_id"]].make_env(**{k: v for k, v in kw.items()
                                                if k != "behavior_id"})
print("behavior:", getattr(env, "behavior", None))
print("n terms:", len(getattr(env, "_terms", []) or []))
obs, _ = env.reset(seed=0)
print("obs dim:", obs.shape)

rews, tr = [], []
for i in range(300):
    a = infer(obs)
    if i < 3:
        print(f"  step{i} action[:6]={np.round(np.asarray(a).ravel()[:6], 3)}")
    obs, r, term, trunc, info = env.step(a)
    rews.append(float(r))
    tr.append(env.data.qpos[:7].copy())
    if term or trunc:
        obs, _ = env.reset(seed=0)

rews = np.array(rews)
tr = np.array(tr)
print("reward mean/min/max:", round(rews.mean(), 2), round(rews.min(), 2), round(rews.max(), 2))
print("trunk pos drift cm:", np.round((tr[:, :3].max(0) - tr[:, :3].min(0)) * 100, 2))
print("trunk quat spread:", np.round(tr[:, 3:].max(0) - tr[:, 3:].min(0), 4))
