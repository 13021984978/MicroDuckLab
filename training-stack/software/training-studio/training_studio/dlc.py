"""Offline packaging of an edited motion + reward setup into a PAI-DLC job bundle.

No cloud calls: the bundle carries a `dlc-job.json` template, the exact training
command, and the validation result (what is still missing before submission).
"""
import hashlib
import json
import zipfile
from pathlib import Path

SCHEMA = "microduck.dlc-job.v1"
BUNDLE_SCHEMA = "microduck.dlc-bundle.v1"
FIELDS = ("image", "workspace_id", "quota_id", "output_uri", "gpus", "cpus", "memory_gb")
REQUIRED = ("image", "workspace_id", "quota_id", "output_uri")


def default_config():
    return {"image": "", "workspace_id": "", "quota_id": "", "output_uri": "",
            "gpus": 1, "cpus": 8, "memory_gb": 32}


def validate(cfg):
    missing = [name for name in REQUIRED if not str(cfg.get(name) or "").strip()]
    numbers = {}
    for name, lower in (("gpus", 1), ("cpus", 2), ("memory_gb", 8)):
        value = cfg.get(name, default_config()[name])
        if type(value) is not int or value < lower:
            missing.append(name)
        else:
            numbers[name] = value
    return {"ready": not missing, "missing": missing}


def train_argv(task_id, config, motion):
    """Same flags the local studio uses, without uv / checkpoint resume."""
    argv = ["train", task_id,
            "--env.scene.num-envs", str(config["num_envs"]),
            "--agent.max-iterations", str(config["iterations"]),
            "--agent.save-interval", str(config["save_interval"]),
            "--agent.seed", str(config["seed"]),
            "--agent.algorithm.learning-rate", str(config["learning_rate"]),
            "--agent.logger", "tensorboard",
            "--agent.run-name", "dlc_" + str(config.get("run_name", "microduck"))[:40]]
    for name, weight in sorted((config.get("rewards") or {}).items()):
        argv += [f"--env.rewards.{name.replace('_', '-')}.weight", repr(float(weight))]
    if motion.get("skill"):
        skill = motion["skill"]
        argv += ["--env.commands.twist.support-side", skill["support_side"],
                 "--env.commands.twist.lift-height-m", str(skill["lift_height_m"]),
                 "--env.commands.twist.hold-seconds", str(skill["hold_seconds"])]
    if motion.get("track"):
        argv += ["--env.commands.twist.track-path", "motion/track.json",
                 "--env.commands.twist.period-s", str(motion["track"]["period_s"])]
    return argv


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_bundle(out_path, *, run, checkpoint, config, dlc, motion, engine_dir=None):
    """Write the zip and return its descriptors. `motion` may carry skill/track data."""
    out_path = Path(out_path)
    train = {"recipe_id": run["recipe_id"], "task_id": run["task_id"],
             "experiment_name": run.get("experiment_name"), "config": config,
             "reward_overrides": config.get("rewards") or {}, "seed_set_by_studio": True}
    argv = train_argv(run["task_id"], {**config, "run_name": run.get("id", "")}, motion)
    job = {
        "schema": SCHEMA,
        "job_name": "microduck-" + str(run.get("id", ""))[:8],
        "engine": {"image": dlc.get("image") or None,
                   "workspace_id": dlc.get("workspace_id") or None,
                   "quota_id": dlc.get("quota_id") or None,
                   "command": "sh run.sh"},
        "storage": {"code": {"type": "oss", "uri": dlc.get("output_uri") or None},
                    "output": {"type": "oss", "uri": dlc.get("output_uri") or None}},
        "resources": {"gpus": dlc.get("gpus", 1), "cpus": dlc.get("cpus", 8),
                      "memory_gb": dlc.get("memory_gb", 32)},
        "training": {"task_id": run["task_id"], "recipe_id": run["recipe_id"],
                     "checkpoint": checkpoint.get("name"), "iteration": checkpoint.get("iteration"),
                     "argv": argv},
        "validation": validate(dlc),
        "notes": ["离线打包：未调用 PAI-DLC。",
                  "补齐 image / workspace_id / quota_id / output_uri 后即可提交。",
                  "run.sh 内使用 uv sync --frozen 安装锁定依赖。"],
    }
    run_sh = "\n".join([
        "#!/bin/sh", "set -eu", 'cd "$(dirname "$0")"',
        "uv sync --frozen --python 3.12",
        "uv run --frozen --no-sync " + " ".join("'" + part + "'" if " " in part else part for part in argv),
        "echo 'training finished; checkpoints are under logs/rsl_rl/'",
        ""]).encode()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    files = []
    with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        def add(name, payload, mode=None):
            data = payload if isinstance(payload, bytes) else json.dumps(payload, ensure_ascii=False, indent=2).encode()
            info = zipfile.ZipInfo(name)
            info.compress_type = zipfile.ZIP_DEFLATED
            if mode:
                info.external_attr = mode << 16
            archive.writestr(info, data)
            files.append({"path": name, "sha256": hashlib.sha256(data).hexdigest(), "size": len(data)})

        add("dlc-job.json", job)
        add("train.json", train)
        add("motion.json", {k: motion.get(k) for k in ("kind", "skill", "track", "initial_pose") if motion.get(k) is not None})
        add("rewards.json", config.get("rewards") or {})
        add("run.sh", run_sh, 0o755)
        if motion.get("track"):
            add("motion/track.json", motion["track"])
        if motion.get("skill"):
            add("motion/skill.json", motion["skill"])
        if engine_dir:
            for name in ("env.yaml", "agent.yaml"):
                source = Path(engine_dir) / name
                if source.is_file():
                    add(f"engine/{name}", source.read_bytes())
        add("manifest.json", {"schema": BUNDLE_SCHEMA, "files": files,
                              "training": train, "validation": job["validation"],
                              "checkpoint": checkpoint.get("name")})
    return {"ready": job["validation"]["ready"], "missing": job["validation"]["missing"],
            "files": [item["path"] for item in files], "size_bytes": out_path.stat().st_size}