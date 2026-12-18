"""Deployment descriptors shipped next to policy.onnx.

The manifest mirrors the schema pollen-robotics/microduck-policies publishes
(schema_version 2, model_api 1, obs_len 61, action_len 14, policies[]), so a
bundle exported here can be read by the same tooling that consumes the official
policy set. The deployment contract carries the runtime requirements that the
manifest deliberately leaves out.
"""

import json
from copy import deepcopy
from pathlib import Path

OBS_LEN = 61
ACTION_LEN = 14
CONTROL_HZ = 50
MODEL_API = 1
SCHEMA_VERSION = 2
TEMPLATE_NAME = "deployment-template.json"

_ROBOT = {"model": "microduck", "hw_rev": 1, "control_hz": CONTROL_HZ}
_EPISODIC = {"standup-recovery", "hd1910-single-leg", "hd1910-track"}


def _servos(task_id):
    return "hd1910" if "HD1910" in (task_id or "") else "xl330"


def _policy_kind(recipe, run):
    if recipe.get("id") in _EPISODIC:
        return "episodic"
    if recipe.get("id") == "hd1910-single-leg":
        return "episodic"
    return "perpetual"


def _episode_seconds(recipe, run):
    if recipe.get("id") == "standup-recovery":
        return 6.0
    skill = run.get("skill")
    if skill:
        return float(skill["hold_seconds"]) + 3.5
    track = run.get("track")
    if track:
        return float(track["period_s"]) + 1.0
    return None


def policy_manifest(run, recipe, checkpoint, provenance, artifact=None):
    task_id = run.get("task_id")
    kind = _policy_kind(recipe, run)
    policy = {"file": "policy.onnx", "kind": kind, "task_id": task_id,
              "entry_pose": "fallen-or-seated" if recipe.get("id") == "standup-recovery" else "standing"}
    if artifact:
        policy.update({"sha256": artifact.get("sha256"), "onnx_sha256": artifact.get("sha256"),
                       "size_bytes": artifact.get("size_bytes")})
    duration = _episode_seconds(recipe, run)
    if duration is not None:
        policy["duration_s"] = duration
    policy["training"] = {"task_id": task_id, "recipe_id": run.get("recipe_id"),
                          "run_id": run.get("id"), "checkpoint": checkpoint.get("name"),
                          "checkpoint_iteration": checkpoint.get("iteration"),
                          "num_envs": run.get("config", {}).get("num_envs"),
                          "iterations": run.get("config", {}).get("iterations"),
                          "seed": run.get("config", {}).get("seed"),
                          "learning_rate": run.get("config", {}).get("learning_rate"),
                          "reward_overrides": run.get("config", {}).get("rewards") or {},
                          "exported": provenance.get("created_at")}
    manifest = {"schema_version": SCHEMA_VERSION, "model_api": MODEL_API,
                "obs_len": OBS_LEN, "action_len": ACTION_LEN,
                "robot": {**_ROBOT, "servos": _servos(task_id)},
                "description": f"Microduck policy exported from Training Studio run {run.get('id')}.",
                "policies": [policy]}
    if artifact:
        # Single-policy repos carry the digest at the top level; keep both shapes.
        manifest["policy_file"] = "policy.onnx"
        manifest["sha256"] = artifact.get("sha256")
        manifest["onnx_sha256"] = artifact.get("sha256")
        manifest["size_bytes"] = artifact.get("size_bytes")
    manifest["task"] = task_id
    manifest["name"] = run.get("name") or ("microduck-" + str(run.get("id", ""))[:8])
    return manifest


JOINT_NAMES = ("left_hip_yaw", "left_hip_roll", "left_hip_pitch", "left_knee", "left_ankle",
               "neck_pitch", "head_pitch", "head_yaw", "head_roll", "right_hip_yaw",
               "right_hip_roll", "right_hip_pitch", "right_knee", "right_ankle")
HD1910_HOME = [0.0, -0.0873, -0.4579, -0.0049, 0.453, 0.3491, 0.3491, 0.0, 0.0,
               0.0, 0.0873, 0.4579, 0.0049, -0.453]
BAM_SHA256 = "ef2d51adfb1cc0831b9b02ca19aa9176fceecdf725148d084378d7d9a64afceb"
OBS_TERMS = ("base_ang_vel", "projected_gravity", "joint_pos", "joint_vel", "actions",
             "command", "head_command", "body_command")


def _slot_for(task_id):
    if task_id.startswith("Mjlab-StandUp-"):
        return "stand"
    if task_id.startswith("Mjlab-SitStand-"):
        return "sitstand"
    if task_id.startswith("Mjlab-Velocity-") or task_id.startswith("Mjlab-VelStand-"):
        return "walk"
    if task_id.startswith("Mjlab-GroundPick-"):
        return "ground_pick"
    return None


def command_ranges(slot):
    """Accepted command ranges, mirroring the trained env's final curriculum stage.

    robotd refuses a contract without a range for every command it feeds the
    policy, so all three obs slots (twist / head_pose / body_pose) are listed —
    a standup policy sees near-zero twist but still has to declare it.
    """
    twist = {"lin_vel_x": [-0.4, 0.4], "lin_vel_y": [-0.3, 0.3], "ang_vel_z": [-1.0, 1.0]}
    if slot != "walk":
        twist = {"lin_vel_x": [-0.01, 0.01], "lin_vel_y": [-0.01, 0.01], "ang_vel_z": [-0.05, 0.05]}
    return {
        "twist": {"ranges": twist},
        "head_pose": {"ranges": [[-1.10, 1.10], [-1.10, 1.10], [-1.40, 1.40], [-0.31, 0.31]]},
        "body_pose": {"ranges": [[-0.005, 0.005], [-0.005, 0.005], [-0.04, 0.03],
                                 [-0.2618, 0.2618], [-0.2618, 0.2618], [-0.05, 0.05]]},
    }


def deployment_contract(run, recipe, checkpoint, provenance, evaluation_evidence, artifact=None,
                        template=None):
    """Contract shape the robot Studio importer validates (microduck-deployment-contract/v1).

    A template — a contract taken from a package robotd already accepts — wins on
    everything hardware-shaped (model dump, BAM parameters, commands, filter and
    firmware settings), because those fields carry the board's real calibration
    and cannot be invented here. Only the policy-specific fields stay ours.
    """
    task_id = run.get("task_id")
    contract = {
        "schema": "microduck-deployment-contract/v1",
        "task": task_id,
        "task_adapter": "hd1910-official0151",
        "input_dim": OBS_LEN,
        "output_dim": ACTION_LEN,
        "obs_normalizer": "baked_in_onnx",
        "control_hz": float(CONTROL_HZ),
        "target_firmware": {"version": "0.15.1"},
        "slot": _slot_for(task_id),
        "model": {
            "joints": [{"name": name, "home_rad": home} for name, home in zip(JOINT_NAMES, HD1910_HOME)],
            "actuators": [{"kp_fw": 5.0, "parameter_file": {"sha256": BAM_SHA256}}],
        },
        "actions": {"action_ema_old_weight": 0.7, "ema": 0.7,
                    "joint_pos": {"entity_name": "robot", "clip": None, "transmission_type": "joint",
                                  "actuator_names": [".*"], "scale": 1.0, "offset": 0.0,
                                  "preserve_order": False, "use_default_offset": True}},
        # robotd reads the action smoothing weight next to action_filter, not
        # inside actions; keep both shapes so either reader finds a finite value.
        "action_ema_old_weight": 0.7,
        "action_ema": 0.7,
        "action_filter": {"enabled": False, "head_alpha": 1.0, "legs_alpha": 1.0},
        "required_policy_settings": {"action_scale": 1.0, "head_lowpass": 1.0, "legs_lowpass": 1.0},
        "observations": {"terms": {
            "base_ang_vel": {"func": {"callable": "mjlab_microduck.tasks.mdp.base_ang_vel_imu_misaligned"}},
            "projected_gravity": {"func": {"callable": "mjlab_microduck.tasks.mdp.projected_gravity_imu_misaligned"}},
            "joint_pos": {"func": {"callable": "mjlab_microduck.tasks.mdp.joint_pos_rel_backlash"}},
            "joint_vel": {"func": {"callable": "mjlab_microduck.tasks.mdp.joint_vel_rel_backlash"}},
            "actions": {"func": {"callable": "mjlab.envs.mdp.observations.last_action"}},
            "command": {"func": {"callable": "mjlab.envs.mdp.observations.generated_commands"},
                        "params": {"command_name": "twist"}},
            "head_command": {"func": {"callable": "mjlab.envs.mdp.observations.generated_commands"},
                             "params": {"command_name": "head_pose"}},
            "body_command": {"func": {"callable": "mjlab.envs.mdp.observations.generated_commands"},
                             "params": {"command_name": "body_pose"}},
        }},
        "onnx_metadata": {
            "joint_names": ",".join(JOINT_NAMES),
            "default_joint_pos": ",".join(f"{value:.3f}" for value in HD1910_HOME),
            "command_names": "twist,head_pose,body_pose",
            "observation_names": ",".join(OBS_TERMS),
            "action_scale": "1.0",
            "joint_stiffness": ",".join(["1.000"] * len(JOINT_NAMES)),
            "joint_damping": ",".join(["0.000"] * len(JOINT_NAMES)),
        },
        "export_contract_revision": 2,
        "model_api": 1,
        "role": "joint",
        "command_encoding": "constant",
        "runtime_joint_order": list(JOINT_NAMES),
        "runtime_home_rad": list(HD1910_HOME),
        "trained_action_scale": 1.0,
        "normalization": "embedded_in_onnx_once",
        "previous_action_observation": "raw_policy_output_before_scaling_and_filtering",
        "robot_mode": "feet",
        "action_mapping": "q_target = home + training_action_scale * raw_policy_output; target passthrough",
        "deployment_verified": False,
    }
    contract["commands"] = command_ranges(_slot_for(task_id))
    # Extra, non-gating provenance for humans and our console.
    contract["policy"] = {"file": "policy.onnx", "sha256": (artifact or {}).get("sha256"),
                          "size_bytes": (artifact or {}).get("size_bytes"),
                          "observations": OBS_LEN, "actions": ACTION_LEN}
    contract["verification"] = {"smoke_test_only": bool(provenance.get("smoke_test_only")),
                                "evaluation_evidence": evaluation_evidence or [],
                                "hardware_validated": False}
    contract["provenance"] = {"run_id": run.get("id"), "recipe_id": run.get("recipe_id"),
                              "checkpoint": checkpoint.get("name"), "exported_at": provenance.get("created_at")}
    return _inherit(contract, template) if template else contract


POLICY_KEYS = ("schema", "task", "slot", "input_dim", "output_dim", "obs_normalizer",
               "actions", "policy", "verification", "provenance",
               "deployment_verified", "normalization", "previous_action_observation",
               "action_mapping", "trained_action_scale", "runtime_joint_order",
               "runtime_home_rad")


def _merge_commands(ours, theirs):
    """Template shapes win; only dict-shaped ranges take our numbers."""
    if not isinstance(theirs, dict) or not theirs:
        return ours
    merged = deepcopy(theirs)
    for name, spec in ours.items():
        target = merged.get(name)
        if not isinstance(target, dict):
            merged[name] = spec
            continue
        target = dict(target)
        if not isinstance(target.get("ranges"), list):
            ranges = dict(target.get("ranges") or {})
            if isinstance(spec.get("ranges"), dict):
                ranges.update(spec["ranges"])
            target["ranges"] = ranges
        target.update({key: value for key, value in spec.items() if key != "ranges"})
        merged[name] = target
    return merged


def _inherit(contract, template):
    """Template keeps the hardware truth; our policy identity and mapping win."""
    merged = dict(contract)
    for key, value in template.items():
        if key not in POLICY_KEYS:
            merged[key] = value
    model = dict(template.get("model") or {})
    for key in ("joints", "actuators"):
        if not model.get(key):
            model[key] = contract["model"][key]
    merged["model"] = model
    merged["commands"] = _merge_commands(contract["commands"], template.get("commands"))
    observations = dict(template.get("observations") or {})
    if isinstance(observations.get("terms"), dict) and observations["terms"]:
        merged["observations"] = observations
    return merged


def ensure_policy_metadata(path, contract):
    """Copy the graph metadata robotd reads, so the ONNX and the contract agree."""
    try:
        import onnx
        from onnx import StringStringEntryProto
    except ImportError:
        return False
    wanted = {
        "microduck.action_filter": json.dumps(contract.get("action_filter") or {}, sort_keys=True,
                                              ensure_ascii=False),
        "microduck.deployment": json.dumps({
            "export_contract_revision": contract.get("export_contract_revision"),
            "normalization": contract.get("normalization"),
            "required_policy_settings": contract.get("required_policy_settings") or {},
            "runtime_only_settings": contract.get("runtime_only_settings") or {},
            "training_snapshot_sha256": (contract.get("training_snapshot") or {}).get("sha256"),
        }, sort_keys=True, ensure_ascii=False),
    }
    model = None
    try:
        model = onnx.load(str(path))
    except Exception:
        return False
    props = {prop.key: prop for prop in model.metadata_props}
    changed = False
    for key, value in wanted.items():
        if key in props:
            if props[key].value == value:
                continue
            props[key].value = value
        else:
            model.metadata_props.append(StringStringEntryProto(key=key, value=value))
        changed = True
    if changed:
        try:
            onnx.save(model, str(path))
        except Exception:
            return False
    return changed


def load_template(state_dir):
    """Return the contract robotd already accepts, if the operator dropped one in."""
    path = Path(state_dir) / TEMPLATE_NAME
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, UnicodeDecodeError):
        return None
    return value if isinstance(value, dict) and value.get("schema") else None


def find_deployment_execution(*folders):
    """Return the first deployment-execution.json found in the given folders."""
    for folder in folders:
        if not folder:
            continue
        path = folder / "deployment-execution.json"
        if path.is_file() and path.stat().st_size:
            return path
    return None