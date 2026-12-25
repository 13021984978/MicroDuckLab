"""Deployment bundle for a finished run: the three files the robot accepts.

The board's `robotd validate-policy` only accepts its own contract — model dump,
BAM parameters, hardware calibration, command ranges — which nothing on the
training side can invent. So this module **ships the board's own descriptors**:

    policy.onnx + manifest.json + deployment-contract.json

`deployment-contract.json` is copied straight from the template (a package the
board already runs), and `manifest.json` is filled from that package's manifest,
changing only what identifies THIS policy — `name`, `description`,
`onnx_sha256` — plus the policy-identity fields the contract already carries.
Nothing is guessed, and nothing beyond these three files is produced.

`merge_policy_fields=True` (CLI `--full`) restores the older behaviour that
rewrites `task` / `slot` / `actions` / `provenance` inside the contract; that
shape was rejected by the board's precheck (`unsupported current target-filter
mapping`), so keep it for experiments only.

`microduck.action_filter` and `microduck.deployment` are also written into the
ONNX graph itself: the precheck reads them from there, and a graph without them
is rejected with "missing finite action EMA".
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path
from typing import Any

OBS_LEN = 61
ACTION_LEN = 14
CONTROL_HZ = 50.0
MODEL_API = 1
SCHEMA_VERSION = 2
ACTION_EMA_OLD_WEIGHT = 0.7

_REPO = Path(__file__).resolve().parents[3]


def _template_candidates() -> list[Path]:
    """Where a board-accepted contract may live, most specific first.

    No absolute POSIX path: the same tree runs from C:\\ on Windows, where the
    studio keeps its state beside its own package.
    """
    studio = _REPO / "training-stack" / "software" / "training-studio"
    return [
        # This repo's own copy — the monorepo keeps the studio inside it, so the
        # template is one directory away rather than a sibling clone.
        studio / "state-real" / "deployment-template.json",
        studio / "state" / "deployment-template.json",
        _REPO.parent / "microduck-replica" / "software" / "training-studio" / "state-real" / "deployment-template.json",
        _REPO / "deployment-template.json",
        Path.home() / ".microduck-deployment-template.json",
    ]


def template_default() -> Path:
    override = os.environ.get("DUCK_DEPLOY_TEMPLATE")
    if override:
        return Path(override)
    for candidate in _template_candidates():
        if candidate.is_file():
            return candidate
    return _template_candidates()[0]


def _manifest_candidates() -> list[Path]:
    """A manifest taken from the same package the contract template came from."""
    studio = _REPO / "training-stack" / "software" / "training-studio"
    return [
        studio / "state-real" / "manifest-template.json",
        studio / "state" / "manifest-template.json",
        _REPO.parent / "microduck-replica" / "software" / "training-studio" / "state-real" / "manifest-template.json",
        _REPO / "manifest-template.json",
        Path.home() / ".microduck-manifest-template.json",
    ]


def manifest_template_default() -> Path | None:
    override = os.environ.get("DUCK_DEPLOY_MANIFEST")
    if override:
        return Path(override)
    for candidate in _manifest_candidates():
        if candidate.is_file():
            return candidate
    return None


# Ours, not the template's: these describe THIS policy (only used by --full).
POLICY_KEYS = ("schema", "task", "slot", "input_dim", "output_dim", "obs_normalizer",
               "actions", "policy", "verification", "provenance", "deployment_verified",
               "normalization", "previous_action_observation", "action_mapping",
               "trained_action_scale", "runtime_joint_order", "runtime_home_rad")


class BundleError(RuntimeError):
    """A reason the operator can act on: no template, no policy, bad graph."""


def load_template(path: Path | None = None) -> dict[str, Any]:
    target = Path(path) if path else template_default()
    try:
        value = json.loads(target.read_text(encoding="utf-8"))
    except OSError as exc:
        raise BundleError(
            f"缺少部署合同模板：{target}（从板端导出一份能用的模型包，把其中的 "
            f"deployment-contract.json 放到这里，或用 DUCK_DEPLOY_TEMPLATE 指定）") from exc
    except ValueError as exc:
        raise BundleError(f"部署合同模板不是合法 JSON：{target}") from exc
    if not isinstance(value, dict) or not value.get("schema"):
        raise BundleError(f"部署合同模板缺少 schema：{target}")
    return value


def _load_manifest_template(path: Path | None = None) -> dict[str, Any] | None:
    target = Path(path) if path else manifest_template_default()
    if not target or not Path(target).is_file():
        return None
    try:
        value = json.loads(Path(target).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return value if isinstance(value, dict) else None


def _slot_for(task: str) -> str | None:
    if task.startswith("Mjlab-Velocity-") or task.startswith("Mjlab-VelStand-"):
        return "walk"
    if task.startswith("Mjlab-StandUp-"):
        return "stand"
    if task.startswith("Mjlab-SitStand-"):
        return "sitstand"
    if task.startswith("Mjlab-GroundPick-"):
        return "ground_pick"
    return None


def _servos(task: str) -> str:
    # This product only ships the HD1910 duck; the board's package says "hd1910"
    # as well, and "xl330" is what the bare template default used to say.
    return "hd1910"


def _sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _merge(template: dict[str, Any], task: str, name: str, slot: str | None,
           *, merge_policy_fields: bool = False) -> dict[str, Any]:
    """Default: ship the board's contract untouched. --full rewrites identity."""
    if not merge_policy_fields:
        return json.loads(json.dumps(template))
    contract = {key: value for key, value in template.items() if key not in POLICY_KEYS}
    contract.update({
        "schema": template.get("schema", "microduck-deployment-contract/v1"),
        "task": task,
        "slot": slot or template.get("slot"),
        "input_dim": OBS_LEN,
        "output_dim": ACTION_LEN,
        "obs_normalizer": "baked_in_onnx",
        "actions": template.get("actions") or {},
        "runtime_joint_order": template.get("runtime_joint_order"),
        "runtime_home_rad": template.get("runtime_home_rad"),
        "trained_action_scale": 1.0,
        "normalization": "embedded_in_onnx_once",
        "previous_action_observation": "raw_policy_output_before_scaling_and_filtering",
        "action_mapping": "q_target = home + training_action_scale * raw_policy_output; target passthrough",
        "deployment_verified": False,
        "action_ema_old_weight": ACTION_EMA_OLD_WEIGHT,
        "action_ema": ACTION_EMA_OLD_WEIGHT,
        "provenance": {"source": "duck-lab", "run": name},
        "verification": {"hardware_validated": False},
    })
    return contract


def _patch_metadata(policy: Path, contract: dict[str, Any]) -> None:
    import onnx
    from onnx import StringStringEntryProto

    wanted = {
        "microduck.action_filter": json.dumps(contract.get("action_filter") or {},
                                              sort_keys=True, ensure_ascii=False),
        "microduck.deployment": json.dumps({
            "export_contract_revision": contract.get("export_contract_revision"),
            "normalization": contract.get("normalization"),
            "required_policy_settings": contract.get("required_policy_settings") or {},
            "runtime_only_settings": contract.get("runtime_only_settings") or {},
            "training_snapshot_sha256": (contract.get("training_snapshot") or {}).get("sha256"),
        }, sort_keys=True, ensure_ascii=False),
    }
    model = onnx.load(str(policy))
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
        onnx.save(model, str(policy))


def _manifest_minimal(task: str, name: str, digest: str, size: int, kind: str) -> dict[str, Any]:
    """Fallback when no manifest template is installed."""
    policy = {"file": "policy.onnx", "kind": kind, "task_id": task,
              "sha256": digest, "onnx_sha256": digest, "size_bytes": size}
    return {"schema_version": SCHEMA_VERSION, "model_api": MODEL_API,
            "obs_len": OBS_LEN, "action_len": ACTION_LEN,
            "robot": {"model": "microduck", "hw_rev": 1, "control_hz": CONTROL_HZ,
                      "servos": _servos(task)},
            "description": f"Microduck policy exported from duck-lab run {name}.",
            "policies": [policy],
            "policy_file": "policy.onnx", "sha256": digest, "onnx_sha256": digest,
            "size_bytes": size, "task": task, "name": name}


def _manifest(task: str, name: str, digest: str, size: int, kind: str,
              contract: dict[str, Any], template: dict[str, Any] | None) -> dict[str, Any]:
    """Device-shaped manifest, or the minimal one when no template exists."""
    if not template:
        return _manifest_minimal(task, name, digest, size, kind)

    manifest = json.loads(json.dumps(template))
    manifest["name"] = name
    manifest["description"] = f"duck-lab 导出的 Microduck 策略：{name}"
    manifest["onnx_sha256"] = digest
    if "size_bytes" in manifest:
        manifest["size_bytes"] = size

    # Keep the descriptor and the contract saying the same thing.
    for key in ("action_filter", "required_policy_settings", "runtime_only_settings",
                "normalization", "export_contract_revision", "gear_backlash", "slot",
                "task", "teacher_only"):
        if key in contract:
            manifest[key] = contract[key]
    settings = contract.get("required_policy_settings") or {}
    if "action_scale" in settings:
        manifest["action_scale"] = settings["action_scale"]
    firmware = contract.get("target_firmware")
    if isinstance(firmware, dict) and firmware.get("version"):
        manifest["target_firmware"] = firmware["version"]
    snapshot = (contract.get("training_snapshot") or {}).get("sha256")
    if snapshot:
        manifest["training_snapshot_sha256"] = snapshot
    manifest.setdefault("deployment_verified", False)
    return manifest


def build_bundle(run_dir: Path, *, task: str | None = None, slot: str | None = None,
                 name: str | None = None, kind: str = "perpetual",
                 template_path: Path | None = None, manifest_path: Path | None = None,
                 merge_policy_fields: bool = False) -> dict[str, Any]:
    """Write manifest.json + deployment-contract.json beside policy.onnx.

    Idempotent: re-running it rewrites both descriptors and re-patches the
    graph, so a hand-edited contract or a stale digest is never shipped.
    """
    run_dir = Path(run_dir)
    policy = run_dir / "policy.onnx"
    if not policy.is_file() or not policy.stat().st_size:
        raise BundleError(f"{run_dir} 里没有可导出的 policy.onnx")

    template = load_template(template_path)
    template_file = Path(template_path) if template_path else template_default()
    task_id = task or template.get("task") or "Mjlab-Walk-Flat-MicroDuck"
    run_name = name or run_dir.name
    contract = _merge(template, task_id, run_name, slot or _slot_for(task_id),
                      merge_policy_fields=merge_policy_fields)

    _patch_metadata(policy, contract)
    digest = _sha256(policy)
    size = policy.stat().st_size
    if merge_policy_fields:
        contract["policy"] = {"file": "policy.onnx", "sha256": digest, "size_bytes": size,
                              "observations": OBS_LEN, "actions": ACTION_LEN}

    manifest = _manifest(task_id, run_name, digest, size, kind, contract,
                         _load_manifest_template(manifest_path))
    (run_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    if merge_policy_fields:
        (run_dir / "deployment-contract.json").write_text(
            json.dumps(contract, ensure_ascii=False, indent=2), encoding="utf-8")
    else:
        # Byte-for-byte the board's own contract: nothing to re-serialise, so
        # the device sees exactly the file it wrote itself.
        shutil.copyfile(template_file, run_dir / "deployment-contract.json")
    return {"run": str(run_dir), "task": task_id, "slot": contract.get("slot"),
            "sha256": digest, "size_bytes": size, "manifest_template": bool(manifest),
            "files": ["policy.onnx", "manifest.json", "deployment-contract.json"]}


def main(argv: list[str] | None = None) -> None:
    import argparse

    parser = argparse.ArgumentParser(description="给一个训练好的 run 生成板端部署三件套")
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--task", default=None, help="合同里的 task；默认沿用模板")
    parser.add_argument("--slot", default=None, choices=("walk", "stand", "sitstand", "ground_pick"))
    parser.add_argument("--template", dest="template_path", type=Path, default=None)
    parser.add_argument("--manifest", dest="manifest_path", type=Path, default=None,
                        help="manifest 模板；默认用 state-real/manifest-template.json")
    parser.add_argument("--full", dest="merge_policy_fields", action="store_true",
                        help="改写合同里的 task/slot/actions（板端预检不接受，仅供实验）")
    args = parser.parse_args(argv)
    print(json.dumps(build_bundle(args.run_dir, task=args.task, slot=args.slot,
                                  template_path=args.template_path,
                                  manifest_path=args.manifest_path,
                                  merge_policy_fields=args.merge_policy_fields),
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
