"""User-authored keyframe action tracks: validation and storage.

A track is replayed by the engine task ``Mjlab-Track-Flat-MicroDuck-HD1910``
(see training/src/mjlab_microduck/tasks/track_mdp.py). The engine validates the
same file again before training; this module keeps the studio honest so a run is
rejected at creation instead of failing after a GPU is allocated.
"""

import hashlib
import json
import math
import uuid
from pathlib import Path

from .config import StudioError

SCHEMA = "microduck-action-track/v1"
JOINTS = (
    "left_hip_yaw", "left_hip_roll", "left_hip_pitch", "left_knee", "left_ankle",
    "neck_pitch", "head_pitch", "head_yaw", "head_roll",
    "right_hip_yaw", "right_hip_roll", "right_hip_pitch", "right_knee", "right_ankle",
)
MAX_ANGLE_RAD = 3.2
MAX_KEYFRAMES = 64
PERIOD_RANGE = (1.0, 5.0)


def digest_of(track):
    return hashlib.sha256(json.dumps(track, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:16]


def validate_track(value):
    if not isinstance(value, dict):
        raise StudioError("动作轨迹必须是 JSON 对象")
    if value.get("schema") != SCHEMA:
        raise StudioError(f"动作轨迹 schema 必须是 {SCHEMA}")
    name = value.get("name")
    if not isinstance(name, str) or not name.strip() or len(name) > 60 or any(ord(c) < 32 for c in name):
        raise StudioError("动作名称最多 60 字，不能包含控制字符")
    period = value.get("period_s")
    if (isinstance(period, bool) or not isinstance(period, (int, float))
            or not math.isfinite(period) or not PERIOD_RANGE[0] <= period <= PERIOD_RANGE[1]):
        raise StudioError(f"动作时长必须是 {PERIOD_RANGE[0]}–{PERIOD_RANGE[1]} 秒的有限数字")
    loop = value.get("loop", False)
    if type(loop) is not bool:
        raise StudioError("loop 必须是布尔值")
    frames = value.get("keyframes")
    if not isinstance(frames, list) or not 2 <= len(frames) <= MAX_KEYFRAMES:
        raise StudioError(f"动作轨迹需要 2–{MAX_KEYFRAMES} 个关键帧")
    result, previous = [], None
    for frame in frames:
        if not isinstance(frame, dict) or set(frame) - {"t", "joints"}:
            raise StudioError("关键帧只能包含 t 和 joints")
        t = frame.get("t")
        if isinstance(t, bool) or not isinstance(t, (int, float)) or not math.isfinite(t) or not 0.0 <= t <= 1.0:
            raise StudioError("关键帧 t 必须是 0–1 之间的有限数字")
        if previous is not None and t <= previous:
            raise StudioError("关键帧时间必须严格递增")
        previous = float(t)
        raw = frame.get("joints") or {}
        if not isinstance(raw, dict) or set(raw) - set(JOINTS):
            raise StudioError("关键帧包含未知关节")
        joints = {}
        for name_, angle in raw.items():
            if (isinstance(angle, bool) or not isinstance(angle, (int, float))
                    or not math.isfinite(angle) or abs(angle) > MAX_ANGLE_RAD):
                raise StudioError(f"关节 {name_} 的角度必须是 ±{MAX_ANGLE_RAD} rad 内的有限数字")
            joints[name_] = round(float(angle), 6)
        result.append({"t": round(float(t), 6), "joints": joints})
    if result[0]["t"] != 0.0 or result[-1]["t"] != 1.0:
        raise StudioError("首帧 t 必须是 0，末帧必须是 1")
    return {"schema": SCHEMA, "name": name.strip(), "period_s": float(period),
            "loop": loop, "keyframes": result}


def track_summary(track_id, track):
    return {"id": track_id, "name": track["name"], "period_s": track["period_s"],
            "loop": track["loop"], "keyframes": len(track["keyframes"]), "digest": digest_of(track)}


def track_command_contract(track):
    """Portable copy of the engine's track contract; parity is tested."""
    return {"version": "microduck.keyframe_track.v1",
            "actor_observation_size": 61, "action_size": 14, "control_hz": 50,
            "twist_slots": ["cos(2*pi*phase)", "sin(2*pi*phase)", "0"],
            "phase_seconds": {"track": track["period_s"], "settle": 0.5},
            "keyframes": len(track["keyframes"]), "loop": track["loop"],
            "head_body_commands": "Near-zero pose command padding; deployment uses zeros.",
            "runtime_adapter_required": True,
            "runtime_note": "Replay the same phase; this is not a velocity policy.",
            "hardware_validated": False}


class TrackStore:
    """Tracks live beside run state so a run stays reproducible after edits."""

    def __init__(self, root):
        self.root = Path(root)

    def _path(self, track_id):
        if not isinstance(track_id, str) or len(track_id) != 12 or any(c not in "0123456789abcdef" for c in track_id):
            raise StudioError("动作编号无效")
        return self.root / f"{track_id}.json"

    def list(self):
        items = []
        for path in sorted(self.root.glob("*.json")):
            try:
                items.append(track_summary(path.stem, json.loads(path.read_text(encoding="utf-8"))))
            except (OSError, ValueError, KeyError):
                continue
        return sorted(items, key=lambda item: item["name"])

    def get(self, track_id):
        path = self._path(track_id)
        if not path.is_file():
            raise StudioError("未找到该动作", 404)
        try:
            return validate_track(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            raise StudioError("动作文件已损坏", 409) from None

    def save(self, payload):
        track = validate_track(payload)
        track_id = payload.get("id")
        if track_id is None:
            track_id = uuid.uuid4().hex[:12]
        else:
            self._path(track_id)
        self.root.mkdir(parents=True, exist_ok=True)
        self._path(track_id).write_text(
            json.dumps(track, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf-8")
        return track_summary(track_id, track)

    def delete(self, track_id):
        path = self._path(track_id)
        if not path.is_file():
            raise StudioError("未找到该动作", 404)
        path.unlink()
        return {"id": track_id, "deleted": True}