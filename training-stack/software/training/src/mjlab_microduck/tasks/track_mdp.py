"""Keyframe action tracks: user-authored joint trajectories as a phase command.

An action track is a list of keyframes over a normalised phase [0, 1]. The
command term interpolates the reference pose and keeps the same three-slot
command layout and 61/14/50 interface as the velocity and balance tasks, so a
trained policy can be exported and loaded like every other action.

Slot semantics (they differ from velocity, same as the balance task):
    [cos(2*pi*phase), sin(2*pi*phase), 0]

The policy cannot read the reference pose from the observation — only the phase
— so the reference is taught through ``track_reference_pose``. Deployment must
replay the same phase schedule; it is not a velocity policy.
"""

import json
import math
from dataclasses import dataclass as _dataclass
from pathlib import Path
from typing import Literal as _Literal

import torch

from mjlab.managers import CommandTermCfg
from mjlab.managers.command_manager import CommandTerm

TRACK_SCHEMA = "microduck-action-track/v1"
TRACK_CONTRACT_VERSION = "microduck.keyframe_track.v1"
TRACK_TASK_ID = "Mjlab-Track-Flat-MicroDuck-HD1910"

# Canonical servo order, identical to the 14-dim action vector and to
# studio/web JOINT_NAMES: left leg, neck/head, right leg.
TRACK_JOINTS = (
    "left_hip_yaw", "left_hip_roll", "left_hip_pitch", "left_knee", "left_ankle",
    "neck_pitch", "head_pitch", "head_yaw", "head_roll",
    "right_hip_yaw", "right_hip_roll", "right_hip_pitch", "right_knee", "right_ankle",
)
SERVO_PATTERN = r"^(?!passive_).*"
MAX_ANGLE_RAD = 3.2


def load_action_track(path):
    """Validate a track file and return (times[K], poses[K, 14]) float tensors."""
    if not path:
        raise ValueError("动作轨迹未指定（使用默认站立轨迹）")
    file = Path(path)
    if not file.is_file():
        raise ValueError(f"动作轨迹文件不存在：{file}")
    try:
        data = json.loads(file.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"动作轨迹不是有效 JSON：{exc}") from None
    if not isinstance(data, dict) or data.get("schema") != TRACK_SCHEMA:
        raise ValueError(f"动作轨迹 schema 必须是 {TRACK_SCHEMA}")
    frames = data.get("keyframes")
    if not isinstance(frames, list) or not 2 <= len(frames) <= 128:
        raise ValueError("动作轨迹需要 2–128 个关键帧")
    times, poses = [], []
    for frame in frames:
        if not isinstance(frame, dict):
            raise ValueError("关键帧必须是对象")
        t = frame.get("t")
        if isinstance(t, bool) or not isinstance(t, (int, float)) or not math.isfinite(t) or not 0.0 <= t <= 1.0:
            raise ValueError("关键帧 t 必须是 0–1 之间的有限数字")
        joints = frame.get("joints") or {}
        if not isinstance(joints, dict) or set(joints) - set(TRACK_JOINTS):
            raise ValueError("关键帧包含未知关节")
        row = []
        for name in TRACK_JOINTS:
            value = joints.get(name, 0.0)
            if (isinstance(value, bool) or not isinstance(value, (int, float))
                    or not math.isfinite(value) or abs(value) > MAX_ANGLE_RAD):
                raise ValueError(f"关节 {name} 的角度必须是 ±{MAX_ANGLE_RAD} rad 内的有限数字")
            row.append(float(value))
        if times and t <= times[-1]:
            raise ValueError("关键帧时间必须严格递增")
        times.append(float(t))
        poses.append(row)
    if times[0] != 0.0 or times[-1] != 1.0:
        raise ValueError("首帧 t 必须是 0，末帧必须是 1")
    return (torch.tensor(times, dtype=torch.float32),
            torch.tensor(poses, dtype=torch.float32))


def stand_track():
    """Placeholder used when a task is registered or played without a track file."""
    return torch.tensor([0.0, 1.0]), torch.zeros(2, len(TRACK_JOINTS))


class TrackCommand(CommandTerm):
    """Replays a keyframe track as a phase signal in the three twist slots."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.period_s = float(getattr(cfg, "period_s", 4.0))
        self.settle_s = float(getattr(cfg, "settle_s", 0.5))
        self.loop = bool(getattr(cfg, "loop", False))
        self.randomize_phase = bool(getattr(cfg, "randomize_phase", False))
        path = getattr(cfg, "track_path", "")
        if path:
            self._times, self._poses = load_action_track(path)
        else:
            self._times, self._poses = stand_track()
        self._times = self._times.to(self.device)
        self._poses = self._poses.to(self.device)
        robot = env.scene["robot"]
        ids, names = robot.find_joints(SERVO_PATTERN)
        lookup = {name: index for index, name in enumerate(names)}
        self.joint_ids = [ids[lookup[name]] for name in TRACK_JOINTS]
        self.elapsed_s = torch.zeros(self.num_envs, device=self.device)
        self._phase = torch.zeros(self.num_envs, device=self.device)
        self._command = torch.zeros(self.num_envs, 3, device=self.device)
        self.reference_joint_pos = torch.zeros(self.num_envs, len(TRACK_JOINTS), device=self.device)
        self._update_command()

    @property
    def command(self) -> torch.Tensor:
        return self._command

    def compute(self, dt: float) -> None:
        # Auto-reset runs compute() on a freshly reset world; that world must
        # still see phase zero rather than skip its first control frame.
        self.elapsed_s += (self._env.episode_length_buf > 0).float() * dt
        self._update_command()

    def reset(self, env_ids: torch.Tensor | None) -> dict:
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, device=self.device)
        self.elapsed_s[env_ids] = 0.0
        if self.randomize_phase and len(env_ids):
            self.elapsed_s[env_ids] = torch.rand(len(env_ids), device=self.device) * self.period_s
        self._update_command()
        return {}

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        pass

    def _update_command(self) -> None:
        phase = self.elapsed_s / max(self.period_s, 1e-3)
        phase = torch.remainder(phase, 1.0) if self.loop else phase.clamp(0.0, 1.0)
        self._command[:, 0] = torch.cos(2 * torch.pi * phase)
        self._command[:, 1] = torch.sin(2 * torch.pi * phase)
        self._command[:, 2] = 0.0
        self._phase = phase
        upper = torch.searchsorted(self._times, phase).clamp(1, self._times.numel() - 1)
        lower = upper - 1
        span = (self._times[upper] - self._times[lower]).clamp_min(1e-6)
        weight = ((phase - self._times[lower]) / span).unsqueeze(-1)
        self.reference_joint_pos[:] = self._poses[lower] * (1.0 - weight) + self._poses[upper] * weight

    def _update_metrics(self) -> None:
        pass


@_dataclass(kw_only=True)
class TrackCommandCfg(CommandTermCfg):
    class_type: type = TrackCommand
    track_path: str = ""
    period_s: float = 4.0
    settle_s: float = 0.5
    loop: bool = False
    randomize_phase: bool = False
    contract_version: str = TRACK_CONTRACT_VERSION

    def build(self, env):
        return TrackCommand(self, env)


def track_reference_pose(env, command_name: str = "twist", std: float = 0.35) -> torch.Tensor:
    """Dense reward for matching the interpolated reference joint pose."""
    term = env.command_manager.get_term(command_name)
    if not isinstance(term, TrackCommand):
        raise ValueError("track_reference_pose 需要 track 命令")
    robot = env.scene["robot"]
    error = (robot.data.joint_pos[:, term.joint_ids] - term.reference_joint_pos).abs().mean(dim=-1)
    return torch.exp(-(error / std).square())


def track_cycle_complete(env, command_name: str = "twist") -> torch.Tensor:
    """End the episode once the track (plus settle) has been played out."""
    term = env.command_manager.get_term(command_name)
    if not isinstance(term, TrackCommand):
        raise ValueError("track_cycle_complete 需要 track 命令")
    if term.loop:
        return torch.zeros(env.num_envs, dtype=torch.bool, device=term.device)
    return term.elapsed_s >= term.period_s + term.settle_s - 1e-5


def track_contract(period_s: float, keyframes: int, loop: bool = False) -> dict:
    """Portable description exported next to the checkpoint."""
    return {
        "version": TRACK_CONTRACT_VERSION,
        "actor_observation_size": 61, "action_size": 14, "control_hz": 50,
        "twist_slots": ["cos(2*pi*phase)", "sin(2*pi*phase)", "0"],
        "phase_seconds": {"track": period_s, "settle": 0.5},
        "keyframes": keyframes, "loop": loop,
        "head_body_commands": "Near-zero pose command padding; deployment uses zeros.",
        "runtime_adapter_required": True,
        "runtime_note": "Replay the same phase; this is not a velocity policy.",
        "hardware_validated": False,
    }