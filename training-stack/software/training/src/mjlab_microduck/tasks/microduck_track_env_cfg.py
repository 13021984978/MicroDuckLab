"""HD1910 keyframe-track task: follow a joint trajectory authored in the studio.

Derived from the HD1910 velocity task so actuators, observations, sim2real
randomisation and the 61/14/50 contract stay identical; only the command,
the task rewards and the termination change. The track file itself is supplied
per run (``--env.commands.twist.track-path``), so any number of actions share
this one registered task and experiment directory.
"""

from copy import deepcopy
from dataclasses import replace
import json
import os
from pathlib import Path

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers import RewardTermCfg, TerminationTermCfg

from mjlab_microduck.robot.microduck_constants import get_standup_spec
from . import track_mdp
from .microduck_hd1910_env_cfg import (
    MicroduckHD1910RlCfg,
    make_microduck_hd1910_velocity_env_cfg,
)

TRACK_EXPERIMENT = "microduck_hd1910_track"
TRACK_PERIOD_S = 4.0
# Ceiling only: the cycle-complete termination ends each episode on schedule
# without rebuilding the config when a longer track arrives on the CLI.
TRACK_EPISODE_CEILING_S = 25.0

VELOCITY_ONLY_REWARDS = (
    "track_linear_velocity", "track_angular_velocity", "air_time", "foot_clearance",
    "foot_swing_height", "foot_slip", "pose", "body_pose_tracking", "head_pose_bias",
)


def make_microduck_track_env_cfg(play: bool = False, period_s: float = TRACK_PERIOD_S) -> ManagerBasedRlEnvCfg:
    cfg = deepcopy(make_microduck_hd1910_velocity_env_cfg(play=play))
    cfg.scene.entities["robot"].spec_fn = get_standup_spec
    cfg.commands["twist"] = track_mdp.TrackCommandCfg(
        resampling_time_range=(1e9, 1e9), period_s=period_s, randomize_phase=False)
    # `play` has no env-cfg overrides, so the live viewer is pointed at the run's
    # own track through the environment instead of the CLI.
    track_env = os.environ.get("MICRODUCK_TRACK")
    if track_env:
        saved = json.loads(Path(track_env).read_text(encoding="utf-8"))
        cfg.commands["twist"].track_path = str(Path(track_env).resolve())
        cfg.commands["twist"].period_s = float(saved["period_s"])
    for name in VELOCITY_ONLY_REWARDS:
        cfg.rewards.pop(name, None)
    # Keep the family observation layout: 4 head + 6 body command slots exist
    # only as zero padding for this task.
    for name, width in (("head_pose", 4), ("body_pose", 6)):
        cfg.commands[name].ranges = ((-1e-5, 1e-5),) * width
        cfg.commands[name].zero_command_prob = .25
    cfg.rewards["track_reference_pose"] = RewardTermCfg(func=track_mdp.track_reference_pose, weight=3.0)
    cfg.rewards["upright"].weight = 1.0
    cfg.rewards["upright"].params["std"] = .5
    cfg.rewards["action_rate_l2"].weight = -.05
    cfg.curriculum.clear()
    cfg.events.pop("push_robot", None)
    cfg.episode_length_s = TRACK_EPISODE_CEILING_S
    cfg.is_finite_horizon = True
    cfg.terminations["track_cycle_complete"] = TerminationTermCfg(
        func=track_mdp.track_cycle_complete, time_out=True)
    return cfg


MicroduckTrackRlCfg = replace(
    deepcopy(MicroduckHD1910RlCfg),
    experiment_name=TRACK_EXPERIMENT,
    run_name="hd1910_keyframe_track",
)