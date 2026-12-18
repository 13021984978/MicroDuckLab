"""Microduck *bow* (磕头 / kowtow) task — CLOSED-LOOP, no phase clock.

One policy, two postures, driven by a commanded posture flag:
    cmd (twist slot) = [bow_flag, 0, 0]   bow_flag ∈ {0 = STAND, 1 = BOW}
"Stand" is the all-zero command — the same deployment idle as every other
policy. The flag flips mid-episode with a dwell of a few seconds, so each
episode trains the descent, the beak-down hold, the return and standing rest,
plus "hold what you're already doing" (reset state × command are independent).

WHY THIS FILE EXISTS (vs. the ground-pick env it is derived from)
    ground_pick is OPEN-LOOP: its command is [cos(2πφ), sin(2πφ), 0] and every
    task reward is gated by max(0, sin(2πφ)) — the reward knows only where the
    4 s clock is, never whether the beak is actually near the floor. The policy
    therefore cannot decide "I'm done, come up" from what it sees; the runtime
    must replay the same phase table at the same rate.
    Here the gate is the commanded posture itself: ``alpha`` (0 = STAND target,
    1 = BOW target) slewed by SitStandCommand over BOW_RAMP_S. The task rewards
    (``bow_mouth_proximity`` / ``bow_mouth_perpendicular`` in mdp.py) are the
    ground-pick objectives multiplied by that blend. So:
      • the command IS the task variable — flip the flag, the whole reward
        stack re-aims;
      • the policy decides its own path and its own timing (in as many or as
        few steps as it likes), because nothing pays for being at a clock
        position;
      • a fall is a real failure (fell_over termination), not a truncated
        cycle, so "dive forward and lie there" cannot harvest the beak reward.

REWARD STACK (task-space objective, NOT a keyframe imitation)
    BOW side  — beak proximity (wide 0.12 bootstrap + sharp 0.04) and beak
    pointing down, both × alpha. There is NO rewarded BOW joint keyframe: the
    official ground-pick policy proves the duck can physically bring the beak
    to the floor, and letting the legs choose their own solution is what makes
    the motion balanced instead of a pose to be tracked.
    STAND side — the standing-composite (height × upright × leg pose vs HOME)
    from the sitstand env. It needs no command gate: at a real bow the trunk
    drops, tilts and the legs leave HOME, so the product collapses to ≈0 by
    construction. That product is what keeps "just stay standing" from being
    optimal under a BOW command, and "sink into a squat" from being optimal
    under a STAND command.
    Both sides keep ground_pick's feet_grounded / feet_flat / head-impact /
    smoothness terms: a kowtow is a two-feet-planted, no-slam gesture.
    NOTE: the beak is allowed to come within ~1-2 cm; head_impact_penalty
    (weight lowered 2.0 → 1.0 vs ground_pick) is the backstop against a slam,
    not a ban on touching.

DEPLOYMENT (why the obs stays 61-D)
    Layout is byte-identical to walking / ground_pick: [twist(3), head(4),
    body(6)] with head/body zero-padded, 14 actions. The runtime writes 0/1
    into the vx slot of the command buffer; a trained response to a flip is the
    ~BOW_RAMP_S glide. Nothing in obs.rs / policy.rs / the manifest changes.

Joint layout (14 actuated joints):
    0-4 : left  leg (hip_yaw, hip_roll, hip_pitch, knee, ankle)
    5-8 : neck/head (neck_pitch, head_pitch, head_yaw, head_roll)
    9-13: right leg (hip_yaw, hip_roll, hip_pitch, knee, ankle)
"""

import math
from copy import deepcopy

# Symmetry — off, like every other v1.5 microduck env (SYMMETRY_CFG's _OBS_PERM
# predates the 61D layout with command padding).
ENABLE_SYMMETRY = False

# ── Domain randomisation (matched to ground_pick / velocity for sim2real parity)
ENABLE_COM_RANDOMIZATION             = True
ENABLE_HEAD_COM_RANDOMIZATION        = True
ENABLE_KP_RANDOMIZATION              = False
ENABLE_KD_RANDOMIZATION              = False
ENABLE_MASS_INERTIA_RANDOMIZATION    = True
ENABLE_JOINT_FRICTION_RANDOMIZATION  = True
ENABLE_ARMATURE_RANDOMIZATION        = True
ENABLE_VELOCITY_PUSHES               = True
ENABLE_IMU_ORIENTATION_RANDOMIZATION = True
ENABLE_ENCODER_BIAS                  = True

# ── Ranges ────────────────────────────────────────────────────────────────────
COM_RANDOMIZATION_RANGE          = 0.003        # ramped to 0.02 via curriculum
HEAD_COM_RANDOMIZATION_RANGE     = 0.003        # ramped to 0.01
MASS_INERTIA_RANDOMIZATION_RANGE = (0.95, 1.05)
KP_RANDOMIZATION_RANGE           = (0.85, 1.15)  # unused (kp DR off)
KD_RANDOMIZATION_RANGE           = (0.9, 1.1)    # unused (kd DR off)
JOINT_FRICTION_RANDOMIZATION_RANGE = (0.9, 1.1)
ARMATURE_RANDOMIZATION_RANGE     = (0.9, 1.1)
ENCODER_BIAS_RANGE               = (-0.015, 0.015)
IMU_ORIENTATION_RANDOMIZATION_ANGLE = 6.0
# Soft pushes: the bow is a quasi-static gesture with the beak near the floor, so
# the ground-pick value (±0.15) carries over; ±0.3 knocks the duck over mid-bow.
VELOCITY_PUSH_RANGE              = (-0.15, 0.15)
VELOCITY_PUSH_INTERVAL_S         = (3.0, 6.0)

# ── Episode / command timing ──────────────────────────────────────────────────
# 12 s covers 2-3 posture segments: at least one full stand → bow → hold →
# rise → rest cycle with the dwell below.
EPISODE_LENGTH_S = 12.0
# Dwell in each commanded posture. The lower bound must exceed a bow down + a
# partial hold (~1.5-2 s at BOW_RAMP_S = 1.2 plus the policy's own dynamics), so
# "arrive, then hold the beak down" is always trained.
BOW_DWELL_S = (2.5, 5.0)
# Probability a resample commands BOW. 0.5 → every (spawn × command) pair,
# including both holds, gets equal coverage.
BOW_PROB = 0.5

# ── Posture geometry ─────────────────────────────────────────────────────────
# Trunk height while standing — MEASURED standing equilibrium (same constant as
# the sit/standup/sitstand envs; never carry it across robot variants).
STAND_Z = 0.115
# Reference height for alpha=1. Used ONLY to initialise the command blend from
# the spawn posture (a bowed spawn must not be dragged upward by a
# stand-initialised ramp). It is NOT a rewarded target — the bow's height is
# whatever the beak-on-floor solution needs.
BOW_REF_Z = 0.085

# Seconds for the internal target blend to traverse STAND↔BOW. THE anti-crash
# mechanism inherited from sitstand: with an instant step, "dive now" collects
# the full goal jackpot for every step saved and the duck learns to slam. With
# the slew, the task reward fades in at the same rate the command does, so the
# first ~1.2 s of every transition is paid for tracking an easy intermediate.
BOW_RAMP_S = 1.2

# Beak height the proximity rewards aim at (m). 12 mm above the floor: close
# enough to read as a kowtow, far enough that the sharp Gaussian does not fight
# head_impact_penalty.
BEAK_TARGET_Z = 0.012

_LEG_JOINTS  = [0, 1, 2, 3, 4, 9, 10, 11, 12, 13]
_NECK_JOINTS = [5, 6, 7, 8]

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp import dr
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers import (
    CurriculumTermCfg,
    EventTermCfg,
    ObservationTermCfg,
    RewardTermCfg,
    TerminationTermCfg,
)
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.rl import (
    RslRlOnPolicyRunnerCfg,
    RslRlModelCfg,
)
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.tasks.velocity import mdp
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg
from mjlab.tasks.velocity.velocity_env_cfg import make_velocity_env_cfg
from mjlab.utils.noise import UniformNoiseCfg as Unoise

from mjlab_microduck.robot.microduck_constants import MICRODUCK_GROUND_PICK_ROBOT_CFG
from mjlab_microduck.tasks import mdp as microduck_mdp
from mjlab_microduck.tasks.microduck_velocity_env_cfg import (
    MICRODUCK_ROUGH_TERRAINS_CFG,
    HEAD_BODY_NAMES,
)
from mjlab_microduck.tasks.symmetry import PpoWithSymmetryCfg, SYMMETRY_CFG


def make_microduck_bow_env_cfg(
    play: bool = False,
    rough: bool = False,
) -> ManagerBasedRlEnvCfg:
    """Create Microduck bow (commanded kowtow) environment configuration."""

    feet_ground_cfg = ContactSensorCfg(
        name="feet_ground_contact",
        primary=ContactMatch(
            mode="geom",
            pattern=r"^(left_foot_collision|right_foot_collision)$",
            entity="robot",
        ),
        secondary=ContactMatch(mode="body", pattern="terrain"),
        fields=("found", "force"),
        reduce="netforce",
        num_slots=1,
        track_air_time=True,
    )

    self_collision_cfg = ContactSensorCfg(
        name="self_collision",
        primary=ContactMatch(mode="subtree", pattern="trunk_base", entity="robot"),
        secondary=ContactMatch(mode="subtree", pattern="trunk_base", entity="robot"),
        fields=("found",),
        reduce="none",
        num_slots=1,
    )

    # Neck-subtree vs terrain — backstop against slamming the beak down
    # (ground_pick's no-touch enforcement, softened: the bow is allowed to come
    # close, it just must not crash into the floor).
    head_impact_cfg = ContactSensorCfg(
        name="head_impact_contact",
        primary=ContactMatch(mode="subtree", pattern="neck", entity="robot"),
        secondary=ContactMatch(mode="body", pattern="terrain"),
        fields=("force",),
        reduce="netforce",
        num_slots=1,
    )

    foot_frictions_geom_names = ("left_foot_collision", "right_foot_collision")

    # ── Base config ───────────────────────────────────────────────────────────
    cfg = make_velocity_env_cfg()

    # Full-collision robot variant: bowing brings a long lever (trunk + head)
    # over the toes, and the beak ends up millimetres from the floor — the
    # collision-free walking variant cannot represent that contact.
    cfg.scene.entities = {"robot": MICRODUCK_GROUND_PICK_ROBOT_CFG}
    cfg.scene.sensors  = (feet_ground_cfg, self_collision_cfg, head_impact_cfg)
    cfg.viewer.body_name = "trunk_base"

    cfg.episode_length_s = EPISODE_LENGTH_S

    # ── Actions ───────────────────────────────────────────────────────────────
    joint_pos_action = cfg.actions["joint_pos"]
    assert isinstance(joint_pos_action, JointPositionActionCfg)
    joint_pos_action.scale = 1.0

    # ── Rewards: drop walking-specific terms ──────────────────────────────────
    for name in [
        "track_linear_velocity",
        "track_angular_velocity",
        "air_time",
        "foot_clearance",
        "foot_swing_height",
        "foot_slip",
        "pose",
    ]:
        if name in cfg.rewards:
            del cfg.rewards[name]

    # ── Rewards: BOW side — beak to the floor, × commanded bow amount ─────────
    # Two layers, the sitstand height recipe: the wide Gaussian gives gradient
    # from the 0.23 m standing beak height (a sharp one alone leaves the
    # discovery phase with exp(-30) ≈ 0 and the motion is never found), the
    # sharp one makes the last 2 cm worth real gradient instead of a plateau.
    cfg.rewards["bow_mouth_proximity_wide"] = RewardTermCfg(
        func=microduck_mdp.bow_mouth_proximity,
        weight=4.0,
        params={
            "asset_cfg": SceneEntityCfg("robot", site_names=["mouth_tip"]),
            "std": 0.12,
            "target_height": BEAK_TARGET_Z,
            "command_name": "twist",
        },
    )
    cfg.rewards["bow_mouth_proximity"] = RewardTermCfg(
        func=microduck_mdp.bow_mouth_proximity,
        weight=2.0,
        params={
            "asset_cfg": SceneEntityCfg("robot", site_names=["mouth_tip"]),
            "std": 0.04,
            "target_height": BEAK_TARGET_Z,
            "command_name": "twist",
        },
    )
    # Beak pointing down: without it the cheapest way to get a beak near the
    # floor is a face-plant (beak horizontal, head shell on the ground).
    cfg.rewards["bow_mouth_perpendicular"] = RewardTermCfg(
        func=microduck_mdp.bow_mouth_perpendicular,
        weight=1.0,
        params={
            "asset_cfg": SceneEntityCfg("robot", site_names=["mouth_tip"]),
            "command_name": "twist",
        },
    )

    # ── Rewards: STAND side — standing quality, SWITCHED OFF while bowing ─────
    # posture_composite with sit_z == stand_z == STAND_Z and an EMPTY override
    # dict reduces to "height at 0.115 × trunk upright × legs at HOME", and
    # gate_by_command multiplies it by (1 − alpha), so it pays ONLY under a
    # STAND command.
    # THE GATE IS LOAD-BEARING (run 1, plateau at iteration 750): ungated, the
    # height factor is a stiff spring around STAND_Z and a beak-down dip that
    # lowers the trunk 1.5 cm costs ~1.0/step — six times what the wide beak
    # Gaussian pays back per centimetre. The policy learned a 14 cm "polite
    # nod", collected the standing reward THROUGH the whole bow command, and
    # never dove. Gated, holding the standing pose under a BOW command is worth
    # exactly 0, and the beak objective is the only positive mass left.
    cfg.rewards["stand_composite"] = RewardTermCfg(
        func=microduck_mdp.posture_composite,
        weight=3.0,
        params={
            "command_name":    "twist",
            "sit_overrides":   {},
            "joint_indices":   _LEG_JOINTS,
            "sit_z":           STAND_Z,
            "stand_z":         STAND_Z,
            "height_std":      0.03,
            "upright_std":     0.40,
            "pose_std":        0.40,
            "gate_by_command": True,
        },
    )
    # Rise bootstrap — pays for upward trunk motion while STAND is commanded and
    # the trunk is still below 0.125 (just ABOVE the target so the final cm
    # still pays). Destination-only rewards have zero gradient at zero motion;
    # without this the return from a bow parks at the bottom. Zero under a BOW
    # command, so it can never fight the descent.
    cfg.rewards["rise_bootstrap"] = RewardTermCfg(
        func=microduck_mdp.posture_rise_bootstrap,
        weight=0.75,
        params={
            "command_name": "twist",
            "max_height":   0.125,
            "max_vz":       0.08,
        },
    )

    # ── Rewards: stability + feet (ground_pick's tuned set) ───────────────────
    # Upright at 0.2 only: the duck MUST lean forward to bow, so this is a
    # "don't topple sideways / don't lie down" floor, not an anti-lean force.
    cfg.rewards["upright"].params["asset_cfg"].body_names = ("trunk_base",)
    cfg.rewards["upright"].weight = 0.2

    cfg.rewards["body_ang_vel"].params["asset_cfg"].body_names = ("trunk_base",)
    cfg.rewards["body_ang_vel"].weight = -0.05
    cfg.rewards["angular_momentum"].weight = -0.02
    cfg.rewards["soft_landing"].weight = -1e-5

    # Both feet stay planted: a kowtow is a bow from the ankles, not a hop.
    cfg.rewards["feet_grounded"] = RewardTermCfg(
        func=microduck_mdp.feet_grounded_reward,
        weight=3.0,
        params={"sensor_name": feet_ground_cfg.name},
    )
    # Contact alone can't see a foot pivoting onto its edge — this projects
    # gravity into the foot site frame (flat ⇒ xy² ≈ 0).
    cfg.rewards["feet_flat"] = RewardTermCfg(
        func=microduck_mdp.feet_flat_penalty,
        weight=-2.0,
        params={
            "asset_cfg": SceneEntityCfg("robot", site_names=["left_foot", "right_foot"]),
        },
    )

    # ── Rewards: regularisation (ground_pick's slow-careful set, one notch in) ─
    cfg.rewards["action_rate_l2"] = RewardTermCfg(func=mdp.action_rate_l2, weight=-0.1)
    cfg.rewards["neck_action_rate_l2"] = RewardTermCfg(
        func=microduck_mdp.neck_action_rate_l2, weight=-1.0
    )
    cfg.rewards["joint_torques_l2"] = RewardTermCfg(
        func=microduck_mdp.joint_torques_l2, weight=-5e-3
    )
    cfg.rewards["self_collisions"] = RewardTermCfg(
        func=mdp.self_collision_cost,
        weight=-1.0,
        params={"sensor_name": self_collision_cfg.name},
    )
    cfg.rewards["head_impact_penalty"] = RewardTermCfg(
        func=microduck_mdp.body_impact_cost,
        weight=-1.0,
        params={"sensor_name": head_impact_cfg.name, "threshold": 1.0},
    )

    # ── Observations (identical 61D layout to walking / ground_pick) ──────────
    del cfg.observations["actor"].terms["base_lin_vel"]

    cfg.observations["critic"].terms["base_lin_vel"] = ObservationTermCfg(
        func=mdp.base_lin_vel, scale=1.0,
    )
    del cfg.observations["critic"].terms["foot_height"]
    del cfg.observations["actor"].terms["height_scan"]
    del cfg.observations["critic"].terms["height_scan"]

    gravity_term_name = "projected_gravity"
    cfg.observations["actor"].terms[gravity_term_name] = deepcopy(
        cfg.observations["actor"].terms[gravity_term_name]
    )
    cfg.observations["actor"].terms["base_ang_vel"] = deepcopy(
        cfg.observations["actor"].terms["base_ang_vel"]
    )

    cfg.observations["actor"].terms["base_ang_vel"].delay_min_lag = 0
    cfg.observations["actor"].terms["base_ang_vel"].delay_max_lag = 3
    cfg.observations["actor"].terms["base_ang_vel"].delay_update_period = 64
    cfg.observations["actor"].terms[gravity_term_name].delay_min_lag = 0
    cfg.observations["actor"].terms[gravity_term_name].delay_max_lag = 3
    cfg.observations["actor"].terms[gravity_term_name].delay_update_period = 64

    cfg.observations["actor"].terms["base_ang_vel"].noise   = Unoise(n_min=-0.03, n_max=0.03)
    cfg.observations["actor"].terms[gravity_term_name].noise = Unoise(n_min=-0.01, n_max=0.01)
    cfg.observations["actor"].terms["joint_pos"].noise      = Unoise(n_min=-0.001, n_max=0.001)
    cfg.observations["actor"].terms["joint_vel"].noise      = Unoise(n_min=-0.25, n_max=0.25)

    if ENABLE_IMU_ORIENTATION_RANDOMIZATION:
        av = cfg.observations["actor"].terms["base_ang_vel"]
        av.func = microduck_mdp.base_ang_vel_imu_misaligned
        av.params = {"max_angle_deg": IMU_ORIENTATION_RANDOMIZATION_ANGLE}
        g = cfg.observations["actor"].terms[gravity_term_name]
        g.func = microduck_mdp.projected_gravity_imu_misaligned
        g.params = {"max_angle_deg": IMU_ORIENTATION_RANDOMIZATION_ANGLE}

    # 1-ctrl-step lag on joint_vel (Dynamixel present_velocity is ~1 period old).
    cfg.observations["actor"].terms["joint_vel"] = deepcopy(
        cfg.observations["actor"].terms["joint_vel"]
    )
    cfg.observations["actor"].terms["joint_vel"].delay_min_lag = 1
    cfg.observations["actor"].terms["joint_vel"].delay_max_lag = 1
    cfg.observations["actor"].terms["joint_vel"].delay_update_period = 0

    passive_excluded = SceneEntityCfg("robot", joint_names=(r"^(?!passive_).*",))
    for grp in ("actor", "critic"):
        for term in ("joint_pos", "joint_vel"):
            cfg.observations[grp].terms[term] = deepcopy(cfg.observations[grp].terms[term])
            cfg.observations[grp].terms[term].params["asset_cfg"] = deepcopy(passive_excluded)

    if ENABLE_ENCODER_BIAS:
        cfg.events["encoder_bias"].params["bias_range"] = ENCODER_BIAS_RANGE
        cfg.observations["actor"].terms["joint_pos"].params["biased"] = True
        cfg.observations["critic"].terms["joint_pos"].params["biased"] = False
    else:
        cfg.events.pop("encoder_bias", None)

    # ── Pad the command vector to the unified 13D layout ──────────────────────
    # The bow uses slot 0 (the posture flag) and the head is part of the task
    # motion, so the 10 trailing slots (head 4 + body 6) are constant zero. This
    # keeps obs ≡ 61 so the runtime feeds one command buffer to every policy.
    for group in ("actor", "critic"):
        cfg.observations[group].terms["head_command"] = ObservationTermCfg(
            func=microduck_mdp.zero_command_padding, params={"dim": 4},
        )
        cfg.observations[group].terms["body_command"] = ObservationTermCfg(
            func=microduck_mdp.zero_command_padding, params={"dim": 6},
        )

    # ── Command: posture flag in the twist slot (0 = STAND, 1 = BOW) ──────────
    # SitStandCommand is reused as-is: it already resamples a binary flag with a
    # dwell, keeps the raw flag in the obs, and slews an internal blend
    # ``alpha`` at BOW_RAMP_S that the posture_* / bow_* rewards track.
    command: UniformVelocityCommandCfg = cfg.commands["twist"]
    command.rel_standing_envs = 0.0
    command.rel_heading_envs  = 0.0
    command.heading_command   = False
    command.ranges.heading    = None
    command.resampling_time_range = BOW_DWELL_S
    command.debug_vis = False
    _base = {k: v for k, v in vars(command).items() if k != "class_type"}
    cfg.commands["twist"] = microduck_mdp.SitStandCommandCfg(
        **{
            **_base,
            "sit_prob": BOW_PROB,   # "sit" = the alpha=1 posture = the bow
            "ramp_s":   BOW_RAMP_S,
            "sit_z":    BOW_REF_Z,  # only used to init alpha from spawn height
            "stand_z":  STAND_Z,
        }
    )

    # ── Terminations ──────────────────────────────────────────────────────────
    # KEEP fell_over (bad_orientation, 70°): unlike sit/stand up, a bow is done
    # ON THE FEET. Without it, "topple forward and leave the beak on the floor"
    # is the cheapest way to hold the beak reward, and the episode never ends,
    # so the fall is never paid for. 70° is well clear of a real bow (~25-35°).
    cfg.terminations["nan_state"] = TerminationTermCfg(
        func=microduck_mdp.robot_state_is_nan,
        time_out=False,
    )

    # ── Events ────────────────────────────────────────────────────────────────
    cfg.events["expand_bam_friction_fields"] = EventTermCfg(
        func=microduck_mdp.expand_bam_friction_fields,
        mode="startup",
    )
    cfg.events["reset_action_history"] = EventTermCfg(
        func=microduck_mdp.reset_action_history,
        mode="reset",
    )
    cfg.events["foot_friction"].params["asset_cfg"].geom_names = foot_frictions_geom_names
    cfg.events["foot_friction"].params["ranges"] = (0.7, 1.3)
    cfg.events["reset_base"].params["pose_range"]["z"] = (0.11, 0.12)

    if ENABLE_VELOCITY_PUSHES:
        interval = (2.0, 4.0) if play else VELOCITY_PUSH_INTERVAL_S
        cfg.events["push_robot"] = EventTermCfg(
            func=mdp.push_by_setting_velocity,
            mode="interval",
            interval_range_s=interval,
            params={
                "velocity_range": {
                    "x": VELOCITY_PUSH_RANGE,
                    "y": VELOCITY_PUSH_RANGE,
                },
                "asset_cfg": SceneEntityCfg("robot"),
            },
        )

    if ENABLE_COM_RANDOMIZATION:
        cfg.events["randomize_com"] = EventTermCfg(
            func=dr.body_ipos,
            mode="reset",
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=("trunk_base",)),
                "operation": "add",
                "ranges": (-COM_RANDOMIZATION_RANGE, COM_RANDOMIZATION_RANGE),
            },
        )

    if ENABLE_HEAD_COM_RANDOMIZATION:
        cfg.events["randomize_head_com"] = EventTermCfg(
            func=dr.body_ipos,
            mode="reset",
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=HEAD_BODY_NAMES),
                "operation": "add",
                "ranges": (-HEAD_COM_RANDOMIZATION_RANGE, HEAD_COM_RANDOMIZATION_RANGE),
            },
        )

    if ENABLE_KP_RANDOMIZATION or ENABLE_KD_RANDOMIZATION:
        kp_range = KP_RANDOMIZATION_RANGE if ENABLE_KP_RANDOMIZATION else (1.0, 1.0)
        kd_range = KD_RANDOMIZATION_RANGE if ENABLE_KD_RANDOMIZATION else (1.0, 1.0)
        cfg.events["randomize_motor_gains"] = EventTermCfg(
            func=microduck_mdp.randomize_delayed_actuator_gains,
            mode="reset",
            params={
                "asset_cfg": SceneEntityCfg("robot"),
                "operation": "scale",
                "kp_range": kp_range,
                "kd_range": kd_range,
            },
        )

    if ENABLE_MASS_INERTIA_RANDOMIZATION:
        _mi_lo, _mi_hi = MASS_INERTIA_RANDOMIZATION_RANGE
        cfg.events["randomize_mass_inertia"] = EventTermCfg(
            func=dr.pseudo_inertia,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=("trunk_base",)),
                "alpha_range": (math.log(_mi_lo) / 2.0, math.log(_mi_hi) / 2.0),
            },
        )

    if ENABLE_JOINT_FRICTION_RANDOMIZATION:
        cfg.events["randomize_joint_friction"] = EventTermCfg(
            func=microduck_mdp.randomize_bam_friction,
            mode="reset",
            params={
                "asset_cfg": SceneEntityCfg("robot"),
                "scale_range": JOINT_FRICTION_RANDOMIZATION_RANGE,
            },
        )

    if ENABLE_ARMATURE_RANDOMIZATION:
        cfg.events["randomize_armature"] = EventTermCfg(
            func=dr.joint_armature,
            mode="reset",
            params={
                "asset_cfg": SceneEntityCfg("robot", joint_names=(r".*",)),
                "operation": "scale",
                "ranges": ARMATURE_RANDOMIZATION_RANGE,
            },
        )

    # ── Terrain ───────────────────────────────────────────────────────────────
    if not rough:
        cfg.scene.terrain.terrain_type = "plane"
        cfg.scene.terrain.terrain_generator = None
    else:
        cfg.scene.terrain.terrain_type = "generator"
        cfg.scene.terrain.terrain_generator = MICRODUCK_ROUGH_TERRAINS_CFG
        if play:
            cfg.scene.terrain.terrain_generator.curriculum = False
            cfg.scene.terrain.terrain_generator.num_cols = 5
            cfg.scene.terrain.terrain_generator.num_rows = 5

    # ── Curriculum ────────────────────────────────────────────────────────────
    if not rough:
        del cfg.curriculum["terrain_levels"]
    del cfg.curriculum["command_vel"]

    # Action-rate: light during discovery (the bow is a big coordinated motion;
    # starting at -2.0 like ground_pick would tax the very motion we want), then
    # velocity-parity -1.0.
    cfg.curriculum["action_rate_weight"] = CurriculumTermCfg(
        func=microduck_mdp.reward_weight,
        params={
            "reward_name":   "action_rate_l2",
            "weight_stages": [
                {"step": 0,         "weight": -0.1},
                {"step": 500 * 24,  "weight": -0.3},
                {"step": 1000 * 24, "weight": -0.6},
                {"step": 1500 * 24, "weight": -1.0},
            ],
        },
    )

    if ENABLE_COM_RANDOMIZATION:
        cfg.curriculum["com_range"] = CurriculumTermCfg(
            func=microduck_mdp.com_range_curriculum,
            params={
                "event_name": "randomize_com",
                "range_stages": [
                    {"step": 0,         "range": 0.003},
                    {"step": 500 * 24,  "range": 0.005},
                    {"step": 1000 * 24, "range": 0.01},
                    {"step": 1500 * 24, "range": 0.015},
                    {"step": 2000 * 24, "range": 0.02},
                ],
            },
        )

    if ENABLE_HEAD_COM_RANDOMIZATION:
        cfg.curriculum["head_com_range"] = CurriculumTermCfg(
            func=microduck_mdp.com_range_curriculum,
            params={
                "event_name": "randomize_head_com",
                "range_stages": [
                    {"step": 0,         "range": 0.003},
                    {"step": 500 * 24,  "range": 0.005},
                    {"step": 1000 * 24, "range": 0.01},
                ],
            },
        )

    # Push curriculum — delayed (the sitstand lesson): a push while the duck is
    # learning to hold itself over its toes makes exploration net-negative and
    # the skill is never found.
    if ENABLE_VELOCITY_PUSHES:
        cfg.curriculum["push_magnitude"] = CurriculumTermCfg(
            func=microduck_mdp.push_curriculum,
            params={
                "event_name": "push_robot",
                "push_stages": [
                    {"step": 0,         "velocity_range": {"x": (0.0, 0.0),   "y": (0.0, 0.0)}},
                    {"step": 1500 * 24, "velocity_range": {"x": (-0.05, 0.05), "y": (-0.05, 0.05)}},
                    {"step": 2000 * 24, "velocity_range": {"x": (-0.10, 0.10), "y": (-0.10, 0.10)}},
                    {"step": 2500 * 24, "velocity_range": {"x": VELOCITY_PUSH_RANGE, "y": VELOCITY_PUSH_RANGE}},
                ],
            },
        )

    return cfg


# ── RL runner config ──────────────────────────────────────────────────────────

MicroduckBowRlCfg = RslRlOnPolicyRunnerCfg(
    actor=RslRlModelCfg(
        hidden_dims=(512, 256, 128),
        activation="elu",
        obs_normalization=True,  # normalizer MUST be baked into the ONNX by export.py
        distribution_cfg={
            "class_name": "GaussianDistribution",
            "init_std": 1.0,
            "std_type": "scalar",
        },
    ),
    critic=RslRlModelCfg(
        hidden_dims=(512, 256, 128),
        activation="elu",
        obs_normalization=True,
    ),
    algorithm=PpoWithSymmetryCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.01,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
        symmetry_cfg=SYMMETRY_CFG if ENABLE_SYMMETRY else None,
    ),
    wandb_project="mjlab_microduck",
    experiment_name="microduck_bow",
    run_name="microduck_bow",
    save_interval=250,
    num_steps_per_env=24,
    max_iterations=6_000,
)
