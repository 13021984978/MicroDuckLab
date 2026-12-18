"""Sit down, lie down, get back up — one duck, one brain, three postures.

The trick the lab's "sample duck" chips made obvious: a reference figure can
be posed sitting or lying, but nothing TRAINED could put a real duck through
the sequence. This recipe does: from a stand, fold into a sit, roll down onto
its back, then push itself back up onto both feet and hold the stand.

WHY A STAGE MACHINE AND NOT A TIMETABLE. A clock ("at 3.2 s be lying down")
prices the trick on the schedule's feasibility, and the first thing a scratch
policy does is miss the schedule and then spend the episode paying for it. The
sequence is the SKILL, not its timing, so the target posture changes only when
the duck has actually reached the previous one, and reaching it is latched —
the reward is "be where the sequence says you are now" with a bonus for
arriving, exactly the imitation idea with authored poses instead of a clip.

WHY IT STARTS FROM A STAND. Every stage test here starts where a person would
start the story. The get-up half is warm-started from `getup-a4` (4M steps,
12/12 recoveries with the neck back home), so the new learning is the way DOWN
— folding into a sit without toppling, then settling onto its back instead of
crashing there.

THE POSES ARE THE LAB'S OWN SAMPLE POSES (`viz_server.MANNEQUIN_POSES`): the
same joint tables the mannequin chips plant, so "what the duck should look like
sitting" has one definition in this repo and a picture to check it against.
They are duplicated here because the training env must not import a FastAPI
server module; the numbers are copied, and `tests` should keep them in step.

WHAT THIS RECIPE CANNOT DO. It cannot teach a sit it never reaches: a duck
flat on its back never folds itself up by accident, but a duck standing never
sits down by accident either. The sit stage pays for the fold from the first
step (pose tracking alone is a slope, not a cliff), and if a run parks in
"stand" the fix is the same one getup needed — a MID-START spawn that begins
the episode already half-sitting, not a bigger weight.
"""

import numpy as np

from .. import contract as C
from .core import (
    Behavior,
    RewardTerm,
    _action_rate_pen,
    _head_up_blend,
    _joint_vel_pen,
    _limit_parking_pen,
    _register,
    _upright,
)

# ---------------------------------------------------------------- postures
# Index order is C.JOINT_NAMES: left hip yaw/roll/pitch, knee, ankle, then
# neck_pitch, head_pitch/yaw/roll, then the right leg mirrored.
def _template(hip_pitch: float, knee: float, ankle: float,
              neck: float = 0.0, head: float = 0.0) -> np.ndarray:
    """A symmetric leg pose on top of DEFAULT_POSE's roll/yaw."""
    j = np.array(C.DEFAULT_POSE, dtype=np.float64)
    j[2], j[11] = hip_pitch, -hip_pitch
    j[3], j[12] = knee, -knee
    j[4], j[13] = ankle, -ankle
    j[5], j[6] = neck, head
    return j


STAND_J = np.array(C.DEFAULT_POSE, dtype=np.float64)
# 坐: knees folded, ankles flat, hips down — a duck sitting on its haunches,
# leaning back off its feet. This is NOT the mannequin's deep fold (1.15/1.90):
# that one is only reachable by falling backwards through it, and 4 training
# runs proved the point. Measured on the posed model, this one HOLDS with the
# servos at z 0.059 m (0.49 of a stand), gz -0.79, with three non-foot floor
# contacts — its backside is genuinely down.
SIT_J = _template(0.88, 1.11, -0.65, neck=0.15, head=0.15)
# 躺: on its back, legs nearly straight and slightly folded — the "supine"
# mannequin. Trunk pitch does the work; the legs only have to stop resisting.
LIE_J = _template(0.30, 0.45, 0.0)


def _gravity_for(pitch: float) -> np.ndarray:
    """Body-frame gravity for a trunk pitched `pitch` about y (+ = nose down).

    Same convention as `_projected_gravity`, so "match the target attitude"
    is a dot product in the frame the policy already observes (obs[3:6]).
    """
    return np.array([np.sin(pitch), 0.0, -np.cos(pitch)], dtype=np.float64)


# Trunk height each posture HOLDS at, as a fraction of the standing height:
# measured by placing the duck in the pose, dropping it onto the floor and
# letting the servos hold it for 0.6 s — sit 0.055 m (0.46), supine 0.046 m
# (0.39). Placed kinematics alone reads 0.057 / 0.050; the settled figure is
# the one a policy can actually reach.
SIT_Z_FRAC = 0.30
LIE_Z_FRAC = 0.39

# Stage list. 0 and 3 both want a stand, but they are different jobs: 0 is the
# start (it just has to not fall over before the trick begins), 3 is the
# finish (it has to get there from its back and hold it).
_STAND, _SIT, _LIE, _RISE = 0, 1, 2, 3
PHASES = ("stand", "sit", "lie", "rise")


def _target(env, stage: int):
    """(joints, target gravity, target trunk z) for one stage."""
    if stage == _SIT:
        # 45 deg back, not the mannequin's 26: a duck that folds its legs under
        # itself does NOT land on the sample pose's exact lean — driven all the
        # way down it settles at ~65 deg back (measured, open-loop), so the
        # target sits in the middle of the range a real sit occupies.
        return SIT_J, _gravity_for(-1.05), SIT_Z_FRAC * env.stand_z
    if stage == _LIE:
        return LIE_J, _gravity_for(-np.pi / 2), LIE_Z_FRAC * env.stand_z
    return STAND_J, _gravity_for(0.0), float(env.stand_z)


def _att_wide(stage: int) -> float:
    """Per-stage tolerance on the attitude: the sit is a RANGE, not an angle."""
    return 0.45 if stage == _SIT else 0.55


# ------------------------------------------------------------------- scores

def _two_layer(d2: float, wide: float, tight: float) -> float:
    return (0.5 * float(np.exp(-d2 / wide ** 2))
            + 0.5 * float(np.exp(-d2 / tight ** 2)))


def _pose_score(env, target: np.ndarray) -> float:
    """Joints against the stage's pose, mean-square so no one joint (or 14 of
    them) can swamp the layer: sigma is quoted per joint, in radians."""
    q = env._joint_qpos()
    d2 = float(((q - target) ** 2).mean())
    return _two_layer(d2, 0.85, 0.25)


def _attitude_score(env, g_target: np.ndarray, wide: float = 0.55) -> float:
    g = env._projected_gravity()
    d2 = float(((g - g_target) ** 2).sum())
    return _two_layer(d2, wide, 0.18)


def _height_score(env, z_target: float) -> float:
    d2 = (float(env._trunk_xpos[2]) - z_target) ** 2
    return _two_layer(d2, 0.045, 0.013)


def _current(env):
    return _target(env, getattr(env, "_du_stage", _STAND))


# -------------------------------------------------------------- the salary
def _props_down(env) -> int:
    """Floor contacts that are not feet. On a held stand this is zero; during
    the sit and the lie it is the whole point, so it is only charged (and only
    gates the salary) in the two standing stages."""
    feet = set(env.foot_geoms.values())
    v = 0
    n = int(env.data.ncon)
    if n:
        con = env.data.contact
        for i in range(n):
            a, b = int(con.geom1[i]), int(con.geom2[i])
            other = b if a == env.floor_geom else a if b == env.floor_geom else None
            if other is not None and other not in feet:
                v += 1
    return v


def _stand_raw(env) -> float:
    """Upright AND tall AND on both feet AND nothing else on the floor."""
    c = env.foot_contact_state
    if not (c["left"] and c["right"]):
        return 0.0
    if _props_down(env) > 0:
        return 0.0
    if float(env._projected_gravity()[2]) > -0.85:
        return 0.0
    if float(env._trunk_xpos[2]) < env.stand_z - 0.045:
        return 0.0
    return float(_upright(env))


def _stage_ok(env, stage: int) -> bool:
    """Has the duck actually ARRIVED in this stage's posture?

    Deliberately stricter than the reward: tracking pays for getting close,
    the latch only fires on the real thing. Without that split a policy can
    "arrive" at the sit by falling through it in one frame and carry the
    bonus into a lie it never chose.
    """
    joints, g_target, z = _target(env, stage)
    gz = float(env._projected_gravity()[2])
    if stage == _STAND:
        return _stand_raw(env) > 0.05
    if stage == _SIT:
        # A sit is a BAND, not an angle: butt down, legs folded, chest still up
        # (0..72 deg back). Pinning it to one lean made the ladder unreachable
        # — the duck either stayed standing or fell straight past the target
        # onto its back, and 1.7M steps never latched a single sit.
        # No joint-pose gate: attitude + backside-on-floor + height already
        # pin this down, and a pose gate was what kept the ladder frozen while
        # the duck sat correctly in its OWN arrangement of the legs (measured
        # pose 0.07 against the authored table, butt firmly down).
        return (_props_down(env) > 0
                and gz < -0.15
                and float(env._trunk_xpos[2]) < 0.82 * env.stand_z)
    # On its back the trunk's z axis lies HORIZONTAL — gz is ~0, not +1 (that
    # would be upside down). Measured: gz 0.00, gx -1.00, trunk 0.050 m.
    return (abs(gz) < 0.30
            and _props_down(env) >= 2
            and float(env._trunk_xpos[2]) < 0.60 * env.stand_z)


# ------------------------------------------------------- per-episode state
# Where an episode starts. Stand-in-the-middle is the real test, but a policy
# warm-started from a standing duck will NOT fold itself down on its own (the
# first 1M steps did exactly that: 8/8 rollouts stood still for the whole 18 s),
# so a slice of episodes starts already half-way — the same mid-start trick
# that got `getup` off its back. Probabilities are (stand, sit, lie).
SPAWN_PROBS = (0.45, 0.30, 0.25)


def _place(env, joints: np.ndarray, pitch: float) -> None:
    """Drop `joints` onto the floor with the trunk pitched `pitch`, servos
    already holding that pose."""
    import mujoco

    q = env.data.qpos
    q[:] = 0.0
    q[env.joint_qpos_adr] = joints
    cp, sp = np.cos(pitch / 2.0), np.sin(pitch / 2.0)
    q[3:7] = [cp, 0.0, sp, 0.0]
    q[2] = 0.4
    env.data.qvel[:] = 0.0
    mujoco.mj_forward(env.model, env.data)
    ft = np.zeros(6)
    lowest = min(mujoco.mj_geomDistance(env.model, env.data, g, env.floor_geom,
                                        1.0, ft)
                 for g in range(env.model.ngeom) if g != env.floor_geom)
    q[2] -= lowest - 0.001
    env.data.qvel[:] = 0.0
    env.data.ctrl[env.ctrl_adr] = joints
    mujoco.mj_forward(env.model, env.data)


def _du_reset(env) -> None:
    """Called at the end of every reset, after the spawn family posed it."""
    import mujoco

    env._du_hold = 0
    env._du_arrived = 0.0
    env._du_done = False
    env._du_streak = 0
    r = env._rng
    roll = r.random()
    stage = _STAND if roll < SPAWN_PROBS[0] else (
        _SIT if roll < SPAWN_PROBS[0] + SPAWN_PROBS[1] else _LIE)
    env._du_stage = stage
    if stage == _STAND:
        # A stand is never exactly the keyframe on a real start, and a policy
        # trained on one exact pose wobbles when the lab's slot offsets place
        # the same duck — so every episode starts somewhere slightly else.
        q = env.data.qpos[env.joint_qpos_adr]
        q[:] = q + r.uniform(-0.05, 0.05, size=q.shape)
        env.data.qvel[:] = 0.0
        env.data.ctrl[:] = q
        mujoco.mj_forward(env.model, env.data)
        return
    joints, _, _ = _target(env, stage)
    pitch = -1.05 if stage == _SIT else -np.pi / 2
    jitter = r.uniform(-0.06, 0.06, size=joints.shape)
    _place(env, joints + jitter, pitch + r.uniform(-0.12, 0.12))


def _du_obs(env) -> None:
    """Which rung of the ladder is being asked for, IN THE OBSERVATION.

    This is the hook whose absence wasted five training runs. The policy is
    memoryless: with the stage invisible, "fold down" and "push back up" are
    the SAME observation with OPPOSITE targets, so PPO learned the compromise
    that satisfies both on average — a stable half-sit plop that never lands
    a posture, never advances, and reads as a duck that went down and stopped.
    The stage rides the body-command slots (noise for every other behavior),
    the same trick the imitation clip's phase uses, so the 61-dim contract is
    untouched.
    """
    stage = getattr(env, "_du_stage", _STAND)
    env.body_cmd[0] = stage / 3.0
    env.body_cmd[1] = 1.0 if getattr(env, "_du_done", False) else 0.0


def _du_update(env) -> None:
    """Advance the sequence when the current posture is reached, and keep the
    one-shot arrival bonus flag for exactly one step."""
    env._du_arrived = 0.0
    stage = getattr(env, "_du_stage", _STAND)
    if stage >= _RISE:
        if _stand_raw(env) > 0.05:
            env._du_streak = getattr(env, "_du_streak", 0) + 1
            env._du_hold = getattr(env, "_du_hold", 0) + 1
        else:
            env._du_streak = 0
            env._du_hold = 0
        # 0.5 s of a real stand AFTER the whole sequence: that is the trick
        # finishing, not a duck that popped up between wobbles.
        if env._du_hold >= 25 and not env._du_done:
            env._du_done = True
            env._du_arrived = 1.0
        return
    # A FORGIVING tally, not a strict streak: one jittery frame must not undo
    # a posture that is otherwise held (the lie is placed, settled and
    # re-placed every reset, and its first frames always wobble — a strict
    # streak meant the lie NEVER latched and `finished` stayed at exactly 0.0
    # for 1.3M steps). Decay-by-two still refuses a duck that merely falls
    # THROUGH a posture on its way down.
    if _stage_ok(env, stage):
        env._du_hold = getattr(env, "_du_hold", 0) + 1
    else:
        env._du_hold = max(getattr(env, "_du_hold", 0) - 2, 0)
    # The lie gets the shortest rope: it is the one posture the next move
    # (pushing back up) leaves immediately, and the duck has to be allowed to
    # get up without the ladder losing count of where it is.
    need = {_STAND: 4, _SIT: 6, _LIE: 4}[stage]
    if env._du_hold >= need:
        env._du_stage = stage + 1
        env._du_hold = 0
        env._du_arrived = 1.0
        return
    # Safety valve: a duck that dives straight past the sit onto its back is
    # already in the lie. The ladder follows it rather than stranding it on a
    # rung it cannot climb back to — but the sit's arrival bonus is NOT paid
    # for a posture it never held, so the money still points at a real sit.
    if stage == _SIT and _stage_ok(env, _LIE):
        env._du_stage = _LIE
        env._du_hold = 0


# ------------------------------------------------------------------- terms
def _du_pose(env) -> float:
    joints, _, _ = _current(env)
    return _pose_score(env, joints)


def _du_attitude(env) -> float:
    stage = getattr(env, "_du_stage", _STAND)
    _, g, _ = _current(env)
    return _attitude_score(env, g, _att_wide(stage))


def _du_height(env) -> float:
    _, _, z = _current(env)
    return _height_score(env, z)


def _du_descend(env) -> float:
    """A slope, not a cliff, and it stops where the posture is.

    Tracking alone is FLAT where the duck starts, so a policy parked in the
    stand reads no gradient toward sitting at all — the first 1M steps parked
    there (8/8 rollouts stood still for the full 18 s). This pays for the
    fraction of the drop already given up, and SATURATES at the stage's own
    height, so diving past the pose pays no more than reaching it.
    """
    stage = getattr(env, "_du_stage", _STAND)
    if stage not in (_SIT, _LIE):
        return 0.0
    _, _, z_target = _target(env, stage)
    frac = (env.stand_z - float(env._trunk_xpos[2])) / max(
        env.stand_z - z_target, 1e-3)
    return float(np.clip(frac, 0.0, 1.0))


def _du_sit_contact(env) -> float:
    """Paid for its BACKSIDE actually being on the floor while the sequence is
    asking for a sit. Without this the duck found the cheap way down — a deep
    crouch, feet flat, trunk upright, z 0.068 m — which is not sitting, and
    nothing in the reward sheared it toward putting its butt down (0/6 rollouts
    parked there for the whole episode)."""
    if getattr(env, "_du_stage", _STAND) != _SIT:
        return 0.0
    if float(env._projected_gravity()[2]) > -0.15:   # flat on its back already
        return 0.0
    return min(_props_down(env), 3) / 3.0


def _du_crouch_pen(env) -> float:
    """Rent for being LOW ON ITS FEET while a sit is being asked for.

    The duck's cheapest way down turned out to be an ultra-deep crouch (z 0.052
    m, feet flat, trunk still upright, backside in the air) — it reads as
    "crouching", not "sitting", and it collects nearly the whole descent pay
    for free. This is the bill that makes that pose worse than the sit; it is
    charged only in the sit stage and only once the duck is already low, so it
    never discourages starting the descent.
    """
    if getattr(env, "_du_stage", _STAND) != _SIT:
        return 0.0
    if _props_down(env) > 0:
        return 0.0
    if float(env._trunk_xpos[2]) > 0.75 * env.stand_z:
        return 0.0
    return 1.0


def _du_salary(env) -> float:
    """A held stand — paid only in the standing stages, ramped so a duck that
    dwells out-earns one that flickers upright and drops back."""
    if getattr(env, "_du_stage", _STAND) not in (_STAND, _RISE):
        return 0.0
    raw = _stand_raw(env)
    if raw <= 0.0:
        return 0.0
    streak = getattr(env, "_du_streak", 0) if getattr(env, "_du_stage", 0) == _RISE else 25
    return raw * (0.3 + 0.7 * min(streak / 25.0, 1.0))


def _du_arrived(env) -> float:
    """One step of pay for landing a posture in the sequence (and a bigger
    one for landing the last). Bounded by construction: each stage latches
    once per episode."""
    return float(getattr(env, "_du_arrived", 0.0))


def _du_finished(env) -> float:
    return 1.0 if getattr(env, "_du_done", False) else 0.0


def _du_stand_rent(env) -> float:
    """Rent for resting on anything but the feet — only while the sequence
    expects a stand. Charged during the sit and the lie it would be a bill for
    doing the trick."""
    if getattr(env, "_du_stage", _STAND) not in (_STAND, _RISE):
        return 0.0
    return -min(0.25 * _props_down(env), 1.0)


def _du_report(env) -> list[str]:
    stage = getattr(env, "_du_stage", _STAND)
    joints, g, z = _current(env)
    return [f"stage: {PHASES[min(stage, len(PHASES) - 1)]}"
            f"{' (finished)' if getattr(env, '_du_done', False) else ''}",
            f"pose {_pose_score(env, joints):.2f} "
            f"attitude {_attitude_score(env, g):.2f} "
            f"height {_height_score(env, z):.2f}",
            f"gz {float(env._projected_gravity()[2]):+.2f} "
            f"z {float(env._trunk_xpos[2]):.3f} "
            f"(target {z:.3f})",
            f"non-foot floor contacts: {_props_down(env)}"]


def _du_caption(env) -> str:
    stage = getattr(env, "_du_stage", _STAND)
    return (f"{PHASES[min(stage, 3)]}"
            f"{'+' if getattr(env, '_du_done', False) else ''} "
            f"gz {float(env._projected_gravity()[2]):+.2f} "
            f"z {float(env._trunk_xpos[2]):.3f}")


_register(Behavior(
    id="downup",
    emoji="🪑",
    title="Sit down, lie down, get up",
    description=(
        "From standing: fold into a sit, settle onto its back, then push "
        "itself back up onto both feet and hold the stand — one brain, one "
        "unbroken sequence."
    ),
    how_it_learns=(
        "The sequence is a ladder of three postures, and the duck is paid for "
        "tracking whichever one the ladder is asking for right now: the sit's "
        "leg fold and lean, the lie's flat back, the stand's height and "
        "balance. It only moves to the next rung once it has actually ARRIVED "
        "in the current one, so the trick cannot be shortcut by collapsing "
        "through it. Landing each posture pays a one-off bonus, and the last "
        "rung — a real stand on both feet with nothing else touching the "
        "floor — pays the big one."
    ),
    keywords=("sit down", "sit", "lie down", "lay down", "sit and lie",
              "sit lie get up", "down and up", "sit down lie down stand up"),
    terms=(
        RewardTerm("stage_pose",
                   "Points for matching the posture the sequence is asking for "
                   "right now (stand, sit or lie)",
                   5.0, _du_pose),
        RewardTerm("stage_attitude",
                   "Points for the body being tilted the way that posture is "
                   "(upright, leaning back in a sit, flat on its back)",
                   3.0, _du_attitude),
        RewardTerm("stage_height",
                   "Points for the body sitting at the height that posture "
                   "implies",
                   2.0, _du_height),
        RewardTerm("descend",
                   "Points for height already given up while the sequence is "
                   "heading down — the slope that makes sitting reachable",
                   3.0, _du_descend),
        RewardTerm("sit_contact",
                   "Points for putting its backside on the floor while the "
                   "sequence is asking for a sit (a crouch does not count)",
                   5.0, _du_sit_contact),
        RewardTerm("crouch_penalty",
                   "Rent for staying low on its feet when the sequence wants a "
                   "sit — a deep crouch is not a sit",
                   1.5, _du_crouch_pen, is_penalty=True),
        RewardTerm("stand_salary",
                   "Big points for a held stand — both feet, nothing else on "
                   "the floor, head home (paid at the start and the finish)",
                   8.0, _du_salary),
        RewardTerm("arrived",
                   "A one-off payment for landing each posture in the sequence",
                   60.0, _du_arrived),
        RewardTerm("finished",
                   "The big one-off payment for coming all the way back up to "
                   "a held stand",
                   200.0, _du_finished),
        RewardTerm("head_up",
                   "Points for keeping the head in its natural pose",
                   0.5, _head_up_blend),
        RewardTerm("resting_on_the_floor",
                   "Rent for resting on anything but its feet — charged only "
                   "while the sequence expects a stand",
                   1.2, _du_stand_rent, is_penalty=True),
        RewardTerm("no_limit_parking",
                   "Penalty for levering off joints jammed against their end "
                   "stops",
                   1.0, _limit_parking_pen, is_penalty=True),
        RewardTerm("smooth_moves",
                   "Small penalty for jerky, twitchy movements",
                   0.25, _action_rate_pen, is_penalty=True),
        RewardTerm("gentle_joints",
                   "Small penalty for flailing the joints fast",
                   0.2, _joint_vel_pen, is_penalty=True),
    ),
    default_steps=4_000_000,
    success_metric="fraction of episodes that walk the whole sequence and end in a held stand",
    episode_s=18.0,          # ~3 s down, ~1 s on its back, ~2 s up, then hold
    scene="all",             # the trunk and head must be able to REST on the floor
    terminate_on_fall=False,  # lying on the floor is the middle of the trick
    height_termination=False, # the sit and the lie are both under the z-kill
    state_fn=_du_update,
    obs_fn=_du_obs,
    reset_fn=_du_reset,
    caption_fn=_du_caption,
    report_fn=_du_report,
))
