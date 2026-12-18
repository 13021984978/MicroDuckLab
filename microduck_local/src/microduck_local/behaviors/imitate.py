from .airflip import *  # noqa: F401,F403 — cascades the full upstream namespace,

# mirroring the flat file's definition order exactly (each module sees
# everything defined before it, helpers included).

# ------------------------------------------------ imitation (authored motion)
# Instead of discovering a maneuver, TRACK one an animator keyframed. The
# reward stops being a landscape to explore and becomes "be where the clip
# says you should be right now" — the standard fix when a trick is too hard
# to stumble into, and the reason most published robot flips exist.

_MI_SHAKE_AMP = 1.0      # head_yaw peak of the 摇头 clip, rad
_MI_JITTER_BAND = 0.12   # per-joint second difference below this is free
_MI_JITTER_CAP = 1.0     # most the chatter term may take from one step


def _mi_pose_match(env) -> float:
    """Joints matching the reference pose for this instant. Two-layer: the
    wide layer keeps a gradient when the body is nowhere near the clip
    (which is where every run starts), the tight layer pays for precision."""
    ref, _ = env.clip.at(env.step_count)
    q = env._joint_qpos()
    d2 = float(((q - ref) ** 2).sum())
    return (0.5 * float(np.exp(-d2 / 6.0 ** 2))
            + 0.5 * float(np.exp(-d2 / 2.0 ** 2)))


def _mi_rotation_match(env) -> float:
    """Body rotation matching the clip's timeline.

    Two regimes, because one measure cannot serve both. A one-shot FLIP needs
    the accumulator (rotation past 180° must keep counting). A LOOPING gait
    needs the instantaneous attitude — and using the accumulator there was a
    silent disaster: it only counts BACKWARD rotation and clips at zero, so a
    duck face-planting FORWARD scored a constant ~80% of this term while
    lying on the floor. Nothing in the recipe noticed it had fallen."""
    _, ref_pitch = env.clip.at(env.step_count)
    if env.clip.loop:
        g = env._projected_gravity()
        pitch_now = float(np.arctan2(g[0], -g[2]))   # 0 upright, + = nose-down
        d = pitch_now - ref_pitch
    else:
        # Clip pitch is sim/editor convention (negative = lean back); the
        # accumulator counts backward rotation as positive. Negate to compare.
        d = float(env._bf_rot) - (-ref_pitch)
    return (0.5 * float(np.exp(-(d ** 2) / 2.0 ** 2))
            + 0.5 * float(np.exp(-(d ** 2) / 0.7 ** 2)))


def _mi_head_match(env) -> float:
    """The HEAD joints following the clip, paid on their own.

    `pose_match` sums squared error over all fourteen joints, so the one joint
    a head-shake clip is about (head_yaw, +/-1 rad) is a 1/14 slice of a 4.0
    term: the first 2M-step run stood rock-steady and swung the head by 3-6
    degrees, because standing still was worth 16.5 per step and shaking was
    worth crumbs. This prices the shake where the clip puts it."""
    ref, _ = env.clip.at(env.step_count)
    q = env._joint_qpos()
    d2 = float(((q[C.HEAD_JOINT_IDS] - ref[C.HEAD_JOINT_IDS]) ** 2).sum())
    # Three kernels, and the money is in the tight ones. A wide Gaussian
    # (sigma 1.0 rad, ~57 deg) pays 0.93 for a 0.26 rad miss, which is why the
    # 3M-step policy stalled at +0.78/-0.26 against a clip asking for
    # +/-0.85: it collected the coarse payment and never finished the swing.
    # Only the 0.12 rad kernel can be satisfied by actually reaching the
    # reference, and the wide one stays purely as a gradient beacon.
    #
    # PHASE WEIGHT (added after the 2M run at 2026-11-28 collapsed): a shake
    # clip passes through yaw 0 three times per cycle (start, centre, end), so
    # a statue standing still matched the reference exactly for roughly half
    # the frames and collected the wide kernel there — measured 3.4 of the
    # 12.0 weight per step for doing nothing. That free dole, not the kernel
    # width, is what made standing as lucrative as performing. Scaling by how
    # hard the clip is actually asking for a swing removes it: at yaw 0 the
    # term pays nothing, at the extremes it pays in full.
    phase = float(np.clip(np.abs(ref[C.HEAD_JOINT_IDS]).max() / _MI_SHAKE_AMP, 0.0, 1.0))
    return phase * (0.25 * float(np.exp(-d2 / 0.9 ** 2))
                    + 0.45 * float(np.exp(-d2 / 0.35 ** 2))
                    + 0.30 * float(np.exp(-d2 / 0.12 ** 2)))


def _mi_jitter(env) -> float:
    """Penalty for servo chatter: the SECOND difference of the action (<= 0).

    `smooth_moves` prices the first difference, which cannot tell a deliberate
    fast swing from noise -- a 2-second head shake legitimately moves the jaw
    joint ~0.06 rad per 20 ms step, and taxing that is taxing the trick itself.
    The second difference separates them by frequency: for a sinusoid at
    omega it scales like (omega*dt)^2 = 0.004 of the amplitude, but for
    step-to-step chatter it scales like 4x. So what a head-shake costs here is
    ~0.0003/step while what a buzz costs is ~1/step."""
    a = np.asarray(env.last_action, dtype=np.float64)
    a1 = getattr(env, "_im_jit_a1", None)
    a2 = getattr(env, "_im_jit_a2", None)
    env._im_jit_a2 = None if a1 is None else a1
    env._im_jit_a1 = a.copy()
    if a1 is None or a2 is None:
        return 0.0
    d2 = a - 2.0 * a1 + a2
    # TWO GUARDS, both learned from the run that died at 2M steps.
    #
    # 1. A free band. Unbounded -sum(d2^2) against a policy that has not yet
    #    learned to stand measured -139 per step, while standing still pays
    #    only ~15: staying alive was a 9:1 loss, so PPO did the only sensible
    #    thing and learned to fall over in ~12 steps to stop the meter. Every
    #    penalty here must be affordable out of the income it competes with.
    #    A real swing's second difference sits well inside the band, so the
    #    trick itself is free; only chatter above it is taxed.
    # 2. A per-step cap, so no single term can ever out-earn survival again.
    excess = np.abs(d2) - _MI_JITTER_BAND
    np.maximum(excess, 0.0, out=excess)
    return max(-float((excess ** 2).sum()), -_MI_JITTER_CAP)


def _mi_fell(env) -> float:
    """-1 ONCE per episode, on the first step it is found fallen (<= 0).

    `terminate_on_fall` alone only stops the income; it hands the policy no
    bill, so quitting early is a legal shortcut. This puts a price on the
    terminal itself — latched per episode, because a duck lying on the floor
    for a frame before the reset would otherwise be billed every step and
    turn a 20 into a 100."""
    if not env.terminate_on_fall:
        return 0.0
    fell = bool(env._projected_gravity()[2] > env.FALL_GRAVITY_Z)
    if env.height_termination:
        fell = fell or bool(env._trunk_xpos[2] < env.FALL_HEIGHT)
    if not fell:
        return 0.0
    eid = int(getattr(env, "episode_id", 0))
    if getattr(env, "_mi_fell_eid", None) == eid:
        return 0.0
    env._mi_fell_eid = eid
    return -1.0


def _mi_on_feet(env) -> float:
    """Still standing on your feet, for a LOOPING gait: upright AND at
    standing height AND actually touching the floor with a foot. A pose-match
    reward alone is blind to this — the joint angles of a run cycle are just
    as matchable lying face-down on the floor, which is exactly what the
    first run policy learned to do."""
    if not env.clip.loop:
        return 0.0
    c = env.foot_contact_state
    if not (c["left"] or c["right"]):
        return 0.0
    z = float(env._trunk_xpos[2])
    tall = float(np.exp(-((z - env.stand_z) ** 2) / 0.05 ** 2))
    return float(_upright(env)) * tall


def _mi_no_slip(env) -> float:
    """Penalty for a planted foot SLIDING (<= 0). Upstream's walking task
    prices this at -0.1 for a reason: without it the cheapest way to satisfy
    a gait's poses is to skate — feet moving through the cycle while stuck to
    the floor — which looks like walking and travels nowhere."""
    if not env.clip.loop:
        return 0.0
    total = 0.0
    for side in ("left", "right"):
        if not env.foot_contact_state[side]:
            continue
        v6 = _v6_buf(env)
        mujoco.mj_objectVelocity(env.model, env.data, mujoco.mjtObj.mjOBJ_GEOM,
                                 env.foot_geoms[side], v6, 0)
        total += float(v6[3] ** 2 + v6[4] ** 2)
    return -total


def _mi_no_spin(env) -> float:
    """Penalty for yawing (<= 0). Upstream commands zero turn rate and pays
    for tracking it; we have no command channel here, so price the spin
    directly — the duck was corkscrewing instead of running straight."""
    if not env.clip.loop:
        return 0.0
    return -float(env._gyro[2] ** 2)


def _mi_travel(env) -> float:
    """For a LOOPING clip (a gait): actually go somewhere. Matching a run
    cycle's poses is satisfied just as well by running on the spot, which is
    the classic way an imitation reward gets gamed — so forward travel is
    priced on its own, and only for loops."""
    if not env.clip.loop:
        return 0.0
    fwd, _, _ = _base_vel(env)
    return float(np.clip(fwd / 0.3, 0.0, 1.0)) * float(_upright(env))


def _mi_end_upright(env) -> float:
    """Once a ONE-SHOT clip is over, be standing — the landing is the part a
    reference clip cannot specify, because it depends on how the physics
    actually went. A loop has no end, so this stays out of its way."""
    if env.clip.loop or env.step_count < env.clip.steps:
        return 0.0
    c = env.foot_contact_state
    if not (c["left"] and c["right"]):
        return 0.0
    z = float(env._trunk_xpos[2])
    tall = float(np.exp(-((z - env.stand_z) ** 2) / 0.06 ** 2))
    return float(_upright(env)) * tall


_register(Behavior(
    id="imitate",
    emoji="🎬",
    title="Copy the animation",
    description=(
        "Physically perform a keyframed motion clip: match the authored pose "
        "and rotation at every instant, then land and stand."
    ),
    how_it_learns=(
        "This one is not asked to invent anything. An animation clip says "
        "where every joint should be at each moment, and the duck earns for "
        "being there — so the hard search for 'how do I flip' becomes the far "
        "easier problem of 'follow this'. What it still has to solve is the "
        "physics: momentum, contact and balance are not in the clip, and no "
        "keyframe can fake them."
    ),
    keywords=("copy the animation", "imitate", "follow the clip",
              "animation clip", "motion clip", "do the animation"),
    terms=(
        # Weights reflect what an IN-PLACE, periodic clip needs, not a gait or
        # a flip. The first three recipes here charged 16.5/step for standing
        # still (rotation_match + on_feet + pose_match all maxed by a statue)
        # and paid the actual motion out of a 1/14 joint slice, so the policy
        # learned to stand and shivered its head 3-6 degrees. A statue now
        # scores ~12 and a correct shake ~24.
        RewardTerm("pose_match", "Points for matching the animation's pose right now (legs/stance floor)",
                   2.0, _mi_pose_match),
        RewardTerm("head_match", "Points for the head joints following the clip (a head-shake clip lives here)",
                   14.0, _mi_head_match),
        RewardTerm("rotation_match", "Points for matching the animation's rotation timing",
                   0.5, _mi_rotation_match),
        RewardTerm("stick_it", "Big points for standing on both feet when a trick clip ends (one-shot clips only)",
                   0.0, _mi_end_upright),
        RewardTerm("on_feet", "Points for staying on its feet at full height (looping clips)",
                   10.0, _mi_on_feet),
        RewardTerm("no_slip", "Penalty for planted feet skating along the floor", 1.0,
                   _mi_no_slip, is_penalty=True),
        RewardTerm("no_spin", "Penalty for turning instead of going straight", 0.6,
                   _mi_no_spin, is_penalty=True),
        RewardTerm("travel", "Points for actually moving forward (looping clips like a run)",
                   0.0, _mi_travel),
        RewardTerm("gentle_head", "Penalty each time the head hits the floor, scaled by impact",
                   1.5, _gentle_plant_pen, is_penalty=True),
        RewardTerm("soft_landings", "Penalty for slamming down hard", 1.0,
                   _soft_landing_pen, is_penalty=True),
        RewardTerm("no_limit_parking", "Penalty for grinding joints against their end stops", 1.2,
                   _limit_parking_pen, is_penalty=True),
        RewardTerm("save_energy", "Penalty for straining the motors", 0.3,
                   _torque_pen, is_penalty=True),
        # One-tick smoothness: damped hard here because it mostly measures
        # optimizer noise, and it also fights a deliberate fast swing.
        RewardTerm("smooth_moves", "Penalty for jerky, twitchy movements", 0.6,
                   _action_rate_pen, is_penalty=True),
        # Two-tick smoothness: only the second difference can tell a servos
        # buzz from a head shake, and a buzz is what the board actually did.
        # Banded and capped inside the term (see _mi_jitter): the 2.0 weight
        # it carried unbounded is exactly what killed the previous run.
        RewardTerm("jitter", "Penalty for step-to-step servo chatter (2nd difference of the action)",
                   1.0, _mi_jitter, is_penalty=True),
        RewardTerm("stay_upright", "Points for keeping the body upright", 3.0, _upright),
        # A terminal has to cost something, or quitting is free and the
        # policy buys a short life to escape a long bill.
        RewardTerm("fall_penalty", "Penalty on the step the episode ends in a fall", 20.0,
                   _mi_fell, is_penalty=True),
    ),
    default_steps=3_000_000,
    success_metric="how closely the authored motion is reproduced, and whether it lands",
    episode_s=4.0,        # the clip plus time to settle on the landing
    scene="all",
    terminate_on_fall=True,
    # A clip that is meant to be performed ON ITS FEET must not be allowed to
    # finish lying down: the fall ends the episode instead (PPO then loses the
    # rest of the clip for free, which is the penalty a shaped term cannot
    # express — see the head-shake run that learned to lie still and collect
    # pose_match + rotation_match for the full four seconds).
    state_fn=_bf_update,  # the rotation accumulator the clip is compared against
    clip_name="backflip",
    # Asymmetric because it carries a CLIP, not because of any clip's own
    # left/right content. The clip phase rides in body_cmd[4:6] (obs 59/60,
    # see _get_obs) and the mirror map negates the cos slot, so M sends phase
    # p to pi - p: it TIME-REFLECTS the clip. The prior then asks for the
    # mirrored action at an unrelated instant of the motion, which no clip
    # satisfies — the shipped backflip clip is exactly mirror-symmetric
    # frame by frame and still fails it. That is why this is a flat False and
    # not derived from the clip; tests/test_symmetry.py carries the numbers.
    symmetric=False,
))




# Star-export EVERYTHING (helpers included) so downstream modules and the
# package __init__ can reassemble the old flat-module surface exactly.
__all__ = [n for n in dir() if not n.startswith("__")]
