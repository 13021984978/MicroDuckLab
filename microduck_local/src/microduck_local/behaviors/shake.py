"""摇头（head shake）—— 相位条件化，只动脖子。

为什么要有这个 recipe
--------------------
板子上原来那个"摇头"是一段零指令的动作片段：它没有外部时钟，节拍完全
由 `last_action` 反馈闭环自己长出来。仿真里物理引擎把环路延迟撑开，它
落在慢速大幅那一档，看着像摇头；实机上总线同步读一次要 12.7 ms（20 ms
控制周期的 63%），舵机又跟不上 1.2–1.6 rad 的下发，环路跳到 5–6 Hz、
边打边饱和——腿和脖子一起抽。

实测（103 帧，25 Hz）：
  · 10 个腿关节全部在动，下发 1.2–1.6 rad，实到 0.2–0.43 rad（≈20%）
  · 把腿的输出缩到 0.6 倍，整个振荡直接死掉（head_yaw 摆幅归零）

v1/v2 的教训（两轮 1.5M/2M 步都失败）：把"现在是正弦的哪一段"只写进奖励、
不写进观测，61 维的无记忆网络根本看不见时间，于是学成"停在目标均值不动"
——实测 head_yaw 恒定 +0.264 rad、30 秒内零次过零。**相位必须在 obs 里。**

所以这里拿 clip 当时钟：`clips/摇头.json` 本身就是一条已知曲线（2 秒一个
往返，只写 head_yaw），它的 (sin, cos) 由 `BehaviorEnv` 填进两个 command 槽
（`motion.phase_signal`，板端部署时喂同样的值），策略就能真的"跟拍"。
幅度按实机能力缩到 0.35 rad（clip 原值是 1.0 rad，实机顶死），腿用惩罚按住。

部署时它对应一个 episodic 技能，进/出都从站姿起，和 board 上
`[pad] a = "shake"` 的技能位对齐。
"""
from .core import *

import math  # noqa: E402 — core 的星号导出不保证带出 math

import mujoco  # noqa: E402 — 只有脚底打滑那项用得到，但必须在这里 import

# ---------------------------------------------------------------- 时钟与目标
#: 引用 clips/摇头.json：2 秒一个完整往返（左-中-右-中），只写 head_yaw。
CLIP_NAME = "摇头"
#: 头左右各摆 0.35 rad（±20°）—— 实机脖子能干净跟上的幅度（clip 是 1.0）。
SHAKE_AMPLITUDE = 0.35

#: head_yaw 在 14 维关节向量里的位置（5 neck_pitch, 6 head_pitch, 7 yaw, 8 roll）。
_HEAD_YAW = 7


def _shake_phase(env) -> tuple[float, float]:
    """(sin, cos) of the clip phase —— 和 env 写进观测 command 槽的那两个数
    完全一致，奖励和策略才不会互相打架。"""
    return env.clip.phase(env.step_count)


def _shake_target(env) -> float:
    s, _c = _shake_phase(env)
    return SHAKE_AMPLITUDE * s


# ------------------------------------------------------------------ 奖励项
def _yaw_follow(env) -> float:
    """头真的跟住那条正弦曲线（宽层 + 紧层，远处也有梯度）。"""
    err = float(env._joint_pos_rel()[_HEAD_YAW]) - _shake_target(env)
    # 0.3/0.7 而不是 0.5/0.5：宽层太重时"停在均值不动"也能拿不少分。
    return (0.3 * float(np.exp(-(err ** 2) / 0.30 ** 2))
            + 0.7 * float(np.exp(-(err ** 2) / 0.08 ** 2)))


def _yaw_speed_follow(env) -> float:
    """跟住目标的速度，而不只是位置——否则慢慢漂过去也算对。"""
    steps = max(1, int(env.clip.steps))
    want = (SHAKE_AMPLITUDE * 2.0 * math.pi
            * math.cos(2.0 * math.pi * (env.step_count % steps) / steps)
            / (steps / 50.0))
    got = float(env._joint_vel()[_HEAD_YAW])
    return float(np.exp(-((got - want) ** 2) / 0.45 ** 2))


def _legs_quiet(env) -> float:
    """腿关节速度惩罚（<= 0）。实测抖动的来源就是这里。

    2026-12-03：这条已经从两条摇头配方里**撤掉**。它把"腿别乱抽"写成了"腿一动
    就罚"，而脑袋左右甩 0.35 rad 时，身体和脚底板的反作用必须靠踝/胯吸收——罚死
    腿，唯一剩下的出路就是整个身体跟着转、脚底打滑，最后侧翻。留下的约束改成
    "脚不许离地、不许滑"（`_feet_planted` / `_feet_slip`），踝可以动，但脚不能动。"""
    v = env._joint_vel()[C.LEG_JOINT_IDS]
    return -float((v ** 2).sum()) / (0.6 ** 2 * len(v))


def _legs_still(env) -> float:
    """腿关节别停在偏置位（<= 0）。同上，2026-12-03 已从摇头配方里撤掉：它把
    "别摆新站姿"变成了"腿必须钉死在零位"，和"用踝吸收颈部反力矩"直接冲突。"""
    q = env._joint_pos_rel()[C.LEG_JOINT_IDS]
    return -float((q ** 2).mean()) / (0.15 ** 2)


def _feet_planted(env) -> float:
    """两只脚都在地上（0..1）。替换 `legs_quiet` 的那条约束的真正主语：脚。"""
    c = env.foot_contact_state
    return 1.0 if (c["left"] and c["right"]) else 0.0


def _feet_slip(env) -> float:
    """落地脚的水平滑动速度（<= 0）。脚可以承重、踝可以转，但脚底板不许在地上
    蹭——摇头时身体被反力矩推着走，最先露馅的就是这里（实机上是轮子/脚垫在桌上
    打滑）。饱和在单脚约 0.5 cm/s（第一版 2 cm/s 太松，实测滑到 0.02 m/s 才罚满，
    等于没罚）。"""
    v6 = getattr(env, "_shake_v6", None)
    if v6 is None:
        v6 = env._shake_v6 = np.zeros(6)
    tot = 0.0
    for side, gid in env.foot_geoms.items():
        if not env.foot_contact_state[side]:
            continue
        mujoco.mj_objectVelocity(env.model, env.data,
                                 mujoco.mjtObj.mjOBJ_GEOM, gid, v6, 0)
        tot += float(v6[3] ** 2 + v6[4] ** 2)
    return -min(tot / (0.008 ** 2), 1.0)


def _hold_heading(env) -> float:
    """整集不许转身（<= 0）：偏离起始朝向 6° 就罚满。

    这一项和 `face_home` 的区别只在**刻度**。`_face_home_pen` 是给"慢慢转了一
    圈"兜底的宽尺子（36° 才罚满、权重 1），而实测摇头 20 s 会稳定漂 3–4°——在
    那把尺子下每步只值 -0.009，等于白送。这里 6° 罚满：漂 3° 时每步 -0.75，已经
    比摇头挣的那几分可观。
    第一版把这里收到 3°，结果策略为了保住朝向反而开始**侧倾**（tilt 峰值 16.8°、
    摔 2/10）——转身和侧倾可以互相顶账，所以转身这一维不能单独往死里拧，得配
    `_level_body` 一起压。"""
    home = getattr(env, "home_yaw", None)
    if home is None:
        return 0.0
    dyaw = _trunk_yaw(env) - home
    dyaw = float(np.arctan2(np.sin(dyaw), np.cos(dyaw)))
    return -min((dyaw / 0.105) ** 2, 1.0)


def _hold_spot(env) -> float:
    """整集不许挪窝（<= 0）：水平位置离起点 1 cm 就罚满。同上，只是把
    `stay_home` 的尺子收紧到"肉眼看不出来"。"""
    if getattr(env, "home_xy", None) is None:
        return 0.0
    x, y = float(env.data.xpos[env.trunk_body_id][0]), \
        float(env.data.xpos[env.trunk_body_id][1])
    dx, dy = x - env.home_xy[0], y - env.home_xy[1]
    return -min((dx * dx + dy * dy) / (0.010 ** 2), 1.0)


def _level_body(env) -> float:
    """身子端平（<= 0）：偏离竖直 3° 就罚满。

    摔之前一定是先歪：实测摔跤的那几个 run，tilt 到 12° 之后 0.2 s 就倒了，而
    `stay_upright` 用的是宽高斯，12° 处照样付大钱，所以"快歪了"这件事在奖励里
    没有陡坡。这里把 0–3° 之外削成负分，给"别歪"一个明确的墙。"""
    q = env.data.qpos[3:7] if env.data.qpos.shape[0] >= 7 else None
    if q is None:
        return 0.0
    # 机身竖直分量：世界系 z 轴在 body 系的投影，tilt = acos(|R[2,2]|)
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    up_z = 1.0 - 2.0 * (x * x + y * y)
    tilt = math.acos(max(-1.0, min(1.0, up_z)))
    return -min((tilt / 0.052) ** 2, 1.0)


def _body_still(env) -> float:
    """躯干"身体不动"的显式价格（<= 0）：侧倾/俯仰角速度、原地扭转角速度、
    水平滑移各一份。之前配方里只有 `stay_home`（位置）和 `stay_upright`（姿态），
    中间那块"身体正在慢慢转过去"没人管 —— 转够 20° 之后重力分量就把鸭子带倒了，
    而每一帧的奖励都还很好看。这一项买的就是"身体停在原地别转"。"""
    w = env._gyro
    fwd, lat, _ = _base_vel(env)
    tilt_rate = float(w[0] ** 2 + w[1] ** 2)
    yaw_rate = float(w[2] ** 2)
    slide = float(fwd ** 2 + lat ** 2)
    return -min(0.35 * tilt_rate + 1.2 * yaw_rate + 6.0 * slide, 1.0)


def _neck_steady(env) -> float:
    """颈部除 yaw 外的三个关节别跟着一起抽。"""
    ids = [i for i in C.HEAD_JOINT_IDS if i != _HEAD_YAW]
    v = env._joint_vel()[ids]
    return -float((v ** 2).sum()) / (0.8 ** 2 * len(ids))


_register(Behavior(
    id="shake",
    suggest="摇头",
    emoji="🙅",
    title="Head shake",
    description=(
        "站在原地只摇脑袋：脖子左右各摆 20°，身体和四条腿一动不动，"
        "像在说“不行不行”——腿上不做任何动作。"
    ),
    how_it_learns=(
        "节拍来自一条 2 秒的循环参考片段：它的相位（sin/cos）被写进观测的两个"
        "命令槽，所以网络看得见“现在是正弦的哪一段”，可以真的跟拍。每个控制步"
        "按“头有没有跟住那条线”给分，同时按“腿有没有乱动”扣分。早先两轮把节拍"
        "只写进奖励、不写进观测，结果学成了停在目标均值上一动不动——这正是这次"
        "改用 clip 相位的原因。"
    ),
    keywords=("shake", "head shake", "shake head", "摇头", "摇个头", "摇一下头",
              "摇脑袋", "晃头", "head yaw", "只摇头"),
    # 时钟：引用既有片段，env 会把它的相位喂进 obs（motion.phase_signal）。
    clip_name=CLIP_NAME,
    terms=(
        RewardTerm("yaw_follow", "Points for keeping the head on the reference sine", 5.0, _yaw_follow),
        RewardTerm("yaw_speed_follow", "Points for swinging at the right speed, not drifting", 3.0,
                   _yaw_speed_follow),
        RewardTerm("feet_planted", "Points for keeping both feet on the floor", 1.5, _both_feet_down),
        RewardTerm("flat_feet", "Points for keeping the soles flat on the floor", 0.8, _flat_feet),
        RewardTerm("neck_steady", "Penalty for twitching neck pitch/roll alongside the yaw", 1.5,
                   _neck_steady, is_penalty=True),
        RewardTerm("smooth_moves", "Penalty for jerky, twitchy joint targets", 1.5,
                   _action_rate_pen, is_penalty=True),
        RewardTerm("stay_home", "Penalty for wandering off the spot (tight: 1 cm)", 2.0,
                   _hold_spot, is_penalty=True),
        RewardTerm("face_home", "Penalty for twisting the body (tight: 6 deg)", 3.0,
                   _hold_heading, is_penalty=True),
        RewardTerm("level_body", "Penalty for tilting the body past 3 deg", 3.0,
                   _level_body, is_penalty=True),
        RewardTerm("feet_slip", "Penalty for skidding a planted foot sideways (tight: 8 mm/s)", 4.0,
                   _feet_slip, is_penalty=True),
        RewardTerm("body_still", "Penalty for leaning, twisting or sliding the trunk", 2.0,
                   _body_still, is_penalty=True),
        _upright_term(3.0, wide=True),
    ),
    default_steps=2_000_000,
    success_metric="head_yaw 跟随参考正弦的误差（rad），要求 <0.08",
    episode_s=20.0,
    # 摇头是左右对称的，但相位带方向（先左后右）；镜像先验会把相位也翻过来。
    symmetric=False,
))


# ====================================================================== #
# 自由摇头（不需要时钟）                                                    #
# ====================================================================== #
# 上面那版靠外部喂 sin/cos 当节拍。板子只在 ground_pick 槽算相位，别的槽一律
# 给常数指令，所以那版到了板子上就不动。这一版把"什么时候该往回摆"写成一个
# **只看当前状态的开关**，不含任何时间量：
#
#   · 头往右走过 +0.72A、或往左走过 -0.72A  → 该往回摆了
#   · 没到边界                            → 保持当前方向（方向取自 head_yaw 角速度）
#   · 还完全没动（|v| < 0.06）            → 先往右踢一脚启动
#
# 奖励就是"以 0.7 rad/s 朝这个方向摆"。这是一条纯状态反馈律：没有计时器、
# 没有相位槽、也没有靠 last_action 自激的延迟环路，所以板端给常数指令也能转。
# 摆幅由 ±0.72A 的换向线兜住，周期由摆速决定（约 1.5–2 s 一个往返），
# 具体快慢会随舵机跟随能力浮动 —— 幅度不会漂。
FREE_AMPLITUDE = 0.35        # 换向线 0.72 × 0.35 ≈ ±0.25 rad，实际峰值 ~0.3
FREE_SWING_SPEED = 0.70      # rad/s：由此定周期，约 1.5–2 s 一个往返
_FREE_SWITCH = 0.72          # 换向线 = FREE_SWITCH × FREE_AMPLITUDE
_FREE_DEADBAND = 0.06        # 起动判据：角速度低于这个就当"还没动"


def _free_direction(env) -> float:
    """该往哪边摆：+1 向右、-1 向左。只读当前状态，不看时间。"""
    y = float(env._joint_pos_rel()[_HEAD_YAW])
    v = float(env._joint_vel()[_HEAD_YAW])
    edge = _FREE_SWITCH * FREE_AMPLITUDE
    if y > edge:
        return -1.0
    if y < -edge:
        return 1.0
    if abs(v) > _FREE_DEADBAND:
        return 1.0 if v > 0.0 else -1.0
    return 1.0


def _free_target(env) -> float:
    """该摆到的角度：±FREE_AMPLITUDE，方向由 `_free_direction` 决定。

    这就是把相位版那条正弦换成"两个端点 + 一条换向线"：到了 ±0.72A 就掉头去
    另一侧，没到就接着走。仍然只读状态，不含任何时间量。"""
    return FREE_AMPLITUDE * _free_direction(env)


def _free_target_track(env) -> float:
    """头有没有到"现在该在的那个端点"（宽层 + 紧层，交给窄层去压准）。

    v3 的关键改动：v1/v2 都在奖励"摆多快"，结果网络学成"停在一个偏角上高频小抖"
    （v1 峰峰 0.072 rad，v2 峰峰 0.142 rad、均值 -0.087、25–50 Hz 抖动）。
    这里改成奖励"到没到 ±0.35"——和相位版里 proven 的写法一致，只是目标由
    状态开关给，不走时钟。"""
    err = float(env._joint_pos_rel()[_HEAD_YAW]) - _free_target(env)
    return (0.3 * float(np.exp(-(err ** 2) / 0.30 ** 2))
            + 0.7 * float(np.exp(-(err ** 2) / 0.08 ** 2)))


def _free_metrics(env):
    """这个 episode 里的慢量：低通后的角度 ylp、速度 vlp、峰包络 peak、偏置 bias。

    v4/v5 学到的教训：训练 rollout 里策略是**带探索噪声采样**的（std 最大 0.6），
    那份采样噪声本身就推着脑袋晃，0.08 s 低通只削掉四成，于是"幅度"这项一直被
    "被噪声推着晃"骗满 —— 训练里 peak 0.24、干净回放只剩 0.02。
    这里低通加长到 0.25 s：50 Hz 的白噪声被压到 1/12，而 1 Hz 的真摆只削 2%。

    peak —— 低通后最近摆到过多大（每秒衰减 0.15 rad）。
    bias —— 低通后最近 ~1 s 偏向哪边（停在 +0.3 会让它顶到 +0.3）。

    这些量都只在奖励里，不进观测，导出的策略依然无记忆、不需要时钟。
    """
    st = getattr(env, "_free_state", None)
    if st is None or st["eid"] != env.episode_id:
        y0 = float(env._joint_pos_rel()[_HEAD_YAW])
        st = {"eid": env.episode_id, "ylp": y0, "vlp": 0.0, "peak": 0.0,
              "bias": 0.0, "vprev": 0.0, "step": -1}
        env._free_state = st
    if st["step"] == env.step_count:
        return st
    st["step"] = env.step_count
    y = float(env._joint_pos_rel()[_HEAD_YAW])
    prev = st["ylp"]
    st["ylp"] += (0.02 / 0.25) * (y - st["ylp"])          # 0.25 s 低通
    st["vlp"] = (st["ylp"] - prev) / 0.02
    st["peak"] = max(abs(st["ylp"]), st["peak"] - 0.15 * 0.02)
    st["bias"] += (0.02 / 1.0) * (st["ylp"] - st["bias"])  # ~1 s 的偏置窗
    return st


def _free_too_fast(env) -> float:
    """别摇成 3 Hz 的颤（<= 0）——v7 回放峰峰 0.8 rad 但 3.5 Hz，看着像哆嗦不像摇头。

    0.25 s 低通会把 3 Hz 以上的速度快削掉（只剩 1/6），所以"摆速"这项比分不出
    1 Hz 和 3.5 Hz，得用**未滤波**的角速度单独压：超过 3.0 rad/s 开始罚。
    ±0.35 rad、1.2 Hz 的峰速约 2.6 rad/s，正好不挨罚；3.5 Hz 的峰速 8.8 rad/s，
    一罚到底。"""
    v = abs(float(env._joint_vel()[_HEAD_YAW]))
    over = max(v - 3.0, 0.0) / 3.0
    return -min(over * over, 1.0)


def _free_peak_amp(env) -> float:
    """低通后的摆速（0..1）——v7 从"奖幅度"改成"奖持续在动"。

    结构性理由：v4–v6 都在奖励"摆到过多大"，可它有个便宜的等价解——**一次摆到
    ±0.34 停在那儿**（v6 回放：峰峰 0.307、均值 +0.339、30 秒零次过零）。幅度
    这个量只看"到过"，不看"还在不在动"，永远会被"停住"偷走。

    改成"低通后的角速度要持续 ≥0.8 rad/s"之后，停住立刻没分，而单向一直走又被
    0.5 rad 的软墙拦住，唯一能同时满足的做法就是**来回摆**。0.25 s 低通保证这份
    分数买不到 4 Hz 的碎抖（同样幅值下只剩 1/12 的速度）。"""
    v = abs(_free_metrics(env)["vlp"])
    return min(v / 0.8, 1.0)


def _free_no_bias(env) -> float:
    """平均别偏在一边（0..1）——防止它整个身体围着偏角摇。"""
    b = _free_metrics(env)["bias"]
    return float(np.exp(-(b ** 2) / 0.20 ** 2))


def _free_at_edge(env) -> float:
    """到端点并停一下（0..1）——把 ±0.30 变成一个有引力的"家"。"""
    st = _free_metrics(env)
    return float(np.exp(-((abs(st["ylp"]) - 0.30) ** 2) / 0.12 ** 2)
                 * np.exp(-(st["vlp"] ** 2) / 0.25 ** 2))


def _free_speed_follow(env) -> float:
    """顺带奖励"朝目标方向真的在动"（线性，0..1），同样只看低通后的速度。"""
    v = _free_metrics(env)["vlp"]
    s = _free_direction(env)
    if v * s <= 0.0:
        return 0.0
    return min(abs(v) / FREE_SWING_SPEED, 1.0)


def _free_accel_pen(env) -> float:
    """头的角加速度罚（<= 0）——碎抖的加速度是慢摆的十几倍，一罚就现原形。"""
    st = _free_metrics(env)
    v = float(env._joint_vel()[_HEAD_YAW])
    a = (v - st["vprev"]) / 0.02
    st["vprev"] = v
    return -min(a * a / 900.0, 1.0)


def _free_amp_guard(env) -> float:
    """别越过 ±0.5 rad（换向线之外的软墙，<= 0）。"""
    over = abs(float(env._joint_pos_rel()[_HEAD_YAW])) - 0.50
    return -max(0.0, over) ** 2 / (0.08 ** 2)


_register(Behavior(
    id="shake_free",
    suggest="自由摇头",
    emoji="🌀",
    title="Head shake (no clock)",
    description=(
        "只摇脑袋、腿不动，而且不需要外部节拍：没有任何相位/时间信号进观测，"
        "网络靠自己的关节角度反馈来回摆，板上给常数指令也能一直摇。"
    ),
    how_it_learns=(
        "奖的是“低通之后脑袋还在持续地摆”（≥0.8 rad/s），不奖“摆到过多大”。因为"
        "幅度只问“到过没有”，永远能被“一次摆到 0.34 就停住”偷走（v6 就是这么输的："
        "回放峰峰 0.31、均值 +0.34、30 秒零次过零）。改成持续摆速之后，停住立刻没分，"
        "单向一直走又被 ±0.5 rad 的软墙拦住，唯一解就是来回摆。0.25 s 低通让这份分"
        "买不到 4 Hz 碎抖（同幅值下只剩 1/12 的速度），再用未滤波角速度压住 >3 rad/s"
        "的高速颤（v7 的 3.5 Hz 哆嗦）。全程没有任何相位/时间进观测。"
    ),
    keywords=("自由摇头", "不用时钟", "不接相位", "clockless shake", "free shake",
              "shake free", "自己摇头", "独立摇头"),
    # 不挂 clip：没有相位进观测，导出的策略就是真正不需要时钟的。
    clip_name=None,
    terms=(
        RewardTerm("swing_all", "Points for keeping the head moving at a real pace (≥0.8 rad/s)", 6.0,
                   _free_peak_amp),
        RewardTerm("no_bias", "Points for averaging in the middle instead of parking on one side", 1.5,
                   _free_no_bias),
        RewardTerm("at_edge", "Points for arriving at ±0.30 rad and settling there", 0.5,
                   _free_at_edge),
        RewardTerm("neck_calm", "Penalty for jerking the neck (what dithering looks like)", 2.0,
                   _free_accel_pen, is_penalty=True),
        RewardTerm("too_fast", "Penalty for wagging so fast it looks like a tremble", 3.0,
                   _free_too_fast, is_penalty=True),
        RewardTerm("amp_guard", "Penalty for swinging past ±0.5 rad", 3.0,
                   _free_amp_guard, is_penalty=True),
        RewardTerm("neck_steady", "Penalty for twitching neck pitch/roll alongside the yaw", 1.5,
                   _neck_steady, is_penalty=True),
        RewardTerm("smooth_moves", "Penalty for jerky, twitchy joint targets", 1.5,
                   _action_rate_pen, is_penalty=True),
        RewardTerm("feet_planted", "Points for keeping both feet on the floor", 1.5, _both_feet_down),
        RewardTerm("flat_feet", "Points for keeping the soles flat on the floor", 0.8, _flat_feet),
        RewardTerm("stay_home", "Penalty for wandering off the spot (tight: 1 cm)", 2.0,
                   _hold_spot, is_penalty=True),
        RewardTerm("face_home", "Penalty for twisting the body (tight: 6 deg)", 3.0,
                   _hold_heading, is_penalty=True),
        RewardTerm("level_body", "Penalty for tilting the body past 3 deg", 3.0,
                   _level_body, is_penalty=True),
        RewardTerm("feet_slip", "Penalty for skidding a planted foot sideways (tight: 8 mm/s)", 4.0,
                   _feet_slip, is_penalty=True),
        RewardTerm("body_still", "Penalty for leaning, twisting or sliding the trunk", 2.0,
                   _body_still, is_penalty=True),
        _upright_term(3.0, wide=True),
    ),
    default_steps=2_000_000,
    success_metric="head_yaw 摆幅（rad）与 30 秒内的往返次数，要求幅度 >0.25 且持续摆动",
    episode_s=20.0,
    # 反馈律左右对称、又没有 clip 的相位，镜像先验在这一版是成立的。
    symmetric=True,
))
