"""Validated public configuration. No user input becomes a shell fragment."""
import copy
import json
import math


class StudioError(Exception):
    def __init__(self, error, status=400, detail=None):
        super().__init__(error)
        self.error, self.status, self.detail = error, status, detail


DEFAULTS = {"num_envs": 2048, "iterations": 1000, "save_interval": 50,
            "seed": 42, "learning_rate": 0.001}
BALANCE_RECIPE = "hd1910-single-leg"
STANDUP_RECIPE = "standup-recovery"
REWARD_LIMITS = {"min": -50.0, "max": 50.0}
# Only the weights the standup task sets at construction time are exposed.
# Curriculum-ramped terms (arrival_damping, body_pose_tracking, head_pose_bias,
# dof_pos_limits, ...) stay under engine control: overriding them would fight the
# ground_state_mix / body-control schedules in microduck_standup_env_cfg.py.
STANDUP_REWARDS = {"height_stand_l1": 7.5, "standing_composite": 3.75,
                   "upright_linear": 1.5, "upright_sharp": 1.5,
                   "com_upward_velocity": 0.75, "gentle_rise": 0.005,
                   "pose_stand_legs": 2.0, "pose_stand_l1": 1.25,
                   "height_stand": 1.0, "height_stand_sharp": 1.0,
                   "action_rate_l2": -0.1, "joint_torque_rate_l2": 0.0,
                   "self_collisions": -1.0}
REWARD_FIELDS = [
    {"key": "height_stand_l1", "label": "站立高度（线性）", "label_en": "Stand height (linear)",     "help": "主干接近站立高度时按线性距离给分，起身过程中提供持续梯度。",
     "help_en": "Linear reward for trunk height approaching the standing target; keeps a gradient during the rise."},
    {"key": "standing_composite", "label": "站立综合", "label_en": "Standing composite",
     "help": "站直、站稳、关节姿态的综合项；权重过高会压过起身过程。",
     "help_en": "Composite of uprightness, stillness and joint pose; too high suppresses the rise itself."},
    {"key": "upright_sharp", "label": "躯干直立（锐）", "label_en": "Upright (sharp)",
     "help": "对躯干接近竖直给更陡的奖励，帮助最后站直。",
     "help_en": "Steeper shaping toward a vertical trunk; helps the final stance."},
    {"key": "upright_linear", "label": "躯干直立（线性）", "label_en": "Upright (linear)",
     "help": "对躯干角度做线性塑形，倒地时也给出方向梯度。",
     "help_en": "Linear shaping on trunk tilt; still gives a direction while lying down."},
    {"key": "com_upward_velocity", "label": "质心上升速度", "label_en": "CoM upward velocity",
     "help": "鼓励质心向上运动，是摔倒后起身的主要驱动力。",
     "help_en": "Rewards upward CoM motion, the main driver for getting up after a fall."},
    {"key": "gentle_rise", "label": "平缓起身", "label_en": "Gentle rise",
     "help": "惩罚过猛的竖直动作，降低实机冲击。",
     "help_en": "Penalises abrupt vertical motion to reduce real-robot impact."},
    {"key": "pose_stand_legs", "label": "腿部姿态", "label_en": "Leg pose",
     "help": "站立关键帧的腿部姿态匹配。",
     "help_en": "Matches the leg pose of the standing keyframe."},
    {"key": "pose_stand_l1", "label": "全身姿态 L1", "label_en": "Full-body pose L1",
     "help": "全身关节与站立关键帧的 L1 距离。",
     "help_en": "L1 distance of all joints from the standing keyframe."},
    {"key": "height_stand", "label": "站立高度（软）", "label_en": "Stand height (soft)",
     "help": "较宽松的高度奖励，用于早期引导。",
     "help_en": "Looser height reward used for early guidance."},
    {"key": "height_stand_sharp", "label": "站立高度（锐）", "label_en": "Stand height (sharp)",
     "help": "接近目标高度时的锐化奖励。",
     "help_en": "Sharpened height reward near the target."},
    {"key": "action_rate_l2", "label": "动作变化率惩罚", "label_en": "Action-rate penalty",
     "help": "负权重，惩罚关节指令突变，提升平滑度。",
     "help_en": "Negative weight penalising abrupt joint commands for smoothness."},
    {"key": "joint_torque_rate_l2", "label": "力矩变化率惩罚", "label_en": "Torque-rate penalty",
     "help": "负权重，惩罚力矩突变；0 表示关闭。",
     "help_en": "Negative weight penalising torque spikes; 0 disables it."},
    {"key": "self_collisions", "label": "自碰撞惩罚", "label_en": "Self-collision penalty",
     "help": "负权重，惩罚机身自碰撞。",
     "help_en": "Negative weight penalising self-collisions."},
]
BOW_RECIPE = "bow-kowtow"
# Only the weights the bow task sets at construction time are exposed. The
# curriculum-ramped terms (action_rate_l2, com_range, push_magnitude,
# joint_torque_rate_l2) stay under engine control.
BOW_REWARDS = {"bow_mouth_proximity_wide": 4.0, "bow_mouth_proximity": 2.0,
               "bow_mouth_perpendicular": 1.0, "stand_composite": 3.0,
               "rise_bootstrap": 0.75, "upright": 0.2,
               "feet_grounded": 3.0, "feet_flat": -2.0,
               "head_impact_penalty": -1.0, "self_collisions": -1.0}
BOW_REWARD_FIELDS = [
    {"key": "bow_mouth_proximity_wide", "label": "喙贴地（宽）", "label_en": "Beak to floor (wide)",
     "help": "喙尖高度的高斯奖励，std 12 cm，从站姿的 23 cm 就能给梯度——发现期靠它。",
     "help_en": "Gaussian on beak-tip height, std 12 cm; already has gradient from the 23 cm standing height."},
    {"key": "bow_mouth_proximity", "label": "喙贴地（锐）", "label_en": "Beak to floor (sharp)",
     "help": "同一目标，std 4 cm，把最后两厘米变成真梯度。",
     "help_en": "Same target with std 4 cm, turning the last two centimetres into real gradient."},
    {"key": "bow_mouth_perpendicular", "label": "喙朝下", "label_en": "Beak pointing down",
     "help": "喙的 x 轴竖直朝下；没有它，最省力的「低头」会变成脸先着地。",
     "help_en": "Keeps the beak axis vertical; without it the cheapest way down is a face-plant."},
    {"key": "stand_composite", "label": "站好（综合）", "label_en": "Stand quality (composite)",
     "help": "高度 × 躯干直立 × 腿部姿态；磕头时三项同时崩，所以能自动区分「站」和「磕」。",
     "help_en": "Height × upright × leg pose; all three collapse during a bow, so it separates stand from bow."},
    {"key": "rise_bootstrap", "label": "起身抬升", "label_en": "Rise bootstrap",
     "help": "站姿指令下奖励躯干向上运动，避免「磕完起不来」；磕头指令下为 0。",
     "help_en": "Pays for upward trunk motion under a STAND command; zero while bowing."},
    {"key": "upright", "label": "躯干直立（底线）", "label_en": "Upright (floor)",
     "help": "只留很小权重：磕头必须前倾，这一项是防侧翻/躺倒的底线。",
     "help_en": "Kept light: a bow needs a forward lean, so this only prevents toppling or lying down."},
    {"key": "feet_grounded", "label": "双脚着地", "label_en": "Both feet planted",
     "help": "磕头是从脚踝起的鞠躬，不是蹦跳。",
     "help_en": "A kowtow bows from the ankles; it must not hop."},
    {"key": "feet_flat", "label": "脚掌放平", "label_en": "Feet flat",
     "help": "负权重，惩罚脚掌侧立/踮脚。",
     "help_en": "Negative weight penalising feet rolling onto an edge."},
    {"key": "head_impact_penalty", "label": "撞地惩罚", "label_en": "Head impact penalty",
     "help": "负权重，惩罚喙/头砸地；允许贴近，不允许砸。",
     "help_en": "Negative weight punishing a beak/head slam. Close is allowed, crashing is not."},
    {"key": "self_collisions", "label": "自碰撞惩罚", "label_en": "Self-collision penalty",
     "help": "负权重，惩罚机身自碰撞。",
     "help_en": "Negative weight penalising self-collisions."},
]
SKILL_DEFAULTS = {"support_side": "left", "lift_height_m": 0.01, "hold_seconds": 3.0}
SKILL_LIMITS = {"support_side": ["left", "right"],
                "lift_height_m": {"min": 0.005, "max": 0.02, "step": 0.005},
                "hold_seconds": {"min": 1, "max": 5, "step": 1}}
RECIPES = [
    {"id": "hd1910-flat", "title": "HD1910 平地行走", "title_en": "HD1910 flat-ground walking",
     "description": "练习在平地站稳、向前行走和转向。先短试跑，确认环境能正常运行。",
     "description_en": "Practise standing, walking forward and turning on flat ground. Run the short smoke test first.",
     "catalog": {"category": "行走", "category_en": "Locomotion", "tags": ["平地", "基础步态", "转向"],
                 "tags_en": ["Flat ground", "Basic gait", "Turning"],
                 "preview_kind": "robot_model", "source_label": "项目内置", "source_label_en": "Built-in",
                 "verification_state": "pipeline", "verification_label": "已完成短试跑", "verification_label_en": "Smoke test passed",
                 "instructions": ["从双脚站立开始。", "根据速度目标练习行走和转向。", "训练后通过检查点评估观察实际步态。"],
                 "instructions_en": ["Start from a two-foot stance.", "Practise walking and turning against the velocity command.", "Evaluate a checkpoint to watch the resulting gait."]},
     "task_id": "Mjlab-Velocity-Flat-MicroDuck-HD1910", "experiment_name": "microduck_hd1910_velocity", "defaults": dict(DEFAULTS),
     "hardware": "Linux + NVIDIA CUDA 显卡；HD1910 舵机模型", "validation": "已通过 WSL / RTX 5060 Ti 的 64 环境、5 轮短试跑；只验证流程，不代表已经学会走路。"},
    {"id": "hd1910-rough", "title": "HD1910 起伏地形", "title_en": "HD1910 rough terrain",
     "description": "练习在有起伏的地面保持平衡和行走。先完成同一配置的短试跑。",
     "description_en": "Practise balancing and walking over uneven ground. Run the matching short smoke test first.",
     "catalog": {"category": "行走", "category_en": "Locomotion", "tags": ["起伏地形", "步态", "平衡"],
                 "tags_en": ["Rough terrain", "Gait", "Balance"],
                 "preview_kind": "text", "source_label": "项目内置", "source_label_en": "Built-in",
                 "verification_state": "unverified", "verification_label": "待 GPU 验证", "verification_label_en": "Pending GPU verification",
                 "instructions": ["在有起伏的地面练习行走。", "在速度目标与地形变化中保持身体稳定。", "目前提供任务说明，尚无经过本项目验证的实际回放。"],
                 "instructions_en": ["Walk across uneven terrain.", "Stay stable against both the velocity command and the terrain.", "Task description only; no validated replay in this project yet."]},
     "task_id": "Mjlab-Velocity-Rough-MicroDuck-HD1910", "experiment_name": "microduck_hd1910_velocity", "defaults": dict(DEFAULTS),
     "hardware": "Linux + NVIDIA CUDA 显卡；HD1910 舵机模型", "validation": "尚未在 GPU 上验证；训练后请先看回放，再决定是否用于机器人。"},
    {"id": BALANCE_RECIPE, "title": "HD1910 单脚平衡", "title_en": "HD1910 single-leg balance",
     "description": "选择支撑脚、另一只脚抬高多少和保持多久，训练完整的抬脚、保持和落脚动作。",
     "description_en": "Choose the support foot, lift height and hold time; train the full lift–hold–lower sequence.",
     "catalog": {"category": "平衡", "category_en": "Balance", "tags": ["单脚站立", "抬脚", "自选目标"],
                 "tags_en": ["Single-leg stance", "Foot lift", "Custom target"],
                 "preview_kind": "balance_target", "source_label": "项目内置", "source_label_en": "Built-in",
                 "verification_state": "pipeline", "verification_label": "已完成短试跑", "verification_label_en": "Smoke test passed",
                 "instructions": ["先双脚站立，向支撑脚转移重心。", "抬起另一只脚，保持设定的高度和时间。", "落脚，恢复双脚支撑后才算完成一次动作。"],
                 "instructions_en": ["Start from a two-foot stance and shift weight onto the support foot.", "Lift the other foot and hold the configured height and duration.", "Lower the foot and return to two-foot support to finish one repetition."]},
     "task_id": "Mjlab-Balance-Flat-MicroDuck-HD1910", "experiment_name": "microduck_hd1910_balance",
     "defaults": dict(DEFAULTS, num_envs=256, save_interval=25),
     "skill_defaults": dict(SKILL_DEFAULTS), "skill_limits": copy.deepcopy(SKILL_LIMITS),
     "hardware": "Linux + NVIDIA CUDA 显卡；HD1910 舵机模型",
     "validation": "已完成左右两组真实 GPU 短试跑、评估和导出；当前 5 轮策略为 0/8 成功，尚未学会动作，也未经过真机验证。"},
    {"id": "hd1910-track", "title": "自建关键帧动作", "title_en": "Custom keyframe motion",
     "description": "在动作编辑器里摆关键帧，训练一个按相位复现这套关节轨迹的策略。",
     "description_en": "Pose keyframes in the motion editor and train a policy that replays the joint trajectory by phase.",
     "catalog": {"category": "自建", "category_en": "Custom", "tags": ["关键帧", "关节轨迹", "可复用"],
                 "tags_en": ["Keyframes", "Joint trajectory", "Reusable"],
                 "preview_kind": "text", "source_label": "本项目", "source_label_en": "This project",
                 "verification_state": "unverified", "verification_label": "待 GPU 验证", "verification_label_en": "Pending GPU verification",
                 "instructions": ["在动作编辑器里选关节、摆姿势、加关键帧。", "保存后先用同一动作完成短试跑。", "训练后按相位评估回放，确认关节轨迹和平衡。"],
                 "instructions_en": ["Pick joints, pose the robot and add keyframes in the motion editor.", "Run the short smoke test with the same motion after saving.", "Evaluate by phase and check the trajectory and balance."]},
     "task_id": "Mjlab-Track-Flat-MicroDuck-HD1910", "experiment_name": "microduck_hd1910_track",
     "defaults": dict(DEFAULTS, num_envs=256, save_interval=25), "track": True,
     "hardware": "Linux + NVIDIA CUDA 显卡；HD1910 舵机模型",
     "validation": "任务已注册并建过配置；轨迹跟踪的收敛性尚未在 GPU 上验收。"},
    {"id": STANDUP_RECIPE, "title": "摔倒起身（倒地恢复）", "title_en": "Fall recovery · stand up",
     "description": "从趴倒、仰倒和坐姿等倒地状态判断自身姿态，再调整四肢把自己撑起来站直。",
     "description_en": "Detect the fallen posture (prone, supine, seated) and push the body back up until it stands upright.",
     "catalog": {"category": "恢复", "category_en": "Recovery",
                 "tags": ["摔倒检测", "倒地恢复", "起身", "姿态调整"],
                 "tags_en": ["Fall detection", "Recovery", "Stand up", "Posture control"],
                 "preview_kind": "robot_model", "source_label": "项目内置", "source_label_en": "Built-in",
                 "verification_state": "unverified", "verification_label": "待 GPU 验证",
                 "verification_label_en": "Pending GPU verification",
                 "instructions": ["从趴倒、仰倒或坐姿开始，自己判断当前姿态。",
                                  "先翻身或收腿，把质心移到可以支撑的位置。",
                                  "撑起躯干并伸直腿部，站稳后保持住。"],
                 "instructions_en": ["Start prone, supine or seated and infer the current posture from proprioception.",
                                     "Roll or tuck the legs to bring the centre of mass over a support.",
                                     "Push the trunk up, extend the legs and hold the standing pose."]},
     "task_id": "Mjlab-StandUp-Flat-MicroDuck", "experiment_name": "microduck_stand",
     "defaults": dict(DEFAULTS, num_envs=2048, iterations=3000, save_interval=250),
     "rewards": dict(STANDUP_REWARDS), "reward_fields": copy.deepcopy(REWARD_FIELDS),
     "hardware": "Linux + NVIDIA CUDA 显卡；Standard Microduck（XL330）仿真模型",
     "validation": "任务自带 ground_state_mix 课程（第 600–2500 轮逐步加入趴倒/仰倒重置）；本机尚未完成正式训练验收。"},
    {"id": BOW_RECIPE, "title": "磕头（闭环姿态指令）", "title_en": "Kowtow · closed-loop posture command",
     "description": "命令只有一位：0=站、1=磕。奖励跟着指令走，没有任何相位时钟——鸭子自己决定怎么低头、什么时候起来。",
     "description_en": "One command bit: 0 = stand, 1 = bow. The reward follows the command, not a phase clock, so the duck decides its own path and timing.",
     "catalog": {"category": "姿态", "category_en": "Posture",
                 "tags": ["磕头", "闭环", "姿态指令", "非时间脚本"],
                 "tags_en": ["Kowtow", "Closed loop", "Posture command", "No phase clock"],
                 "preview_kind": "text", "source_label": "本项目", "source_label_en": "This project",
                 "verification_state": "unverified", "verification_label": "待 GPU 验证",
                 "verification_label_en": "Pending GPU verification",
                 "instructions": ["命令第 0 位写 0 就是「站」，写 1 就是「磕」。",
                                  "奖励 = 喙尖贴近地面 + 喙朝下（都按指令量加权）+ 站姿综合分。",
                                  "摔过 70° 直接终止本回合，所以「趴下不起来」拿不到分。"],
                 "instructions_en": ["Slot 0 of the command buffer: 0 = stand, 1 = bow.",
                                     "Reward = beak near the floor + beak pointing down (both scaled by the command) + standing quality.",
                                     "Tilting past 70° ends the episode, so 'fall over and stay there' earns nothing."]},
     "task_id": "Mjlab-Bow-Flat-MicroDuck", "experiment_name": "microduck_bow",
     "defaults": dict(DEFAULTS, num_envs=1024, iterations=4000, save_interval=100),
     "rewards": dict(BOW_REWARDS), "reward_fields": copy.deepcopy(BOW_REWARD_FIELDS),
     "hardware": "Linux / Windows + NVIDIA CUDA 显卡；Standard Microduck（XL330）仿真模型",
     "validation": "任务已注册并能建环境、步进（本机 RTX 5080）；闭环收敛性以训练曲线与回放验收，见训练页。"},
]
RECIPE_BY_ID = {r["id"]: r for r in RECIPES}


def validate_skill(recipe_id, value):
    if not isinstance(recipe_id, str) or recipe_id not in RECIPE_BY_ID:
        raise StudioError("未知训练配方")
    if recipe_id != BALANCE_RECIPE:
        if value is not None:
            raise StudioError("行走配方不接受单脚平衡参数")
        return None
    if value is None:
        value = {}
    if not isinstance(value, dict) or set(value) - set(SKILL_DEFAULTS):
        raise StudioError("动作参数包含未知字段，或不是 JSON 对象")
    result = dict(SKILL_DEFAULTS, **value)
    if result["support_side"] not in ("left", "right"):
        raise StudioError("support_side 必须是 left 或 right")
    for name in ("lift_height_m", "hold_seconds"):
        number, limits = result[name], SKILL_LIMITS[name]
        if type(number) not in (int, float) or not limits["min"] <= number <= limits["max"] or not math.isfinite(number):
            raise StudioError(f"{name} 必须是 {limits['min']}–{limits['max']} 的有限数字")
        result[name] = float(number)
    return result


def skill_command_contract(skill):
    """Portable copy of engine balance_parameters contract; parity is tested.

    The Studio runtime need not have the engine's Python package installed.
    Update the version together with the engine when command semantics change.
    """
    skill = validate_skill(BALANCE_RECIPE, skill)
    return {
        "version": "microduck.single_leg_balance.v1",
        "actor_observation_size": 61, "action_size": 14, "control_hz": 50,
        "twist_slots": ["support_sign (+1 left, -1 right)",
                        "scheduled swing sole clearance (metres)",
                        "phase / 3 (0 init, 1 lift, 2 hold, 3 return)"],
        "phase_seconds": {"init": 1.0, "lift": 1.0,
                          "hold": skill["hold_seconds"], "return": 1.5},
        "return_includes_settle_seconds": .5,
        "cycle_seconds": skill["hold_seconds"] + 3.5,
        "head_body_commands": "Near-zero pose command padding; deployment uses zeros.",
        "runtime_adapter_required": True,
        "runtime_note": "A matching phase scheduler is required; this is not a velocity policy.",
        "hardware_validated": False, "skill": skill,
    }


def recipe_config(recipe_id, value, kind):
    if not isinstance(value, dict):
        raise StudioError("配置必须是 JSON 对象")
    return validate_config(dict(RECIPE_BY_ID[recipe_id]["defaults"], **value), kind, recipe_id)


def validate_config(config, kind, recipe_id=None):
    if kind not in ("smoke", "train"):
        raise StudioError("任务类型必须是 smoke 或 train")
    if not isinstance(config, dict) or set(config) - set(DEFAULTS) - {"rewards"}:
        raise StudioError("配置包含未知字段，或不是 JSON 对象")
    result = dict(DEFAULTS, **config)
    for name, lower, upper in (("num_envs", 16, 16384), ("iterations", 1, 100000),
                               ("save_interval", 1, 10000), ("seed", 0, 2147483647)):
        value = result[name]
        if type(value) is not int or not lower <= value <= upper:
            raise StudioError(f"{name} 必须是 {lower}–{upper} 的整数")
    if result["num_envs"] % 4:
        raise StudioError("num_envs 必须是 4 的倍数（PPO 小批次约束）")
    lr = result["learning_rate"]
    if type(lr) not in (int, float) or not 0.000001 <= lr <= 0.01 or not math.isfinite(lr):
        raise StudioError("learning_rate 必须在 0.000001–0.01 之间")
    result["learning_rate"] = float(lr)
    result["rewards"] = validate_rewards(recipe_id, result.get("rewards"))
    if kind == "smoke":
        result.update(num_envs=64, iterations=5, save_interval=1)
    return result


def validate_rewards(recipe_id, value):
    """Only explicit overrides are stored; engine defaults stay authoritative."""
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise StudioError("奖惩参数必须是 JSON 对象")
    recipe = RECIPE_BY_ID.get(recipe_id) if isinstance(recipe_id, str) else None
    allowed = (recipe or {}).get("rewards") or {}
    if not allowed:
        if value:
            raise StudioError("当前配方不支持自定义奖惩参数")
        return {}
    unknown = set(value) - set(allowed)
    if unknown:
        raise StudioError("奖惩参数包含未知项：" + "、".join(sorted(unknown)))
    result = {}
    for name, weight in value.items():
        if type(weight) not in (int, float) or not math.isfinite(weight):
            raise StudioError(f"{name} 的权重必须是有限数字")
        if not REWARD_LIMITS["min"] <= weight <= REWARD_LIMITS["max"]:
            raise StudioError(f"{name} 的权重必须在 {REWARD_LIMITS['min']}–{REWARD_LIMITS['max']} 之间")
        result[name] = float(weight)
    return result


def validate_profile(profile):
    if profile is None:
        return None
    if not isinstance(profile, dict) or profile.get("schema") != "microduck-studio-duck-profile/v1":
        raise StudioError("档案 schema 必须是 microduck-studio-duck-profile/v1")
    allowed = {"schema", "exported_at", "note", "duck", "body", "imu", "joints", "servo", "walk_model", "policy_global", "voltage"}
    if set(profile) - allowed:
        raise StudioError("档案包含未知的顶层字段")
    try:
        encoded = json.dumps(profile, ensure_ascii=False, allow_nan=False).encode("utf-8")
    except (ValueError, TypeError, RecursionError):
        raise StudioError("档案包含非有限数字或无效 JSON 值") from None
    if len(encoded) > 65536:
        raise StudioError("档案不得超过 64 KiB")

    def walk(value, depth=0):
        if depth > 10:
            raise StudioError("档案嵌套过深")
        if isinstance(value, dict):
            if len(value) > 128:
                raise StudioError("档案对象字段过多")
            for key, child in value.items():
                if not isinstance(key, str) or len(key) > 100:
                    raise StudioError("档案字段名无效")
                walk(child, depth + 1)
        elif isinstance(value, list):
            if len(value) > 256:
                raise StudioError("档案数组过长")
            for child in value:
                walk(child, depth + 1)
        elif isinstance(value, str):
            if len(value) > 4096 or any(ord(c) < 32 and c not in "\n\r\t" for c in value):
                raise StudioError("档案文本无效或过长")
        elif type(value) in (int, float):
            if abs(value) > 1e12 or not math.isfinite(value):
                raise StudioError("档案数字超出范围")
        elif value is not None and type(value) is not bool:
            raise StudioError("档案值类型无效")

    walk(profile)
    for key in ("duck", "body", "imu", "servo", "walk_model", "policy_global", "voltage"):
        if profile.get(key) is not None and not isinstance(profile[key], dict):
            raise StudioError(f"档案 {key} 必须是对象或 null")
    for key, value in (profile.get("body") or {}).items():
        if key.endswith("_g") and value is not None and (type(value) not in (int, float) or not 0 < value <= 10000):
            raise StudioError("档案重量必须在 0–10000 克之间")
    quat = (profile.get("imu") or {}).get("mount_quat_wxyz")
    if (profile.get("imu") or {}).get("verified") is not None and type(profile["imu"]["verified"]) is not bool:
        raise StudioError("IMU verified 必须是布尔值或 null")
    if quat is not None and (not isinstance(quat, list) or len(quat) != 4 or
                             any(type(v) not in (int, float) for v in quat) or
                             not 0.8 <= sum(v * v for v in quat) <= 1.2):
        raise StudioError("IMU 四元数必须包含 4 个归一化有限数字")
    joints = profile.get("joints")
    if joints is not None:
        if not isinstance(joints, list) or len(joints) > 32:
            raise StudioError("关节档案必须是最多 32 项的数组")
        ids = set()
        for joint in joints:
            if not isinstance(joint, dict):
                raise StudioError("关节档案必须是对象")
            jid = joint.get("id")
            if jid is not None:
                if type(jid) is not int or not 1 <= jid <= 253 or jid in ids:
                    raise StudioError("关节 ID 必须唯一且在 1–253 之间")
                ids.add(jid)
            if joint.get("direction") is not None and (type(joint["direction"]) not in (int, float) or joint["direction"] not in (-1, 1)):
                raise StudioError("关节方向必须为 -1 或 1")
            for key in ("min_rad", "max_rad"):
                if joint.get(key) is not None and (type(joint[key]) not in (int, float) or abs(joint[key]) > 4 * math.pi):
                    raise StudioError("关节角度超出范围")
            if joint.get("min_rad") is not None and joint.get("max_rad") is not None and joint["min_rad"] >= joint["max_rad"]:
                raise StudioError("关节最小角必须小于最大角")
    voltage = profile.get("voltage") or {}
    if set(voltage) - {"adapt", "nominal_v", "mult"}:
        raise StudioError("电压档案包含未知字段")
    if voltage.get("adapt") is not None and type(voltage["adapt"]) is not bool:
        raise StudioError("电压 adapt 必须是布尔值或 null")
    for key, upper in (("nominal_v", 30), ("mult", 10)):
        value = voltage.get(key)
        if value is not None and (type(value) not in (int, float) or not 0 < value <= upper):
            raise StudioError("电压档案数值超出范围")
    return copy.deepcopy(profile)
