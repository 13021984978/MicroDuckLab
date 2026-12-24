"""让 DeepSeek 当「动作编排 + 训练配方」的助手。

鸭子实验室里，"一个新动作"其实是两件事：
  1. 一串关键帧（clips/*.json，14 个关节，按时间排）；
  2. 一个训练配方：用哪个 recipe（imitate 复刻片段，或者 shake / stand 这类
     既有技能），把它的奖励项权重怎么调，练多少步。

这个模块只负责「问」和「把回答掰回合约」：
  · `plan()` 把需求 + 关节表 + 配方卡发给 DeepSeek，拿回 JSON；
  · `normalize()` 把 JSON 收敛成安全范围（时间递增、角度夹到限位、
    奖励项只留 recipe 里真有的、步数设上下限）。

真正的落盘（clean_clip + 写 clips/、/teach 起训练）仍在 viz_server 里，
因为那些校验和座位/环境预算的规则都住在那儿。这个模块不 import viz_server，
避免循环依赖。
"""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from pathlib import Path

#: 用户给的 key 作为出厂默认；环境变量 DEEPSEEK_API_KEY 或
#: ~/.microduck-lab-ai.json 里的 apiKey 都能覆盖它。
DEFAULT_API_KEY = "sk-eaa79f055f804c089236ddbef75d24d9"
API_URL = "https://api.deepseek.com/chat/completions"
DEFAULT_MODEL = "deepseek-chat"
CONFIG_FILE = Path(os.environ.get("DUCK_LAB_AI_FILE",
                                  str(Path.home() / ".microduck-lab-ai.json")))

MAX_STEPS = 5_000_000
MIN_STEPS = 100_000
MAX_KEYS = 24
MAX_DURATION = 20.0
MAX_WEIGHT_X = 3.0        # 单项权重最多是配方默认值的 3 倍
MAX_WEIGHT_ABS = 40.0


def config() -> dict:
    """merged config: file, then env — env wins (a scratch lab pins its own)."""
    data: dict = {}
    try:
        raw = json.loads(CONFIG_FILE.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            data = raw
    except (OSError, ValueError, UnicodeDecodeError):
        data = {}
    key = os.environ.get("DEEPSEEK_API_KEY") or data.get("apiKey") or DEFAULT_API_KEY
    model = os.environ.get("DEEPSEEK_MODEL") or data.get("model") or DEFAULT_MODEL
    return {"apiKey": str(key).strip(), "model": str(model).strip()}


def masked_key() -> str:
    k = config()["apiKey"]
    return f"{k[:6]}…{k[-4:]}" if len(k) > 12 else "（未配置）"


# ------------------------------------------------------------------ 提问
def _post(payload: dict, key: str, timeout: float = 120.0) -> dict:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        API_URL, data=body,
        headers={"Content-Type": "application/json",
                 "Authorization": f"Bearer {key}"},
        method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8", "replace"))


def _strip_fence(text: str) -> str:
    t = text.strip()
    if t.startswith("```"):
        t = re.sub(r"^```[a-zA-Z]*\s*", "", t)
        t = re.sub(r"\s*```$", "", t)
    # 有的模型会在 JSON 前后带一句解释 —— 只取第一个 { 到最后一个 }
    i, j = t.find("{"), t.rfind("}")
    if i >= 0 and j > i:
        t = t[i:j + 1]
    return t.strip()


def system_prompt(joints_meta: dict, cards: list[dict]) -> str:
    joints = [{"i": j["index"], "name": j["name"], "min": round(j["min"], 3),
               "max": round(j["max"], 3), "default": round(j["default"], 3)}
              for j in joints_meta["joints"]]
    recipes = []
    for c in cards:
        terms = [{"key": t["key"], "weight": t["weight"], "penalty": bool(t["isPenalty"]),
                  "what": t.get("friendly") or t["key"]} for t in c.get("terms", [])]
        recipes.append({"id": c["id"], "title": c["title"], "what": c["description"],
                        "defaultSteps": c["defaultSteps"], "terms": terms})
    return (
        "你是「鸭子实验室」的动作编排 AI，服务对象是小学生课堂。"
        "用户用一句话提需求，你要给出三样东西：①关键帧动作组 ②训练奖惩（用现成 recipe 的奖励项调权重）"
        "③训练参数。\n\n"
        "【机身】Microduck 四足+脖子，14 个关节，关节顺序固定（index 必须原样用）：\n"
        + json.dumps(joints, ensure_ascii=False) + "\n\n"
        "【可选 recipe（只能用下面的 id 和 term key）】\n"
        + json.dumps(recipes, ensure_ascii=False) + "\n\n"
        "【硬规则】\n"
        "1. 想「照着一段编排好的动作演」就选 behavior=\"imitate\"，并给 clip；"
        "想「原地练一个既有技能」就选对应 recipe（如 shake、shake_free），clip 可为 null。\n"
        "2. clip.keys：第一帧 t 必须 = 0，t 严格递增，至少 2 帧、最多 24 帧，"
        "相邻帧间隔 0.1–1.0 秒；最后一个 t 必须 < duration；duration ≤ 20 秒。\n"
        "3. 每帧 joints 必须是 14 个数字，顺序就是上面的 index；尽量贴近 default（站姿），"
        "不要超过 min/max（服务器会夹到限位，但你最好自己夹）。\n"
        "4. 关键帧之间是线性插值，50 Hz 播放；所以相邻帧别差太多（单个关节每帧变化 ≤ 0.8 rad）。\n"
        "5. weights：只能用该 recipe 里真实存在的 term key，值为正数（惩罚项函数本身返回负数，你不用写负号），"
        "范围 0–默认权重的 3 倍。\n"
        "5a. 必须挑这个动作最吃紧的 2–4 项写成 weights（课堂面板要能看到你动过奖惩），"
        "并在 why.reward 里逐项说为什么加/减；确实一项都不用动时，why.reward 要写明理由。\n"
        "5b. weights 只写需要改的项（没写的保持默认），但改过的项要给出明确数值，不要写回默认值。\n"
        "6. steps：10 万 ~ 500 万之间；imitate 一般 100 万–300 万，简单原地动作可以 100 万。\n"
        "7. 只在 JSON 里回答，不要解释性前后缀。\n\n"
        "【输出 JSON 结构】\n"
        "{\n"
        '  "name": "中文动作名（≤12 字）",\n'
        '  "summary": "一句话说清这个动作长什么样",\n'
        '  "behavior": "imitate",\n'
        '  "clip": {"loop": false, "duration": 3.0, "keys": [{"t": 0, "joints": [14 个数], "rootPitch": 0}]},\n'
        '  "weights": {"head_match": 14.0},\n'
        '  "steps": 1000000,\n'
        '  "why": {"keyframes": "为什么这样分帧", "reward": "为什么这样配奖惩", "params": "为什么练这么多步"},\n'
        '  "risks": ["可能翻车的地方，1-3 条"]\n'
        "}"
    )


#: imitate 配方里可以被老师用一句话调整的项，以及它们的意思和合理区间。
#: 这张表就是给模型的「能碰的东西」清单 —— 不让它发明新的奖惩项。
REWARD_TERMS = {
    "pose_match": ("匹配动画姿势（腿/站姿）", 0.0, 8.0),
    "head_match": ("头部关节跟随动画", 0.0, 30.0),
    "rotation_match": ("匹配动画的转动时机", 0.0, 4.0),
    "stick_it": ("一次性动作结尾站稳在双脚上", 0.0, 12.0),
    "on_feet": ("循环动作全程保持站高", 0.0, 20.0),
    "travel": ("真的往前走", 0.0, 6.0),
    "no_slip": ("踩地的脚不许打滑（惩罚）", 0.0, 4.0),
    "no_spin": ("不许原地乱转（惩罚）", 0.0, 4.0),
    "gentle_head": ("头磕地惩罚", 0.0, 6.0),
    "soft_landings": ("落地砸下惩罚", 0.0, 6.0),
    "no_limit_parking": ("关节顶着限位磨（惩罚）", 0.0, 4.0),
    "save_energy": ("电机用力惩罚", 0.0, 3.0),
    "smooth_moves": ("抖一下惩罚", 0.0, 4.0),
    "jitter": ("伺服高频抖动惩罚", 0.0, 4.0),
    "stay_upright": ("身体保持直立", 0.0, 10.0),
}


def ask_clip_revision(clip: dict, joints_meta: dict, feedback: str) -> dict:
    """在同一段动作上反复改关键帧：老师一句话，模型返回改过的整段 clip。

    和 `ask()` 的区别：那边是「一句话从零编排」，这边是「在现有 keyframes 上
    改」—— 所以必须把当前的 keys 原样喂进去，并要求模型返回**完整**的 clip
    （不是补丁），服务端再用 clean_clip 校验一遍。返回 {"clip": {...}, "message": "..."}。
    """
    cfg = config()
    names = [j.get("name") or f"joint{i}" for i, j in
             enumerate((joints_meta or {}).get("joints") or [])]
    system = (
        "你是小鸭子机器人的动作编辑助手。老师已经有一段关键帧动作，"
        "会连续提意见让你改，你每次都要返回**修改后的完整动作**。\n\n"
        "动作 JSON 契约：\n"
        '{"version":1,"name":"…","duration":秒,"loop":false,'
        '"keys":[{"t":0.0,"joints":[14 个弧度],' '"rootPitch":弧度}]}\n'
        f"关节顺序（14 个，绝对弧度）：{', '.join(names) or '见动作里的顺序'}\n"
        "硬性要求：keys 按 t 升序、第一帧 t=0；duration ≥ 最后一个关键帧的 t；"
        "只改老师说的那部分，其余尽量保持；关键帧 2–12 个即可，别为了改一点就重排全部。\n"
        '返回 JSON：{"clip": {...完整动作...}, "message": "≤60字中文说明你改了什么"}'
    )
    user = json.dumps({"current": clip, "feedback": feedback}, ensure_ascii=False)
    payload = {
        "model": cfg["model"],
        "messages": [{"role": "system", "content": system},
                     {"role": "user", "content": user}],
        "temperature": 0.3,
        "max_tokens": 3000,
        "response_format": {"type": "json_object"},
        "stream": False,
    }
    data = _post(payload, cfg["apiKey"])
    content = (data.get("choices") or [{}])[0].get("message", {}).get("content", "")
    if not content:
        raise RuntimeError("模型返回了空内容")
    parsed = json.loads(_strip_fence(content))
    out = parsed.get("clip") if isinstance(parsed, dict) else None
    if not isinstance(out, dict):
        raise RuntimeError("模型没有返回动作")
    return {"clip": out, "message": str(parsed.get("message") or "")[:200]}


def ask_reward(feedback: str, weights: dict, summary: str) -> dict:
    """老师用一句话说「哪儿不对」，模型只改这张表里的权重。

    返回 {"weights": {改动的项}, "message": "≤80 字中文说明", "why": {...}}。
    和编排不同：这里不动动作、不动关节，只调奖惩数字 —— 训练目标由老师说了算，
    模型做的是把一句话翻译成几项权重的增减。
    """
    cfg = config()
    lines = [f"- {k}: {v[0]}，范围 {v[1]}–{v[2]}" for k, v in REWARD_TERMS.items()]
    current = "\n".join(f"- {k}: {weights.get(k, '（默认）')}" for k in REWARD_TERMS)
    system = (
        "你是小鸭子机器人强化学习的助教。老师会描述训练结果哪里不对，"
        "你只能调整下面这些奖励/惩罚的权重（单位：每步得分或扣分），不能发明新项、"
        "不能改动作、不能改训练步数。\n\n"
        "可用项：\n" + "\n".join(lines) + "\n\n"
        "当前权重：\n" + current + "\n\n"
        f"这段动作：{summary}\n\n"
        "要求：只返回你**改动**的项（1–5 项），数值必须在范围内；"
        "解释要具体到「为什么这项要加/减」。JSON 形状："
        '{"weights": {"head_match": 20}, "message": "≤80字说明", '
        '"why": {"head_match": "理由"}}'
    )
    payload = {
        "model": cfg["model"],
        "messages": [{"role": "system", "content": system},
                     {"role": "user", "content": feedback}],
        "temperature": 0.3,
        "max_tokens": 800,
        "response_format": {"type": "json_object"},
        "stream": False,
    }
    data = _post(payload, cfg["apiKey"])
    content = (data.get("choices") or [{}])[0].get("message", {}).get("content", "")
    if not content:
        raise RuntimeError("模型返回了空内容")
    parsed = json.loads(_strip_fence(content))
    if not isinstance(parsed, dict):
        raise RuntimeError("模型返回的不是 JSON 对象")
    out = {}
    for key, value in (parsed.get("weights") or {}).items():
        spec = REWARD_TERMS.get(key)
        if spec is None or not isinstance(value, (int, float)):
            continue
        out[key] = round(min(spec[2], max(spec[1], float(value))), 2)
    return {"weights": out,
            "message": str(parsed.get("message") or "")[:200],
            "why": {k: str(v)[:120] for k, v in (parsed.get("why") or {}).items()
                    if k in REWARD_TERMS}}


def ask(text: str, joints_meta: dict, cards: list[dict]) -> dict:
    """一次 DeepSeek 调用，返回解析后的 JSON dict。"""
    cfg = config()
    payload = {
        "model": cfg["model"],
        "messages": [
            {"role": "system", "content": system_prompt(joints_meta, cards)},
            {"role": "user", "content": text},
        ],
        "temperature": 0.4,
        "max_tokens": 4000,
        "response_format": {"type": "json_object"},
        "stream": False,
    }
    last = None
    for attempt in range(2):
        try:
            data = _post(payload, cfg["apiKey"])
            content = (data.get("choices") or [{}])[0].get("message", {}).get("content", "")
            if not content:
                raise RuntimeError("DeepSeek 返回了空内容")
            parsed = json.loads(_strip_fence(content))
            if not isinstance(parsed, dict):
                raise RuntimeError("DeepSeek 返回的不是 JSON 对象")
            return parsed
        except urllib.error.HTTPError as e:
            body = ""
            try:
                body = e.read().decode("utf-8", "replace")[:300]
            except Exception:
                pass
            last = f"DeepSeek HTTP {e.code}: {body or e.reason}"
            if e.code in (401, 402, 403, 422):
                break                      # 钥匙/余额问题，重试没用
        except Exception as e:            # 网络、超时、坏 JSON
            last = f"{type(e).__name__}: {e}"
    raise RuntimeError(last or "DeepSeek 调用失败")


# -------------------------------------------------------------- 收敛到合约
def _num(x, default=0.0) -> float:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return default
    if v != v or v in (float("inf"), float("-inf")):
        return default
    return v


def normalize(raw: dict, joints_meta: dict, cards: list[dict],
              default_behavior: str = "imitate") -> dict:
    """把模型的回答掰进合约：夹角度、排时间、筛 term、限步数。

    宁可丢掉一个不合法的帧，也不让 clean_clip 在后面报 422 —— 课堂里没人
    看得懂 “key 3: times must ascend”。
    """
    joints = joints_meta["joints"]
    lo = [float(j["min"]) for j in joints]
    hi = [float(j["max"]) for j in joints]
    dflt = [float(j["default"]) for j in joints]

    by_id = {c["id"]: c for c in cards}
    behavior = str(raw.get("behavior") or default_behavior)
    if behavior not in by_id:
        behavior = ("imitate" if "imitate" in by_id else next(iter(by_id)))
    card = by_id[behavior]
    term_w = {t["key"]: float(t["weight"]) for t in card.get("terms", [])}
    penalty = {t["key"]: bool(t["isPenalty"]) for t in card.get("terms", [])}

    name = str(raw.get("name") or "AI 动作").strip()[:12] or "AI 动作"
    summary = str(raw.get("summary") or "").strip()[:200]

    clip_raw = raw.get("clip") if isinstance(raw.get("clip"), dict) else None
    clip = None
    if clip_raw:
        keys_in = clip_raw.get("keys") if isinstance(clip_raw.get("keys"), list) else []
        keys = []
        for k in keys_in:
            if not isinstance(k, dict):
                continue
            jr = k.get("joints")
            if not isinstance(jr, (list, tuple)) or len(jr) != len(joints):
                continue
            vals = []
            for v, a, b, d in zip(jr, lo, hi, dflt):
                vals.append(round(min(max(_num(v, d), a), b), 5))
            keys.append({"t": round(max(0.0, _num(k.get("t"), 0.0)), 3),
                         "joints": vals,
                         "rootPitch": round(_num(k.get("rootPitch"), 0.0), 3)})
        keys.sort(key=lambda k: k["t"])
        # 去掉同一时刻的重复帧（合约要求严格递增）
        dedup = []
        for k in keys:
            if dedup and abs(k["t"] - dedup[-1]["t"]) < 0.02:
                continue
            dedup.append(k)
        keys = dedup[:MAX_KEYS]
        if keys:
            keys[0]["t"] = 0.0
            # 相邻帧至少 0.05 s：模型偶尔会把 0.1/0.1/0.1 写成 0.1/0.1/0.1(重复)
            for i in range(1, len(keys)):
                if keys[i]["t"] <= keys[i - 1]["t"]:
                    keys[i]["t"] = round(keys[i - 1]["t"] + 0.1, 3)
            dur = _num(clip_raw.get("duration"), max(1.0, keys[-1]["t"] + 0.5))
            dur = min(max(dur, keys[-1]["t"] + 0.1), MAX_DURATION)
            clip = {"version": 1, "name": name, "robot": joints_meta["robot"],
                    "duration": round(dur, 3), "loop": bool(clip_raw.get("loop", False)),
                    "keys": keys}

    weights = {}
    raw_w = raw.get("weights") if isinstance(raw.get("weights"), dict) else {}
    for k, v in raw_w.items():
        if k not in term_w:
            continue                       # 只留 recipe 真有的项
        base = max(term_w[k], 0.05)
        cap = min(MAX_WEIGHT_ABS, base * MAX_WEIGHT_X)
        weights[k] = round(min(max(_num(v, base), 0.0), cap), 3)

    steps = int(min(max(_num(raw.get("steps"), card["defaultSteps"]), MIN_STEPS), MAX_STEPS))

    why = raw.get("why") if isinstance(raw.get("why"), dict) else {}
    risks = raw.get("risks") if isinstance(raw.get("risks"), list) else []
    return {
        "name": name,
        "summary": summary,
        "behavior": behavior,
        "behaviorTitle": card.get("title") or behavior,
        "clip": clip,
        "weights": weights,
        "terms": [{"key": t["key"], "weight": weights.get(t["key"], t["weight"]),
                   "default": t["weight"], "penalty": bool(t["isPenalty"]),
                   "what": t.get("friendly") or t["key"]} for t in card.get("terms", [])],
        "steps": steps,
        # 这个配方自己的默认步数 —— 面板要能说"AI 把 300 万改成了 120 万"，
        # 而不只是"120 万步"。
        "defaultSteps": int(card.get("defaultSteps") or steps),
        "why": {k: str(v)[:600] for k, v in why.items()},
        "risks": [str(r)[:300] for r in risks][:4],
    }
