"use client";

// The lab was authored in English. This pass rewrites the rendered DOM into
// Chinese and puts the English back when the reader switches — the same shape
// the training studio uses for its own pages, so both halves of the product
// toggle the same way.
//
// Why the DOM instead of a `t()` call in every component: this UI is ~30
// components of inline strings, most of them static labels. A phrase table
// translates all of them at once, including strings that arrive from the lab
// server, and components added later inherit the behaviour without an import.
//
// The /sim page (world mode: pitch, room, tidy, follow) keeps its own table in
// lib/i18n-sim.ts — a different vocabulary, merged in below.

import { SIM_PHRASES, SIM_RULES } from "@/lib/i18n-sim";
import { TRAIN_KNOBS, TRAIN_PHRASES, TRAIN_RULES } from "@/lib/i18n-train";

const KEY = "ducklab-lang";

export type Lang = "zh" | "en";

export function getLang(): Lang {
  if (typeof localStorage === "undefined") return "zh";
  try {
    return localStorage.getItem(KEY) === "en" ? "en" : "zh";
  } catch {
    return "zh";
  }
}

export function setLang(lang: Lang) {
  try {
    localStorage.setItem(KEY, lang);
  } catch {
    /* private mode */
  }
}

const listeners = new Set<() => void>();

export function subscribeLang(fn: () => void) {
  listeners.add(fn);
  return () => listeners.delete(fn);
}

export function toggleLang(): Lang {
  const next: Lang = getLang() === "zh" ? "en" : "zh";
  setLang(next);
  applyLang(next);
  for (const fn of listeners) fn();
  return next;
}

// English → Chinese. Keys are matched after trimming; anything without an
// entry stays in English rather than being mangled.
const PHRASES: Record<string, string> = {
  // Stage chrome
  "duck lab sim": "鸭子仿真台",
  "🦆 duck lab sim →": "🦆 鸭子仿真台 →",
  live: "在线",
  "● live": "● 在线",
  "● offline": "● 离线",
  offline: "离线",
  "frames arriving": "正在接收帧",
  "on the stage": "在场上",
  "click to select": "点击选择",
  "drop to spawn": "拖入以放置",
  filter: "筛选",
  "filter policies": "筛选策略",
  "refresh policy list": "刷新策略列表",
  "hide duck name labels": "隐藏鸭子名称标签",
  "remove this duck from the lab": "把这只鸭子从实验室移除",
  "keyboard controls": "键盘控制",
  "download a PNG of the current view (selection ring hidden for the shot)": "下载当前视图的 PNG（截图时隐藏选中框）",
  "keyframe animation editor — pose the robot, key it, save a clip": "关键帧动画编辑器——摆姿势、打关键帧、保存片段",
  "settings — connect Hugging Face for real GPU training": "设置——连接 Hugging Face 以进行真实 GPU 训练",
  "the world page — rooms, sensors, brains": "世界页——房间、传感器、大脑",
  "widen the panel — full recipe sentences": "加宽面板——显示完整配方句子",
  "how long the next run practices — click to change it": "下次训练时长——点击修改",
  "as long as the recipe says": "按配方设定",
  "clear the conversation and any finished training card": "清空对话和已完成的训练卡片",
  collapse: "收起",

  // Table headers and units
  policy: "策略",
  robot: "机器人",
  falls: "摔倒",
  "m/s": "米/秒",
  s: "秒",
  all: "全部",
  no: "否",
  cpu: "CPU",
  "· mem": "· 内存",
  "⏱ practice:": "⏱ 训练：",

  // Robots and tricks
  "Stand on one leg": "单脚站立",
  "Stand still": "站着不动",
  "Crouch down low": "低伏",
  "Do a headstand": "倒立",
  "Spin in place": "原地旋转",
  "🦆 duck": "🦆 鸭子",
  "🦆 duck lab": "🦆 鸭子实验室",
  "🤖 G1": "🤖 G1",
  "🤖 Asimov": "🤖 Asimov",
  "🛸 MARS": "🛸 MARS",
  "🛸 MOSS": "🛸 MOSS",
  "🌀 spin in place": "🌀 原地旋转",
  "🐥 crouch down": "🐥 低伏",
  "🙃 do a headstand": "🙃 倒立",
  "🦩 stand on one leg": "🦩 单脚站立",
  "🧍 stand still": "🧍 站着不动",
  "🎓 Stand on one leg (untrained)": "🎓 单脚站立（未训练）",

  // Teach panel
  "teach": "训练",
  "stop": "停止",
  "recipe": "配方",
  "the recipe": "配方内容",
  "practice for": "训练时长",
  "practicing on": "训练设备",
  "jobs training": "训练中的任务",
  "parallel ducks (": "并行鸭子（",
  "helper": "助手视角",
  "add a helper — another viewer of the same live policy (does not change training speed)": "添加助手视图——同一个在线策略的另一个观察窗口（不影响训练速度）",
  "score per practice run (higher = doing the trick better)": "每轮训练得分（越高表示动作做得越好）",
  "where the points come from right now": "当前得分的来源",
  "what pays points": "加分项",
  "what costs points": "扣分项",
  "green terms pay points, red ones charge — drag to change how much each matters, then retrain.": "绿色是加分项，红色是扣分项——拖动可调整权重，然后重新训练。",
  "training… 122,880 / 2,000,000 practice steps": "训练中… 122,880 / 2,000,000 步",
  "(read-only while training)": "（训练中只读）",
  "2.0M practice steps in total": "共 200 万训练步",
  "how fast the trainee duck is actually walking right now, forward, in metres per second": "受训鸭子当前实际向前的速度（米/秒）",
  "forward speed in metres per second, averaged over the\n last half second — what it manages / what it was asked for": "过去半秒的平均前进速度（米/秒）——实际达到 / 指令要求",
  "no limit parking": "关节不顶限位",
  "M steps": "M 步",
  "1.9k steps/s": "1.9k 步/秒",

  // Reward terms (short names and their sentences)
  "stand tall": "站直",
  "stand still": "站住不动",
  "stay upright": "保持直立",
  "stay home": "留在原地",
  "face home": "朝向起始方向",
  "flat feet": "脚掌贴地",
  "both feet": "双脚着地",
  "head up": "抬头",
  "hold still": "保持不动",
  "normal pose": "标准姿态",
  "save energy": "省力",
  "smooth moves": "动作平滑",
  "gentle joints": "关节轻柔",
  "Big points for standing at full height": "站到全高得分高",
  "Points for standing in the normal ready pose": "站成标准准备姿态得分",
  "Points for keeping the body upright": "保持身体直立得分",
  "Points for holding the head level and up": "保持头部水平抬起得分",
  "Points for keeping the feet flat on the floor": "脚掌贴地得分",
  "Points for both feet on the ground": "双脚着地得分",
  "Penalty for flailing the joints fast": "关节快速乱摆扣分",
  "Penalty for grinding joints against their end stops": "关节顶到限位扣分",
  "Penalty for jerky, twitchy movements": "动作抖动抽搐扣分",
  "Penalty for straining the motors": "电机过载扣分",
  "Penalty for swaying and fidgeting": "身体晃动不安扣分",
  "Penalty for turning away from the starting direction": "偏离起始朝向扣分",
  "Penalty for wandering away from the starting spot": "离开起始位置扣分",

  // Panel buttons
  "🎥 controls": "🎥 控制",
  "📷 shot": "📷 截图",
  "🧠 policies": "🧠 策略库",
  "🎓 teach": "🎓 训练",
  "🎬 animate": "🎬 动作",
  "sim →": "仿真 →",
  "＋ put a": "＋ 放置",
  "robot to teach": "要训练的机器人",
  "teach the duck a trick": "教鸭子一个动作",
  "teach the G1 a trick": "教 G1 一个动作",
  "teach the duck a new policy…": "教鸭子一个新策略…",
  "teach the duck: Crouch down low": "教鸭子：低伏",
  "teach the duck: Do a headstand": "教鸭子：倒立",
  "teach the duck: Spin in place": "教鸭子：原地旋转",
  "teach the duck: Stand on one leg": "教鸭子：单脚站立",
  "teach the duck: Stand still": "教鸭子：站着不动",
  "Ask me to teach the duck a trick — try one of the suggestions below.": "让我教鸭子一个动作——试试下面的建议。",
  "show Microduck policies": "显示 Microduck 策略",
  "show Unitree G1 policies": "显示 Unitree G1 策略",
  "show every robot policies": "显示所有机器人的策略",
  "r̄": "r̄",
  "r̄ scores the WALKING recipe — trick policies score low here by design": "r̄ 按行走配方评分——技巧类策略在这里得分偏低是设计如此",
  "Asimov 1 — not set up yet": "Asimov 1 — 尚未配置",
  "Innate MARS — not set up yet": "Innate MARS — 尚未配置",
  "MOSS (Show Robotics) — not set up yet": "MOSS（Show Robotics）— 尚未配置",
  "Innate MARS isn't downloaded yet — see 🧠 policies": "Innate MARS 尚未下载——见 🧠 策略库",
  "MOSS (Show Robotics) isn't downloaded yet — see 🧠 policies": "MOSS（Show Robotics）尚未下载——见 🧠 策略库",
  "policies yet — put one on the stage to look at it.": "还没有策略——放一个到场上看看。",

  // 动画与动作编辑器（🎬 animate）
  "a click selects one servo; dragging rotates just that hinge": "单击选中一个舵机；拖动只旋转那个关节",
  "back to start": "回到开头",
  "back to the default pose along this control": "沿这个控件回到默认姿态",
  "clicking the robot edits": "点击机器人即可编辑",
  "clip name": "片段名称",
  "every joint back to DEFAULT_POSE": "所有关节回到默认姿态",
  "frame the preview robot": "把预览机器人放进画面",
  "joint limits from the MJCF": "关节限位来自 MJCF",
  "key the current pose at the playhead": "在播放头处为当前姿态打关键帧",
  "loading joint limits…": "正在加载关节限位…",
  "loop the clip (the RL side reads this flag)": "循环播放片段（RL 侧会读取这个标记）",
  "no saved clips yet": "还没有保存的片段",
  "play / pause": "播放 / 暂停",
  "root pitch": "根节点俯仰",
  "save the clip so a policy can be trained to track it": "保存片段，便于训练策略跟随它",
  "save to clips/": "保存到 clips/",
  "saved as clips/<name>.json": "已保存为 clips/<name>.json",
  "saved clips": "已保存片段",
  "start over: one key at t = 0, standing": "重新开始：t = 0 处一个关键帧，站立",

  // 训练图（/train）
  "brain training runs — live curves from train-brain": "大脑训练记录——train-brain 的实时曲线",
  "brain training · train-brain": "大脑训练 · train-brain",
  "by family": "按族系",
  "chart every run": "绘制每条训练",
  "clear the chart — then add runs with their swatches": "清空图表——再用各自的色块添加训练",
  "Our runs": "我们的训练",
  "nothing selected": "未选择",
  "the first charted run — every other card shows what it changed against this one": "第一条入图的训练——其余卡片显示相对它的改动",
  "the run's name on disk — what --init-from and learned:<name> address": "这次训练在磁盘上的名字——--init-from 与 learned:<name> 用它定位",
  "training curves": "训练曲线",

  // 策略库（🧠 policies）
  "clear filter": "清除筛选",
  "keep it": "保留",

  // 录制与截图（📷 shot / capture）
  "discard the take": "放弃这次录制",
  "download a PNG of the current view": "下载当前视图的 PNG",
  "film the selected duck — the camera frames it, then mp4 + gif land in captures/": "录制所选鸭子——相机自动取景，mp4 与 gif 写入 captures/",
  "film the view — your camera, up to 60 s; mp4 + gif land in microduck_local/captures/": "录制当前视角——用你的相机，最长 60 秒；mp4 与 gif 写入 microduck_local/captures/",
  "stop and save": "停止并保存",

  // 训练（🎓 teach）
  "How long this stage practices for.": "这一阶段练习多久。",
  "every catalog term is already in the recipe": "目录里的每一项都已在配方中",
  "how will it learn this?": "它怎么学会这个？",
  "practices for": "练习时长",
  "skipped this run — its result came from an earlier training": "本次跳过——结果来自更早的一次训练",
  "stage weights ride along when you retrain or start from a stage": "从某一阶段重训或起步时，阶段权重会一并带上",
  "the scorecard (checked 50× per second):": "记分板（每秒检查 50 次）：",
  "this stage's weights (stage overrides win over the chain sliders):": "这一阶段的权重（阶段覆盖优先于链路滑块）：",
  "green = points to win · red = points lost · bar = how much it matters": "绿色＝可赢的分 · 红色＝会丢的分 · 条长＝权重",

  // 世界页相机与传感器（/sim）
  "drag to move · double-click to re-dock": "拖动移动 · 双击停靠回原位",
  "expand the head camera": "展开头部相机",
  "expand the head camera · drag to move · double-click to re-dock": "展开头部相机 · 拖动移动 · 双击停靠回原位",
  "minimize the head camera": "收起头部相机",
  "expand the wrist camera": "展开腕部相机",
  "expand the wrist camera · drag to move · double-click to re-dock": "展开腕部相机 · 拖动移动 · 双击停靠回原位",
  "minimize the wrist camera": "收起腕部相机",
  "head camera": "头部相机",
  "wrist camera": "腕部相机",
  "wrist camera scanning": "腕部相机扫描中",
  "HEAD CAMERA · what MOSS can see": "头部相机 · MOSS 能看到的",
  "MOSS'S MAP · what it believes": "MOSS 的地图 · 它自己认为的",
  "Shaded: floor it has looked at (brighter = more recent). Dashed teal: its rim patrol.": "阴影：它看过的地面（越亮越新）。青色虚线：它的巡边路线。",
  "can't see it: something is in the way": "看不见：有东西挡住了",
  "can't see it: too few pixels at this range": "看不见：这个距离上像素太少",
  "sees it every frame": "每帧都看得到",
  "sees it on some frames (small, or at range)": "部分帧看得到（太小或太远）",
  "outside the camera's view": "在相机视野之外",
  "Shift+E (plain E flies the camera down)": "Shift+E（单独 E 让相机下降）",
  "M: the selected duck's occupancy map, in its own odometry frame": "M：所选鸭子的占用地图（以它自己的里程计坐标系）",
  "click a duck (or press 1–9)": "点击一只鸭子（或按 1–9）",
  "drive: ducks": "操控：鸭子",
  "possess a person: your keys move them, the ducks keep their brains": "接管一个人物：你的按键移动它，鸭子保留自己的大脑",
  "person / ball / marker are simulated-only classes today; the robot's NPU detects ducks": "人物／球／标记目前只是仿真类别；机器人的 NPU 只检测鸭子",
  "one ball · a goal restarts from the spawns": "一个球 · 进球后从出生点重开",
  "a goal within 4 s of a kick is the kick's; the rest were walked into": "踢球后 4 秒内进的球算这次踢球；其余是走进去的",
  "goals are ~2.5 a run and resolve almost nothing; these are what the benchmark judges by": "每场大约 2.5 个进球，几乎不决定胜负；这些才是基准的评判依据",
  "in the basket": "篮子里",
  "tof ball": "ToF 球",
  "Tidy score": "整理得分",
  "per min": "每分钟",
  "lab cost per 20 ms tick: physics+policies + sensors + frame encode": "每 20 ms tick 的 lab 开销：物理＋策略 ＋ 传感器 ＋ 帧编码",
  "odometry drift the brain lives with (roadmap 1.7)": "大脑要忍受的里程计漂移（规划 1.7）",
  "write the ring to recordings/": "把环形回放写入 recordings/",
  "brain in auto mode": "大脑自动模式",
  "What the brain sees": "大脑看到的内容",
  "the target slots [65:71] and the track flags, in words": "目标槽位 [65:71] 与跟踪标志的说明",
  "hover a bar": "悬停在条上",
  "going for": "目标",
  "the last dozen states, oldest first": "最近十来个状态，最早在前",
  "hover a state for what the duck is doing there, and how long it has spent there this run": "悬停某个状态，看鸭子在那里做什么、这一场待了多久",
  "resize the state graph": "调整状态图大小",
  "drag to resize the graph · double-click for the default size": "拖动调整图表大小 · 双击恢复默认",
  "States": "状态",
  "Chase": "追拍",

  // 世界编辑器（/sim editor）
  "World editor": "世界编辑器",
  "scenario name": "场景名称",
  "add at least one duck": "至少添加一只鸭子",
  "any role": "任意角色",
  "no team": "无队伍",
  "what it plays; blank = the team board picks one attacker and the rest support": "它踢什么；留空＝队伍自动指定进攻一人、其余支援",
  "Person": "人物",
  "Pitch": "球场",
  "Prop": "道具",

  // 舞台与加载提示
  "Its bodies cannot draw.": "它的机体无法绘制。",
  "Nothing has requested it — that is a bug in this loader, not the lab.": "没有任何请求用到它——这是加载器的 bug，不是 lab 的问题。",
  "The fetch has not come back; the scene is several MB, but 8s is long.": "场景还没取回来；它有几 MB，但 8 秒太久了。",
  "connected as": "连接身份",
  "Inspector · sensors": "检查器 · 传感器",
  "Controls": "控制",

  // 动作编辑器（🎬 animate）：工具栏与片段条
  "◎ focus": "◎ 取景",
  "dur": "时长",
  "loop": "循环",
  "💾 save": "💾 保存",
  "⚡ train this": "⚡ 训练这个",
  "◆ key": "◆ 打键",
  "✕ key": "✕ 删键",
  "○ unkeyed pose": "○ 未打键姿态",
  "delete the key under the playhead": "删除播放头下的关键帧",
  "the first key anchors t = 0 and can't be deleted": "第一个关键帧锚定 t = 0，不能删除",
  "no key under the playhead": "播放头下没有关键帧",
  "t = 0 — the clip's anchor key (fixed)": "t = 0 — 片段锚点关键帧（固定）",
  "train a policy to perform ": "训练一个策略来表演",

  // 动作编辑器：点击机器人编辑什么
  "🦴 joints": "🦴 关节",
  "🎮 rig": "🎮 联动",
  "🎯 ik": "🎯 IK",
  "🎯 ik handles": "🎯 IK 手柄",
  "⊕ balance": "⊕ 重心",
  "a click selects the rig control for that part (feet → toes, thigh → swing, shin → squat, trunk → lean, head → look, hip sides → sway/twist); dragging drives the whole coupling": "单击选中该部位的联动控件（脚→脚尖、大腿→摆动、小腿→下蹲、躯干→前倾、头→视线、髋侧→侧摆/扭转）；拖动会带动整组耦合",
  "a click selects the IK handle for that limb (a foot, a hand, the head); dragging a handle asks the solver for the joints that put it there, the other feet held where they are": "单击选中该肢体的 IK 手柄（脚、手或头）；拖动手柄让求解器算出把它放到那里的关节角，其他脚保持在原位",
  "this lab's /joints lists no IK handles": "本 lab 的 /joints 没有列出 IK 手柄",
  "each control drives several servos in a fixed coupling; its range ends where the first servo hits its MJCF limit": "每个控件按固定耦合驱动多个舵机；范围止于第一个舵机撞到 MJCF 限位处",
  "each handle is a point the solver can be asked to put somewhere: drag it in the scene, and the joints on that limb follow. The readout is how far short the last solve fell.": "每个手柄是一个可以让求解器放到某处的点：在场景里拖动它，那条肢体上的关节就会跟随。读数表示上次求解还差多少。",
  "show where the centre of mass falls: a ball at the CoM, a plumb line, and a crosshair on the floor with the soles outlined under it — green inside a sole, blue inside the two-foot stance, amber outside": "显示重心落在哪里：重心处一个球、一条铅垂线，地面上一个十字准星并画出脚掌轮廓——脚掌内为绿色、双脚站距内为蓝色、之外为琥珀色",
  "drag the handle in the scene": "在场景里拖动手柄",
  " · static, no momentum": " · 静态，无动量",
  "⊕ this lab's /pose doesn't report balance": "⊕ 本 lab 的 /pose 不上报重心",
  "trunk": "躯干",
  "− lean back": "− 后仰",
  "↺ default pose": "↺ 默认姿态",
  "✧ new clip": "✧ 新建片段",
  "reset to ": "重置到 ",
  "loading…": "加载中…",

  // 动作编辑器：分组名与关节名（/joints 给的是 left_hip_yaw 一类，面板去掉左右前缀）
  "left leg": "左腿",
  "right leg": "右腿",
  "head + neck": "头＋颈",
  "hip_yaw": "髋偏转",
  "hip_roll": "髋侧摆",
  "hip_pitch": "髋俯仰",
  "knee": "膝",
  "ankle": "踝",
  "neck_pitch": "颈俯仰",
  "head_pitch": "头俯仰",
  "head_yaw": "头偏转",
  "head_roll": "头侧倾",

  // 动作编辑器：联动控件名与提示（lib/rig.ts）
  "squat": "下蹲",
  "lean": "前倾",
  "L swing": "左腿摆",
  "R swing": "右腿摆",
  "sway": "侧摆",
  "stance": "站距",
  "twist": "扭转",
  "toes": "脚尖",
  "look": "视线",
  "+ crouch": "+ 蹲下",
  "+ fwd": "+ 前",
  "hips ±": "髋 ±",
  "+ wide": "+ 变宽",
  "+ out": "+ 外八",
  "+ down": "+ 下",

  // 动作编辑器：IK 手柄标签
  "left foot": "左脚",
  "right foot": "右脚",
  "centre of mass": "重心",

  // 动作编辑器：底部操作说明
  "click a body part to edit it — 🦴 drags one servo, 🎮 drags that part's rig control (feet→toes, thigh→swing, shin→squat, trunk→lean, head→look, shift = fine), 🎯 drags that limb's IK handle in the view plane and the solver finds the joints (the other feet stay planted; an amber handle is a point the limb can't reach) · the ⇕ handle drags the selected rig control (squat when none) and parks on the part it moves · rig sliders end where a servo hits its limit — hover one to see which · keys interpolate linearly and the RL side resamples the saved clip at 50 Hz":
    "点身体部位即可编辑它——🦴 拖动单个舵机，🎮 拖动该部位的联动控件（脚→脚尖、大腿→摆动、小腿→下蹲、躯干→前倾、头→视线，按 Shift 精调），🎯 在视图平面里拖动该肢体的 IK 手柄，求解器会反解关节角（其他脚保持不动；琥珀色手柄表示肢体够不到的点）· ⇕ 手柄拖动当前选中的联动控件（未选中时为下蹲），并停靠在它驱动的部位 · 联动滑块止于舵机撞限位处——悬停可看是哪个 · 关键帧线性插值，RL 侧按 50 Hz 重采样保存的片段",

  // 左上角名册（HUD）与训练条
  "selected — ⌫ removes it": "已选中——⌫ 移除",
  "remove this helper": "移除这个助手",
  "the lab is adding or removing a helper — try again in a moment": "lab 正在添加或移除助手——稍后再试",
  "stop this training run — the trainee keeps its last snapshot, the run stays on disk": "停止这次训练——受训鸭子保留最后一次快照，训练记录仍留在磁盘上",
  "show duck name labels": "显示鸭子名牌",
  "✔ done": "✔ 完成",
  "■ stopped": "■ 已停止",
  "✗ failed": "✗ 失败",
  // 训练页：创建前的确认框（不再点一下就开练）
  "Start a training run?": "开始一次训练？",
  "Start this fine-tune?": "开始这次微调？",
  "Start training": "开始训练",
  "Fine-tune it": "开始微调",
  "Cancel": "取消",
  "confirm a training run": "确认这次训练",
  "One run at a time keeps the machine honest — every job you start competes for the same CPU. Running jobs can be stopped with ■ in the roster, top-left.":
    "一次只跑一个训练更稳——每个任务都在抢同一份 CPU。正在跑的任务可以在左上角名册里点 ■ 停下。",
  "Cancelled — no training run was created.": "已取消，没有创建训练。",
  "starting from the chosen stage": "从所选阶段开始",
  "as many practice steps as the recipe asks for": "按配方约定的训练步数",
  "— edit it:": "— 改一改：",
  "↻ retrain with edited recipe": "↻ 按改过的配方重训",
  "✨ fine-tune the result": "✨ 微调现有结果",
  "fine-tune keeps what it learned and adjusts; retrain starts fresh": "微调保留已学会的再调整；重训从头开始",
  "＋ add a term": "＋ 添加一项",

  // 训练页：配方里每个奖励项短名（/behaviors 的 key，下划线换空格后显示）
  "body drag": "身体拖地",
  "body lifted": "身体抬起",
  "calm body": "身体稳定",
  "calm up top": "顶上稳住",
  "crouch height": "下蹲高度",
  "face plant": "脸着地",
  "feet on top": "双脚在上",
  "feet planted": "双脚踏实",
  "feet rise": "抬脚更高",
  "feet up": "双脚朝天",
  "flat stance foot": "左脚掌贴地",
  "foot in air": "右脚悬空",
  "gentle head": "头部轻放",
  "get air": "双脚离地",
  "head straight": "头朝正前",
  "head up pull": "抬头归位",
  "headstand hold": "倒立保持",
  "legs straight": "双腿伸直",
  "neck tuck": "收住下巴",
  "no stall": "别空转憋劲",
  "one leg hold": "单脚站立",
  "planted foot": "左脚踏实",
  "smooth torque": "力矩平顺",
  "soft landings": "轻落地",
  "spin back": "反向旋转",
  "spin fast": "转得快",
  "stay on line": "别跑偏",
  "stay put": "待在原地",
  "step dont skid": "抬脚迈步不打滑",
  "tuck spin": "抱团旋转",
  "upside down": "更倒过来",
  "wrong way": "别往反方向",
  "heads up": "抬头看",

  // 训练页：配方里每个奖励项的完整说明（/behaviors 的 friendly 原句）
  "Small rent for lying on the ground instead of trying": "躺在地上不出力的小额扣分",
  "Points for keeping the body stacked tall on the head": "把身体稳稳叠在头顶上得分",
  "Points for keeping both feet on the ground": "双脚都踩在地上得分",
  "Penalty for thrashing while balanced on the head (polish — taxes learning)": "头顶平衡时乱蹬扣分（属于打磨项，会拖慢学习）",
  "Big points for holding the body ~3.5 cm lower than standing": "身体比站立时低约 3.5 厘米并保持住，高分",
  "Penalty for twisting away from the starting direction": "偏离起始朝向扭开扣分",
  "Penalty for resting on the face or underside instead of the crown": "靠脸或腹部着地、而不是头顶着地扣分",
  "Points for carrying both feet above the head and the body": "双脚举过头顶和身体之上得分",
  "Points for lifting the feet higher than before": "把脚抬得比之前更高得分",
  "Points for kicking BOTH feet up overhead while upside down": "倒立时把双脚都踢到头顶上方得分",
  "Points for keeping the left foot flat on the floor": "左脚掌平贴地面得分",
  "Points for holding the right foot ~5 cm off the ground": "右脚抬起约 5 厘米并保持得分",
  "Penalty each time the head hits the floor, scaled by impact": "头每砸一次地面都扣分，撞得越重扣得越多",
  "Small penalty for flailing the joints fast": "关节快速乱摆的小额扣分",
  "Points for getting both feet off the floor": "双脚都离地得分",
  "Points for facing straight ahead, not turning to the side": "头朝正前方、不侧转得分",
  "Points for holding the head up in its natural pose": "把头抬到自然姿态并保持得分",
  "Points for lifting the head toward its natural pose": "把头朝自然姿态抬起得分",
  "The one salary: head down, body above it, feet on top, all airborne": "唯一的收入：头朝下、身体在其上、双脚在最上面，全都悬空",
  "Points for keeping the legs straight up while upside down": "倒立时双腿笔直朝上得分",
  "Points for keeping the chin tucked so it stays on the crown": "收住下巴、让重量留在头顶得分",
  "Penalty for cranking joints to their end stops": "把关节拧到限位扣分",
  "Penalty for straining a motor that isn't moving (pure heat)": "电机不动却死使劲（纯发热）扣分",
  "Points for holding the normal ready pose (walk-ready)": "保持标准准备姿态（随时能走）得分",
  "Big points for being upright with ONLY the left foot down": "只靠左脚落地、身体还直立，高分",
  "Points for keeping the left foot on the ground": "左脚留在地面得分",
  "Small penalty for straining the motors": "电机过载的小额扣分",
  "Small penalty for jerky, twitchy movements": "动作抖动抽搐的小额扣分",
  "Penalty for shuddering motor forces": "力矩忽大忽小地抖扣分",
  "Penalty for slamming down hard": "重重砸下扣分",
  "Points for rotating backwards": "向后转得分",
  "Points for yaw speed (capped — no points for violence)": "转得快得分（有上限——猛甩不加分）",
  "Points for standing at full height, not crouching": "站到全高、不蹲着得分",
  "Penalty for ending up away from where the spin started": "转完后离开起点扣分",
  "Penalty for drifting sideways off the straight line it started on": "从起始直线侧向跑偏扣分",
  "Penalty for drifting away from the spot": "从原地漂走扣分",
  "Penalty for drifting off the spot": "漂离原地扣分",
  "Points for keeping the body level": "保持身体水平得分",
  "Points for lifting the feet to step around (no skid-steering)": "抬脚迈步转身得分（不许蹭地转向）",
  "Points for balling up tight (spins faster, lands softer)": "缩成一团得分（转得更快、落得更轻）",
  "Points for getting MORE upside down than before": "比之前更倒过来得分",
  "Penalty for going over backwards instead": "往反方向翻扣分",
  // 训练页：动作卡片本身（标题、说明、成功标准是 lab 服务器发的英文）
  "Training started: 🧍 Stand still": "训练已开始：🧍 站住不动",
  "On it! Here's the deal I'm offering the duck:": "马上开始！这是我要给鸭子的奖惩条件：",
  "now going": "当前",
  "Just stand: both feet flat, body at full height, head up, holding still in the normal standing pose.":
    "就站着：双脚踩平、身体到全高、头抬起，在标准站立姿态里稳稳不动。",
  "Balance flamingo-style: right foot in the air, all weight on the left leg — calmly, stance foot flat, no flailing.":
    "像火烈鸟那样平衡：右脚抬起，全部重量压在左腿上——还要稳，支撑脚踩平，不乱甩。",
  "Bend the knees and hold a steady squat about 3.5 cm lower than normal standing.":
    "屈膝下蹲，比平常站立低约 3.5 厘米并稳住。",
  "Turn on the spot as fast as it can without falling or walking away.":
    "原地尽量快地转，但不能摔倒、也不能走开。",
  "Tip forward, plant the head on the floor, and balance upside down with the feet in the air.":
    "往前倾，把头抵在地上，双脚悬空倒立平衡。",
  "Physically perform a keyframed motion clip: match the authored pose and rotation at every instant, then land and stand.":
    "真的把一段关键帧动作做出来：每一刻都贴合编排好的姿态和旋转，最后落地站稳。",
  "unbroken seconds at full standing height on both feet": "双脚、全高连续站住的秒数",
  "average time balanced calmly on one foot per episode": "每回合单脚稳稳平衡的平均时长",
  "how close the body height sits to the crouch target": "身体高度离下蹲目标的差距",
  "average turning speed while upright": "直立时的平均转速",
  "time spent inverted on the head with feet airborne": "头着地、双脚悬空的倒立时长",
  "how closely the authored motion is reproduced, and whether it lands": "动作还原得多像，以及有没有落稳",
  "Copy the animation": "照着动画做",

  // 控制页（🎥 controls）的三行操作提示
  "↺ R restart sim — every duck's episode from zero": "↺ R 重启仿真——每只鸭子都从零重开一回合",
  "🖱 click a duck to select · ⌫ remove it · esc deselect": "🖱 点一只鸭子选中 · ⌫ 移除 · esc 取消选中",
  "B hold to kowtow — only on a duck running the bow policy": "B 按住就磕头——只对跑「磕头（闭环）」的鸭子有效",
  "🎥 drag orbit · scroll zoom · 2-finger swipe slide · A/D slide · W/S·↑↓ dolly · ←/→ orbit · E up · Q down · Shift+R reset view":
    "🎥 拖动旋转 · 滚轮缩放 · 双指滑动平移 · A/D 平移 · W/S·↑↓ 推拉 · ←/→ 旋转 · E 升 · Q 降 · Shift+R 复位视角",

  // 训练页：动作片段（🎬 立刻训练）那一份配方的奖励项
  "■ stopped — trainee keeps the last snapshot": "■ 已停止——受训鸭子保留最后一次快照",
  "✔ finished — the trainee duck runs the final result": "✔ 已完成——受训鸭子正跑最终结果",
  "✗ training crashed (see runs/…/train.log)": "✗ 训练崩溃了（看 runs/…/train.log）",
  "no slip": "脚不打滑",
  "no spin": "别原地转",
  "on feet": "站稳",
  "pose match": "姿态吻合",
  "rotation match": "旋转吻合",
  "stick it": "落地站稳",
  "travel": "真的往前走",
  "Penalty for planted feet skating along the floor": "着地的脚在地面上打滑扣分",
  "Penalty for turning instead of going straight": "该直行却转身扣分",
  "Points for staying on its feet at full height (looping clips)": "循环片段里站到全高并保持不倒得分",
  "Points for matching the animation's pose right now": "每一刻都跟上动画里的姿态得分",
  "Points for matching the animation's rotation timing": "旋转节奏跟动画对上得分",
  "Big points for standing on both feet when a trick clip ends": "技巧片段结束时双脚站稳，高分",
  "Points for actually moving forward (looping clips like a run)": "循环片段（跑步这类）真的往前走了得分",
  "Points for the head joints following the clip": "头部关节也要跟上动画",
  "Penalty for step-to-step servo chatter": "舵机一步一步乱抖扣分",
  "Penalty on the step the episode ends in a fall": "这一回合以摔倒结束的那一步扣分",
  "Penalty for wobbling and thrashing the body": "身体乱晃乱蹬扣分",

  // 策略库：导出（⤓ 导出 按钮 + 确认框）
  "⤓ export": "⤓ 导出",
  "Export this trained brain?": "导出这个训练结果？",
  "Export a trained policy": "导出训练好的策略",
  "Export .onnx": "导出 .onnx",
  "Export .zip": "导出 .zip",
  "A .zip with the three files the board imports — policy.onnx (observation normalizer baked in), manifest.json and deployment-contract.json. The same package Training Studio exports.":
    "一个 .zip，里面是板端要导入的三个文件——policy.onnx（观测归一化已烘进网络）、manifest.json、deployment-contract.json，和训练台导出的包同一个规格。",
  "A run that is still training has no deployable policy.onnx yet; its export becomes available when it finishes.":
    "还在训练的 run 还没有可部署的 policy.onnx，训完才能导出这个包。",
  "policy.onnx — the export with the observation normalizer baked in, the file you can deploy. Raw checkpoints stay on the lab.":
    "policy.onnx——观测归一化已经烘进网络，是可以直接部署的文件；原始 checkpoint 留在 lab，不对外发。",
  "If this run is still training, you get the current live snapshot (live.onnx) instead.":
    "如果这个 run 还在训练中，导出到的是当前快照（live.onnx）。",
  "This run is still training — you get the current live snapshot (live.onnx) instead.":
    "这个 run 还在训练中——导出的会是当前快照（live.onnx）。",
  "in the run dir": "在该 run 目录里",

  // 策略库：区块标题、机器人、技巧名、计数
  "Checkpoints": "检查点",
  "Unitree G1 — not set up yet": "Unitree G1——尚未配置",
  "imitate": "模仿",
  stand: "站立",
  one_leg: "单脚站立",
  crouch: "低伏",
  spin: "旋转",
  headstand: "倒立",
  "🎬 pose": "🎬 摆姿势",
  "runs": "个训练",
  "more": "条更早的",
  "just now": "刚刚",
  "🧍 Stand still": "🧍 站着不动",
  "🦩 Stand on one leg": "🦩 单脚站立",
  "🐥 Crouch down low": "🐥 低伏",
  "🌀 Spin in place": "🌀 原地旋转",
  "🙃 Do a headstand": "🙃 倒立",

  // 动作编辑器：联动控件提示的第一行（第二行 drives: 交给规则拼接）
  "fold both legs symmetrically, feet flat, trunk upright — the ⇕ handle drags this when no other control is selected":
    "两条腿对称折叠、脚掌放平、躯干直立——没有选中其它控件时，⇕ 手柄拖的就是这一项",
  "swing the whole left leg forward/back about the hip, foot kept level — pair with R swing for a stride":
    "整条左腿绕髋前后摆、脚掌保持水平——和右腿摆配合就是一步",
  "swing the whole right leg forward/back about the hip, foot kept level — pair with L swing for a stride":
    "整条右腿绕髋前后摆、脚掌保持水平——和左腿摆配合就是一步",
  "both hip rolls together — swing the legs sideways under the trunk":
    "两侧髋侧摆联动——把腿在躯干下左右摆",
  "hip rolls apart — widen or narrow the stance":
    "两侧髋侧摆反向——加宽或收窄站距",
  "both hip yaws together — pivot the hips against the feet":
    "两侧髋偏转联动——髋相对脚掌拧转",
  "hip yaws apart — duck-foot or pigeon-toe the stance":
    "两侧髋偏转反向——站成外八或内八",
  "neck and head pitch share the motion — one radian of control is one radian of gaze":
    "颈和头俯仰同步——控件转 1 弧度，视线也转 1 弧度",
  "the trunk pitches while the legs counterbalance, feet flat":
    "躯干俯仰、腿部自动配平，脚掌保持放平",
};

// Dynamic strings: [pattern, replacement]. Numbers stay as they are.
type Rule = [RegExp, (match: RegExpMatchArray) => string];

/** The tail balanceLabel tacks on when one sole is up: " (right foot in the
 *  air)" → "（右脚悬空）". Anything else passes through untouched. */
function translateAir(tail: string): string {
  const m = tail.match(/^\s*\((left|right) foot in the air\)\s*$/);
  if (!m) return tail;
  return `（${m[1] === "left" ? "左" : "右"}脚悬空）`;
}

/** Joint names as the lab writes them ("L hip_pitch", "root pitch") → the
 *  names the 动作编辑器 sliders use ("左 髋俯仰", "根节点俯仰"). Used by the
 *  "drives: …" second line of a control's tooltip. */
const JOINT_ZH: Record<string, string> = {
  "root pitch": "根节点俯仰",
  root_pitch: "根节点俯仰",
  hip_pitch: "髋俯仰",
  hip_roll: "髋侧摆",
  hip_yaw: "髋偏转",
  knee: "膝",
  ankle: "踝",
  neck_pitch: "颈俯仰",
  head_pitch: "头俯仰",
  head_yaw: "头偏转",
  head_roll: "头侧倾",
};

function jointList(text: string): string {
  return text
    .split(",")
    .map((raw) => {
      let t = raw.trim();
      const prefix = /^(left|right)_/.exec(t);
      const side = t.startsWith("L ") ? "左" : t.startsWith("R ") ? "右" : prefix ? (prefix[1] === "left" ? "左" : "右") : "";
      t = t.replace(/^(L|R)\s+/, "").replace(/^(left|right)_/, "");
      return `${side} ${JOINT_ZH[t] ?? t}`.trim();
    })
    .join("、");
}

const RULES: Rule[] = [
  [/^Training started: (.+)$/, (m) => `训练已开始：${translate(m[1])}`],
  [/^(\S+) steps$/, (m) => `${m[1]} 步`],
  [/^💾 saved “(.+)” \((\d+) keys?\)$/, (m) => `💾 已保存「${m[1]}」（${m[2]} 个关键帧）`],
  [/^training… (.+) practice steps$/, (m) => `训练中… ${m[1]} 步`],
  [/^(\d+) steps\/s$/, (m) => `${m[1]} 步/秒`],
  [/^(.+) steps\/s( · .+)?$/, (m) => `${translate(m[1])} 步/秒${m[2] ?? ""}`],
  [/^(✔ done|■ stopped|✗ failed)( · .+)?$/, (m) => `${translate(m[1])}${m[2] ?? ""}`],
  [/^(.+) steps\/s$/, (m) => `${translate(m[1])} 步/秒`],
  [/^(\d+) falls$/, (m) => `摔倒 ${m[1]} 次`],
  [/^(\d+) envs$/, (m) => `${m[1]} 个环境`],
  [/^(\d+) steps$/, (m) => `${m[1]} 步`],
  [/^(.+) iters$/, (m) => `${translate(m[1])} 轮`],
  [/^(.+) s$/, (m) => `${translate(m[1])} 秒`],
  [/^📷 (.+\.png) → downloads$/, (m) => `📷 ${m[1]} → 已下载`],
  [/^· train (.+)$/, (m) => `· 训练 ${translate(m[1])}`],
  [/^· train$/, () => "· 训练"],
  [/^· mem (.+)$/, (m) => `· 内存 ${m[1]}`],
  [/^· now going (.+)$/, (m) => `· 当前 ${translate(m[1])}`],
  [/^· (\d+)m$/, (m) => `· ${m[1]} 分`],
  [/^cpu (.+)$/, (m) => `CPU ${m[1]}`],
  [/^🎓 teach (.+)$/, (m) => `🎓 训练 ${translate(m[1])}`],
  [/^🎓 (.+) · (.+)$/, (m) => `🎓 ${translate(m[1])} · ${m[2]}`],
  [/^training… (.+)$/, (m) => `训练中… ${m[1]}`],
  [/^🎓 (.+) \(untrained\)$/, (m) => `🎓 ${translate(m[1])}（未训练）`],
  [/^(Stand on one leg|Stand still|Crouch down low|Do a headstand|Spin in place) · (.+)$/,
   (m) => `${translate(m[1])} · ${m[2]}`],

  // 动作编辑器：时间轴、关键帧计数、求解残差
  [/^(\d+) keys · (.+)s$/, (m) => `${m[1]} 个关键帧 · ${m[2]}s`],
  [/^(\d+) keys · (.+)s · loop$/, (m) => `${m[1]} 个关键帧 · ${m[2]}s · 循环`],
  [/^● on key (\d+) — edits auto-key$/, (m) => `● 在关键帧 ${m[1]} 上 — 编辑自动打键`],
  [/^key (\d+) at (.+)s — drag to retime$/, (m) => `关键帧 ${m[1]} @ ${m[2]}s — 拖动改时间`],
  [/^(.+) cm short$/, (m) => `${m[1]} 厘米未达`],

  // 动作编辑器：重心落点（lib/anim.ts 的 balanceLabel）
  [/^(\S+) mm inside the (left|right) sole$/,
   (m) => `${m[1]} mm 在${m[2] === "left" ? "左" : "右"}脚掌内`],
  [/^(\S+) mm inside the stance, (\S+) mm short of a sole$/,
   (m) => `${m[1]} mm 在站距内，距脚掌还差 ${m[2]} mm`],
  [/^(\S+) mm inside the stance, (\S+) mm short of the (left|right) sole$/,
   (m) => `${m[1]} mm 在站距内，距${m[3] === "left" ? "左" : "右"}脚掌还差 ${m[2]} mm`],
  [/^(\S+) mm outside both soles(.*)$/, (m) => `${m[1]} mm 在双脚掌之外${translateAir(m[2])}`],
  [/^(\S+) mm outside the (left|right) sole(.*)$/,
   (m) => `${m[1]} mm 在${m[2] === "left" ? "左" : "右"}脚掌之外${translateAir(m[3])}`],

  // 滑块的提示与限位
  [/^(.+) rad · − end: (.+) at its limit · \+ end: (.+) at its limit$/,
   (m) => `${m[1]} 弧度 · − 端：${jointList(m[2])} 已到限位 · + 端：${jointList(m[3])} 已到限位`],
  [/^travel from here: (.+) … (.+) rad \(ends at (.+) \/ (.+)\)$/,
   (m) => `从此处起的行程：${m[1]} … ${m[2]} 弧度（止于 ${jointList(m[3])} / ${jointList(m[4])}）`],
  [/^at the rig limit — (.+) has no travel left$/,
   (m) => `已到联动限位——${jointList(m[1])} 没有余量了`],
  [/^type an exact value \((.+) … (.+) rad\)$/, (m) => `输入精确值（${m[1]} … ${m[2]} 弧度）`],
  [/^(.+): (.+) … (.+) rad$/, (m) => `${translate(m[1])}：${m[2]} … ${m[3]} 弧度`],
  [/^(.+): (.+) rad$/, (m) => `${translate(m[1])}：${m[2]} 弧度`],
  [/^reset to (.+)$/, (m) => `重置到 ${m[1]}`],
  [/^pose the (.+) \((\d+) joints?\)$/, (m) => `摆姿态：${translate(m[1])}（${m[2]} 个关节）`],
  [/^(.+) — (foot|hand|head|com) on (.+); the solver may move (\d+) joints?$/,
   (m) => `${translate(m[1])} — ${translate(m[3])} 上的${m[2] === "foot" ? "脚" : m[2] === "hand" ? "手" : m[2] === "head" ? "头" : "重心"}；求解器可移动 ${m[4]} 个关节`],
  [/^helper cap \((\d+)\)$/, (m) => `助手上限（${m[1]}）`],
  [/^⚠ can't reach the lab's \/joints(.+) on :(\d+) — (.+)$/,
   (m) => `⚠ 连不上 lab 的 /joints${m[1]} 于 :${m[2]} — ${m[3]}`],

  // 训练页：训到一半的状态行
  [/^Trainee updated to (.+) steps?$/, (m) => `陪练已更新到 ${m[1]} 步`],

  // 左上角名册：多任务并发计数
  [/^· (\d+) jobs training$/, (m) => `· ${m[1]} 个训练任务在跑`],

  // 训练页：确认框里的练习步数、配方改动计数
  [/^🎬 Perform “(.+)”$/, (m) => `🎬 表演「${translate(m[1])}」`],
  [/^🎬 Perform “(.+)”（未训练）$/, (m) => `🎬 表演「${translate(m[1])}」（未训练）`],
  [/^🎬 Perform “(.+)” \(untrained\)$/, (m) => `🎬 表演「${translate(m[1])}」（未训练）`],
  [/^(\S+) practice steps(?: \(the recipe says (\S+)\))?$/,
   (m) => `${m[1]} 步训练${m[2] ? `（配方给的是 ${m[2]}）` : ""}`],
  [/^· (\d+) weights? changed$/, (m) => `· 改了 ${m[1]} 项权重`],
  [/^· (\d+) terms? added$/, (m) => `· 加了 ${m[1]} 项`],

  // 策略库：导出按钮与确认框（含按钮的 aria/title）
  [/^export (.+) — the deployment bundle \(policy\.onnx \+ manifest \+ contract, zipped\)$/,
   (m) => `导出 ${m[1]}——部署三件套压缩包（policy.onnx + manifest + 部署合同）`],
  [/^export (.+) — the trained \.onnx brain, ready to run$/,
   (m) => `导出 ${m[1]}——训练好的 .onnx 决策网络，可直接运行`],
  [/^export (.+)$/, (m) => `导出 ${m[1]}`],
  [/^delete (.+) — removes its training data from disk$/,
   (m) => `删除 ${m[1]}——从磁盘移除它的训练数据`],
  [/^delete (.+)$/, (m) => `删除 ${m[1]}`],
  [/^The browser saves it to your Downloads folder as (.+)$/,
   (m) => `浏览器会把它存到「下载」文件夹，文件名 ${m[1]}`],
  [/^⤓ (.+\.onnx) → downloads$/, (m) => `⤓ ${m[1]} → 已下载`],
  [/^⤓ (.+\.zip) → downloads$/, (m) => `⤓ ${m[1]} → 已下载`],
  [/^(\S+ \S+|\S+) in the run dir$/, (m) => `${m[1]} 在该 run 目录里`],
  [/^· (.+) in the run dir$/, (m) => `· run 目录共 ${m[1]}（含 checkpoint）`],
  [/^(.+) · “(.+)”$/, (m) => `${translate(m[1])} · “${translate(m[2])}”`],
  [/^· “(stand|one_leg|crouch|spin|headstand|imitate|standstill)”$/,
   (m) => `· “${({ stand: "站立", one_leg: "单脚站立", crouch: "低伏", spin: "旋转", headstand: "倒立", imitate: "模仿", standstill: "站着不动" } as Record<string, string>)[m[1]] ?? m[1]}”`],
  [/^(.+) \((final stage|best stage, s(\d+))\)$/,
   (m) => `${translate(m[1])}（${m[2].startsWith("final") ? "最后一个阶段" : `最佳阶段 s${m[3]}`}）`],

  // 策略库：相对时间、run 计数、"更多"、可折叠标题、配方行
  [/^(\d+)m ago$/, (m) => `${m[1]} 分钟前`],
  [/^(\d+)h ago$/, (m) => `${m[1]} 小时前`],
  [/^(\d+)d ago$/, (m) => `${m[1]} 天前`],
  [/^(\d+) runs?$/, (m) => `${m[1]} 个训练`],
  [/^(\d+) stages? · (.+)$/, (m) => `${m[1]} 个阶段 · ${translate(m[2])}`],
  [/^(\d+) more$/, (m) => `还有 ${m[1]} 个`],
  [/^collapse (.+)$/, (m) => `收起 ${translate(m[1])}`],
  [/^recipe: (.+)$/, (m) => `配方：${translate(m[1])}`],
  [/^([^]*)\nrecipe: (.+)$/, (m) => `${translate(m[1])}\n配方：${translate(m[2])}`],
  [/^· “(.+)”$/, (m) => `· “${translate(m[1])}”`],
  [/^([^]*?)\s*drag onto a duck to assign[^]*?click to arm: ([^\n]+)$/,
   (m) => `${translate(m[1].trim())}\n拖到鸭子身上即可指派——双击（或拖到空地放下）生成新鸭子——单击则是选中待放：${m[2]}`],
  [/^armed — click a duck to assign, or empty floor to spawn · esc cancels$/,
   () => "已选中——点鸭子指派，点空地生成新鸭子 · esc 取消"],

  // 动作编辑器：联动控件提示的第二行 "drives: L hip_pitch, L knee, …"
  [/^([^]*)\ndrives: ([^]*)$/, (m) => `${translate(m[1])}\n驱动：${jointList(m[2])}`],

  // 名册里的英文长提示（Episodes …）
  [/^Episodes that ended badly\.[^]*$/,
   () => "失败结束的回合。任务型环境也可能因为“成功”而结束——那些单独统计、以绿色显示。标 ✗ 的是任务型环境，橙色数字是被判失败的回合数，不是摔倒数：带轮子的车翻不了，而对“把罐子收进箱子”来说意味着罐子没进箱。"],
  [/^Episodes that ended in FAILURE\.[^]*$/,
   () => "以失败结束的回合。在任务型环境里这不算摔倒——MOSS 翻不了；对“把罐子收进箱子”来说意味着罐子没进箱。"],

];

// The sim page's vocabulary, appended after the lab's so a lab rule can never
// shadow it (the sim patterns are the narrower ones).
for (const [key, value] of Object.entries(SIM_PHRASES)) {
  if (!(key in PHRASES)) PHRASES[key] = value;
}
RULES.push(...SIM_RULES);

// /train has its own vocabulary again (charted, in_band, shipped@, family).
for (const [key, value] of Object.entries(TRAIN_PHRASES)) {
  if (!(key in PHRASES)) PHRASES[key] = value;
}
for (const [key, value] of Object.entries(TRAIN_KNOBS)) {
  if (!(key in PHRASES)) PHRASES[key] = value;
}
RULES.push(...TRAIN_RULES);

// The matrix row tooltip is "<run description>\n\nclick: add to the chart", so
// the description half has to go through translate() again here — a phrase
// table entry alone never matches the composite string.
RULES.push([
  /^([^]*?)\n\nclick: (add to|remove from) the chart$/,
  (m) =>
    `${translate(m[1].trim())}\n\n点一下：${m[2] === "add to" ? "把它画进图" : "把它从图上移走"}`,
]);
RULES.push([
  // 训练窗的带货行：📸 9 snapshots sent to the 🎓 duck — watch it improve…
  /^📸 (\d+) snapshots? sent to the 🎓 duck — watch it improve in the scene$/,
  (m) => `📸 已给 🎓 鸭子发了 ${m[1]} 张快照——看它在场上自己变好`,
]);

// 服务端会往同一条奖惩句子后面补括号说明（"(legs/stance floor)"、
// "(2nd difference of the action)"），整句对不上就整行退回英文——2026-12-17
// 记分板又变英文就是这个原因。所以匹配分三级：整句 → 去掉尾部括号再匹配 →
// 最长前缀兜底（"Points for matching the animation's pose right now" 这类是
// 稳定前缀，括号里的话永远在后面变）。
const PHRASE_KEYS = Object.keys(PHRASES).sort((a, b) => b.length - a.length);

function stripTailParens(text: string): string {
  let out = text.trim();
  for (let i = 0; i < 3; i++) {
    const next = out.replace(/\s*[（(][^（()）]*[)）]\s*$/, "").trim();
    if (next === out) break;
    out = next;
  }
  return out;
}

function longestPrefix(text: string): string | null {
  for (const k of PHRASE_KEYS) {
    // 太短的键容易误伤（"stand" 之类），只认整句级别的键。
    if (k.length < 16 || !k.includes(" ")) continue;
    if (text.startsWith(k)) return PHRASES[k];
  }
  return null;
}

function translate(value: string): string {
  const key = value.trim();
  if (!key) return value;
  const direct = PHRASES[key];
  if (direct) return value.replace(key, direct);
  const bare = stripTailParens(key);
  if (bare !== key) {
    const hit = PHRASES[bare];
    if (hit) return value.replace(key, hit);
  }
  const prefixed = longestPrefix(bare);
  if (prefixed) return value.replace(key, prefixed);
  for (const [pattern, render] of RULES) {
    const match = key.match(pattern);
    if (match) return value.replace(key, render(match));
  }
  return value;
}

/** 同一套词表，留给组件直接调用：不依赖 DOM 扫描的时机，首帧就是中文。 */
export function translateText(value: string): string {
  if (getLang() !== "zh") return value;
  const next = translate(value);
  return next;
}

const ATTRS = ["placeholder", "aria-label", "title", "alt"];
const originals = new Map<Node, string | Map<string, string | null>>();
// Our own writes must not be re-translated; React's rewrites must be.
const lastWritten = new Map<Node, string>();

function remember(node: Node, attr: string | null, value: string) {
  if (node.nodeType === Node.TEXT_NODE) {
    if (!originals.has(node)) originals.set(node, node.nodeValue ?? "");
    (node as Text).nodeValue = value;
    lastWritten.set(node, value);
    return;
  }
  const element = node as Element;
  let attrs = originals.get(node) as Map<string, string | null> | undefined;
  if (!attrs) {
    attrs = new Map();
    originals.set(node, attrs);
  }
  if (!attrs.has(attr!)) attrs.set(attr!, element.getAttribute(attr!));
  element.setAttribute(attr!, value);
}

function walk(root: ParentNode) {
  const walker = document.createTreeWalker(root as Node, NodeFilter.SHOW_TEXT);
  const texts: Text[] = [];
  while (walker.nextNode()) texts.push(walker.currentNode as Text);
  for (const node of texts) {
    const parent = node.parentElement;
    if (!parent) continue;
    if (["SCRIPT", "STYLE", "CODE", "PRE", "TEXTAREA"].includes(parent.tagName)) continue;
    const next = translate(node.nodeValue ?? "");
    if (next !== node.nodeValue) remember(node, null, next);
  }
  const elements = (root as Element).querySelectorAll?.("*") ?? [];
  for (const element of Array.from(elements)) {
    for (const attr of ATTRS) {
      const value = element.getAttribute(attr);
      if (!value) continue;
      const next = translate(value);
      if (next !== value) remember(element, attr, next);
    }
  }
}

function restore() {
  for (const [node, value] of originals) {
    try {
      if (!node.isConnected) continue;
      if (node.nodeType === Node.TEXT_NODE) {
        lastWritten.delete(node);
        (node as Text).nodeValue = value as string;
      }
      else for (const [attr, original] of value as Map<string, string | null>) {
        if (original === null) (node as Element).removeAttribute(attr);
        else (node as Element).setAttribute(attr, original);
      }
    } catch {
      /* the node went away mid-pass */
    }
  }
  originals.clear();
}

let observer: MutationObserver | null = null;
let paused = false;

export function applyLang(lang: Lang = getLang(), root: ParentNode | null = document.body) {
  if (!root) return;
  if (lang === "en") {
    restore();
    return;
  }
  paused = true;
  walk(root);
  paused = false;
}

export function watchLang() {
  if (observer || typeof MutationObserver === "undefined") return;
  observer = new MutationObserver((records) => {
    if (paused || getLang() !== "zh") return;
    paused = true;
    for (const record of records) {
      if (record.type === "characterData") {
        const node = record.target as Text;
        if (!node.isConnected) continue;
        if (lastWritten.get(node) === node.nodeValue) continue;
        const parent = node.parentElement;
        if (!parent || ["SCRIPT", "STYLE", "CODE", "PRE"].includes(parent.tagName)) continue;
        const next = translate(node.nodeValue ?? "");
        if (next !== node.nodeValue) remember(node, null, next);
        continue;
      }
      // React rewrites properties (a chip's title is recomputed every render)
      // without touching its text, so tooltips need their own pass. Our own
      // writes land here too — translate() leaves Chinese alone, so they
      // settle immediately instead of looping.
      if (record.type === "attributes") {
        const element = record.target as Element;
        const attr = record.attributeName;
        if (!attr) continue;
        const value = element.getAttribute(attr);
        if (!value) continue;
        const next = translate(value);
        if (next !== value) remember(element, attr, next);
        continue;
      }
      for (const node of Array.from(record.addedNodes)) {
        if (node.nodeType === Node.TEXT_NODE) {
          const parent = node.parentElement;
          if (!parent || ["SCRIPT", "STYLE", "CODE", "PRE"].includes(parent.tagName)) continue;
          const next = translate(node.nodeValue ?? "");
          if (next !== node.nodeValue) remember(node, null, next);
        } else if (node.nodeType === Node.ELEMENT_NODE) {
          walk(node as Element);
        }
      }
    }
    paused = false;
  });
  observer.observe(document.body, {
    childList: true,
    subtree: true,
    characterData: true,
    attributes: true,
    attributeFilter: ATTRS,
  });
}
