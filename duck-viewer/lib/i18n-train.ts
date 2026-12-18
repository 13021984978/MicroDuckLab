// Chinese wording for /train (the brain-training page: run cards + curve chart +
// the knob sweep matrix). A third vocabulary again — "charted", "in_band",
// "shipped@", "family" — so it gets its own table rather than bloating the lab's.

export const TRAIN_PHRASES: Record<string, string> = {
  // 顶栏与计数
  "← sim": "← 仿真",
  idle: "空闲",
  "runs ·": "训练 ·",
  charted: "已入图",
  none: "无",

  // 分组
  "Followers (shipped)": "跟随器（出厂）",
  "fold this group": "收起该组",
  "unfold this group": "展开该组",

  // 卡片读数
  steps: "步数",
  reward: "回报",
  elapsed: "已用时间",
  eta: "预计剩余",
  rollouts: "回合数",
  "steps/s": "步/秒",
  baseline: "基线",
  shipped: "已入仓",
  on: "开",
  off: "关",
  "rows · click a header to sort, a row to chart it": "行 · 点表头排序，点一行就把它画进图",
  "one row per name-minus-seed AND recipe, scores averaged over the seeds":
    "一行 = 一个「名字去掉种子」+ 同一配方的组合，分数取各种子的平均",
  "one row per run": "一行 = 一次训练",

  // 图表
  chart: "曲线",
  matrix: "矩阵",
  "episode reward": "回合回报",
  "episode length": "回合长度",
  "ep len": "回合长度",
  "sweep matrix": "参数矩阵",
  "family": "族系",
  in_band: "达标率",
  final: "终局分",
  "shipped@": "入仓步数",
  "by family": "按族系",
  "by run": "按训练",
  "chart every run": "把所有训练都画进图里",
  "clear the chart — then add runs with their swatches":
    "清空图表——再点各训练的色块把它们加回来",
  "add to the chart": "加入图表",
  "remove from the chart": "移出图表",
  "reward over training steps": "训练步数上的回报",
  "every run against the knobs that changed, with its benchmark score":
    "每次训练对照它改过的参数，并附上基准分",
  "benchmark score of the checkpoint select-brain shipped — mean ± sd over the family's seeds":
    "select-brain 最终入仓那个 checkpoint 的基准分——族系各种子的均值 ± 标准差",
  "the same benchmark on the end-of-run model — how much selecting a checkpoint bought":
    "同一个基准放在训练末尾模型上的分数——挑 checkpoint 到底赚了多少",
  "the step the shipped checkpoint came from": "入仓 checkpoint 来自哪一步",
  "last training reward — the curve's number, not the benchmark's":
    "训练最后一步的回报——曲线上的数，不是基准分",
  "Columns are the knobs that differ between runs;": "下面这些列是各训练之间有差别的参数；",
  "every run that records them shares": "凡是记了这些参数的训练，共用",
  "A — is a run from before the trainer wrote that knob down.":
    "显示“—”的训练，是在训练器还没记录这个参数之前跑的。",

  // 没有曲线可画的那种 run
  "no training log on disk — only brain.onnx and brain.json are committed, so a brain from a clone has no curve to draw":
    "磁盘上没有训练日志——只提交了 brain.onnx 和 brain.json，所以从仓库克隆来的大脑没有曲线可画",

  // 出厂那五条（描述固定在 brain.json 里，翻了也不会动）
  "Follower v1 — obs v1 baseline": "跟随器 v1——观测 v1 基线",
  "The first learned follower: version-1 observation, no reflex tier, 400k decisions on 12 envs. The baseline every later follower is scored against — 0.72 / 0.57 in band (datasheet / hostile).":
    "第一个学习出来的跟随器：观测版本 1、没有反射层、12 个环境跑了 40 万次决策。后来每个跟随器都以它为基线——达标率 0.72 / 0.57（数据手册 / 恶劣条件）。",
  "Follower v2 — warm-started, obs v2": "跟随器 v2——热启动，观测 v2",
  "Follower on the pinned 2026-09 model at observation version 2: 400k decisions, then 400k more warm-started with --init-from. 0.77 / 0.67 in band; the reflex tier took it from 0.69 to 0.80 on datasheet.":
    "在锁定的 2026-09 模型上、观测版本 2：先跑 40 万次决策，再用 --init-from 热启动接着跑 40 万。达标率 0.77 / 0.67；加上反射层后在数据手册条件下从 0.69 提到 0.80。",
  "Follower v3 — reflex tier + variety": "跟随器 v3——反射层 + 场景变化",
  "Trained WITH the reflex tier and --variety (furniture and a wandering duck), 600k decisions on 8 envs. 0.74 / 0.63 in band — still climbing when it stopped, which v4 settles by running the recipe to 2M.":
    "带反射层并开 --variety（家具 + 一只乱走的鸭子）训练，8 个环境 60 万次决策。达标率 0.74 / 0.63——停下时还在涨，v4 就是把这套配方跑到 200 万来收尾。",
  "Follower v4 — the pick": "跟随器 v4——最终选中",
  "v3's recipe run to 2M decisions with --variety, retrained on the legs detector. 0.81 / 0.76 in band, the widest lead on the table; ships as the default learned brain (learned:follow-v4).":
    "v3 的配方加 --variety 跑到 200 万次决策，并在腿部检测器上重训。达标率 0.81 / 0.76，是表上领先最多的一条；作为默认学习大脑出货（learned:follow-v4）。",
  "Follower v5 — polite person (not the pick)": "跟随器 v5——礼貌的人（未选中）",
  "v4's recipe against a person who always stops (polite 0.55). It learned that the person stops: bump signal 2.6×/episode against v4's 0.3, and no wider lead on the benchmark. v4 stays the pick.":
    "用 v4 的配方面对一个总是停下来的人（礼貌 0.55）。它学会了“人会停”：每回合碰撞信号 2.6 次，而 v4 只有 0.3 次，基准上也没拉开更大差距，所以还是 v4 入选。",
};

// Knob names as they appear on the cards/matrix. The lab sends them as data, so
// these are the chip label itself, not a pattern.
export const TRAIN_KNOBS: Record<string, string> = {
  obs: "观测版本",
  envs: "环境数",
  budget: "决策预算",
  seed: "随机种子",
  variety: "场景变化",
  polite: "礼貌",
  task: "任务",
  init: "热启动",
  ref: "参考权重",
  steps: "步数",
};

export const TRAIN_RULES: Array<[RegExp, (m: RegExpMatchArray) => string]> = [
  [/^lab offline — (.+)$/, (m) => `实验后端离线——${m[1]}`],
  [/^(\d+) training$/, (m) => `${m[1]} 个训练中`],
  [/^(\d+) charted$/, (m) => `${m[1]} 条已入图`],
  [/^· (\d+) charted$/, (m) => `· ${m[1]} 条已入图`],
  [/^(\d+) rows · click a header to sort, a row to chart it$/,
   (m) => `${m[1]} 行 · 点表头排序，点一行就把它画进图`],
  [/^(.+) \(shipped\)$/, (m) => `${m[1]}（出厂）`],
  [/^task ([^\s·]+)$/, (m) => `任务 ${m[1]}`],
  [/^envs (\d+)$/, (m) => `环境 ${m[1]}`],
  [/^budget (\d+)$/, (m) => `预算 ${m[1]}`],
  [/^seed (\d+)$/, (m) => `种子 ${m[1]}`],
  [/^obs (\d+)$/, (m) => `观测版本 ${m[1]}`],
  [/^polite ([\d.]+)$/, (m) => `礼貌 ${m[1]}`],
  [/^variety (on|off)$/, (m) => `场景变化 ${m[1] === "on" ? "开" : "关"}`],
  // 卡片上的参数差异提示：follow-v1 has obs —
  [/^(.+) has (\S+) (\S+)$/, (m) => {
    const knob = TRAIN_KNOBS[m[2]] ?? m[2];
    return `相对基线：${m[1]} 的${knob} = ${m[3]}`;
  }],
  [/^in_band is the follow benchmark[^]*$/,
   () => "达标率（in_band）是入仓那个 checkpoint 上的跟随基准，± 表示它在族系各种子上的波动——单个种子自己就能晃 ±0.02，所以一个参数要赢过这个量才算真起了作用。同名但配方不同的训练分行列出（“p-de”、“p-de (2)”），从不合并取平均。"],
  [/^The bold line is a 9-rollout trailing mean[^]*$/,
   () => "粗线是最近 9 个回合的滑动平均，细线是每回合的原始值。悬停曲线能看到某一步的准确数值。一条线在最后还往上爬，就说明它没训够——不管它的最终数字多好看。"],
  [/^(.+) differs between runs$/,
   (m) => `${TRAIN_KNOBS[m[1]] ?? m[1]}在这几次训练之间不同`],
  [/^no description — describe-brain (.+)$/,
   (m) => `还没有说明——用 describe-brain ${m[1]} 补上`],
  // The matrix's "shared" line: "task follow · obs 2 · variety · polite 0.55"
  [/^(?:task|obs|envs|budget|seed|variety|polite)(?:[^]*?)(?: · .+)+$/,
   (m) => m[0].split(" · ").map((token) => knobToken(token) ?? token).join(" · ")],
];

/** One knob token as a chip value, for the matrix's "shared" line. */
function knobToken(token: string): string | null {
  const t = token.trim();
  const map: Array<[RegExp, (m: RegExpMatchArray) => string]> = [
    [/^task ([^\s·]+)$/, (m) => `任务 ${m[1]}`],
    [/^obs (\d+)$/, (m) => `观测版本 ${m[1]}`],
    [/^envs (\d+)$/, (m) => `环境数 ${m[1]}`],
    [/^budget (\d+)$/, (m) => `决策预算 ${m[1]}`],
    [/^seed (\d+)$/, (m) => `随机种子 ${m[1]}`],
    [/^variety$/, () => "场景变化"],
    [/^polite ([\d.]+)$/, (m) => `礼貌 ${m[1]}`],
  ];
  for (const [re, render] of map) {
    const hit = t.match(re);
    if (hit) return render(hit);
  }
  return null;
}
