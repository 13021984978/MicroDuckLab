// DOM-level English translation for the pages that are still authored in Chinese.
// Components that already take a `lang` prop (Action Lab, New Run) keep their own strings;
// this pass only rewrites leftover Chinese text nodes and accessibility attributes.

const PHRASES = {
  '训练工作台': 'Workspace', '动作实验室': 'Action Lab', '动作编辑器': 'Motion editor',
  '我的实验': 'Experiments', '模型与成果': 'Models & results', '计算环境': 'Compute environment',
  '主导航': 'Main navigation', '手机导航': 'Mobile navigation',
  '设置练习目标，观察训练，保存并评估模型。': 'Set a practice goal, watch training, save and evaluate models.',
  '新建训练': 'New training', '开始第一次训练': 'Start your first run',
  '推荐配方已经准备好，先检查环境，再开始学习基础步态。': 'The recommended recipe is ready. Check the environment, then learn the basic gait.',
  '准备计算环境': 'Prepare the environment', '完成一次短试跑': 'Finish one smoke test',
  '训练，观察，再比较': 'Train, observe, compare', '开始正式训练': 'Start formal training',
  '开始第一次短试跑': 'Start the first smoke test', '训练时不需要保持机器人在线': 'You can close the browser while training',
  '选择一个练习方向': 'Pick a practice direction', '为 HD1910 小鸭子准备': 'Prepared for the HD1910 duck',
  '创建实验': 'Create a run', '推荐起点': 'Recommended start', '最近实验': 'Recent runs',
  '每一次尝试都有记录': 'Every attempt is recorded', '你的第一条训练记录，将出现在这里。': 'Your first run will appear here.',
  '模型外观示意': 'Model preview', 'M6 仿真基线': 'M6 simulation baseline',
  '每一次尝试，都有参数、曲线和模型记录。': 'Every attempt keeps its parameters, curves and model.',
  '全部实验': 'All runs', '正在运行': 'Running', '已完成': 'Completed', '全部': 'All',
  '正式训练': 'Formal training', '短试跑': 'Smoke test', '搜索实验名称': 'Search run name',
  '还没有训练记录': 'No runs yet', '从短试跑开始，记录你的第一次尝试。': 'Start with a smoke test to record your first attempt.',
  '选择两个实验进行比较': 'Compare two runs', '找到一次练习的成果，再决定继续训练、评估或导出。': 'Find what a run produced, then continue, evaluate or export.',
  '这里将收藏小鸭子的进步': 'Your checkpoints will appear here', '开始一次训练': 'Start a run',
  '训练在这里运行，浏览器负责查看和控制。': 'Training runs here; the browser is just the control surface.',
  '重新检测': 'Re-check', '训练环境就绪': 'Training environment ready', '需要准备训练环境': 'Environment needs setup',
  '已就绪': 'Ready', '待准备': 'Pending', '训练工程': 'Training project', '暂停能力': 'Pause support',
  '支持暂停与继续': 'Pause and resume supported', '当前环境不支持原地暂停': 'In-place pause is unavailable',
  '在你的云电脑上运行': 'Run it on your cloud computer',
  '将仓库下载到已准备好的 Linux GPU 环境，先安装训练依赖，再启动训练台。': 'Clone the repository onto a prepared Linux GPU machine, install the pinned dependencies, then start the studio.',
  '通过 SSH 转发端口后，在本机浏览器打开训练台：': 'Forward the port over SSH, then open the studio in your local browser:',
  '项目与训练说明': 'Project and training docs',
  '暂停训练不会释放显存，也不会自动关闭云电脑或停止平台计费。': 'Pausing keeps VRAM and billing; it does not stop the cloud instance.',
  '比较实验': 'Compare', '模型预览': 'Model preview', '三维模型': '3D model', '评估回放': 'Evaluation replay',
  '动作观察': 'Motion preview', '训练控制': 'Run controls', '暂停训练': 'Pause', '继续训练': 'Resume',
  '停止任务': 'Stop run', '练习的轨迹': 'Training curves', '平均奖励': 'Mean reward',
  '回合长度': 'Episode length', '采样速度': 'Sample rate', '保存的检查点': 'Saved checkpoints',
  '检查点': 'Checkpoints', '迭代进度': 'Iteration progress', '已运行': 'Elapsed', '已保存检查点': 'Checkpoints saved',
  '评估所选检查点': 'Evaluate selected checkpoint', '评估回放': 'Evaluate',
  '导出模型包': 'Export bundle', '导出并下载': 'Export & download', '下载模型包': 'Download bundle',
  '训练日志': 'Training log', '原始输出 · 最近记录': 'Raw output · latest', '跟随日志': 'Follow log',
  '等待进程输出…': 'Waiting for output…', '正在评估…': 'Evaluating…', '正在准备导出文件': 'Preparing export',
  '这一次，有什么不同？': 'What changed this time?', '比较相同任务与运行模式的正式训练。': 'Compare formal runs of the same task and mode.',
  '实验 A': 'Run A', '实验 B': 'Run B', '暂无可比较的实验': 'No comparable run yet',
  '还需要另一次正式训练': 'One more formal run is needed', '参数变化': 'Parameter diff', '参数': 'Parameter',
  '动作目标不同会改变任务难度，奖励更高不一定代表动作更好。结合相同测试条件下的检查点回放与成功次数一起判断。': 'Different goals change difficulty; a higher reward is not automatically a better motion. Compare replays and success counts under identical tests.',
  '演示环境': 'Demo environment', 'GPU 训练环境': 'GPU training', '训练执行端': 'Training host',
  '本机演示服务': 'Local demo service', '已连接 · 任务独立运行': 'Connected · jobs keep running',
  '正在连接服务…': 'Connecting…', '服务已连接': 'Connected', '连接中': 'Connecting',
  '自定义动作训练指南': 'Custom motion guide', '环境与使用说明': 'Environment & help',
  '关闭提示': 'Dismiss', '访问令牌': 'Access token', '连接训练台': 'Connect to the studio',
  '连接你的训练台': 'Connect to your studio', '输入启动服务时设置的访问令牌。': 'Enter the access token configured when the service started.',
  '正在连接训练台': 'Connecting to the training studio', '读取你的实验与计算环境…': 'Reading your runs and environment…',
  '与服务的连接暂时中断，正在自动重连。': 'Connection lost. Reconnecting automatically.',
  '暂停任务仍占用资源。': 'A paused run still holds resources.',
  '暂停保留进程；停止后需要从已有检查点继续。': 'Pause keeps the process; after stopping, resume from a checkpoint.',
  '停止本次任务？已写入的检查点会保留；尚未保存的迭代不会恢复。': 'Stop this run? Saved checkpoints are kept; unsaved iterations are lost.',
};

const RULES = [
  [/^第 (\d+) 轮$/, 'Checkpoint $1'],
  [/^第 (\d+) 轮 · (.+)$/, 'Checkpoint $1 · $2'],
  [/^(\d+) 个检查点$/, '$1 checkpoints'],
  [/^(\d+) 个配方 · (\d+) 个模型$/, '$1 recipes · $2 models'],
  [/^显示 (\d+) \/ (\d+) 个配方$/, 'Showing $1 / $2 recipes'],
  [/^(\d+) 个环境 \/ (\d+) 轮$/, '$1 envs / $2 iters'],
  [/^(\d+) 个环境$/, '$1 envs'],
  [/^(\d+) 轮$/, '$1 iters'],
  [/^(.+) 秒$/, '$1 s'],
];

function translateText(value) {
  const key = value.trim();
  if (!key) return value;
  const direct = PHRASES[key];
  if (direct) return value.replace(key, direct);
  for (const [pattern, replacement] of RULES) {
    if (pattern.test(key)) return value.replace(key, key.replace(pattern, replacement));
  }
  return value;
}

const ATTRS = ['placeholder', 'aria-label', 'title', 'alt'];
const originals = new Map();

function remember(node, attr, value) {
  if (node.nodeType === 3) {
    if (!originals.has(node)) originals.set(node, node.nodeValue);
    node.nodeValue = value;
    return;
  }
  let attrs = originals.get(node);
  if (!attrs) { attrs = new Map(); originals.set(node, attrs); }
  if (!attrs.has(attr)) attrs.set(attr, node.getAttribute(attr));
  node.setAttribute(attr, value);
}

function walk(root) {
  if (!root) return;
  const doc = root.ownerDocument || root;
  const walker = doc.createTreeWalker(root, 4 /* NodeFilter.SHOW_TEXT */, null);
  const nodes = [];
  while (walker.nextNode()) nodes.push(walker.currentNode);
  for (const node of nodes) {
    const parent = node.parentElement;
    if (!parent || ['SCRIPT', 'STYLE', 'CODE', 'PRE'].includes(parent.tagName)) continue;
    const next = translateText(node.nodeValue);
    if (next !== node.nodeValue) remember(node, null, next);
  }
  const elements = root.querySelectorAll ? root.querySelectorAll('*') : [];
  for (const element of elements) {
    for (const attr of ATTRS) {
      const value = element.getAttribute?.(attr);
      if (!value) continue;
      const next = translateText(value);
      if (next !== value) remember(element, attr, next);
    }
  }
}

function restore() {
  for (const [node, value] of originals) {
    try {
      if (node.nodeType === 3) { if (node.isConnected) node.nodeValue = value; }
      else if (node.isConnected) { for (const [attr, original] of value) node.setAttribute(attr, original); }
    } catch { /* detached nodes */ }
  }
  originals.clear();
}

export function applyDomLang(lang, root = document.getElementById('app')) {
  if (!root) return;
  if (lang === 'en') walk(root);
  else restore();
}

let observer = null;
export function watchDomLang(getLang) {
  if (observer || typeof MutationObserver === 'undefined') return;
  observer = new MutationObserver(records => {
    if (getLang() !== 'en') return;
    for (const record of records) {
      if (record.type === 'childList') record.addedNodes.forEach(node => walk(node.nodeType === 1 ? node : node.parentElement));
      else if (record.type === 'characterData') walk(record.target.parentElement);
    }
  });
  observer.observe(document.body, { childList: true, subtree: true, characterData: true });
}
