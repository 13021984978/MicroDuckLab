const KEY = 'microduck-lang';

export function getLang() {
  try { return localStorage.getItem(KEY) === 'en' ? 'en' : 'zh'; } catch { return 'zh'; }
}

export function setLang(lang) {
  try { localStorage.setItem(KEY, lang === 'en' ? 'en' : 'zh'); } catch { /* private mode */ }
}

export function pick(lang, zh, en) { return lang === 'en' && en ? en : zh; }

const STRINGS = {
  zh: {
    title: '动作实验室',
    subtitle: '选择练习配方，或了解官方与社区已经发布的动作策略。',
    badge: (r, m) => `${r} 个配方 · ${m} 个模型`,
    tabRecipes: '训练配方', tabModels: '预训练模型',
    language: 'EN', languageLabel: '切换到 English',
    preview: '预览与说明', start: '开始训练',
    ariaPreview: title => `预览与说明：${title}`,
    ariaStart: title => `开始训练：${title}`,
    coverBalance: '可设置单脚目标', coverModel: '三维模型说明', coverText: '动作文字说明',
    cardFallback: '使用当前训练服务提供的配方，创建一次仿真实验。',
    pipelineNote: '短试跑验证训练链路，不代表已学会动作。',
    unverifiedNote: '训练前请先确认环境，动作效果需要实际评估。',
    experimental: '实验性 · 尚未实机验证',
    introEyebrow: '从想法到一次练习',
    introTitle: '配方已经写好，从选择开始。',
    introBody: '作者把动作目标和训练规则写进配方；你选择配方、修改参数，再通过短试跑、训练与评估观察结果。',
    step1: '看预览，选配方', step2: '改参数，做短试跑', step3: '正式训练，看评估',
    filterAria: '按动作类别筛选', searchLabel: '搜索配方', searchPlaceholder: '搜索名称、用途或标签',
    showing: (shown, total) => `显示 ${shown} / ${total} 个配方`,
    allPreviews: '所有预览均非训练结果',
    noMatch: '没有找到匹配的配方', noRecipes: '当前服务还没有提供动作配方',
    clearFilters: '清除筛选', retryHint: '试试其他关键词，或切换到全部类别。',
    emptyHint: '连接提供训练配方的服务后，这里会显示可以使用的内容。',
    footnote: '当前展示项目内置配方。社区配方分享暂未开放。',
    previewIntro: '先了解动作目标，再设置你的训练。',
    closePreview: '关闭配方预览',
    modelPreview: '模型预览 · 非训练结果。可拖动旋转查看机器人外观。',
    textPreview: '动作文字预览', taskNote: '任务说明 · 非训练结果',
    actionDescription: '动作说明', environment: '适用环境', validation: '验证记录',
    useRecipe: '使用此配方', nextStepTitle: '把这个目标交给小鸭子', nextStepBody: '下一步设置参数，再开始短试跑。',
    fallbackDescription: '按配方目标进行仿真练习。',
    fallbackHardware: '请在「计算环境」确认当前配方的训练环境已就绪。',
    fallbackValidation: '当前服务尚未提供这项配方的验证记录。',
    previewNote: '预览用于理解动作。短试跑只验证训练链路，实际效果请查看训练后保存的检查点评估回放。',
  },
  en: {
    title: 'Action Lab',
    subtitle: 'Pick a training recipe, or browse the action policies published by the project and the community.',
    badge: (r, m) => `${r} recipes · ${m} models`,
    tabRecipes: 'Training recipes', tabModels: 'Pretrained models',
    language: '中文', languageLabel: 'Switch to Chinese',
    preview: 'Preview & details', start: 'Start training',
    ariaPreview: title => `Preview and details: ${title}`,
    ariaStart: title => `Start training: ${title}`,
    coverBalance: 'Configurable single-leg target', coverModel: '3D model notes', coverText: 'Text description',
    cardFallback: 'Create a simulation run from a recipe provided by this training service.',
    pipelineNote: 'The smoke test verifies the pipeline, not that the motion is learned.',
    unverifiedNote: 'Check the environment first; the motion still needs a real evaluation.',
    experimental: 'Experimental · not validated on hardware',
    introEyebrow: 'From an idea to one practice run',
    introTitle: 'The recipes are written. Start by choosing one.',
    introBody: 'Authors encode the motion goal and training rules in a recipe. Pick one, tune the parameters, then watch the smoke test, training and evaluation.',
    step1: 'Preview and choose', step2: 'Tune and smoke-test', step3: 'Train and evaluate',
    filterAria: 'Filter by motion category', searchLabel: 'Search recipes', searchPlaceholder: 'Search name, purpose or tag',
    showing: (shown, total) => `Showing ${shown} / ${total} recipes`,
    allPreviews: 'No preview is a training result',
    noMatch: 'No matching recipe', noRecipes: 'This service has not published any recipe yet',
    clearFilters: 'Clear filters', retryHint: 'Try another keyword, or switch to All.',
    emptyHint: 'Recipes will appear here once the training service provides them.',
    footnote: 'Only built-in recipes are listed. Community recipe sharing is not available yet.',
    previewIntro: 'Understand the motion goal before configuring your run.',
    closePreview: 'Close recipe preview',
    modelPreview: 'Model preview · not a training result. Drag to rotate.',
    textPreview: 'Text description', taskNote: 'Task description · not a training result',
    actionDescription: 'What the motion does', environment: 'Environment', validation: 'Validation record',
    useRecipe: 'Use this recipe', nextStepTitle: 'Hand this goal to the duck', nextStepBody: 'Next: set the parameters, then run the smoke test.',
    fallbackDescription: 'Practise the recipe goal in simulation.',
    fallbackHardware: 'Confirm the training environment in “Compute environment”.',
    fallbackValidation: 'This service has no validation record for the recipe yet.',
    previewNote: 'Previews explain the motion. The smoke test only checks the pipeline; evaluate a saved checkpoint for real behaviour.',
  },
};

export function t(lang, key, ...args) {
  const table = STRINGS[lang] || STRINGS.zh;
  const value = table[key] ?? STRINGS.zh[key];
  if (typeof value === 'function') return args.length ? value(...args) : value;
  return value ?? key;
}

export const CATEGORY_EN = { '全部': 'All', '行走': 'Locomotion', '平衡': 'Balance', '自建': 'Custom', '恢复': 'Recovery' };

export function categoryName(lang, name) {
  return lang === 'en' ? (CATEGORY_EN[name] || name) : name;
}