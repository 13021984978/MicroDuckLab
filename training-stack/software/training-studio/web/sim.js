import {html,useState} from '/shared/vendor/preact-htm.module.js';
import {Icon,Badge,Empty} from './ui.js';
import {request,download} from './client.js';
import {recipeTitle} from './state.js';

const POSES = [
  ['default', '默认（任务设定）', 'Task default'],
  ['standing', '站立', 'Standing'],
  ['prone', '趴倒（腹朝下）', 'Prone'],
  ['supine', '仰倒（背朝下）', 'Supine'],
  ['seated', '坐姿', 'Seated'],
];

export function SimLab({state}) {
  const runs = (state.runs || []).filter(run => run.mode === 'real' && (run.checkpoints || []).length);
  const [runId, setRunId] = useState(runs[0]?.id || '');
  const [checkpointId, setCheckpointId] = useState('');
  const [pose, setPose] = useState('default');
  const [busy, setBusy] = useState('');
  const [error, setError] = useState('');
  const run = runs.find(item => item.id === runId);
  const checkpoints = (run?.checkpoints || []).slice().reverse();
  const selected = checkpoints.find(item => item.id === checkpointId) || checkpoints[0];
  const live = state.live || {status: 'stopped', port: 8080};
  const mine = live.run_id === runId;
  const viewerUrl = live.viewer_url || `https://${(location.host || '').replace(/-proxy-8093/, '-proxy-' + (live.port || 8080))}/`;

  const call = async (path, body) => {
    setBusy(path.includes('stop') ? 'stop' : 'start');
    setError('');
    try { await request(path, {method: 'POST', body: body || {}}); }
    catch (exception) { setError(exception.message); }
    finally { setBusy(''); }
  };
  const start = () => selected ? call(`/api/runs/${runId}/live`, {checkpoint_id: selected.id}) : setError('先选择一个检查点。');
  const stop = () => call(`/api/runs/${runId}/live/stop`);

  if (!runs.length) {
    return html`<div class="page-enter"><div class="page-heading"><div><h1>仿真实验室<span class="title-dot">.</span></h1><p>在 MuJoCo 里观察训练好的策略。</p></div></div><section class="panel"><${Empty} icon="box" title="还没有可用的检查点">先完成一次正式训练并保存检查点。<//></section></div>`;
  }

  return html`<div class="page-enter sim-lab"><div class="page-heading"><div><h1>仿真实验室<span class="title-dot">.</span></h1><p>选择检查点与初始姿态，在 MuJoCo 里观察实际动作。</p></div><${Badge} tone=${live.status === 'running' ? 'green' : 'neutral'}>${live.status === 'running' ? '查看器运行中' : live.status === 'starting' ? '启动中' : '未启动'}<//></div>
    <div class="sim-grid">
      <section class="panel sim-controls"><div class="panel-head"><h2>仿真设置</h2></div>
        <label class="advanced-field"><span>实验</span><select value=${runId} onChange=${e => { setRunId(e.target.value); setCheckpointId(''); }}>${runs.map(item => html`<option value=${item.id}>${item.name} · ${recipeTitle(item, state.recipes)}</option>`)}</select></label>
        <label class="advanced-field"><span>检查点</span><select value=${selected?.id || ''} onChange=${e => setCheckpointId(e.target.value)}>${checkpoints.map(item => html`<option value=${item.id}>第 ${item.iteration} 轮 · ${item.name}</option>`)}</select></label>
        <label class="advanced-field"><span>鸭子初始姿态</span><select value=${pose} onChange=${e => setPose(e.target.value)}>${POSES.map(([value, zh]) => html`<option value=${value}>${zh}</option>`)}</select><small>初始姿态会写入 DLC 训练包；本地实时查看器目前按任务自带的 reset 姿态运行。</small></label>
        <a class="btn" href="/lab/" target="_blank" rel="noopener noreferrer">打开开源仿真界面（duck-viewer）<${Icon} name="link" size=${14}/></a>
        <div class="sim-actions"><button class="btn primary" disabled=${!!busy || live.status === 'running'} onClick=${start}>${busy === 'start' ? '正在启动…' : html`<${Icon} name="play" size=${15}/>启动仿真`}</button><button class="btn" disabled=${!!busy || live.status === 'stopped'} onClick=${stop}>停止</button><a class="btn" href=${viewerUrl} target="_blank" rel="noopener noreferrer">新窗口打开<${Icon} name="link" size=${14}/></a></div>
        ${error && html`<div class="notice red" role="alert"><${Icon} name="alert" size=${16}/><span>${error}</span></div>`}
        ${live.status === 'starting' && html`<div class="notice compact"><${Icon} name="clock" size=${16}/><span>正在加载模型并启动查看器，通常需要 30–60 秒。</span></div>`}
        ${live.status === 'failed' && html`<div class="notice red"><${Icon} name="alert" size=${16}/><span>查看器已退出，日志见实验目录的 live.log。</span></div>`}
        <p class="field-help">说明：这一页与训练台的“实时仿真”共用同一个查看器进程（端口 ${live.port || 8080}），同一时间只能开一个。</p>
      </section>
      <section class="panel sim-stage"><div class="panel-head"><div><h2>${selected ? `第 ${selected.iteration} 轮` : '未选择检查点'}</h2><span class="muted small-copy">${selected ? `${selected.name} · ${run?.name || ''}` : ''}</span></div><${Badge}>${pose === 'default' ? '任务默认姿态' : POSES.find(item => item[0] === pose)?.[1] || pose}<//></div>
        ${live.status === 'running' && mine ? html`<iframe src=${viewerUrl} title="MuJoCo 仿真" class="sim-frame"/>` : html`<div class="sim-placeholder"><${Icon} name="chip" size=${34}/><b>仿真查看器未运行</b><p>选择检查点后点“启动仿真”，页面会在这里嵌入 MuJoCo 视图，可拖动视角。</p></div>`}
      </section>
    </div>
  </div>`;
}