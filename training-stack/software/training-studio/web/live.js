import {html,useState} from '/shared/vendor/preact-htm.module.js';
import {Icon,Badge} from './ui.js';
import {request} from './client.js';

function viewerUrl(port) {
  const host = location.host;
  if (host.includes('-proxy-8093')) return `https://${host.replace('-proxy-8093', `-proxy-${port}`)}/`;
  return `${location.protocol}//${location.hostname}:${port}/`;
}

export function LivePanel({run, checkpoint, live}){
  const [error,setError]=useState(''),[busy,setBusy]=useState('');
  const mine=live?.run_id===run.id, status=mine?live.status:'stopped', port=live?.port||8080;
  const url=live?.viewer_url||viewerUrl(port);
  const start=async()=>{
    if(!checkpoint?.id){setError('先选择一个检查点。');return;}
    setError('');setBusy('start');
    try{await request(`/api/runs/${run.id}/live`,{method:'POST',body:{checkpoint_id:checkpoint.id}});}
    catch(e){setError(e.message);}
    finally{setBusy('');}
  };
  const stop=async()=>{
    setBusy('stop');
    try{await request(`/api/runs/${run.id}/live/stop`,{method:'POST',body:{}});}
    catch(e){setError(e.message);}
    finally{setBusy('');}
  };
  return html`<section class="panel live-panel">
    <div class="panel-head"><div><h2>MuJoCo 实时仿真</h2><span class="muted small-copy">用所选检查点在物理仿真里持续运行，可在浏览器里拖动视角；同一时间只能开一个</span></div>
      <${Badge} tone=${status==='running'?'green':status==='starting'?'amber':status==='failed'?'red':'neutral'}>${status==='running'?'运行中':status==='starting'?'启动中':status==='failed'?'已退出':'未启动'}<//></div>
    <div style="display:flex;gap:8px;flex-wrap:wrap;align-items:center;margin:10px 0">
      <button class="btn primary small" disabled=${busy==='start'||run.mode!=='real'} onClick=${start}>${busy==='start'?'正在启动…':html`<${Icon} name="play" size=${14}/>启动实时仿真`}</button>
      <button class="btn small" disabled=${busy==='stop'||status==='stopped'} onClick=${stop}>停止</button>
      <a class="text-button" href=${url} target="_blank" rel="noopener noreferrer">新窗口打开${html`<${Icon} name="link" size=${13}/>`}</a>
      <span class="muted small-copy">${checkpoint?`检查点：第 ${checkpoint.iteration} 轮`:'未选择检查点'} · 端口 ${port}</span>
    </div>
    ${run.mode!=='real'&&html`<div class="notice compact"><${Icon} name="info" size=${16}/><span>演示模式只有记录，没有可运行的权重。</span></div>`}
    ${status==='starting'&&html`<div class="notice compact"><${Icon} name="clock" size=${16}/><span>正在加载模型并启动查看器，通常需要 30–60 秒。</span></div>`}
    ${status==='failed'&&html`<div class="notice red"><${Icon} name="alert" size=${16}/><span>查看器已退出，常见原因是端口 ${port} 被占用。查看实验目录的 live.log。</span></div>`}
    ${error&&html`<div class="notice red"><${Icon} name="alert" size=${16}/><span>${error}</span></div>`}
    ${status==='running'&&mine&&html`<iframe src=${url} title="MuJoCo 实时仿真" style="width:100%;height:540px;border:1px solid #E5E5EA;border-radius:10px;background:#fff"></iframe>`}
  </section>`;
}