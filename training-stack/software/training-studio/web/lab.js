import {html,useState,useEffect} from '/shared/vendor/preact-htm.module.js';
import {Icon,Badge,Empty} from './ui.js';
import {request} from './client.js';
import {pick} from './i18n.js';

const DEVICES = ['cpu', 'cuda'];
const deviceLabel = (lang, device) => (device === 'cuda'
  ? pick(lang, 'GPU（CUDA）', 'GPU (CUDA)')
  : pick(lang, 'CPU', 'CPU'));

// The exported duck-viewer build lives on this same origin (/lab/), and the
// studio tunnels its HTTP API + WebSocket at /labapi/* — no tunnel URL, no
// second port, no CORS. `lib/lab.ts` in the viewer picks the same-origin route
// up on its own when it sees it is running under /lab/.
const LOOP = '/lab/';
const LAB_API = '/labapi/';

export function DuckLab({state,lang='zh',onToast}) {
  const E = (zh, en) => pick(lang, zh, en);
  const [nonce, setNonce] = useState(0);
  const [device, setDevice] = useState((state.lab_training || {}).device || 'cuda');
  const [busy, setBusy] = useState(false);
  const [backend, setBackend] = useState('unknown');

  // One cheap round-trip tells us whether duck-lab (8788) answers through the
  // proxy, so the page can say "start it first" instead of showing a dead frame.
  useEffect(()=>{
    let alive = true;
    setBackend('checking');
    fetch(LAB_API + 'robots', {cache:'no-store'})
      .then(response => { if (alive) setBackend(response.ok ? 'up' : 'down'); })
      .catch(() => { if (alive) setBackend('down'); });
    return () => { alive = false; };
  }, [nonce]);

  const save = async next => {
    if (next === device) return;
    const previous = device;
    setDevice(next);
    setBusy(true);
    try {
      await request('/api/lab/device', {method: 'POST', body: {device: next}});
      onToast && onToast({text: E(`训练设备已切换到 ${deviceLabel(lang, next)}`, `Training device set to ${deviceLabel(lang, next)}`)});
    } catch (error) {
      setDevice(previous);
      onToast && onToast({text: error.message, error: true});
    } finally {
      setBusy(false);
    }
  };

  return html`<div class="page-enter lab-page">
    <div class="page-heading"><div><h1>${E('鸭子实验室', 'Duck lab')}<span class="title-dot">.</span></h1><p>${E('三维实验界面就在这一页里：摆动作、看策略、短试跑与训练，训练设备可以在 CPU 和 GPU 之间切换。它和训练台是同一个服务、同一个端口。', 'The 3D playground lives inside this page: pose, watch policies, smoke-test and train — on CPU or GPU. Same service, same port as the studio.')}</p></div>
      <div class="heading-actions">${backend === 'up' ? html`<${Badge} tone="green">${E('已连接', 'Connected')}<//>` : backend === 'down' ? html`<${Badge} tone="red">${E('未连接', 'Offline')}<//>` : null}<${Badge} tone="blue">${deviceLabel(lang, device)}<//></div></div>

    <div class="panel lab-toolbar">
      <div class="lab-toolbar-main">
        <span class="muted small-copy">${E('训练设备', 'Training device')}</span>
        <div class="segmented" role="group" aria-label=${E('训练设备', 'Training device')}>
          ${DEVICES.map(item => html`<button type="button" class=${device === item ? 'active' : ''} disabled=${busy} onClick=${() => save(item)}>${deviceLabel(lang, item)}</button>`)}
        </div>
        <small class="muted">${E('GPU 需要 CUDA 可用；CPU 适合小网络和快速验证。', 'GPU needs CUDA; CPU suits small networks and quick checks.')}</small>
      </div>
      <div class="lab-toolbar-actions">
        <button class="btn small" type="button" onClick=${() => setNonce(value => value + 1)}><${Icon} name="refresh" size=${14}/>${E('刷新', 'Reload')}</button>
        <a class="btn small" href=${LOOP} target="_blank" rel="noopener noreferrer">${E('新窗口打开', 'Open in new window')}<${Icon} name="link" size=${14}/></a>
      </div>
    </div>

    ${backend === 'down' ? html`<section class="panel"><${Empty} icon="link" title=${E('鸭子实验室后端没有运行', 'The duck-lab backend is not running')}>${E('这一页已经和 duck-lab 同端口（本服务的 /labapi 转发到 127.0.0.1:8788）。先在终端运行 start-lab.ps1 启动它，回来点“刷新”即可。', 'This page shares one port with duck-lab (the studio forwards /labapi to 127.0.0.1:8788). Start it with start-lab.ps1, then press Reload.')}<//></section>` : null}

    <section class="panel lab-frame-panel">
      <iframe key=${nonce} class="lab-frame" src=${LOOP} title=${E('duck-lab 三维实验界面', 'duck-lab 3D playground')} allow="fullscreen"></iframe>
    </section>
    <p class="field-help">${E('这一页和“新窗口打开”共用同一个 duck-lab 进程，同一时间只有一个三维会话；不再需要隧道地址，刷新服务也不会换链接。', 'This page and the new window share one duck-lab process — one 3D session at a time. No tunnel URL any more: the link survives a restart.')}</p>
  </div>`;
}
