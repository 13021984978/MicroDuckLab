import {html,useState,useEffect,useRef} from '/shared/vendor/preact-htm.module.js';
import {Icon,Badge} from './ui.js';
import {request} from './client.js';
import {sortedFrames,frameAt,sampleTrack,setJoint,clearJoint,clearAllJoints,upsertFrame,removeFrame} from './trackstate.js';
import {slotsFull} from './state.js';

const JOINTS=[
  ['left_hip_yaw','左髋偏航','左腿'],['left_hip_roll','左髋横滚','左腿'],['left_hip_pitch','左髋俯仰','左腿'],['left_knee','左膝','左腿'],['left_ankle','左踝','左腿'],
  ['neck_pitch','颈部俯仰','颈/头'],['head_pitch','头部俯仰','颈/头'],['head_yaw','头部偏航','颈/头'],['head_roll','头部横滚','颈/头'],
  ['right_hip_yaw','右髋偏航','右腿'],['right_hip_roll','右髋横滚','右腿'],['right_hip_pitch','右髋俯仰','右腿'],['right_knee','右膝','右腿'],['right_ankle','右踝','右腿'],
];
const NAMES=JOINTS.map(j=>j[0]),GROUPS=['左腿','颈/头','右腿'];
const DURATIONS=[1,1.5,2,2.5,3,3.5,4,4.5,5];
const THIGH=0.046,SHANK=0.064,FOOT_H=0.02;
const blank=()=>({schema:'microduck-action-track/v1',name:'新动作',period_s:3,loop:false,
  keyframes:[{t:0,joints:{}},{t:1,joints:{}}]});
const clamp=(v,lo,hi)=>Math.max(lo,Math.min(hi,v));
const toArray=pose=>NAMES.map(name=>pose[name]||0);

function solveLeg(footX, hipHeight){
  const l1=THIGH,l2=SHANK;
  const d=clamp(Math.hypot(footX,hipHeight-FOOT_H),Math.abs(l1-l2)+1e-3,l1+l2-1e-3);
  const knee=Math.PI-Math.acos(clamp((l1*l1+l2*l2-d*d)/(2*l1*l2),-1,1));
  const hip=Math.atan2(footX,Math.max(0.01,hipHeight-FOOT_H))+Math.acos(clamp((l1*l1+d*d-l2*l2)/(2*l1*d),-1,1));
  return {hip:-hip,knee,ankle:hip-knee};
}

const fmt=(v,d=3)=>(v>=0?'+':'')+Number(v).toFixed(d);

export function TrackEditor({state,onNew,onToast}){
  const tracks=state?.tracks||[];
  const [draft,setDraft]=useState(blank);
  const [savedId,setSavedId]=useState(null);
  const [selT,setSelT]=useState(0);
  const [scrub,setScrub]=useState(0);
  const [playing,setPlaying]=useState(false);
  const [busy,setBusy]=useState('');
  const [sim,setSim]=useState(null);
  const [physics,setPhysics]=useState(false);
  const [scene,setScene]=useState({gravity:100,friction:1,pose:'standing'});
  const [ik,setIk]=useState({hipHeight:0.115,footX:0,side:'both'});
  const canvas=useRef(null),duck=useRef(null),raf=useRef(0),physRef=useRef(false);
  const frames=sortedFrames(draft);
  const current=frameAt(draft,selT)||frames[0];
  const pose=current?.joints||{};

  const applySim=next=>{
    if(!next)return;
    setSim(next);
    duck.current?.setJoints(NAMES.map(name=>next.joints?.[name]||0));
    duck.current?.setGravity(next.gravity_body);
  };
  const simCall=async(path,body)=>{
    try{const result=await request(`/api/sim/${path}`,{method:'POST',body:body||{}});applySim(result.state);return result;}
    catch(e){onToast&&onToast({text:'仿真服务：'+e.message,error:true});return null;}
  };

  useEffect(()=>{
    let live=true;
    import('/shared/duck3d.js').then(async({Duck3D})=>{
      if(!live||!canvas.current)return;
      const instance=new Duck3D(canvas.current,{view:'front34',centerX:.5,centerY:.52,fill:.9,pageScroll:true});
      duck.current=instance;
      try{
        await instance.load('/shared/model/');
        instance.setJoints(toArray({}));
        const initial=await request('/api/sim/state').catch(()=>null);
        if(live&&initial?.state)applySim(initial.state);
      }catch(e){onToast&&onToast({text:'三维模型加载失败：'+e.message,error:true});}
    });
    return ()=>{live=false;duck.current=null;};
  },[]);

  useEffect(()=>{
    let live=true;
    request('/api/sim/state').then(r=>{if(live&&r.state)applySim(r.state);}).catch(()=>{});
    return ()=>{live=false;};
  },[]);
  useEffect(()=>{physRef.current=physics;},[physics]);
  useEffect(()=>{
    if(!physics)return;
    const id=setInterval(async()=>{
      if(!physRef.current)return;
      try{const r=await request('/api/sim/step',{method:'POST',body:{steps:4}});applySim(r.state);}catch{}
    },90);
    return ()=>clearInterval(id);
  },[physics]);

  useEffect(()=>{
    if(!playing)return;
    const start=performance.now(),period=Math.max(0.5,draft.period_s)*1000;
    const tick=now=>{
      const t=((now-start)%period)/period;
      setScrub(t);
      duck.current?.setJoints(toArray(sampleTrack(draft,t)));
      raf.current=requestAnimationFrame(tick);
    };
    raf.current=requestAnimationFrame(tick);
    return ()=>cancelAnimationFrame(raf.current);
  },[playing,draft]);

  const update=patch=>setDraft(d=>({...d,...patch}));
  const sendTargets=values=>simCall('targets',{joints:values,steps:24});
  const writeJoints=(values,{toSim=true}={})=>{
    let next=draft;
    for(const [name,value] of Object.entries(values)) next=setJoint(next,current.t,name,value);
    setDraft(next);setPlaying(false);
    if(toSim)sendTargets(values);
  };
  const applyIk=(next=ik)=>{
    const solved=solveLeg(next.footX,next.hipHeight),values={};
    (next.side==='right'?['right']:next.side==='left'?['left']:['left','right']).forEach(side=>{
      values[side+'_hip_pitch']=solved.hip;values[side+'_knee']=solved.knee;values[side+'_ankle']=solved.ankle;
    });
    writeJoints(values);
  };
  const setIkField=(key,value)=>{const next={...ik,[key]:value};setIk(next);applyIk(next);};
  const setSceneField=(key,value)=>{
    const next={...scene,[key]:value};setScene(next);
    if(key==='pose')simCall('reset',{pose:value});
    else simCall('scene',{gravity_z:-9.81*(next.gravity/100),friction:next.friction});
  };

  const addFrame=()=>{
    const source=sim?.joints?Object.fromEntries(NAMES.map(n=>[n,+(sim.joints[n]||0).toFixed(4)])):sampleTrack(draft,scrub);
    const {track,t,added}=upsertFrame(draft,scrub,source);
    setDraft(track);setSelT(t);setPlaying(false);
    if(!added)onToast&&onToast({text:'这个位置已经有关键帧'});
  };
  const deleteFrame=()=>{
    const {track,removed,reason}=removeFrame(draft,selT);
    if(!removed){onToast&&onToast({text:reason,error:true});return;}
    setDraft(track);
    const left=sortedFrames(track).filter(f=>f.t<selT);
    setSelT((left.length?left[left.length-1]:sortedFrames(track)[0]).t);
  };
  const save=async({then}={})=>{
    setBusy('save');
    try{
      const body={...draft,...(savedId?{id:savedId}:{})};
      const {track}=await request('/api/tracks',{method:'POST',body});
      setSavedId(track.id);
      onToast&&onToast({text:`已保存「${track.name}」`});
      if(then)then(track);
    }catch(e){onToast&&onToast({text:e.message,error:true});}
    finally{setBusy('');}
  };
  const train=()=>save({then:track=>onNew({recipe_id:'hd1910-track',track_id:track.id,name:track.name,kind:'smoke'})});
  const trainFormal=()=>save({then:track=>onNew({recipe_id:'hd1910-track',track_id:track.id,name:track.name,kind:'train'})});
  const load=async id=>{
    try{const {track}=await request(`/api/tracks/${id}`);setDraft(track);setSavedId(id);setSelT(sortedFrames(track)[0].t);setScrub(0);
      duck.current?.setJoints(toArray(sortedFrames(track)[0].joints));
      onToast&&onToast({text:`已载入「${track.name}」`});}
    catch(e){onToast&&onToast({text:e.message,error:true});}
  };
  const removeTrack=async track=>{
    if(!window.confirm(`删除动作「${track.name}」？已保存的实验各自留有副本，不受影响。`))return;
    try{
      await request(`/api/tracks/${track.id}`,{method:'DELETE'});
      if(savedId===track.id){setSavedId(null);setDraft(blank());setSelT(0);setScrub(0);}
      onToast&&onToast({text:`已删除「${track.name}」`});
    }catch(e){onToast&&onToast({text:e.message,error:true});}
  };

  const currentTrack=tracks.find(t=>t.id===savedId),smokePassed=!!currentTrack?.smoke_passed;
  const tilt=sim?.tilt_deg??0,height=sim?.trunk?.position?.[2]??0,com=sim?.com?.[0]??0;

  return html`<div class="page-enter lab-shell">
    <div class="page-heading"><div><h1>动作编辑器 · 物理仿真</h1><p>在真实的 MuJoCo 物理里摆姿态：调 IK 目标，伺服带动机身，重力与接触实时反馈；再把姿态录成关键帧。</p></div><div class="heading-actions"><${Badge} tone=${sim?'green':'amber'}>${sim?'物理会话在线':'仿真服务未连接'}<//><${Badge} tone="blue">${draft.period_s.toFixed(1)} s · ${frames.length} 帧<//></div></div>
    <div class="editor-grid">
      <section class="panel editor-side">
        <div class="panel-head"><h2>仿真环境</h2></div>
        <label class="advanced-field"><span>初始姿态</span><select value=${scene.pose} onChange=${e=>setSceneField('pose',e.target.value)}><option value="standing">站立</option><option value="seated">坐姿</option><option value="prone">趴倒</option><option value="supine">仰倒</option></select><small>切换会重置物理状态。</small></label>
        <label class="advanced-field"><span>重力 <b>${scene.gravity}%</b></span><input type="range" min="0" max="100" step="5" value=${scene.gravity} onInput=${e=>setSceneField('gravity',+e.target.value)}/><small>0% 相当于悬吊架，便于先摆姿势。</small></label>
        <label class="advanced-field"><span>地面摩擦 <b>${scene.friction.toFixed(1)}×</b></span><input type="range" min="0.2" max="3" step="0.1" value=${scene.friction} onInput=${e=>setSceneField('friction',+e.target.value)}/></label>
        <button class=${'btn full '+(physics?'primary':'')} type="button" onClick=${()=>setPhysics(v=>!v)}><${Icon} name=${physics?'pause':'play'} size=${15}/>${physics?'暂停物理步进':'开始物理步进'}</button>
        <div class="panel-head" style="margin-top:14px"><h2>IK 联动</h2></div>
        <label class="advanced-field"><span>作用腿</span><select value=${ik.side} onChange=${e=>setIkField('side',e.target.value)}><option value="both">双腿对称</option><option value="left">仅左腿</option><option value="right">仅右腿</option></select></label>
        <label class="advanced-field"><span>髋部高度 <b>${(ik.hipHeight*100).toFixed(1)} cm</b></span><input type="range" min="0.07" max="0.13" step="0.001" value=${ik.hipHeight} onInput=${e=>setIkField('hipHeight',+e.target.value)}/></label>
        <label class="advanced-field"><span>足部前伸 <b>${(ik.footX*100).toFixed(1)} cm</b></span><input type="range" min="-0.05" max="0.05" step="0.001" value=${ik.footX} onInput=${e=>setIkField('footX',+e.target.value)}/></label>
        <button class="btn full" type="button" onClick=${()=>simCall('reset',{pose:'standing'})}>恢复标准站姿</button>
        <div class="panel-head" style="margin-top:14px"><h2>物理读数</h2></div>
        <dl class="hud"><div><dt>躯干高度</dt><dd>${(height*100).toFixed(1)} cm</dd></div><div><dt>倾角</dt><dd class=${tilt>35?'warn':''}>${tilt.toFixed(1)}°</dd></div><div><dt>质心 X</dt><dd>${(com*100).toFixed(1)} cm</dd></div><div><dt>接触点数</dt><dd>${sim?.contacts??0}</dd></div><div><dt>物理时间</dt><dd>${(sim?.time??0).toFixed(2)} s</dd></div><div><dt>左膝</dt><dd>${fmt(sim?.joints?.left_knee??pose.left_knee??0,2)}</dd></div></dl>
        <p class="field-help">读数来自 MuJoCo：高度与质心是机身坐标，倾角是躯干 z 轴与重力方向的夹角。倒下时数值会直接变化，这是物理结果而不是动画。</p>
      </section>

      <section class="panel editor-stage"><div class="panel-head"><div><h2>${draft.name}</h2><span class="muted small-copy">t = ${(current?.t??0).toFixed(2)} · ${physics?'物理运行中':'编辑模式'}</span></div><div class="segmented"><button class=${!playing?'active':''} onClick=${()=>setPlaying(false)}>编辑</button><button class=${playing?'active':''} onClick=${()=>setPlaying(v=>!v)}>回放</button></div></div>
        <div class="editor-canvas"><canvas ref=${canvas}/><span class="stage-label"><span class="status-dot"/>MuJoCo 物理 · 姿态实时</span><span class="editor-hud">高度 ${(height*100).toFixed(1)} cm · 倾角 ${tilt.toFixed(0)}°</span></div>
        <div class="editor-timeline"><div class="frames">${frames.map(frame=>html`<button type="button" class=${frame.t===current?.t?'chosen':''} onClick=${()=>{setSelT(frame.t);setScrub(frame.t);setPlaying(false);duck.current?.setJoints(toArray(frame.joints));sendTargets(frame.joints);}}>${frame.t===0||frame.t===1?(frame.t===0?'0':'1'):frame.t.toFixed(2)}</button>`)}</div>
          <label class="scrub">拖动查看插值<input type="range" min="0" max="1000" value=${Math.round(scrub*1000)} onInput=${e=>{const t=+e.target.value/1000;setScrub(t);setPlaying(false);duck.current?.setJoints(toArray(sampleTrack(draft,t)));}}/></label>
          <div class="timeline-actions"><button class="btn small" type="button" onClick=${addFrame}><${Icon} name="plus" size=${14}/>记录当前物理姿态</button><button class="btn small" type="button" onClick=${deleteFrame}><${Icon} name="close" size=${14}/>删除选中帧</button><button class="btn small" type="button" onClick=${()=>setDraft(d=>clearAllJoints(d,current.t))}>关节归零</button></div>
        </div>
      </section>

      <section class="panel editor-side">
        <div class="panel-head"><h2>关节与保存</h2></div>
        <label class="field-label">动作名称<input value=${draft.name} maxlength="60" onInput=${e=>update({name:e.target.value})}/></label>
        <label class="field-label">时长<select value=${draft.period_s} onChange=${e=>update({period_s:+e.target.value})}>${DURATIONS.map(v=>html`<option value=${v}>${v} 秒</option>`)}</select></label>
        <div class="joint-list">${GROUPS.map(group=>html`<div class="joint-group"><h4>${group}</h4>${JOINTS.filter(j=>j[2]===group).map(([name,cn])=>{const value=pose[name]??0;return html`<label class="joint-row"><span>${cn}</span><input type="range" min="-2.2" max="2.2" step="0.02" value=${value} onInput=${e=>writeJoints({[name]:+e.target.value})}/><b>${Number(value).toFixed(2)}</b><button type="button" class="icon-button" aria-label=${`重置 ${cn}`} disabled=${!value} onClick=${()=>{setDraft(d=>clearJoint(d,current.t,name));sendTargets({[name]:0});}}><${Icon} name="refresh" size=${12}/></button></label>`;})}</div>`)}</div>
        <div class="editor-save"><button class="btn" type="button" onClick=${async()=>{
          try{const r=await request(`/api/tracks/${savedId}/lab-clip`,{method:'POST',body:{}});
            onToast&&onToast({text:`已发送「${r.clip.name}」到 duck-lab（${r.clip.keys} 帧）`});}
          catch(e){onToast&&onToast({text:e.message,error:true});}
        }} disabled=${!savedId}>发送到 duck-lab</button><button class="btn" type="button" disabled=${busy==='save'} onClick=${()=>save()}>${busy==='save'?'保存中…':'保存动作'}</button><button class="btn primary" type="button" disabled=${busy==='save'||slotsFull(state)} onClick=${train}><${Icon} name="play" size=${14}/>短试跑</button><button class="btn" type="button" disabled=${!smokePassed||busy==='save'||slotsFull(state)} onClick=${trainFormal}>正式训练</button></div>
        <p class="field-help">${smokePassed?'短试跑已通过，可以开始正式训练。':'保存后先做 64 环境 × 5 轮短试跑；通过后解锁正式训练。'}</p>
        <div class="track-list">${tracks.length?tracks.map(t=>html`<div class="track-row"><button type="button" class=${t.id===savedId?'chosen':''} onClick=${()=>load(t.id)}><b>${t.name}</b><small>${t.period_s.toFixed(1)} s · ${t.keyframes} 帧${t.smoke_passed?' · 短试跑已通过':''}</small></button><button type="button" class="icon-button" aria-label=${`删除 ${t.name}`} onClick=${()=>removeTrack(t)}><${Icon} name="close" size=${14}/></button></div>`):html`<p class="field-help">还没有保存的动作。</p>`}</div>
      </section>
    </div>
  </div>`;
}