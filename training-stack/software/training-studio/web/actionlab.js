import {html,useState,useEffect} from '/shared/vendor/preact-htm.module.js';
import {Icon,Badge,Empty,DuckStage} from './ui.js';
import {PretrainedCatalog} from './pretrained.js';
import {recipeCatalog,recipeCategories,filterRecipes,recipeTitle,skillSummary,hasMatchingSmoke,defaultsFor} from './state.js';
import {getLang,pick,t,categoryName} from './i18n.js';

const desc=(recipe,lang)=>lang==='en'?(recipe.description_en||recipe.description):recipe.description;

export function ActionLab({state,onNew,lang=getLang()}) {
  const L=key=>t(lang,key),E=(zh,en)=>pick(lang,zh,en);
  const [tab,setTab]=useState('recipes'),[query,setQuery]=useState(''),[category,setCategory]=useState(null),[selectedId,setSelectedId]=useState(null);
  const recipes=state.recipes||[],models=state.pretrained_models||[];
  const categories=recipeCategories(recipes,lang).slice(1);
  const active=category&&categories.includes(category)?category:null;
  const filtered=filterRecipes(recipes,{query,category:active||(lang==='en'?'All':'全部'),lang});
  useEffect(()=>{setCategory(null);setQuery('');},[lang]);
  const recipe=recipes.find(item=>item.id===selectedId)||filtered[0]||recipes[0];
  const catalog=recipe?recipeCatalog(recipe,lang):null;
  const smokePassed=recipe?hasMatchingSmoke(state.runs||[],recipe.id,state.mode,defaultsFor(recipe),null,null,null):false;
  const start=(kind)=>onNew({recipe_id:recipe.id,kind});

  if(!recipes.length) return html`<div class="page-enter"><section class="panel"><${Empty} icon="flask" title=${E('当前服务还没有提供动作配方','No recipe published yet')}>${E('连接提供训练配方的服务后，这里会显示内容。','Recipes appear once the service provides them.')}<//></section></div>`;

  return html`<div class="page-enter lab-shell">
    <div class="page-heading"><div><h1>${L('title')}</h1><p>${E('左边挑配方，中间看动作，右边直接进入训练步骤。','Pick a recipe, inspect the motion, then run the training steps.')}</p></div><div class="heading-actions"><${Badge}>${recipes.length}${E(' 个配方',' recipes')} · ${models.length}${E(' 个模型',' models')}<//></div></div>
    <div class="segmented catalog-tabs" role="group"><button type="button" class=${tab==='recipes'?'active':''} onClick=${()=>setTab('recipes')}>${E('训练配方','Recipes')} <span>${recipes.length}</span></button><button type="button" class=${tab==='models'?'active':''} onClick=${()=>setTab('models')}>${E('预训练模型','Pretrained')} <span>${models.length}</span></button></div>
    ${tab==='models'?html`<${PretrainedCatalog} models=${models}/>`:html`<div class="lab-grid">
      <aside class="panel lab-list"><div class="lab-list-head"><input type="search" placeholder=${E('搜索配方','Search recipes')} value=${query} onInput=${e=>setQuery(e.target.value)}/></div><div class="lab-chips">${categories.map(item=>html`<button type="button" class=${active===item?'active':''} onClick=${()=>setCategory(active===item?null:item)}>${categoryName(lang,item)}</button>`)}</div><div class="lab-items">${filtered.length?filtered.map(item=>{const meta=recipeCatalog(item,lang);return html`<button type="button" class=${'lab-item '+(recipe?.id===item.id?'chosen':'')} onClick=${()=>setSelectedId(item.id)}><span class="lab-item-top"><b>${recipeTitle(item,[],lang)}</b><i class=${'dot '+(meta.verification_state==='pipeline'?'ok':'')}/></span><small>${meta.category} · ${meta.source_label}</small><span class="lab-item-tags">${meta.tags.slice(0,3).map(tag=>html`<em>${tag}</em>`)}</span></button>`;}):html`<div class="lab-none">${E('没有匹配的配方','No match')}</div>`}</div></aside>
      <section class="panel lab-stage"><div class="lab-stage-head"><div><span class="eyebrow">${catalog.source_label} · ${catalog.category}</span><h2>${recipeTitle(recipe,[],lang)}</h2></div><${Badge} tone=${catalog.verification_state==='pipeline'?'blue':'neutral'}>${catalog.verification_label}<//></div>
        <div class="lab-stage-body">${catalog.preview_kind==='robot_model'?html`<${DuckStage} demo=${false} allowDemoMotion=${false}/>`:html`<div class="lab-stage-text"><${Icon} name="chart" size=${40}/><b>${E('动作说明','Motion description')}</b><p>${desc(recipe,lang)||E('按配方目标进行仿真练习。','Practise the recipe goal in simulation.')}</p></div>`}</div>
        <div class="lab-stage-meta"><p>${desc(recipe,lang)}</p>${recipe.skill_defaults&&html`<p class="catalog-goal">${skillSummary(recipe.skill_defaults)}</p>`}<div class="catalog-tags">${catalog.tags.map(tag=>html`<span>${tag}</span>`)}</div></div>
        <div class="lab-detail"><section><h3>${E('动作步骤','Steps')}</h3><ol class="recipe-instructions">${catalog.instructions.map(text=>html`<li>${text}</li>`)}</ol></section><section><h3>${E('适用环境','Environment')}</h3><p>${recipe.hardware||E('请在“计算环境”确认训练环境已就绪。','Check the compute environment first.')}</p></section><section><h3>${E('验证记录','Validation')}</h3><p>${recipe.validation||E('尚未提供验证记录。','No validation record yet.')}</p></section></div>
      </section>
      <aside class="panel lab-steps"><h3>${E('训练步骤','Training steps')}</h3><ol class="lab-step-list"><li class=${smokePassed?'done':''}><b>1</b><span><strong>${E('环境短试跑','Smoke test')}</strong><small>${E('64 环境 / 5 轮，只验证链路','64 envs / 5 iters, pipeline only')}</small></span></li><li><b>2</b><span><strong>${E('正式训练','Formal training')}</strong><small>${smokePassed?E('参数已匹配，可以开始','Smoke matched, ready'):E('先完成相同设置的短试跑','Run a matching smoke test first')}</small></span></li><li><b>3</b><span><strong>${E('评估与导出','Evaluate & export')}</strong><small>${E('检查点回放、ONNX、DLC 任务包','Replay, ONNX, DLC bundle')}</small></span></li></ol>
        <div class="lab-step-actions"><button class="btn full" type="button" onClick=${()=>start('smoke')}><${Icon} name="play" size=${15}/>${E('开始短试跑','Run smoke test')}</button><button class="btn primary full" type="button" disabled=${!smokePassed} onClick=${()=>start('train')}><${Icon} name="flask" size=${15}/>${E('开始正式训练','Start formal training')}</button><button class="btn full" type="button" onClick=${()=>onNew({recipe_id:recipe.id})}>${E('打开完整参数','All parameters')}<${Icon} name="arrow" size=${14}/></button></div>
        <div class="lab-facts"><div><dt>${E('训练轮数','Iterations')}</dt><dd>${recipe.defaults.iterations}</dd></div><div><dt>${E('并行环境','Environments')}</dt><dd>${recipe.defaults.num_envs}</dd></div><div><dt>${E('保存间隔','Save every')}</dt><dd>${recipe.defaults.save_interval}</dd></div>${recipe.rewards&&html`<div><dt>${E('可调奖惩项','Reward terms')}</dt><dd>${Object.keys(recipe.rewards).length}</dd></div>`}</div>
        <p class="field-help">${E('正式训练保存检查点后，可在“模型与成果”里评估、导出，或打包 DLC 任务。','After checkpoints are saved, evaluate/export them in Models, or package a DLC job.')}</p>
      </aside>
    </div>`}
  </div>`;
}