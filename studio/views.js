const data=JSON.parse(document.getElementById("snapshot").textContent);
const summary=data.summary, main=document.getElementById("main"), modal=document.getElementById("dialog");
const tasks={fast_low_error:"快协调",balanced:"均衡",robust:"高鲁棒"};
const methods={indexed:"平衡图索引",cycle:"简单平衡环",legacy:"旧路由",degree_first_repair:"度优先",simple_star_repair:"星形修复",cut_repair:"割证书重构"};
const originNames={role_isomorphism:"结构去重索引",minimum_edits:"最少改边",task_balanced:"均衡构造",task_fast_low_error:"快协调构造",task_robust:"高鲁棒构造",full_retention_floor:"全冗余平衡图",dynamics_floor:"平衡广播",keep_and_broadcast:"保留旧边并广播",cycle_bypass:"环与旁路",shallow_tree:"浅层树",partial_cleanup:"局部删边",extra_parents:"补充上游",max_support_construction:"最大覆盖构造",exact_balanced_index:"平衡图精确索引",balanced_core_sinks:"平衡核心与接收端",cover_fallback:"覆盖优先"};
const kindNames={root_node_failure:"根失效",edge_failure:"断边",follower_node_failure:"普通节点失效"};
const reason={balanced_family_shortage:"该配置下的达标平衡广播结构数量不足。",no_surviving_observe:"没有存活的观察节点，无法指定新根。",required_ooda_layer_empty:"有必需角色已全部失效。固定角色约束下无解。",no_viable_root_under_permanent_failures:"永久断边阻断了所有允许的根路径。",infeasible_r1_bound:"当前边数下，单边保持率的理论上限低于任务要求。",outside_root_free_domain:"当前边数超出根无入边的构造范围。",strict_evaluation_budget_reached:"已耗尽严格评价预算。",candidate_batch_exhausted:"当前候选已用完。"};
const state={family:false,page:"generate",run:30,index:0,focus:"",off:[],scenario:5,choice:-1,compare:"after",live:false,custom:null,customCase:null,block:5,taskFilter:"all",compact:innerWidth<550};
const pct=n=>(n*100).toFixed(n===1||n===0?0:2)+"%";
const fixed=(n,d=3)=>Number(n).toFixed(d);
const ms=n=>n>=1000?(n/1000).toFixed(2)+" s":n.toFixed(2)+" ms";
const pad=n=>String(n).padStart(2,"0");
const head=(i,title,sub,buttons="")=>'<div class="hero"><div><div class="title"><span class="chapter">'+i+'</span><h1>'+title+'</h1></div><p>'+sub+'</p></div><div class="action">'+buttons+'</div></div>';
const btn=(act,label,cls="",more="")=>'<button type="button" class="'+cls+'" data-act="'+act+'" '+more+'>'+label+'</button>';
const next=(act,label)=>btn(act,label+'<span>→</span>',"primary wide");
const option=(value,label,isSelected)=>'<option value="'+esc(value)+'"'+(isSelected?" selected":"")+'>'+esc(label)+'</option>';
const select=(id,opts,name)=>'<select id="'+id+'" aria-label="'+name+'">'+opts+'</select>';
const pill=(text,warn=false)=>'<span class="pill'+(warn?" warn":"")+'">'+text+'</span>';
const stat=(label,value,detail)=>'<div class="stat"><span>'+label+'</span><b>'+value+'</b><small>'+detail+'</small></div>';
const table=(cols,rows)=>'<div class="tablewrap"><table><thead><tr>'+cols.map(c=>'<th>'+c+'</th>').join("")+'</tr></thead><tbody>'+rows+'</tbody></table></div>';
const cells=arr=>arr.map(v=>'<td>'+v+'</td>').join("");
const choiceRow=(i,selected,values)=>'<tr data-act="choose" data-i="'+i+'"'+(selected?' class="active"':'')+'>'+cells([btn("choose",values[0],"link",'data-i="'+i+'"'),...values.slice(1)])+'</tr>';
const note=(cap,body,alert=false)=>'<div class="note'+(alert?' alert':'')+'"><h3>'+cap+'</h3>'+body+'</div>';
function currentRun(){return state.custom||(state.family?data.families:data.generation)[state.run]}
function currentCase(){return state.customCase||data.recovery[state.scenario]}
function rowOf(r){return r.rows[state.index]}
function graphPanel(toolbar,opts,legend=roleKey()){
  const signature=(opts.focus?"聚焦 "+opts.focus+" · 再点一次还原":opts.picking?"点击连线切换失效，最多两条":"点击节点聚焦关联边");
  const countLabel=opts.nodes.length+" 节点 · "+opts.edges.length+" 边";
  return '<div class="panel graph-panel"><div class="toolbar between wraprow">'+toolbar+'</div><div class="graph">'+
    graphSVG({...opts,compact:state.compact})+'<div class="hint"><span>'+signature+'</span><span>根节点 '+opts.root+'</span></div></div>'+
    '<div class="between graph-foot"><div class="legend">'+legend+'</div>'+btn("zoom","放大查看","link")+btn("graph","导出 SVG ↗","link",'aria-label="导出 '+countLabel+'的 SVG 图"')+'</div></div>';
}
function dropRun(){
  let r=currentRun();
  const choices=summary.generation.conditions.map((c,i)=>option(i,c.n+" 节点 · "+c.m+" 边",!state.custom&&c.m===r.m)).join("");
  return '<div class="line"><label>条件 '+select("condition",(state.custom?option("own","当前输入",true):"")+choices,"节点和边数")+'</label>'+
    (!state.custom?'<label>种子 '+select("seed",data.seeds.map((s,i)=>option(i,s,r.seed===s)).join(""),"随机种子")+'</label>':"")+'</div>'+
    '<div class="line">'+select("candidate",r.rows.map((_,i)=>option(i,"图 "+pad(i+1)+" / "+pad(r.rows.length),i===state.index)).join(""),"候选图")+'</div>';
}
let scanCache=null;
function inspection(){
  const run=currentRun(),row=rowOf(run);
  const nodes=makeNodes(run.roles);
  if(!scanCache||scanCache.row!==row)scanCache={row,nodes,...scan(nodes,row.edges,"OBS1")};
  return scanCache;
}
function generateView(){
  const r=currentRun(),row=rowOf(r),ins=inspection(),p=row.certificate;
  const qualified=r.rows.filter(y=>y.task_qualified).length,task=data.tasks[r.task];
  const slots=Array.from({length:r.target},(_,i)=>'<span class="slot '+(i<qualified?"good":"")+'"></span>').join("");
  const distinct=r.plan?.engine==="role_isomorphism";
  const keys=[...new Set(r.rows.map(x=>x.family_id).filter(Boolean))];
  const mode=state.custom?"":'<div class="switch" aria-label="选择生成目标">'+
    btn("byLabel","质量优先",state.family?"":"selected",'aria-pressed="'+!state.family+'"')+
    btn("byFamily","结构去重",state.family?"selected":"",'aria-pressed="'+state.family+'"')+'</div>';
  const title=head("01","按预算生成拓扑","设定角色、边数和任务门槛，比较通过严格评价的候选图。",mode+btn("capacity","预算试算")+btn("parameters",state.live?"自定义生成":"切换实验条件")+btn("export","导出 JSON ↓","primary"));
  const diagram=graphPanel(dropRun(),{nodes:ins.nodes,edges:row.edges,root:"OBS1",focus:state.focus});
  const origin=originNames[row.proposed_by]||"严格评价";
  const groupInfo=distinct?"该结构代表 "+Number(row.multiplicity).toLocaleString("en-US")+" 张标号图。本条件共 "+Number(r.plan.qualified_families).toLocaleString("en-US")+" 种达标平衡广播结构。":"";
  const detail=p ? (p.reaches_all_bounds?"这张图同时达到固定边数下的三个理论界。":"这张图在收敛时间和能量上达界，单边保持率还有提升空间。")+
    "根广播之外的 "+p.surplus+" 条边覆盖 "+p.covered+" 个节点，形成 "+p.minimal_pair_count+" 组最小双边割。":
    "该方案用通用数值求解器复核收敛时间与能量。"+(row.task_qualified?"已达到所选门槛。":"尚未达到所选门槛。");
  const side='<aside class="panel metric-panel pad"><div class="metric-intro"><div class="between"><span class="heading">达标输出</span>'+pill(tasks[r.task]+" · "+(qualified>=r.target?"交付完成":"未交齐"),qualified<r.target)+'</div>'+
    '<div class="hero-metric">'+qualified+' <em>/ '+r.target+' 张</em></div><div class="slots">'+slots+'</div>'+
    (keys.length?'<div class="between mt2"><span class="tiny">本批含 <b id="family-count">'+keys.length+'</b> 种不同结构</span>'+btn("familyHelp","怎么去重？","link")+'</div>':"")+'</div>'+
    '<div class="between"><h2>图 '+pad(state.index+1)+' 的表现</h2>'+btn("help","指标解释 ↗","link")+'</div>'+
    '<div class="stats grid2">'+stat("单边保持率 R₁",pct(row.R1),ins.singleSafe+" / "+r.m+" 条可单独删除")+
    stat("双边保持率 R₂",pct(ins.r2),ins.safe+" / "+pairCount(r.m)+" 组仍可达")+
    stat("最坏收敛时间 T",fixed(row["T_0.02_math"]),"任务上限 "+fixed(task.maximum_t,2))+
    stat("最坏误差能量 J",fixed(row.J_wc),"任务上限 "+fixed(task.maximum_j,2))+'</div>'+
    note(origin,distinct?groupInfo:detail)+ '<div class="bottom">'+next("inspect","在这张图上模拟断边")+'</div></aside>';
  const tableRows=r.rows.map((v,i)=>choiceRow(i,i===state.index,["图 "+pad(i+1),'<span class="mono">'+v.topology_id.slice(0,10)+'</span>',v.family_id?"类 "+pad(keys.indexOf(v.family_id)+1):"—",originNames[v.proposed_by]||"数值评价",pct(v.R1),v.certificate?pct(v.certificate.R2):"见分析",fixed(v["T_0.02_math"]),fixed(v.J_wc),pill(v.task_qualified?"达标":"未达标",!v.task_qualified)])).join("");
  const c=summary.generation.conditions.find(x=>x.m===r.m);
  return title+'<div class="split">'+diagram+side+'</div>'+
    '<section class="panel mt"><div class="section-head between"><h2>候选图对照</h2><span class="tiny">角色配置 '+r.roles.join(" / ")+'　·　R₁ ≥ '+pct(task.minimum_r1[0]/task.minimum_r1[1])+'　·　严格评价 '+r.rows.length+' 次</span></div>'+
    table(["选择","标号图 ID","结构类","构造方式","R₁ ↑","R₂ ↑","T ↓","J ↓","结果"],tableRows)+
    '<div class="footnote between wraprow"><span>'+(state.custom?"本地现场计算，未计入配对实验。":distinct?"同一角色内互换非根节点编号视为同一结构。每种结构只给一张代表图。":"本条件下 6 个种子的调用耗时中位数　新方法 "+ms(c.methods.indexed.median_ms)+"　简单环 "+ms(c.methods.cycle.median_ms)+"　旧路由 "+ms(c.methods.legacy.median_ms))+'</span>'+btn("edges","查看完整边表","link")+'</div></section>';
}
function outagesView(){
  const r=currentRun(),row=rowOf(r),a=inspection(),lost=a.lost(...state.off),m=r.m;
  const title=head("02","单边与双边失效分析","在同一张图上逐条断边，比较根可达性和每个节点的失联次数。",btn("pick","从边表选择")+btn("export","导出分析 ↓","primary"));
  const legend='<span><i class="keyline" style="color:#759497"></i>可用边</span><span><i class="keyline" style="color:#c15035;border-top-style:dashed"></i>失效边</span><span><i class="dot" style="background:#d8664f"></i>失联节点</span>';
  const chart=graphPanel(dropRun(),{nodes:a.nodes,edges:row.edges,root:"OBS1",off:state.off,focus:state.focus,picking:true,unreachable:lost},legend);
  const failed=state.off.map(i=>btn("fail",edgeName(row.edges[i])+"　×","chip red mono",'data-i="'+i+'"')).join("");
  const picks=a.pairs.length?'<div class="stack">'+a.pairs.slice(0,3).map((pair,i)=>btn("pair","<span>边对 "+pad(i+1)+"</span><span class='mono'>"+pair.map(x=>"#"+(x+1)).join(" + ")+"</span><span>"+(a.lost(...pair).length)+" 个失联</span>","checkrow"+(state.off.join()===pair.join()?" selected-option":""),'data-i="'+i+'"')).join("")+'</div>':note("未发现最小双边割","当前图中，断开两条分别安全的边后仍可达。");
  const side='<aside class="panel metric-panel pad"><div class="metric-intro"><div class="between"><span class="heading">当前根可达节点</span>'+pill(lost.length?"部分失联":"全图可达",!!lost.length)+'</div><div class="hero-metric">'+(a.nodes.length-lost.length)+' <em>/ '+a.nodes.length+' 个</em></div><p class="break">'+(lost.length?"失联节点　"+lost.join("、"):"根节点能向所有节点传递信息。")+'</p></div>'+
    '<div><div class="between"><h3>已断开 '+state.off.length+' / 2 条</h3>'+(state.live&&state.off.length?btn("quickRepair","最少改边","link"):"")+btn("reset","恢复全部","link")+'</div><div class="tagline mt2">'+(failed||'<span class="tiny">点击图中连线或从边表选择。</span>')+'</div></div>'+
    '<div><div class="between"><h3>最小双边割 · '+a.pairs.length+' 组</h3>'+btn("pairs","查看全部","link")+'</div><p class="tiny">单独删除都安全，同时删除会导致失联。</p></div>'+picks+
    '<div class="bottom">'+(state.off.length?(state.live?next("recoverCurrent","重构当前断边图"):next("quickRepair","计算最少改边")):next("repairExamples","查看故障重构案例"))+'</div></aside>';
  const rows=a.nodes.filter(v=>v!=="OBS1").sort((v,w)=>a.exposure[w]-a.exposure[v]).map(v=>{
    const count=a.exposure[v];
    return '<tr>'+cells(['<b class="mono">'+v+'</b>',a.singles.filter(s=>s.includes(v)).length,count,pct(count/pairCount(m)),lost.includes(v)?pill("失联",true):"可达"])+'</tr>';
  }).join("");
  return title+'<div class="split">'+chart+side+'</div><div class="grid3 mt">'+
    info("单边保持率 R₁",pct(a.r1),a.singleSafe+" / "+m+" 次单边删除后仍全图可达")+
    info("双边保持率 R₂",pct(a.r2),a.safe+" / "+pairCount(m)+" 次双边删除后仍全图可达")+
    info("最小双边割",a.pairs.length+" 组","其余 "+(pairCount(m)-a.safe-a.pairs.length)+" 组失效组合包含单独就致失联的边。")+'</div>'+
    '<section class="panel mt"><div class="section-head between"><h2>节点失联统计</h2><span class="tiny">逐一枚举全部删除组合，按双边失联次数排序</span></div>'+table(["节点","单边失联次数","双边失联次数","双边失联率","当前状态"],rows)+'</section>';
}
const info=(name,n,sub)=>'<article class="panel small-box"><div class="heading">'+name+'</div><div class="tkey"><b>'+n+'</b></div><p>'+sub+'</p></article>';
