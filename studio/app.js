let toastTimer;
function toast(message){
  const box=document.getElementById("toast");
  box.textContent=message;box.hidden=false;clearTimeout(toastTimer);
  toastTimer=setTimeout(()=>box.hidden=true,3400);
}
function popup(title,content){
  modal.innerHTML='<div class="between"><h2 id="dialogTitle">'+title+'</h2>'+btn("close","×","icon",'aria-label="关闭"')+'</div><div class="content">'+content+'</div>';
  if(!modal.open)modal.showModal();
}
function save(file,text,type="application/json"){
  const blob=new Blob([text],{type:type+";charset=utf-8"});
  const link=document.createElement("a");link.href=URL.createObjectURL(blob);link.download=file;link.click();
  setTimeout(()=>URL.revokeObjectURL(link.href),1000);
}
function render(){
  document.querySelectorAll("nav a").forEach(a=>{
    const active=a.hash==="#"+state.page;
    a.classList.toggle("current",active);
    if(active)a.setAttribute("aria-current","page");else a.removeAttribute("aria-current");
  });
  main.innerHTML=({generate:generateView,repair:repairView,outages:outagesView,results:resultsView})[state.page]();
}
function go(page){
  if(location.hash!=="#"+page)location.hash=page;
  else {state.page=page; render();window.scrollTo(0,0)}
}
function navigation(){
  if(modal.open)modal.close();
  let name=location.hash.slice(1);
  if(!["generate","outages","repair","results"].includes(name))name="generate";
  state.page=name;state.focus="";
  render();window.scrollTo(0,0);
}
function setRun(i){
  state.custom=null;state.run=i;state.index=0;state.focus="";state.off=[];
}
function changeCase(i){
  state.customCase=null;state.scenario=i;state.choice=-1;state.compare="after";state.focus="";
}
function choose(i){
  if(state.page==="generate"){state.index=i;state.off=[]}
  if(state.page==="repair"){state.choice=i;state.compare="after"}
  if(state.page==="results")state.block=i;
  state.focus="";render();
  if(state.page!=="results")window.scrollTo({top:0,behavior:"smooth"});
}
function showProof(){
  const s=currentCase(),c=chosenRepair();
  const proof=s.proofs.find(p=>p.root===c.root);
  const forced=proof.forced_removals.map(edgeName);
  popup("为什么至少改 "+proof.cost+" 条边？",'<p>当前候选根 <b>'+proof.root+'</b>。在不允许根入边的约束下，先清理 '+forced.length+' 条旧边。'+(forced.length?forced.join("，")+"。":"")+'</p>'+
    (proof.cuts.length?'<p>下面每组节点都缺少外部输入。可用的入边集合两两不重叠，所以每组至少需要一条不同的新边。</p>'+
      table(["割内节点","选取的入边"],proof.cuts.map(c=>'<tr>'+cells([c.nodes.join("、"),edgeName(c.entry)])+'</tr>').join("")):'<p>清理后已全图可达，无需新增边。</p>')+
    '<div class="mt">'+note("上下界相等",forced.length+" 条必删边 + "+proof.cuts.length+" 条必加入边 = "+proof.cost+" 条。已构造出同成本的可达图。所有可行根中最低为 "+s.minimum_cost+" 条。")+'</div>'+
    (c.cost!==proof.cost?'<p>正在查看的性能方案需要 '+c.cost+' 条改动。此证明针对仅恢复可达的最低成本。</p>':"")+
    btn("root","查看该根的最低成本方案","primary mt",'data-k="'+proof.root+'"'));
}
function inspectPairs(){
  const a=inspection(),edges=rowOf(currentRun()).edges;
  popup("最小双边割 · "+a.pairs.length+" 组",a.pairs.length?
    '<div class="stack">'+a.pairs.map(([i,j],k)=>btn("pair",'<span class="mono">'+edgeName(edges[i])+'<br>'+edgeName(edges[j])+'</span><span>失联 '+a.lost(i,j).length+' 个节点 →</span>',"checkrow",'data-i="'+k+'"')).join("")+'</div>':"这张图没有最小双边割。");
}
function parameterForm(){
  const r=currentRun();
  if(!state.live){
    popup("切换已测条件",'<p>每组提供 6 个种子下的严格评价结果。切换后可直接在图中断边。</p><div class="stack">'+summary.generation.conditions.map((c,i)=>btn("setRun","<span>"+c.n+" 节点 · "+c.m+" 条边</span><span>"+c.methods.indexed.targets/6+" 张 / 次 →</span>","checkrow",'data-i="'+i+'"')).join("")+'</div>'+
      '<h3>自定义角色和边数</h3><p>在仓库目录运行以下命令，再打开终端显示的本地地址。计算只在本机执行。</p><pre>python -m topolab studio</pre>');
    return;
  }
  popup("现场生成",'<p>在线下本机计算，限定 4–32 个节点。新结果不会加入已保存的实验数据。</p><form id="generate-form"><div class="grid4">'+
  roles.map((v,i)=>'<label>'+v+' '+palette[v][3]+'<input type="number" min="1" max="29" name="role" value="'+r.roles[i]+'" required></label>').join("")+'</div>'+
  '<div class="grid2 fields mt"><label>边数<input required type="number" min="3" max="256" name="edges" value="'+r.m+'"></label><label>任务<select name="task">'+Object.entries(tasks).map(([k,v])=>option(k,v,k===r.task)).join("")+'</select></label>'+
  '<label>目标张数<input required type="number" min="1" max="12" name="target" value="'+r.target+'"></label><label>种子<input required type="number" min="0" max="2147483647" name="seed" value="'+r.seed+'"></label></div>'+
  '<label class="mt">生成模式<select name="mode">'+option("generate","质量优先",!r.rows[0]?.multiplicity)+option("families","结构去重",!!r.rows[0]?.multiplicity)+'</select></label>'+
  '<p class="tiny">质量优先最多构造 2K 张，严格评价 K 张。结构去重要求每层非根节点不超过 5，最多输出 K 类平衡广播图。</p><div role="status" class="danger form-msg"></div><button class="primary wide mt">生成并评价<span>→</span></button></form>');
}
function faultInput(){
  const s=currentCase(),payload={roles:s.roles,edges:s.original_edges,failed_nodes:s.failed_nodes,failed_edges:s.failed_edges};
  popup("自定义故障",'<p>输入原图及失效项。可删除多个节点或多条边。一次选择一种故障类型。</p><form id="fault-form"><textarea aria-label="故障输入 JSON" rows="14" required>'+esc(JSON.stringify(payload,null,1))+'</textarea><div role="status" class="danger form-msg"></div><button class="primary wide mt">计算重构方案<span>→</span></button></form>');
}
async function request(op,payload){
  const res=await fetch("/api/"+op,{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(payload)});
  const result=await res.json();
  if(!res.ok)throw Error(result.error||"计算失败");
  return result;
}
let ticket=0;
async function takeFault(payload){
  const id=++ticket;
  const s=await request("recover",{scenario:payload});
  if(id!==ticket)return;
  state.customCase=s;state.choice=-1;state.compare="after";state.focus="";
  modal.close();go("repair");
}
modal.addEventListener("submit",async e=>{
  e.preventDefault();
  const form=e.target,fields=new FormData(form),button=form.querySelector("button"),msg=form.querySelector(".form-msg");
  const original=button.innerHTML;
  button.disabled=true;button.textContent="正在计算…";msg.textContent="";
  try{
    if(form.id==="fault-form"){await takeFault(JSON.parse(form.querySelector("textarea").value));return}
    const k=Number(fields.get("target")),id=++ticket;
    const payload={roles:fields.getAll("role").map(Number),edges:Number(fields.get("edges")),target:k,cap:2*k,strict:k,seed:Number(fields.get("seed")),task:fields.get("task")};
    const operation=fields.get("mode");
    if(operation==="families"){
      if(Math.max(payload.roles[0]-1,...payload.roles.slice(1))>5)throw Error("结构去重要求每层非根节点不超过 5。");
      delete payload.cap;
      delete payload.strict;
    }
    const r=await request(operation,payload);
    if(id!==ticket)return;
    if(!r.strict_rows.length)throw Error((reason[r.status]||"无候选")+(r.bounds?" R₁ 上限 "+pct(r.bounds.R1_max):""));
    state.family=operation==="families";
    state.custom={...r,m:r.edge_count,rows:r.strict_rows};state.index=0;state.off=[];state.focus="";
    modal.close();render();
  }catch(error){msg.textContent=error.message}
  finally{button.disabled=false;button.innerHTML=original}
});
function explain(){
  popup("在仓库中复现",'<p>使用 Python 3.13。在仓库根目录安装依赖后，以下命令可以分别验证、试算与重新计时。</p>'+
    '<pre>python -m pip install -r requirements.txt\npython -m experiments.audit\npython -m topolab generate --roles 6 5 5 5 --edges 50 --target 6 --cap 24 --seed 121300 -o output.json\npython -m topolab analyze output.json\npython -m topolab families --roles 3 3 2 2 --edges 17 --target 4\npython -m topolab capacity --roles 3 3 2 2 --target 8\npython -m topolab recover --scenario S88_N14_C185_root\npython -m topolab harden --scenario S88_N14_C185_root</pre>'+
    '<h3>重新计时</h3><pre>python -m experiments.generation\npython -m experiments.outages\npython -m experiments.recovery\npython -m experiments.sweep\npython -m experiments.hardening\npython -m experiments.families</pre>'+
    '<p>运行前将 BLAS 线程数设为 1。每组实验保存在 outputs/bench，原始配对记录保存在 benchmarks。计时包含算法内部的构造和严格评价，不含 Python 导入和导出。</p>');
}
function help(){
  popup("如何读这张图",'<p>连线从发送者指向接收者，深色节点为根。四种颜色依次表示观察、研判、决策和执行。点击节点可突出连入和连出边。</p>'+
    '<h3>建议演示顺序</h3><ol><li>生成页选择 10 节点 17 边，比较第 1 张和第 4 张。</li><li>进入失效分析，选择一组最小双边割，再恢复其中一条。</li><li>在 14 节点根失效案例中比较三个根，查看最低成本证明。</li></ol>'+
    '<h3>指标含义</h3><p><b>R₁ / R₂</b>　删除一条 / 两条不同的有向边后，全图仍可从根到达的组合比例。越高越好。</p>'+
    '<p><b>T</b>　任意单位初始误差进入 0.02 后不再越界的收敛时间上界。<b>J</b>　最坏单位初始误差的累计平方能量。两者越低越好。</p>'+
    '<p><b>改动数</b>　相对故障后工作边集新增和移除的边数之和。根无入边，保持每个存活节点的原有角色。</p>'+
    '<p class="note">生成页和重构页提供实测记录。失效分析在浏览器中实时重新计算。'+(state.live?"当前已连接本地 Python，可提交新输入。":"运行 python -m topolab studio 可启用自定义计算。")+'</p>'+btn("explain","查看复现命令 →","link"));
}
document.addEventListener("click",async e=>{
  const t=e.target.closest("[data-act]");
  if(t?.closest(".preview")||t?.closest(".zoom"))return;
  if(!t)return;
  const act=t.dataset.act,i=Number(t.dataset.i),k=t.dataset.k;
  if(act==="close"){ticket++;modal.close();return}
  if(act==="help")return help();
  if(act==="explain")return explain();
  if(act==="parameters")return parameterForm();
  if(act==="capacity")return showPlanner();
  if(act==="capacityDemo")return showPlanner(true);
  if(act==="budgetCell"){ticket++;return drawPlanner(i)}
  if(act==="saveBudget")return save("capacity.json",JSON.stringify(planner,null,2));
  if(act==="runBudget")return runPlanned(t);
  if(act==="familyHelp"){
    const r=currentRun(),counts=summary.families.overall;
    const total=r.plan?.strata?.[0];
    return popup("标号图与结构类",
      "<p>保留根节点、角色和有向边。只在每个角色内部给其他节点换编号，如能重合，就属于同一结构。表格中的类别编号只在当前批次有效。</p>"+
      (total?note("本配置质量最高的一档",Number(total.labels).toLocaleString("en-US")+" 张标号图，对应 "+Number(total.families).toLocaleString("en-US")+" 种结构。每种只取一张，数量不够时进入下一档。"):
      note("试试 10 节点、17 边","质量最高的 3 张标号图只对应一种结构。选择结构去重后，可以交付 4 种不同的达标图。"))+
      "<p>36 个配对单元中，按结构去重后仍交齐目标的次数如下。表中结构总数已跨批去重。</p>"+
      table(["方法","交齐","结构总数"],[["legacy","旧路由"],["indexed","质量优先"],["families","结构去重"]].map(([key,name])=>"<tr>"+cells([name,counts[key].complete+" / 36",counts[key].classes])+"</tr>").join("")));
  }
  if(act==="byLabel"||act==="byFamily"){
    state.family=act==="byFamily";setRun(state.run);render();return;
  }
  if(act==="inputFault")return faultInput();
  if(act==="choose")return choose(i);
  if(act==="setRun"){modal.close();setRun(i*data.seeds.length)}
  if(act==="runFromChart"){setRun(state.block*data.seeds.length);return go("generate")}
  if(act==="inspect"){state.off=inspection().pairs[0]?.slice()||[];return go("outages")}
  if(act==="repairExamples"||act==="returnCase"){changeCase(5);return go("repair")}
  if(act==="focus")state.focus=state.focus===t.dataset.node?"":t.dataset.node;
  if(act==="reset"){state.off=[];state.focus=""}
  if(act==="fail"){
    state.focus="";
    if(state.off.includes(i))state.off=state.off.filter(x=>x!==i);
    else {if(state.off.length===2)state.off.shift();state.off.push(i)}
    if(modal.open)modal.close();
  }
  if(act==="pair"){state.off=inspection().pairs[i].slice();state.focus="";modal.close()}
  if(act==="pairs")return inspectPairs();
  if(act==="pick"||act==="edges"){
    const row=rowOf(currentRun());
    popup(act==="pick"?"选择失效边":"已评价边表",'<p class="tiny break mono">'+esc(row.topology_id)+'</p><div class="edge-list">'+row.edges.map((edge,j)=>
      act==="pick"?btn("fail",(j+1)+". "+edgeName(edge),state.off.includes(j)?"chip red":"","data-i="+j):'<span class="mono">'+edgeName(edge)+'</span>').join("")+'</div>');
    return;
  }
  if(act==="compare"){state.compare=k;state.focus=""}
  if(act==="proof")return showProof();
  if(act==="budget")return openBudget();
  if(act==="bar")return selectBudget(i);
  if(["more","less","barGraph"].includes(act)){
    const b=Number(modal.querySelector('.bar-point[aria-pressed=true]').dataset.i);
    return act==="barGraph"?showStructuralChoice(b):selectBudget(b+(act==="more"?1:-1));
  }
  if(act==="saveStudy")return save("hardening.json",JSON.stringify(activeStudy,null,2));
  if(act==="adopt"){
    state.choice="hardened";state.compare="diff";state.focus="";modal.close();
    render();window.scrollTo(0,0);return;
  }
  if(act==="root"){
    state.choice=currentCase().rows.findIndex(r=>r.root===k&&r.source==="minimum_edits");
    state.compare="diff";state.focus="";modal.close();
  }
  if(act==="recoverCurrent"){
    const r=currentRun(),row=rowOf(r);
    popup("计算当前故障","正在对存活节点和可用边进行重构…");
    try{await takeFault({roles:r.roles,edges:row.edges,failed_edges:state.off.map(x=>row.edges[x])})}
    catch(err){popup("计算未完成",esc(err.message))}
    return;
  }
  if(act==="edits"){
    const v=chosenRepair();
    popup("改动清单 · "+v.cost+" 条",'<div class="grid2">'+[["新增",v.add],["移除",v.remove]].map(([label,arcs])=>'<div><h3>'+label+' '+arcs.length+' 条</h3><div class="mono mt2">'+(arcs.map(edgeName).join("<br>")||"无")+'</div></div>').join("")+'</div><p class="tiny break mono">'+v.topology_id+'</p>');
    return;
  }
  if(act==="zoom"){
    const svg=main.querySelector("svg").cloneNode(true);
    svg.removeAttribute("id");
    svg.querySelectorAll("[data-act]").forEach(el=>el.removeAttribute("data-act"));
    popup("拓扑图 · 可横向滚动",'<div class="zoom">'+new XMLSerializer().serializeToString(svg)+'</div>');
    return;
  }
  if(act==="quickRepair")return quickRepair();
  if(act==="saveCase"||act==="saveSolution"){
    const row=rowOf(currentRun()),a=inspection(),payload={roles:currentRun().roles,edges:row.edges};
    if(act==="saveCase")payload.failed_edges=state.off.map(i=>row.edges[i]);
    else payload.edges=offlineRepair(a.nodes,row.edges,state.off,"OBS1").edges;
    save(act==="saveCase"?"fault.json":"repaired.json",JSON.stringify(payload,null,2));return;
  }
  if(act==="graph"){
    const svg=main.querySelector("svg").cloneNode(true);
    svg.querySelectorAll(".target").forEach(el=>el.remove());
    svg.querySelectorAll(".node text").forEach(el=>{el.setAttribute("font-family","Consolas, monospace");el.setAttribute("font-weight","600")});
    svg.querySelectorAll(".edge").forEach(el=>el.setAttribute("fill","none"));
    const v=svg.viewBox.baseVal;svg.setAttribute("width",v.width);svg.setAttribute("height",v.height);
    save("topology-"+state.page+".svg",new XMLSerializer().serializeToString(svg),"image/svg+xml");
    return;
  }
  if(act==="export"){
    let result;
    if(state.page==="generate")result={roles:currentRun().roles,edges:rowOf(currentRun()).edges};
    if(state.page==="repair")result=state.choice==="hardened"?studyFor(currentCase()):currentCase();
    if(state.page==="results")result=summary;
    if(state.page==="outages"){
      const r=currentRun(),a=inspection(),edges=rowOf(r).edges;
      result={roles:r.roles,edges,failed_edges:state.off.map(i=>edges[i]),R1:a.r1,R2:a.r2,
              minimal_pair_indices:a.pairs,node_pair_outages:a.exposure,unreachable:a.lost(...state.off)};
    }
    save("topology-"+state.page+".json",JSON.stringify(result,null,2));return;
  }
  render();
});
document.addEventListener("change",e=>{
  const v=e.target.value;
  switch(e.target.id){
    case "condition":if(v!=="own")setRun(Number(v)*data.seeds.length);break;
    case "seed":setRun(Math.floor(state.run/data.seeds.length)*data.seeds.length+Number(v));break;
    case "candidate":state.index=Number(v);state.focus="";state.off=[];break;
    case "scenario":if(v!=="own")changeCase(Number(v));break;
    case "taskFilter":state.taskFilter=v;break;
    default:return;
  }
  render();
});
document.addEventListener("keydown",e=>{
  if((e.key==="Enter"||e.key===" ")&&e.target.matches(".node")){e.preventDefault();e.target.dispatchEvent(new MouseEvent("click",{bubbles:true}))}
});
modal.addEventListener("cancel",()=>ticket++);
window.addEventListener("hashchange",navigation);
window.addEventListener("resize",()=>{if(state.compact!==(innerWidth<550)){state.compact=innerWidth<550;render()}});
navigation();
if(location.hostname==="127.0.0.1" && location.protocol==="http:"){
  fetch("/api/info").then(r=>r.json()).then(info=>{
    if(info.mode==="local"&&info.version===2){state.live=true;document.getElementById("mode").textContent="本地计算";render()}
  }).catch(()=>toast("已切换为离线演示"));
}
