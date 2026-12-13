function caseChoice(s){
  const own=state.customCase?option("own","现场故障",true):"";
  const cases=data.recovery.map((item,i)=>{
    const name=item.scenario_id==="nested-cut"?"嵌套割案例":item.scenario_id==="missing-role"?"必需角色消失":item.roles.reduce((a,b)=>a+b)+" 节点 · "+kindNames[item.kind];
    return option(i,name,!state.customCase&&i===state.scenario)
  });
  return select("scenario",own+cases.join(""),"故障场景");
}
function chosenRepair(){
  const s=currentCase();
  if(state.choice==="hardened")return studyFor(s).rows.at(-1);
  if(state.choice<0)state.choice=s.rows.findIndex(r=>r.cost===s.minimum_cost);
  return s.rows[state.choice];
}
function repairView(){
  const s=currentCase(),v=chosenRepair(),before=state.compare==="before";
  const title=head("03","固定角色故障重构","先证明恢复可达所需的最少改动，再比较各任务的性能和成本。",
    (state.live?btn("inputFault","自定义故障"):"")+(v&&(studyFor(s)||state.live)?btn("budget","高鲁棒专项 ↗"):"")+btn("export",state.choice==="hardened"?"导出专项 ↓":"导出重构 ↓","primary"));
  const fault=s.failed_nodes.length?s.failed_nodes.join("、")+" 失效":s.failed_edges.map(edgeName).join("、")+" 断开";
  const toggle='<div class="switch">'+["before","after","diff"].map((name,i)=>btn("compare",["故障后","修复后","改动对照"][i],state.compare===name?"selected":"",'data-k="'+name+'"')).join("")+'</div>';
  const tools='<div class="line">'+caseChoice(s)+'</div>'+(v?toggle:pill("模型无解",true));
  const nodes=before||!v?makeNodes(s.roles):s.surviving_nodes;
  const legend='<span><i class="keyline" style="color:#769297"></i>保留</span><span><i class="keyline" style="color:#00856d"></i>新增</span><span><i class="keyline" style="color:#c2836d;border-top-style:dashed"></i>移除</span>';
  const edges=before||!v?s.working_edges:v.edges;
  const root=v?v.root:"OBS1";
  const reachableLost=v&&before?createWalk(s.surviving_nodes,edges,root)():[];
  const diagram=graphPanel(tools,{nodes,edges,root,deleted:s.failed_nodes,unreachable:reachableLost,focus:state.focus,
    added:v&&!before?v.add:[],removed:v&&state.compare==="diff"?v.remove:[]},before?roleKey():legend);
  if(!v)return title+'<div class="split">'+diagram+'<aside class="panel metric-panel pad"><h2>'+fault+'</h2>'+note("无法恢复原任务",reason[s.status],true)+'<p>缺失层　'+s.missing_layers.join("、")+'</p><p>角色不重新分配。此状态直接返回，不占用评价预算。</p>'+btn("returnCase","切回根接替案例","primary")+'</aside></div>';
  const roots=s.proofs.map(p=>btn("root",'<b>'+p.root+'</b>　'+p.cost+' 条',p.root===v.root&&v.source==="minimum_edits"?"selected-option":"",'data-k="'+p.root+'"')).join("");
  const min=v.cost===s.minimum_cost;
  const side='<aside class="panel metric-panel pad"><div class="metric-intro"><div class="between"><h3 class="break">'+fault+'</h3>'+pill(state.choice==="hardened"?"高鲁棒专项":min?"最低改动":"性能方案")+'</div><div class="hero-metric">'+v.cost+' <em>条改动 · 根 '+v.root+'</em></div>'+
    '<p>新增 '+v.add.length+' 条，移除 '+v.remove.length+' 条。失效时消失的边免计。</p></div>'+
    '<div><div class="between"><h3>各候选根的最低成本</h3>'+btn("proof","查看证明 ↗","link")+'</div><div class="tagline mt2">'+roots+'</div></div>'+
    '<div class="stats grid2">'+stat("单边保持率 R₁",pct(v.R1),v.safe+" / "+v.m+" 条")+
    stat("修复后边数",v.m,s.working_edges.length+" 条工作边起算")+
    stat("最坏收敛时间 T",fixed(v.T),"单位增益模型")+
    stat("最坏误差能量 J",fixed(v.J),"最坏单位初值")+'</div>'+
    note(state.choice==="hardened"?(studyFor(s).certified_minimum?"三指标达标 · 已证最优":"三指标达标 · 相距下界 "+studyFor(s).cost_gap+" 条"):originNames[v.source]||"重构方案",v.qualifies.length?"达标任务　"+v.qualifies.map(t=>tasks[t]).join("、"):"可恢复根可达，尚未满足三类任务门槛。")+
    '<div class="bottom">'+next("edits","查看增删边清单")+'</div></aside>';
  const goals=Object.entries(tasks).map(([task,label])=>{
    const result=s.best_by_task[task];
    if(!result)return info(label,"暂无达标方案","当前严格评价预算内");
    const i=s.rows.findIndex(r=>r.topology_id===result.topology_id);
    return '<div class="panel small-box"><div class="between"><span class="heading">'+label+'</span>'+btn("choose","查看方案 ↗","link",'data-i="'+i+'"')+'</div><div class="tkey"><b>'+result.cost+' 条</b></div><p>综合方案中的最低成本 · '+s.rows[i].root+'</p></div>';
  }).join("");
  const rows=s.rows.map((row,i)=>choiceRow(i,i===state.choice,[originNames[row.source]||"结构候选",row.root,row.cost,row.m,pct(row.R1),fixed(row.T),fixed(row.J),row.on_sample_front?pill("前沿"):"—"])).join("");
  return title+'<div class="split">'+diagram+side+'</div>'+budgetBand(s)+'<div class="grid3 mt">'+goals+'</div>'+
    '<section class="panel mt"><div class="section-head between"><h2>改动数与性能的取舍</h2><span class="tiny">前沿仅比较本次 '+s.rows.length+' 个候选，按五项目标筛选</span></div>'+
    table(["选择方案","根","改动 ↓","边数 ↓","R₁ ↑","T ↓","J ↓","候选前沿"],rows)+'</section>';
}

function resultsView(){
  const g=summary.generation, rep=summary.recovery, out=summary.outages, sweep=summary.sweep;
  const title=head("04","实验对照与边界","同一机器、相同种子与严格评价上限。点击行切换实验，查看逐组数据。",btn("explain","复现命令")+btn("export","导出汇总 ↓","primary"));
  const intro='<div class="grid3">'+info("完整交付 · 配对实验",g.overall.indexed.complete+" / "+g.overall.indexed.runs,"6 种已知条件 × 6 个种子，按每次是否交齐 K 张计数。")+
    info("最少改边 · 15 个场景",rep.methods.degree_first_repair.total+" → "+rep.methods.cut_repair.total,"比较各场景恢复根可达的最低改动之和。")+
    info("双边删除 · 逐对复算",out.pairs.toLocaleString("en-US")+" 组",out.distinct+" 张历史图，位并行结果与逐组遍历一致。")+'</div>';
  const selected=g.conditions[state.block],basis=selected.methods;
  const rows=g.conditions.map((c,i)=>choiceRow(i,i===state.block,[c.n+" 节点 · "+c.m+" 边",ms(c.methods.legacy.median_ms),ms(c.methods.cycle.median_ms),"<strong>"+ms(c.methods.indexed.median_ms)+"</strong>",fixed(c.speedups.cycle,2)+"×"])).join("");
  const overview=["legacy","cycle","indexed"].map(method=>{
    const x=g.overall[method];
    return '<tr>'+cells([methods[method],x.complete+" / "+x.runs,x.qualified+" / "+x.targets,x.distinct,x.all_bounds])+'</tr>';
  }).join("");
  const speed='<section class="panel mt"><div class="section-head between"><h2>01　生成耗时中位数</h2><span class="tiny">各方法每条件 6 次，包含候选构造与严格评价</span></div>'+
    table(["固定条件","旧路由","简单平衡环","平衡图索引","相对简单环"],rows)+
    '<div class="footnote between wraprow"><span>当前条件下，旧路由与新方法的中位数之比为 '+fixed(selected.speedups.legacy,2)+' 倍。'+(selected.m===50?"旧路由含两次组件等待。":"")+'</span>'+btn("runFromChart","打开这组图 →","link")+'</div></section>'+
    '<section class="panel mt"><div class="section-head between"><h2>交付数量与质量</h2><span class="tiny">按完整 SHA-256 去重，图身份保留节点标签</span></div>'+
    table(["方法","交齐次数","达标输出","互异达标图","同时达到三界"],overview)+'<div class="footnote">每种方法总计 180 个严格评价槽位。10 节点交付 4 张，21 节点交付 6 张。试验采用快协调任务。不同标号可能对应同构结构。</div></section>';
  const orbitRows=[["legacy","旧路由"],["cycle","简单平衡环"],["indexed","质量优先"],["families","结构去重"]].map(([key,label])=>{
    const row=summary.families.overall[key];
    return "<tr>"+cells([label,row.complete+" / "+row.runs,row.per_batch,row.classes,row.all_bounds??g.overall[key].all_bounds])+"</tr>";
  }).join("");
  const orbitPanel='<section class="panel mt"><div class="section-head between"><h2>换编号后还能交齐几批？</h2><span class="tiny">固定根和角色，合并同构图</span></div>'+
    table(["方法","每批交齐 K 类","批内类别数合计","跨批去重","同时达到三界"],orbitRows)+
    '<div class="footnote">为交付不同结构，部分候选需从下一质量档取。结构去重模式单独统计，未参与上方计时。</div></section>';
  const timings=out.timings.map(t=>'<tr>'+cells([t.n+" / "+t.m,pairCount(t.m).toLocaleString("en-US"),fixed(t.bfs_ms,3)+" ms",fixed(t.bits_ms,3)+" ms",fixed(t.speedup,1)+"×"])+'</tr>').join("");
  const repairs=Object.entries(rep.methods).map(([method,t])=>'<tr>'+cells([methods[method],t.total,t.root_total,...Object.keys(tasks).map(task=>t.task_hits[task]+" / "+t.count),ms(t.median_ms)])+'</tr>').join("");
  const groups=Object.entries(sweep.by_task).map(([k,x])=>'<tr>'+cells([tasks[k],x.complete||0,x.ruled_out||0,x.catalogue_short||0,x.unresolved||0])+'</tr>').join("");
  const sampleRows=data.sweep.filter(x=>state.taskFilter==="all"||state.taskFilter===x[2]).map(([roles,m,task,before,final,status])=>
    '<tr>'+cells([roles.reduce((a,b)=>a+b),roles.join(" / "),m,tasks[task],before+" / 3",final+" / 3",final===3?pill("交齐"):status==="infeasible_r1_bound"?"上界排除":"四节点图库不足"])+'</tr>').join("");
  return title+intro+speed+orbitPanel+
    '<section class="panel mt"><div class="section-head between"><h2>02　双边失效压力测试</h2><span class="tiny">合成图，每张交替测量 5 次，取中位数</span></div>'+
    table(["节点 / 边","双边组合","逐组 BFS","位并行","耗时比"],timings)+
    '<div class="footnote">耗时仅含结构分析。历史样本另作正确性验证，196 张图中共发现 '+out.minimal.toLocaleString("en-US")+' 组最小双边割。</div></section>'+
    '<section class="panel mt"><div class="section-head between"><h2>03　故障重构对照</h2><span class="tiny">15 个 Step88 输入，每场景严格评价 8 个方案</span></div>'+
    table(["方法","总改动","其中根失效","快协调","均衡","高鲁棒","耗时中位数"],repairs)+
    '<div class="footnote">总改动以仅恢复可达的最低值计。三列任务按是否找到至少一张对应达标图计，不要求同一张图完成三种任务。共核验 '+rep.roots_checked+' 个根的证书。</div></section>'+
    studyTable()+
    '<section class="panel mt"><div class="section-head between"><h2>边界测试 · '+sweep.cases+' 组</h2><span class="tiny">4–72 节点，固定单个种子。每组目标为 3 张。</span></div>'+
    table(["任务","全部交齐","R₁ 上界排除","图库不足 3 张","其余未交齐"],groups)+
    '<div class="footnote">后备构造使交齐条件从 '+sweep.before+' 组增至 '+sweep.counts.complete+' 组。四节点穷举图库用于事后核对可行性。条件来自开发实验，不能将其视为未知输入的成功概率。</div></section>'+
    '<section class="panel mt"><div class="section-head between"><h2>全部边界记录</h2>'+select("taskFilter",option("all","全部任务",state.taskFilter==="all")+Object.entries(tasks).map(([key,v])=>option(key,v,state.taskFilter===key)).join(""),"按任务筛选")+'</div><div class="scroll">'+table(["节点","角色","边数","任务","原后备","新后备","结果"],sampleRows)+'</div></section>';
}
