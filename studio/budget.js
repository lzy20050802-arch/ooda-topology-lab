// Structural envelopes and targeted strict evaluations have different meanings.
// A bar is a structural optimum. The three-metric witness is shown separately.
const localCurves = new WeakMap();
let activeStudy;

function studyFor(s) {
  return state.customCase ? localCurves.get(s) : data.hardening[s.scenario_id];
}

function budgetBand(s) {
  const result = studyFor(s);
  if (!result && !state.live) return "";
  const detail = !result ? "按单边保持率、时间和能量三项门槛重新分配评价次数。" :
    result.best_cost === null ? "本次专项未找到三项达标方案。" :
    '最低可能成本 <b>' + result.lower_bound + ' 条</b>　达标方案 <b>' + result.best_cost +
    ' 条</b>　' + pill(result.certified_minimum ? "已证最优" : "至多再省 " + result.cost_gap + " 条");
  return '<section class="panel mt budget-band between wraprow">' +
    '<div><h2>高鲁棒专项</h2><p>集中使用最多 8 次严格评价</p></div>' +
    '<div>' + detail + '</div>' + btn("budget", result ? "查看成本曲线 →" : "计算成本曲线 →","primary") +
    '</section>';
}

function studyTable() {
  const rows = [];
  for (const [group, label] of [["historical","历史"],["synthetic","合成"]]) {
    const cohort = summary.hardening[group];
    for (const [method, tag] of [["structure","按结构选图"],["greedy","增边"],["exchange","增边与换边"]]) {
      const r = cohort.methods[method];
      rows.push("<tr>" + cells([label,tag,r.qualified+" / "+r.cases,
        r.certified+" / "+r.cases,r.total===null?"—":r.total,cohort.proofs.lower,r.evaluations,ms(r.median_ms)]) + "</tr>");
    }
  }
  return '<section class="panel mt"><div class="section-head between wraprow"><h2>高鲁棒专项 · 成本下界</h2>' +
    btn("repairExamples","查看 14 节点案例 →","link") + '</div>' +
    table(["样本","方法","达标","已证最优","总改动","下界之和","严格评价","耗时中位数"],rows.join("")) +
    '<div class="footnote">15 个历史场景，另用 10 张合成图各设 3 种故障。每次最多改 16 条边、评价 8 张图。未全部达标时不汇总成本。下界只用可达性和 R₁，达标方案还需通过 T、J。</div></section>';
}

async function openBudget() {
  const s = currentCase();
  let data = studyFor(s);
  if (!data) {
    const id = ++ticket;
    popup("计算高鲁棒方案","正在比较各预算的可行改法并验证时间与能量…");
    try {
      const payload = {roles:s.roles,edges:s.original_edges,failed_edges:s.failed_edges,failed_nodes:s.failed_nodes};
      data = await request("harden",{scenario:payload});
      if (id !== ticket || currentCase() !== s || !modal.open) return;
      localCurves.set(s,data);
      render();
    } catch (err) {
      if (id === ticket) popup("计算未完成",esc(err.message));
      return;
    }
  }
  activeStudy = data;
  const points = data.curve.frontier;
  if (!points.length) {
    popup("当前预算不足",note("无可行方案","最多改 16 条边仍无法恢复根可达。",true));
    return;
  }
  const selected = data.best_cost ?? Math.min(data.lower_bound,points.at(-1).budget);
  const left = points.find(p=>p.budget===data.lower_bound-1);
  const floor = data.lower_bound;
  const why = left ? "最多改 "+left.budget+" 条时，R₁ 上限为 "+pct(left.upper)+"，低于 80%。" :
    "恢复可达至少需要改 "+points[0].budget+" 条边。";
  const witness = data.rows.at(-1);
  const found = data.best_cost !== null;
  const info = found ? "改 "+data.best_cost+" 条的图通过全部门槛。" +
    (data.certified_minimum?"因此 "+data.best_cost+" 条就是最低成本。":"与下界相差 "+data.cost_gap+" 条。") :
    (floor>data.curve.max_cost?"预算内无法达到单边保持率门槛。":"已评方案中暂无三项达标图。");
  const strong = found ? '<div class="grid3 mt strong-witness">' +
    stat("实际 R₁",pct(witness.R1),"至少 80%") +
    stat("实际 T",fixed(witness.T,4),"至多 6.0") +
    stat("实际 J",fixed(witness.J,4),"至多 1.0") + '</div>' : "";
  const bars = points.map(p=>btn("bar",'<i style="height:'+pct(p.R1)+'"></i><span>'+p.budget+'</span>',
    "bar-point",'data-i="'+p.budget+'" aria-label="改 '+p.budget+' 条边，保持率 '+pct(p.R1)+'"')).join("");
  popup("高鲁棒专项 · 改边成本",'<div class="between"><span class="heading">给定预算下的最佳单边保持率</span>'+
    pill("目标 R₁ ≥ 80%")+'</div><div class="budget-plot"><div class="budget-guide"></div>'+bars+'</div>' +
    '<div class="between budget-controls">'+btn("less","−","","aria-label=\"减少改边预算\"")+
    '<div id="readout" role="status"></div>'+btn("more","+","","aria-label=\"增加改边预算\"")+'</div>' +
    '<div class="tiny mt2">横轴为可改边数。点选柱形可看结构方案。实际达标方案可使用相同预算的另一组边。</div>' +
    '<div class="mt">'+note(found?"三项达标 · "+witness.root:"严格评价结果",why+info,!found)+'</div>'+strong+
    '<div class="action mt">'+(found?btn("adopt","在图上查看达标方案","primary"):"")+btn("barGraph","查看所选结构图")+btn("saveStudy","导出专项 JSON")+'</div>');
  selectBudget(selected);
  modal.scrollTop = 0;
}

function selectBudget(b) {
  const points = activeStudy.curve.frontier;
  const p = points.find(p=>p.budget===b);
  if (!p) return;
  for (const item of modal.querySelectorAll(".bar-point")) {
    item.setAttribute("aria-pressed", Number(item.dataset.i)===b);
  }
  modal.querySelector('[data-act="less"]').disabled = b===points[0].budget;
  modal.querySelector('[data-act="more"]').disabled = b===points.at(-1).budget;
  const x = activeStudy.curve.roots.find(r=>r.root===p.root).points[p.index];
  document.getElementById("readout").innerHTML = '预算 <b>'+b+'</b> 条 · '+p.root+
    ' · <b>'+pct(p.R1)+'</b> <small>'+x.safe+' / '+x.m+(p.exact?"":"　上限 "+pct(p.upper))+'</small>';
}

function showStructuralChoice(b) {
  const p = activeStudy.curve.frontier.find(p=>p.budget===b);
  const root = activeStudy.curve.roots.find(r=>r.root===p.root);
  const x = root.points[p.index];
  const edges = activeStudy.curve.working_edges.filter(e=>e[1]!==p.root).concat(x.add);
  const graph = graphSVG({nodes:currentCase().surviving_nodes,edges,root:p.root,added:x.add,removed:root.minimum.forced_removals,compact:state.compact});
  popup("结构方案 · 改 "+p.cost+" 条边",'<p>'+p.root+' 为根，'+x.safe+' / '+x.m+' 条边可安全单删。绿色为新增边。</p>' +
    '<div class="graph preview">'+graph+'</div><p class="tiny">单独删除后会失联的边　'+
    (x.bridges.map(edgeName).join("、")||"无")+'</p>'+btn("budget","← 返回成本曲线"));
  modal.scrollTop = 0;
}
