// For at most five followers per role the total number of labelled balanced
// graphs is at most 7736^4, below Number.MAX_SAFE_INTEGER. All comparisons of
// R1 use cross multiplication. Counts are never interpolated between budgets.
function capacitySeries(sizes, task) {
  const limit = data.tasks[task];
  const q = sizes.reduce((x,y)=>x+y,0);
  const width = q+1;
  let table = new Map([[0,[1,1]]]);
  for (const size of sizes) {
    const next = new Map();
    for (const [idx,[a,b]] of table) {
      for (const [k,c,n,w] of data.factors[size]) {
        const pos=idx+k*width+c;
        const cell=next.get(pos)||[0,0];
        cell[0]+=a*n;
        cell[1]+=b*w;
        next.set(pos,cell);
      }
    }
    table=next;
  }
  const length = 1+sizes.reduce((s,n)=>s+n*(n-1),0);
  const rows=Array.from({length},(_,i)=>({edges:q+i,families:0,labels:0}));
  const [a,b]=limit.minimum_r1;
  for (const [pos,[n,w]] of table) {
    const k=Math.floor(pos/width), c=pos%width;
    if ((k+c)*b >= (k+q)*a && limit.maximum_t>=Math.log(50) && limit.maximum_j>=0.5) {
      rows[k].families+=n;
      rows[k].labels+=w;
    }
  }
  return rows;
}

function capacityRanges(values) {
  const ranges=[];
  for (const m of values) {
    const prev=ranges.at(-1);
    if (prev && m===prev[1]+1) prev[1]=m;
    else ranges.push([m,m]);
  }
  return ranges.map(([a,b])=>a===b?String(a):a+"–"+b).join("、");
}

let planner;
function showPlanner(demo=false) {
  const r=currentRun();
  if (Math.max(r.roles[0]-1,...r.roles.slice(1))>5) demo=true;
  const init=demo?{roles:[3,3,2,2],m:17,task:"fast_low_error",target:8}:r;
  const controls=roles.map((item,i)=>{
    const choices=Array.from({length:i===0?6:5},(_,j)=>option(j+1,j+1,init.roles[i]===j+1)).join("");
    return '<label>'+item+select("count-"+i,choices,item+" 节点数")+'</label>';
  }).join("");
  const profiles=Object.entries(tasks).map(([k,v])=>option(k,v,k===init.task)).join("");
  const targets=Array.from({length:64},(_,i)=>option(i+1,i+1,init.target===i+1)).join("");
  popup("反推边数预算",'<div class="between wraprow"><p class="tiny">离线计算 · 固定根与角色 · 750 种配置</p>'+
    btn("capacityDemo","试试 8 种结构的例子 ↗","link")+'</div>'+
    '<div id="plan-fields" class="planning-controls"><div class="role-choices">'+controls+'</div>'+
    '<div class="task-choices"><label>任务'+select("plan-task",profiles,"预算任务")+'</label>'+
    '<label>目标结构数 K'+select("plan-target",targets,"目标结构数")+'</label></div></div>'+
    '<div id="availability" aria-live="polite"></div>');
  document.getElementById("plan-fields").addEventListener("change",()=>{ticket++;drawPlanner(null)});
  drawPlanner(init.m);
  modal.scrollTop=0;
}

function drawPlanner(requested) {
  const get=id=>document.getElementById(id).value;
  const chosen=roles.map((_,i)=>Number(get("count-"+i)));
  const task=get("plan-task"),target=Number(get("plan-target"));
  const rows=capacitySeries([chosen[0]-1,...chosen.slice(1)],task);
  const good=rows.filter(row=>row.families>=target).map(row=>row.edges);
  const best=rows.reduce((a,b)=>a.families>=b.families?a:b);
  const min=good[0]??null;
  const current=rows.find(row=>row.edges===requested) || rows.find(row=>row.edges===min) || best;
  const hit=current.families>=target;
  planner={roles:chosen,task,target,budgets:rows,feasible:good,minimum_edges:min,selected:current.edges};
  const cells=rows.map(row=>{
    const n=row.edges;
    const ok=row.families>=target;
    return btn("budgetCell",n,"budget-cell"+(ok?" meets":""),
      'data-i="'+n+'" aria-pressed="'+(n===current.edges)+'" title="'+n+' 条边 · '+row.families+' 种" aria-label="'+n+' 条边，可选 '+row.families+' 种结构"');
  }).join("");
  const focus=hit?current.edges:min;
  const advice=good.length?"满足 K 的边数　<b id='feasible-values'>"+capacityRanges(good)+"</b>":"当前目标超出容量。最佳边数 "+best.edges+"，最多 "+best.families+" 种。";
  const cmd="python -m topolab families --roles "+chosen.join(" ")+" --edges "+focus+" --target "+target+" --task "+task;
  const run=state.live&&target<=12&&hit ? btn("runBudget","生成这 "+target+" 种图","primary") : "";
  document.getElementById("availability").innerHTML=
    '<div class="between mt wraprow"><h3 style="margin:0">选择边数</h3><span class="tiny">浅绿表示达标　描边表示当前选择</span></div>'+
    '<div class="budget-cells mt2">'+cells+'</div><div class="mt budget-facts">'+
    stat("最少边数",min??"无",good.length+" 个可行预算")+
    stat("当前 "+current.edges+" 条边",current.families.toLocaleString("en-US")+" 类",hit?"可交齐 "+target+" 类":"还差 "+(target-current.families)+" 类")+
    stat("对应标号图",current.labels.toLocaleString("en-US"),"含可重命名的图")+
    '</div><div class="note mt">'+advice+'</div>'+
    '<p class="tiny">按平衡广播类精确计数，某个边数不足时不排除其他结构类。'+
    (focus!==null?(hit?"以下命令生成当前预算下的图。":"以下命令改用最小可行预算。"):"")+'</p>'+
    (focus!==null?'<pre class="budget-command">'+cmd+'</pre>':"")+
    '<div id="plan-message" class="danger" role="status"></div><div class="action">'+run+
    (!hit&&min!==null?btn("budgetCell","改用 "+min+" 条边","primary",'data-i="'+min+'"'):"")+
    btn("saveBudget","导出全部预算 ↓")+'</div>';
}

async function runPlanned(button) {
  const id=++ticket;
  const {roles,task,target,selected:edges}=planner;
  button.disabled=true;
  try {
    const r=await request("families",{roles,task,target,edges,seed:121300});
    if(id!==ticket || !modal.open)return;
    if(r.qualified_count!==target)throw Error("容量与严格评价不一致");
    state.family=true;
    state.custom={...r,m:r.edge_count,rows:r.strict_rows};
    state.index=0;state.off=[];state.focus="";
    modal.close();render();
  } catch(err) {
    if(id===ticket&&modal.open)document.getElementById("plan-message").textContent=err.message;
  } finally {
    button.disabled=false;
  }
}
