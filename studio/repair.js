// Browser-only edge recovery. No numeric T or J is inferred for this preview.
// Among unreachable nodes, one with the fewest ancestors belongs to a source
// SCC. Every ancestor then belongs to that same SCC.
function offlineRepair(nodes,edges,off,root){
  const disabled=new Set(off.map(i=>key(edges[i])));
  const available=[];
  for(const u of nodes)for(const v of nodes){
    if(u===v||v===root||disabled.has(key([u,v])))continue;
    if(roles.indexOf(u.slice(0,3))<=roles.indexOf(v.slice(0,3)))available.push([u,v]);
  }
  const working=edges.filter((_,i)=>!off.includes(i));
  const removed=working.filter(e=>e[1]===root);
  const active=new Map(working.filter(e=>e[1]!==root).map(e=>[key(e),e]));
  const cuts=[];
  while(true){
    const free=[...active.values()];
    const unseen=createWalk(nodes,free,root)();
    if(!unseen.length)break;
    const from=new Map(unseen.map(v=>[v,new Set(createWalk(nodes,free,v)())]));
    const choices=unseen.map(v=>unseen.filter(u=>!from.get(u).has(v)));
    const cut=new Set(choices.sort((a,b)=>a.length-b.length)[0]);
    const entries=available.filter(([u,v])=>!cut.has(u)&&cut.has(v));
    if(!entries.length)return {feasible:false,cut:[...cut]};
    cuts.push({members:[...cut],entries});
    for(const e of entries)active.set(key(e),e);
  }
  const added=[];
  for(let i=cuts.length-1;i>=0;i--){
    const {entries}=cuts[i];
    for(const e of entries)active.delete(key(e));
    const absent=new Set(createWalk(nodes,[...active.values()],root)());
    const choice=entries.find(([u])=>!absent.has(u));
    if(!choice)throw Error("无法复原割");
    active.set(key(choice),choice);added.push(choice);cuts[i].entry=choice;
  }
  const repaired=[...active.values()];
  if(createWalk(nodes,repaired,root)().length)throw Error("重构后仍有失联节点");
  return {feasible:true,edges:repaired,added,removed,cuts,cost:added.length+removed.length};
}
function quickRepair(){
  const r=currentRun(),a=inspection(),row=rowOf(r);
  const result=offlineRepair(a.nodes,row.edges,state.off,"OBS1");
  if(!result.feasible)return popup("当前故障无法修复",note("不存在合法入边","永久失效约束下无法为 "+result.cut.join("、")+" 补入外部边。",true));
  const repaired=scan(a.nodes,result.edges,"OBS1");
  const graph=graphSVG({nodes:a.nodes,edges:result.edges,added:result.added,root:"OBS1",compact:state.compact});
  const changed=result.added.map(edgeName).join("、");
  const text=result.cost?("停用 "+state.off.length+" 条故障边后，存在 "+result.cuts.length+" 组必须分别补入的边。新增 "+changed+" 后全图恢复可达。"):"当前图仍可从根到达全部节点，不必修改。";
  const rows=result.cuts.map(c=>'<tr>'+cells([c.members.join("、"),edgeName(c.entry)])+'</tr>').join("");
  popup("最少改动 · "+result.cost+" 条",'<p>'+text+'</p><div class="graph preview">'+graph+'</div><div class="grid2 fields mt">'+
        stat("修复后 R₁",pct(repaired.r1),"单边保持率")+stat("修复后 R₂",pct(repaired.r2),"双边保持率")+'</div>'+
        (rows?'<div class="mt">'+table(["割内节点","新增入边"],rows)+'</div>':"")+
        '<p class="tiny">浏览器按当前故障实时计算结构可达性。T 与 J 需由 Python 求解。下载场景后可运行 python -m topolab recover --input fault.json。</p>'+
        btn("saveCase","下载故障场景","primary")+" "+btn("saveSolution","下载修复图"));
}
