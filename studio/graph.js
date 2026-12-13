"use strict";
const roles = ["OBS","ORI","DEC","ACT"];
const palette = {
  OBS:["#ac601f","#fff3df","#98511b","观察"],
  ORI:["#148579","#e4f5ee","#00685c","研判"],
  DEC:["#4765a5","#ebf0fd","#38548d","决策"],
  ACT:["#855594","#f4ecf8","#79458a","执行"]
};
const key = edge => edge.join(">");
const edgeName = edge => edge.join(" → ");
const makeNodes = counts => counts.flatMap((n,i)=>Array.from({length:n},(_,j)=>roles[i]+(j+1)));
const esc = value => String(value).replace(/[&<>"']/g, c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
const pairCount = n => n*(n-1)/2;

function createWalk(nodes,edges,root){
  const position=new Map(nodes.map((v,i)=>[v,i])), adjacency=nodes.map(()=>[]);
  edges.forEach(([u,v],i)=>adjacency[position.get(u)].push([position.get(v),i]));
  const start=position.get(root);
  return function lost(a=-1,b=-1){
    const seen=new Uint8Array(nodes.length), queue=[start];
    seen[start]=1;
    for(const u of queue){
      for(const [v,i] of adjacency[u]){
        if(!seen[v] && i!==a && i!==b){seen[v]=1;queue.push(v)}
      }
    }
    return queue.length===nodes.length?[]:nodes.filter((_,i)=>!seen[i]);
  }
}

// Independent browser reference, also usable from a file: URL without a service.
function scan(nodes,edges,root){
  const lost=createWalk(nodes,edges,root);
  if(lost().length)throw Error("初始图中存在根不可达的节点。");
  const singles=edges.map((_,i)=>lost(i)), pairs=[],hits=edges.map(()=>0);
  const exposure=Object.fromEntries(nodes.map(v=>[v,0]));
  let safe=0;
  for(let i=0;i<edges.length;i++)for(let j=i+1;j<edges.length;j++){
    const absent=lost(i,j);
    if(!absent.length){safe++;continue}
    absent.forEach(v=>exposure[v]++);
    if(!singles[i].length && !singles[j].length){pairs.push([i,j]); hits[i]++;hits[j]++}
  }
  const singleSafe=singles.filter(list=>!list.length).length;
  return {singles,pairs,safe,exposure,hits,singleSafe,lost,
          r1:singleSafe/edges.length,r2:safe/pairCount(edges.length)};
}
function roleKey(){
  return roles.map(r=>'<span><i class="dot" style="background:'+palette[r][0]+'"></i>'+r+' '+palette[r][3]+'</span>').join("");
}
function graphSVG({nodes,edges,root="OBS1",off=[],deleted=[],added=[],removed=[],unreachable=[],focus="",picking=false,compact=false}){
  const n=nodes.length, rest=nodes.filter(v=>v!==root),count=rest.length;
  const center=[380,228], small=compact && n<16;
  const rx=compact?274:n>14?294:266,ry=compact?274:n>14?174:160;
  const box=compact?"54 -98 652 652":"0 0 760 456";
  const point=(i,grow=0)=>[center[0]+(rx+grow)*Math.sin(i*2*Math.PI/count),center[1]-(ry+grow)*Math.cos(i*2*Math.PI/count)];
  const base=count%2===0?.5:0, coords=new Map([[root,center]]);
  rest.forEach((v,i)=>coords.set(v,point(i+base)));
  const nodeW=compact&&n<=23?66:n>24?42:n>15?53:60, nodeH=compact&&n<=23?38:n>24?22:n>15?27:31;
  const attributes=v=>v===root?[70,37]:[nodeW,nodeH];
  const colors={normal:"#63848b",broadcast:"#789a9e",hot:"#c15035",fresh:"#00856d",focus:"#075c59",ghost:"#c2836d"};
  let result='<svg id="graph-svg" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="'+n+' 个节点的有向通信图" viewBox="'+box+'"><defs>';
  for(const [name,color] of Object.entries(colors)){
    result+='<marker id="arrow-'+name+'" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse" markerUnits="userSpaceOnUse"><path d="M0 0 L10 5 L0 10 L2 5 Z" fill="'+color+'"/></marker>';
  }
  result+='</defs>';
  let offset=0;
  for(const r of roles){
    const size=rest.filter(v=>v.startsWith(r)).length;
    if(size){
      let d="";
      for(let j=0;j<=size*10;j++){
        const [x,y]=point(offset+base-.38+(size-.24)*j/(size*10),34);
        d+=(j?" L":"M")+x.toFixed(2)+" "+y.toFixed(2);
      }
      result+='<path d="'+d+'" fill="none" stroke="'+palette[r][0]+'" stroke-width="3" opacity=".38" stroke-linecap="round"/>';
    }
    offset+=size;
  }
  const lookup=new Set(edges.map(key)),exits=new Set(removed.map(key)),fresh=new Set(added.map(key));
  const broken=new Set(off), dead=new Set(unreachable), gone=new Set(deleted);
  const lines=[...edges,...removed.filter(e=>!lookup.has(key(e)))].map((e,i)=>{
    const [u,v]=e;
    const selected=focus && (focus===u||focus===v);
    const type=broken.has(i)?"hot":exits.has(key(e))?"ghost":fresh.has(key(e))?"fresh":selected?"focus":u===root?"broadcast":"normal";
    return {u,v,i,selected,type,order:({broadcast:0,normal:1,ghost:2,focus:3,fresh:4,hot:5})[type]};
  }).sort((a,b)=>a.order-b.order);
  for(const {u,v,i,selected,type} of lines){
    const a=coords.get(u),b=coords.get(v);
    if(!a||!b)continue;
    const dx=b[0]-a[0],dy=b[1]-a[1],dist=Math.hypot(dx,dy);
    let bend=0;
    if(lookup.has(key([v,u])))bend=Math.min(49,Math.max(23,dist*.22));
    else if(u!==root && v!==root)bend=dist>rx*1.35?(dy>0?84:-84):dist*.085;
    const guide=d=>[(a[0]+b[0])/2-dy/dist*d,(a[1]+b[1])/2+dx/dist*d];
    if(u!==root && v!==root){
      const reciprocal=lookup.has(key([v,u]));
      const options=reciprocal?[bend,42,62,88,110,144]:[bend,-bend,0,38,-38,63,-63,94,-94,128,-128];
      let best=Infinity;
      for(const offset of options){
        const c=guide(offset);
        let penalty=Math.abs(offset)*.085;
        for(let k=1;k<20;k++){
          const t=k/20;
          const x=a[0]*(1-t)**2+c[0]*2*(1-t)*t+b[0]*t*t;
          const y=a[1]*(1-t)**2+c[1]*2*(1-t)*t+b[1]*t*t;
          if(((x-center[0])/(rx+32))**2+((y-center[1])/(ry+32))**2>1)penalty+=20;
          for(const [v0,pt] of coords)if(v0!==u&&v0!==v){
            const [w,h]=attributes(v0);
            const gap=Math.max(Math.abs(pt[0]-x)-w/2,Math.abs(pt[1]-y)-h/2);
            if(gap<6)penalty+=(6-gap)*6;
          }
          if(penalty>=best)break;
        }
        if(penalty<best){best=penalty;bend=offset}
      }
    }
    const control=guide(bend);
    // Locate the intersection with each node on the actual Bézier curve.
    function curve(t){return [0,1].map(j=>a[j]*(1-t)**2+control[j]*2*(1-t)*t+b[j]*t*t)}
    function stop(v,from){
      const origin=coords.get(v),[width,height]=attributes(v);
      let lo=from,hi=1-from;
      for(let z=0;z<13;z++){
        const t=(lo+hi)/2,[x,y]=curve(t);
        if(Math.abs(x-origin[0])<width/2+2 && Math.abs(y-origin[1])<height/2+2)lo=t;
        else hi=t;
      }
      return hi;
    }
    const t0=stop(u,0),t1=stop(v,1);
    const s=curve(t0),f=curve(t1);
    const q=s.map((x,k)=>x+(t1-t0)*((1-t0)*(control[k]-a[k])+t0*(b[k]-control[k])));
    const d="M"+s.join(",")+" Q"+q.join(",")+" "+f.join(",");
    const alpha=focus&&!selected?.09:type==="broadcast"?.62:type==="normal"?.79:type==="ghost"?.7:1;
    const strong=type==="fresh"||type==="hot"||selected, dotted=type==="hot"||type==="ghost";
    const attr=picking&&i<edges.length?' data-act="fail" data-i="'+i+'"':'';
    result+='<g class="edge-row"'+attr+' opacity="'+alpha+'"><title>'+u+' → '+v+(dotted?" · 已断开":"")+'</title>';
    result+='<path class="edge" d="'+d+'" stroke="'+colors[type]+'" stroke-width="'+(strong?2.7:type==="broadcast"?1.35:1.6)+'" '+(dotted?'stroke-dasharray="6,5"':'')+' marker-end="url(#arrow-'+type+')"/>';
    if(attr)result+='<path class="target" d="'+d+'"/>';
    if(type==="hot"){
      const [x,y]=curve(.56);
      result+='<circle cx="'+x+'" cy="'+y+'" r="9" fill="white" stroke="'+colors.hot+'"/><path d="M'+(x-3)+','+(y-3)+'l6 6m-6 0l6 -6" stroke="'+colors.hot+'" stroke-width="2"/>';
    }
    result+='</g>';
  }
  for(const v of nodes){
    const [x,y]=coords.get(v),[w,h]=attributes(v),role=v.slice(0,3);
    const [border,fill,text]=palette[role],inactive=dead.has(v)||gone.has(v);
    const rootNode=v===root,hot=focus===v;
    const bg=inactive?"#fff0ea":rootNode?"#103f43":hot?border:fill;
    const ink=inactive?"#ad4128":rootNode||hot?"#fff":text;
    const outline=inactive?"#d8664f":rootNode?"#103f43":border;
    result+='<g class="node" data-act="focus" data-node="'+v+'" tabindex="0" role="button" aria-label="查看 '+v+' 的关联边" transform="translate('+x+' '+y+')"><title>'+v+' · '+palette[role][3]+(rootNode?" · 根节点":"")+'</title>';
    if(rootNode||hot||inactive)result+='<rect x="'+(-w/2-5)+'" y="'+(-h/2-5)+'" width="'+(w+10)+'" height="'+(h+10)+'" rx="12" fill="none" stroke="'+outline+'" stroke-width="2.5" opacity=".25"/>';
    result+='<rect x="'+(-w/2)+'" y="'+(-h/2)+'" width="'+w+'" height="'+h+'" rx="8" stroke="'+outline+'" stroke-width="1.5" fill="'+bg+'"/>';
    result+='<text text-anchor="middle" dominant-baseline="central" fill="'+ink+'" font-size="'+(compact&&n<=23?18:rootNode?16:n>24?11:n>15?14:15)+'" '+(gone.has(v)?'text-decoration="line-through"':'')+'>'+v+'</text></g>';
  }
  return result+"</svg>";
}
