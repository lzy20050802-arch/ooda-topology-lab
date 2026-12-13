// Optional browser smoke suite. Requires Playwright and a Chromium browser.
// Usage: node studio/check.cjs [screenshots-folder] [localhost-url]
const { chromium }=require("playwright");
const { strict: assert }=require("node:assert");
const path=require("node:path");
const { pathToFileURL }=require("node:url");
const fs=require("node:fs");

async function check(){
  const dir=path.resolve(process.argv[2]||"outputs/browser");
  fs.mkdirSync(dir,{recursive:true});
  const browser=await chromium.launch({headless:true,...(process.env.EDGE?{channel:"msedge"}:{})});
  const errors=[];
  try{
    const p=await browser.newPage({viewport:{width:1280,height:886},acceptDownloads:true});
    p.on("pageerror",err=>errors.push(String(err)));
    const click=async act=>p.locator('[data-act="'+act+'"]').first().click();
    const snap=async name=>p.screenshot({path:path.join(dir,name+".png")});
    const url=pathToFileURL(path.resolve(__dirname,"..","Workbench.html")).href;
    await p.goto(url);
    await snap("generate");
    await click("capacity");
    await click("capacityDemo");
    await snap("capacity");
    assert.equal(await p.locator("#feasible-values").textContent(),"15");
    assert.equal(await p.evaluate(()=>planner.minimum_edges),15);
    await p.locator("button.budget-cell[data-i='15']").click();
    assert.equal(await p.evaluate(()=>planner.selected),15);
    await p.locator("dialog [data-act=close]").click();
    const budgetChecks=await p.evaluate(()=>{
      let total=0;
      for(const task of Object.keys(tasks)){
        let configurations=0,feasible_configurations=0,non_contiguous=0,feasible_budgets=0,budgets=0;
        for(let i=0;i<=5;i++)for(let j=1;j<=5;j++)for(let k=1;k<=5;k++)for(let l=1;l<=5;l++){
          const values=capacitySeries([i,j,k,l],task);
          const costs=values.filter(v=>v.families>=4).map(v=>v.edges);
          configurations++;
          budgets+=values.length;
          feasible_budgets+=costs.length;
          if(costs.length)feasible_configurations++;
          if(costs.length&&costs.at(-1)-costs[0]+1>costs.length)non_contiguous++;
        }
        for(const [prop,v] of Object.entries({configurations,feasible_configurations,non_contiguous,feasible_budgets,budgets})){
          if(summary.capacity.by_task[task][prop]!==v)throw Error("Capacity mismatch "+task+" "+prop);
        }
        total+=budgets;
      }
      return total;
    });
    assert.equal(budgetChecks,71250);
    assert.equal(await p.locator(".node").count(),21);
    const stats=await p.evaluate(()=>{
      let strict=0,edited=0,graphs=0,proofs=0;
      for(const family of [false,true])for(let i=0;i<data.generation.length;i++){
        state.family=family;
        setRun(i);
        for(let j=0;j<currentRun().rows.length;j++){
          state.index=j;
          const r=currentRun(), row=rowOf(r),a=inspection();
          if(a.r1!==row.R1||a.r2!==row.certificate.R2)throw Error("R1/R2");
          render();strict++;
          if(document.querySelectorAll(".node").length!==a.nodes.length ||
             document.querySelectorAll(".edge").length!==r.m ||
             main.innerHTML.includes("NaN"))throw Error("Bad generation render");
        }
      }
      state.family=false;
      state.page="repair";
      for(let i=0;i<data.recovery.length;i++){
        changeCase(i);const s=currentCase();proofs+=s.proofs.length;
        if(!s.rows.length){render();continue}
        for(let j=0;j<s.rows.length;j++){
          state.choice=j;
          const r=s.rows[j];
          if(r.add.length+r.remove.length!==r.cost)throw Error("Bad cost");
          for(const compare of ["after","before","diff"]){
            state.compare=compare;render();graphs++;
            if(main.innerHTML.includes("NaN")||main.innerText.includes("undefined"))throw Error("Bad recovery render");
          }
          edited++;
        }
      }
      state.page="generate";changeCase(5);setRun(30);render();
      return {strict,edited,graphs,proofs};
    });
    console.log(stats);assert.equal(stats.strict,360);
    await click("inspect");
    await p.waitForSelector('[data-act="reset"]');
    assert.equal(await p.locator(".chip.red").count(),2);
    await snap("outages");
    await click("quickRepair");
    await snap("quick");
    assert.match(await p.locator("dialog").innerText(),/最少改动/);
    await p.locator("dialog [data-act=close]").click();
    await click("reset");
    await click("pick");
    await p.locator("dialog [data-act=fail]").first().click();
    assert.equal(await p.locator(".chip.red").count(),1);
    await p.click("nav a[href='#repair']");
    await p.waitForSelector("#scenario");
    await snap("repair");
    await click("proof");
    await snap("proof");
    await p.locator("dialog [data-act=root]").click();
    await click("budget");
    await snap("curve");
    assert.match(await p.locator("dialog").innerText(),/8 条就是最低成本/);
    await click("less");
    assert.match(await p.locator("#readout").innerText(),/78.26%/);
    await click("barGraph");
    assert.match(await p.locator("dialog").innerText(),/18 . 23/);
    await p.locator("dialog [data-act=budget]").click();
    await click("adopt");
    assert.match(await p.locator(".metric-panel").innerText(),/已证最优/);
    await snap("optimum");
    await p.selectOption("#scenario","16");
    assert.match(await p.locator("main").innerText(),/无法恢复/);
    await p.click("nav a[href='#results']");
    await p.waitForSelector("#taskFilter");
    await p.selectOption("#taskFilter","robust");
    assert.equal(await p.locator(".scroll tbody tr").count(),39);
    await snap("results");
    await click("runFromChart");
    await p.waitForSelector("#candidate");
    await p.selectOption("#condition","2");
    await p.selectOption("#candidate","3");
    await snap("fourth");
    assert.equal(await p.locator("#family-count").textContent(),"2");
    await click("byFamily");
    assert.equal(await p.locator("#family-count").textContent(),"4");
    await snap("families");
    await click("familyHelp");
    assert.match(await p.locator("dialog").innerText(),/对应 1 种结构/);
    await p.locator("dialog [data-act=close]").click();
    await click("byLabel");
    await p.selectOption("#candidate","3");
    const download=p.waitForEvent("download");
    await click("export");
    const file=await download;
    const graph=JSON.parse(fs.readFileSync(await file.path(),"utf8"));
    assert.equal(graph.edges.length,17);
    await p.selectOption("#condition","5");
    await p.setViewportSize({width:375,height:850});
    for(const name of ["generate","outages","repair","results"]){
      await p.locator("nav a[href='#"+name+"']").click();
      await p.waitForFunction(n=>state.page===n,name);
      assert.equal(await p.evaluate(()=>document.documentElement.scrollWidth),375,name+" overflow");
      if(name==="generate"){
        await click("capacity");
        await click("capacityDemo");
        assert.ok(await p.locator("dialog").evaluate(d=>d.scrollWidth<=d.clientWidth));
        await snap("phone-capacity");
        await p.locator("dialog [data-act=close]").click();
      }
      if(name==="repair"){
        await p.selectOption("#scenario","5");
        await click("budget");
        assert.ok(await p.locator("dialog").evaluate(d=>d.scrollWidth<=d.clientWidth));
        await snap("phone-curve");
        await p.locator("dialog [data-act=close]").click();
      }
      await snap("phone-"+name);
    }
    if(process.argv[3]){
      await p.setViewportSize({width:1200,height:900});
      await p.goto(process.argv[3]);
      await p.waitForFunction(()=>state.live);
      await click("parameters");
      const fields=p.locator("input[name=role]");
      for(let j=0;j<4;j++)await fields.nth(j).fill("2");
      await p.fill("input[name=edges]","10");
      await p.fill("input[name=target]","3");
      await p.locator("form button").click();
      await p.waitForFunction(()=>state.custom?.m===10);
      await snap("live");
      await click("inspect");await p.waitForSelector("[data-act=reset]");
      if(!await p.locator(".chip.red").count()){
        await click("pick");await p.locator("dialog [data-act=fail]").first().click();
      }
      await click("recoverCurrent");await p.waitForFunction(()=>state.customCase!==null);
      assert.equal(await p.evaluate(()=>currentCase().original_edges.length),10);
      await snap("live-repair");
      await click("budget");
      await p.waitForFunction(()=>document.querySelector("#readout")!==null);
      assert.match(await p.locator("dialog").innerText(),/高鲁棒专项/);
      await snap("live-curve");
      await p.locator("dialog [data-act=close]").click();
      await p.click("nav a[href='#generate']");
      await click("parameters");
      await p.selectOption("select[name=mode]","families");
      const ff=p.locator("input[name=role]");
      for(let j=0;j<4;j++)await ff.nth(j).fill(String([3,3,2,2][j]));
      await p.fill("input[name=edges]","17");
      await p.fill("input[name=target]","8");
      await p.locator("form button").click();
      await p.waitForFunction(()=>state.custom?.plan?.engine==="role_isomorphism");
      assert.equal(await p.locator("#family-count").textContent(),"7");
      await snap("live-shortage");
      await click("capacity");
      await p.locator("button.budget-cell[data-i='15']").click();
      await click("runBudget");
      await p.waitForFunction(()=>state.custom?.m===15 && state.custom?.rows.length===8);
      assert.equal(await p.locator("#family-count").textContent(),"8");
      await snap("live-filled");
    }
    assert.deepEqual(errors,[]);
    console.log("Browser checks passed");
  } finally {await browser.close()}
}
check().catch(e=>{console.error(e);process.exitCode=1});
