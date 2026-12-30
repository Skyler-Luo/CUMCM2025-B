// Optional offline browser checks. Run with Node and Playwright installed.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const {pathToFileURL} = require("node:url");
const {chromium} = require("playwright");
const root = path.resolve(__dirname, "..");
const out = path.join(root, ".local", "browser");
const html = path.join(root, "v2_research", "interactive", "explore.html");
const csv = fs.readFileSync(path.join(root, "comparison", "results", "scores.csv"), "utf8").trim().split(/\r?\n/);
const cols = csv.shift().split(",");
const expected = csv.map(row => Object.fromEntries(row.split(",").map((v,i) => [cols[i],v])));
const exe = [process.env.CHROME_PATH, "C:/Program Files/Google/Chrome/Application/chrome.exe",
             "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe"].find(p=>p&&fs.existsSync(p));
fs.mkdirSync(out,{recursive:true});

async function checkLayout(page, name) {
  const diff = await page.evaluate(() => document.documentElement.scrollWidth - innerWidth);
  assert.ok(diff <= 1, name+" horizontal overflow "+diff);
  await page.screenshot({path:path.join(out, name+".png"),fullPage:true});
}

(async()=>{
  const browser = await chromium.launch({executablePath:exe,headless:true});
  try {
    const page = await browser.newPage({viewport:{width:1410,height:900},offline:true,acceptDownloads:true});
    const errors=[];
    page.on("pageerror",e=>errors.push(e.message));
    page.on("request",r=>{if(/^https?:/.test(r.url())) errors.push(r.url())});
    page.setDefaultTimeout(5000);
    await page.goto(pathToFileURL(html).href);
    await page.waitForFunction(()=>document.querySelector("#range").textContent.length>2);
    const text = id=>page.locator("#"+id).innerText();
    await checkLayout(page,"desktop");
    assert.equal(await text("dV2"),"3.4067");
    const chart = page.locator("#chart");
    const box=await chart.boundingBox();
    await chart.focus();await page.keyboard.press("ArrowRight");
    assert.ok((await text("value")).includes("实测"));
    await page.mouse.move(box.x+box.width*.25,box.y+80);
    await page.mouse.down();
    await page.mouse.move(box.x+box.width*.53,box.y+120,{steps:6});await page.mouse.up();
    assert.ok(parseFloat(await text("range"))>1750);
    await page.keyboard.press("Escape");
    assert.equal(await text("maeV2"),"0.509");
    const rail = await page.locator("#overview").boundingBox();
    await page.mouse.move(rail.x+rail.width*.2,rail.y+10);
    await page.mouse.down();await page.mouse.move(rail.x+rail.width*.4,rail.y+10);await page.mouse.up();
    assert.ok(Math.abs(parseFloat(await text("range"))-1120)<15);
    await page.locator("[data-line=ref]").click();
    assert.equal(await page.locator("[data-line=ref]").getAttribute("aria-pressed"),"false");
    await page.locator("[data-line=ref]").click();
    let checks=0;
    const models={paper:"paper",v1_native:"v1_native",v1:"v1",v2_single:"v2_single",passive:"passive",two:"v2_two"};
    for(let f=0;f<4;f++){
      const material=f<2?"SiC":"Si", angle=f%2?"15":"10";
      await page.locator("#files button").nth(f).click();
      for(const width of ["0","100","180"]){
        await page.selectOption("#kind",width);
        const opts=await page.locator("#ref option").evaluateAll(es=>es.map(e=>e.value));
        assert.equal(opts.length,width==="0"?(material==="Si"?6:5):4);
        for(const opt of opts){
          await page.selectOption("#ref",opt);
          for(const [model,part] of [[models[opt],"Ref"],["v2_multi","V2"]]){
            const target=expected.find(r=>r.material===material&&r.angle===angle&&r.width===width&&r.model===model);
            assert.ok(target, [material,width,angle,model].join(" "));
            for(const metric of ["mae","rmse"]){
              assert.ok(Math.abs(Number(await text(metric+part))-Number(target[metric]))<=.000501);
              checks++;
            }
          }
        }
      }
    }
    await page.selectOption("#ref","v1");
    await page.selectOption("#kind","100");
    const download=page.waitForEvent("download");
    await page.click("#download");
    const file=await download;
    const content=fs.readFileSync(await file.path(),"utf8").trim().split(/\r?\n/);
    assert.equal(content.length,7470);
    assert.equal(content.filter(row=>row.endsWith(",1")).length,7363);
    assert.match(file.suggestedFilename(),/Si_15_v1_cv100/);
    await page.setViewportSize({width:390,height:844});
    await page.locator("#files button").nth(1).click();
    await page.locator("#bands button").nth(1).click();
    await checkLayout(page,"mobile");
    await page.setViewportSize({width:768,height:1024});
    await page.selectOption("#kind","0");
    await page.locator("#files button").nth(2).click();
    await page.selectOption("#ref","paper");
    await checkLayout(page,"tablet");
    await page.setViewportSize({width:320,height:700});
    await checkLayout(page,"narrow");
    assert.deepEqual(errors,[]);
    console.log(checks+" error cells, 4 viewports, plot/overview zoom, keyboard and CSV passed.");
  } finally { await browser.close(); }
})().catch(err=>{console.error(err);process.exitCode=1;});
