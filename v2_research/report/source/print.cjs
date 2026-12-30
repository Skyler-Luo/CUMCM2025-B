// Headless print, and fail if any physical page crosses its footer.
const fs = require("node:fs");
const path = require("node:path");
const {pathToFileURL} = require("node:url");
const {chromium} = require("playwright");
(async () => {
  const executablePath = [process.env.CHROME_PATH,
    "C:/Program Files/Google/Chrome/Application/chrome.exe",
    "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe"
  ].find(f => f && fs.existsSync(f));
  const browser = await chromium.launch({executablePath, headless:true});
  try {
    const page = await browser.newPage();
    await page.emulateMedia({media:"print"});
    await page.goto(pathToFileURL(path.join(__dirname,"index.html")).href);
    const audit = await page.evaluate(async () => {
      await document.fonts.ready;
      await Promise.all(Array.from(document.images,i=>i.decode()));
      return Array.from(document.querySelectorAll("article"), (a, i) => ({
        page:i+1,
        gap:Math.floor(a.querySelector("footer").getBoundingClientRect().top -
                      a.querySelector("main").getBoundingClientRect().bottom),
        overflow:Math.max(...Array.from(a.querySelectorAll("main,main p,table,div.eq"), e=>e.scrollWidth-e.clientWidth))
      }));
    });
    console.table(audit);
    if(audit.some(a=>a.overflow>2 || a.gap<7)) throw Error("Adjust page layout.");
    await page.pdf({path:path.join(__dirname,"..","analysis.pdf"),format:"A4",
      printBackground:true,preferCSSPageSize:true,tagged:true,outline:true});
  } finally {
    await browser.close();
  }
})().catch(err => { console.error(err); process.exitCode = 1; });
