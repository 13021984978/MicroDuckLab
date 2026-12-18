import { chromium } from "playwright";
import { writeFileSync } from "node:fs";

const URL = process.argv[2];
const OUT = process.argv[3] || "/tmp/viewer-probe.png";

const browser = await chromium.launch({ args: ["--use-gl=swiftshader", "--enable-unsafe-swiftshader"] });
const page = await browser.newPage({ viewport: { width: 1280, height: 800 } });
const logs = [];
page.on("console", (m) => logs.push(`[${m.type()}] ${m.text()}`));
page.on("pageerror", (e) => logs.push(`[pageerror] ${e.message}`));
page.on("requestfailed", (r) => logs.push(`[requestfailed] ${r.url()} ${r.failure()?.errorText}`));

await page.goto(URL, { waitUntil: "domcontentloaded", timeout: 120000 });
await page.waitForTimeout(Number(process.argv[4] || 45000));

const state = await page.evaluate(() => {
  const canvas = document.querySelector("canvas");
  let painted = "no canvas";
  if (canvas) {
    const gl = canvas.getContext("webgl2") || canvas.getContext("webgl");
    painted = gl ? `gl ok ${canvas.width}x${canvas.height}` : "no gl context";
  }
  const res = performance.getEntriesByType("resource")
    .filter((r) => r.name.includes("/scene") || r.name.endsWith("/ws"))
    .map((r) => ({ url: r.name.slice(-40), ms: Math.round(r.duration), bytes: r.transferSize }));
  return {
    res,
    painted,
    canvases: document.querySelectorAll("canvas").length,
    bodyText: (document.body.innerText || "").slice(0, 400),
    bodyChildren: document.body.children.length,
  };
});

await page.screenshot({ path: OUT, fullPage: false });
writeFileSync("/tmp/viewer-console.log", logs.join("\n"));
console.log(JSON.stringify(state, null, 1));
console.log("--- console (last 40) ---");
console.log(logs.slice(-40).join("\n"));
await browser.close();