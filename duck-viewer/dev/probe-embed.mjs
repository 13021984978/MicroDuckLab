// Opens the studio's Duck lab page and reports whether the embedded viewer
// actually loaded (and in which language), instead of relying on the browser.
import { chromium } from "playwright";

const URL = process.argv[2];
const browser = await chromium.launch({ args: ["--use-gl=swiftshader", "--enable-unsafe-swiftshader"] });
const page = await browser.newPage({ viewport: { width: 1500, height: 950 } });
const blocked = [];
page.on("console", (m) => {
  if (/refused|blocked|frame-ancestors|X-Frame|CSP/i.test(m.text())) blocked.push(m.text());
});

await page.goto(URL, { waitUntil: "domcontentloaded", timeout: 120000 });
await page.waitForTimeout(12000);

const frames = [];
for (const frame of page.frames()) {
  const url = frame.url();
  if (url === "about:blank") continue;
  const text = await frame.evaluate(() => document.body?.innerText?.slice(0, 300) || "").catch(() => "");
  const canvas = await frame.evaluate(() => document.querySelectorAll("canvas").length).catch(() => 0);
  frames.push({ url: url.slice(0, 80), canvas, text });
}
console.log(JSON.stringify({ frames, blocked: blocked.slice(0, 4) }, null, 1));
await browser.close();