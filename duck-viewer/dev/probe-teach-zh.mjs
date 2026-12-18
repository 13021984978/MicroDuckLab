// Opens the 🎓 teach panel in Chinese and reports how much of it is translated.
import { chromium } from "playwright";

const URL = process.argv[2];
const browser = await chromium.launch({ args: ["--use-gl=swiftshader", "--enable-unsafe-swiftshader"] });
const page = await browser.newPage({ viewport: { width: 1600, height: 1000 } });
await page.addInitScript(() => localStorage.setItem("ducklab-lang", "zh"));
await page.goto(URL, { waitUntil: "domcontentloaded", timeout: 120000 });
await page.waitForTimeout(16000);

const teach = page.locator("button", { hasText: "teach" }).first();
if (await teach.count()) {
  await teach.click({ timeout: 5000 }).catch(() => {});
  await page.waitForTimeout(4000);
}

const stats = await page.evaluate(() => {
  const parts = [];
  const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
  while (walker.nextNode()) {
    const t = (walker.currentNode.nodeValue || "").trim();
    if (t.length > 1 && /[A-Za-z\u4e00-\u9fa5]/.test(t)) parts.push(t);
  }
  const all = parts.join(" ");
  const cjk = (all.match(/[\u4e00-\u9fa5]/g) || []).length;
  const words = (all.match(/[A-Za-z]{2,}/g) || []).length;
  const englishLeft = parts.filter((t) => /[A-Za-z]{3,}/.test(t) && !/[\u4e00-\u9fa5]/.test(t)).slice(0, 12);
  return { cjk, englishWords: words, englishLeft, sample: all.slice(0, 260) };
});
console.log(JSON.stringify(stats, null, 1));
await browser.close();