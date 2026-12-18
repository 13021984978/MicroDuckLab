// Checks the lab's language switch end to end: Chinese by default, English
// after one click, Chinese again after the next.
import { chromium } from "playwright";

const URL = process.argv[2];
const browser = await chromium.launch({ args: ["--use-gl=swiftshader", "--enable-unsafe-swiftshader"] });
const page = await browser.newPage({ viewport: { width: 1280, height: 800 } });
const errors = [];
page.on("pageerror", (e) => errors.push(e.message));

await page.goto(URL, { waitUntil: "domcontentloaded", timeout: 120000 });
await page.waitForTimeout(15000);

const cjk = (text) => (text.match(/[\u4e00-\u9fa5]/g) || []).length;
const read = async () => (await page.evaluate(() => document.body.innerText || "")).slice(0, 500);

const first = await read();
const toggle = page.getByRole("button", { name: /切换到 English|切换到中文/ });
await toggle.click();
await page.waitForTimeout(1500);
const second = await read();
await toggle.click();
await page.waitForTimeout(1500);
const third = await read();

console.log(JSON.stringify({
  zh_first: { cjk: cjk(first), sample: first.slice(0, 160) },
  en_after_click: { cjk: cjk(second), sample: second.slice(0, 160) },
  zh_again: { cjk: cjk(third), sample: third.slice(0, 160) },
  pageerrors: errors,
}, null, 1));
await browser.close();