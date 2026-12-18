// Harvests the 🎓 teach panel's own strings: that panel only exists once it is
// opened, so a page-level dump misses most of it.
import { chromium } from "playwright";
import { writeFileSync } from "node:fs";

const URL = process.argv[2];
const browser = await chromium.launch({ args: ["--use-gl=swiftshader", "--enable-unsafe-swiftshader"] });
const page = await browser.newPage({ viewport: { width: 1600, height: 1000 } });
await page.addInitScript(() => localStorage.setItem("ducklab-lang", "en"));
await page.goto(URL, { waitUntil: "domcontentloaded", timeout: 120000 });
await page.waitForTimeout(18000);

const dump = () =>
  page.evaluate(() => {
    const out = new Set();
    const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
    while (walker.nextNode()) {
      const text = (walker.currentNode.nodeValue || "").trim();
      if (text && /[A-Za-z]/.test(text) && text.length < 120) out.add(text);
    }
    for (const el of document.querySelectorAll("[title],[aria-label],[placeholder]")) {
      for (const attr of ["title", "aria-label", "placeholder"]) {
        const value = el.getAttribute(attr);
        if (value && /[A-Za-z]/.test(value) && value.length < 120) out.add(value);
      }
    }
    return [...out];
  });

const seen = new Set();
const openPanel = async (label) => {
  const button = page.locator("button", { hasText: label }).first();
  if (await button.count()) {
    await button.click({ timeout: 4000 }).catch(() => {});
    await page.waitForTimeout(3000);
    for (const text of await dump()) seen.add(text);
    return true;
  }
  return false;
};

await openPanel("teach");
// The panel's inner tabs (suggestions, recipe, settings) hold further strings.
for (const label of ["suggestions", "recipe", "settings", "start training", "practice"]) {
  const tab = page.locator("button", { hasText: new RegExp(label, "i") }).first();
  if (await tab.count()) {
    await tab.click({ timeout: 3000 }).catch(() => {});
    await page.waitForTimeout(2000);
    for (const text of await dump()) seen.add(text);
  }
}

const list = [...seen].sort();
writeFileSync("/tmp/lab-teach-strings.json", JSON.stringify(list, null, 1));
console.log(JSON.stringify({ count: list.length }, null, 1));
console.log(list.join("\n"));
await browser.close();