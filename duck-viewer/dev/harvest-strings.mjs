// Dumps every text node the lab renders, so the Chinese phrase table can be
// built from what is actually on screen instead of guessed from source.
import { chromium } from "playwright";
import { writeFileSync } from "node:fs";

const URL = process.argv[2];
const browser = await chromium.launch({ args: ["--use-gl=swiftshader", "--enable-unsafe-swiftshader"] });
const page = await browser.newPage({ viewport: { width: 1440, height: 900 } });

// Start in English so the harvest sees the authored strings, not our own output.
await page.addInitScript(() => localStorage.setItem("ducklab-lang", "en"));
await page.goto(URL, { waitUntil: "domcontentloaded", timeout: 120000 });
await page.waitForTimeout(20000);

const harvest = () =>
  page.evaluate(() => {
    const out = new Set();
    const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
    while (walker.nextNode()) {
      const text = (walker.currentNode.nodeValue || "").trim();
      if (text && /[A-Za-z]/.test(text) && text.length < 90) out.add(text);
    }
    for (const el of document.querySelectorAll("[title],[aria-label],[placeholder]")) {
      for (const attr of ["title", "aria-label", "placeholder"]) {
        const value = el.getAttribute(attr);
        if (value && /[A-Za-z]/.test(value) && value.length < 90) out.add(value);
      }
    }
    return [...out];
  });

const seen = new Set(await harvest());
// Open the side panels: their labels only exist once mounted.
for (const name of ["policies", "teach", "shot", "animate", "controls", "record"]) {
  const button = page.getByRole("button", { name: new RegExp(name, "i") }).first();
  if (await button.count()) {
    await button.click({ timeout: 3000 }).catch(() => {});
    await page.waitForTimeout(2500);
    for (const text of await harvest()) seen.add(text);
    await button.click({ timeout: 3000 }).catch(() => {});
    await page.waitForTimeout(800);
  }
}

const list = [...seen].sort();
writeFileSync("/tmp/lab-strings.json", JSON.stringify(list, null, 1));
console.log(JSON.stringify({ count: list.length }, null, 1));
console.log(list.join("\n"));
await browser.close();