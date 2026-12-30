import { chromium } from "playwright-core";

const chapter = process.argv[2];
if (!chapter) throw new Error("usage: bun run walk <chapter path>");
const out = `.cache/walk/${chapter}`;
const server = Bun.serve({
  port: 0,
  async fetch(request) {
    const { pathname } = new URL(request.url);
    const file = Bun.file(`dist${pathname.replace(/\/$/, "/index.html")}`);
    return (await file.exists())
      ? new Response(file)
      : new Response("not found", { status: 404 });
  },
});
const site = process.env.URL ?? server.url.href;
const browser = await chromium.launch({ channel: "chrome" });
const problems: string[] = [];

async function walk(
  name: string,
  width: number,
  height: number,
  colorScheme: "light" | "dark",
) {
  const page = await browser.newPage({
    viewport: { width, height },
    colorScheme,
  });
  page.on("pageerror", (error) => problems.push(`${name}: ${error.message}`));
  page.on("response", (response) => {
    if (!response.ok())
      problems.push(`${name}: ${response.status()} for ${response.url()}`);
  });
  page.on("console", (message) => {
    if (message.type() === "error")
      problems.push(`${name}: ${message.text().split("\n")[0]}`);
  });
  await page.goto(`${site}${chapter}/`);
  await page.locator("section").filter({ visible: true }).first().waitFor();
  await page.waitForTimeout(1000);
  // Browsers cache files separately, so a new page could get an old script.
  if (await page.locator("script[src], link[rel=stylesheet]").count())
    problems.push(`${name}: script or styles are not inlined`);
  const count = await page.locator("section").count();
  for (let step = 1; step <= count; step++) {
    if (step > 1) await page.click("nav >> text=Next");
    await page.waitForFunction((n) => {
      const main = document.querySelector("main");
      const shown = document.querySelectorAll("section")[n - 1];
      return (
        shown.offsetParent && main && getComputedStyle(main).opacity === "1"
      );
    }, step);
    await page.waitForTimeout(200);
    const { title, blanks, wide, tall } = await page.evaluate(() => ({
      title: [...document.querySelectorAll("h1")].find((h) => h.offsetParent)
        ?.textContent,
      // A line ending in a colon promises something below it.
      blanks: [...document.querySelectorAll("section p")]
        .filter((p) => p.textContent?.trim().endsWith(":"))
        .filter((p) => {
          const next = p.nextElementSibling as HTMLElement | null;
          const filled =
            next?.innerText?.trim() ||
            [...(next?.querySelectorAll("*") ?? [])].some(
              (part) => part.getBoundingClientRect().height > 0,
            );
          return (p as HTMLElement).offsetParent && !filled;
        })
        .map((p) => p.textContent?.trim().slice(-40)),
      wide: document.documentElement.scrollWidth - innerWidth,
      tall: document.documentElement.scrollHeight - innerHeight,
    }));
    console.log(`${name} ${step}/${count} "${title}" scrolls ${tall}px`);
    if (!title) problems.push(`${name} ${step}: no visible heading`);
    for (const text of blanks)
      problems.push(`${name} ${step}: nothing shows after "${text}"`);
    if (wide > 0) problems.push(`${name} ${step}: ${wide}px too wide`);
    await page.screenshot({
      path: `${out}/${name}-${step}.png`,
      fullPage: true,
    });
  }
}

await Promise.all([
  walk("phone", 390, 844, "light"),
  walk("desktop", 1280, 800, "dark"),
]);
await browser.close();
server.stop(true);
for (const problem of problems) console.error(`PROBLEM ${problem}`);
console.log(`screenshots in ${out}`);
if (problems.length) process.exit(1);
