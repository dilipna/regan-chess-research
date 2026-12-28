// What a visitor does: plays the home page game (mouse, keyboard, phone), follows the header and home page links,
// and opens every page. Fails on crashes, console errors, failed requests or a finding that leads nowhere.
// Run after `npm run build`, with the site served at QA_BASE_URL (default http://127.0.0.1:3190).
import { chromium, devices } from "playwright";
import { mkdir, readFile } from "node:fs/promises";

const base = process.env.QA_BASE_URL || "http://127.0.0.1:3190";
const shots = process.env.SHOTS || "../../outputs/visitor-journey";
await mkdir(shots, { recursive: true });
const problems = [];
const note = (where, what) => problems.push(`${where}: ${what}`);
const browser = await chromium.launch({ channel: "chrome", headless: true });

async function session(name, options) {
  const context = await browser.newContext(options);
  const page = await context.newPage();
  // Next.js preloads a linked page's stylesheet ahead of time; Chrome sometimes remarks that it went unused.
  page.on("console", (m) => { if (["error", "warning"].includes(m.type()) && !m.text().includes("was preloaded using link preload")) note(`${name} ${new URL(page.url()).pathname}`, `console ${m.type()}: ${m.text().slice(0, 200)}`); });
  page.on("pageerror", (e) => note(`${name} ${new URL(page.url()).pathname}`, `crash: ${e.message.slice(0, 200)}`));
  page.on("response", (r) => { if (r.status() >= 400) note(name, `HTTP ${r.status()} ${r.url()}`); });
  return { context, page };
}

async function playSet(page, name, press) {
  for (let i = 1; i <= 8; i++) {
    const status = page.getByText(new RegExp(`Position ${i} of 8`));
    if (!(await status.isVisible())) { note(name, `position ${i} not shown`); return; }
    const options = page.getByRole("group", { name: "Which move did the human play?" }).getByRole("button");
    if ((await options.count()) !== 2) note(name, `position ${i}: ${await options.count()} choices`);
    await press(options.nth(i % 2));
    if (!(await page.getByText(/^(Correct\.|That was the engine\.)/).isVisible())) note(name, `position ${i}: no feedback after choosing`);
    if (!(await options.first().isDisabled())) note(name, `position ${i}: could answer twice`);
    if (i < 8) await press(page.getByRole("button", { name: "Next position" }));
  }
  if (!(await page.getByText(/Final score: you \d/).isVisible())) note(name, "no final score");
}

// 1. desktop visitor: the game, twice, then a second set
{
  const { context, page } = await session("desktop", { viewport: { width: 1440, height: 900 } });
  await page.goto(base + "/", { waitUntil: "networkidle" });
  await page.screenshot({ path: `${shots}/home-first-screen.png` });
  const squares = await page.locator("#spot-board [data-square], [id^=spot] [data-square]").count();
  if (squares !== 64) note("desktop /", `board has ${squares} squares`);
  await playSet(page, "desktop", (l) => l.click());
  await page.screenshot({ path: `${shots}/home-after-eight.png` });
  await page.getByRole("button", { name: "Play another eight" }).click();
  await playSet(page, "desktop second set", (l) => l.click());
  await page.getByRole("button", { name: "Play another eight" }).click();
  if (!(await page.getByText(/Position 1 of 8/).isVisible())) note("desktop /", "third set did not start");
  await context.close();
}
// 2. keyboard only
{
  const { context, page } = await session("keyboard", { viewport: { width: 1280, height: 800 } });
  await page.goto(base + "/", { waitUntil: "networkidle" });
  await playSet(page, "keyboard", async (l) => { await l.focus(); await page.keyboard.press("Enter"); });
  await context.close();
}
// 3. phone
{
  const { context, page } = await session("phone", { ...devices["Pixel 7"] });
  await page.goto(base + "/", { waitUntil: "networkidle" });
  await page.screenshot({ path: `${shots}/phone-first-screen.png` });
  await playSet(page, "phone", (l) => l.tap());
  await page.screenshot({ path: `${shots}/phone-home-full.png`, fullPage: true });
  await context.close();
}
// 4. header links and the home page's own links, clicked
{
  const { context, page } = await session("links", { viewport: { width: 1440, height: 900 } });
  await page.goto(base + "/", { waitUntil: "networkidle" });
  const header = await page.locator("header nav a[href^='/']").evaluateAll((a) => [...new Set(a.map((x) => x.getAttribute("href")))]);
  console.log("header links:", header.join(" "));
  for (const href of header) {
    await page.goto(base + "/", { waitUntil: "networkidle" });
    await page.locator(`header nav a[href='${href}']`).first().click();
    await page.waitForURL((u) => u.pathname === href.split("#")[0], { timeout: 15000 }).catch(() => note("links", `clicking ${href} did not navigate`));
    await page.waitForLoadState("networkidle");
    if ((await page.locator("h1").count()) !== 1) note("links", `${href} has no single heading`);
    await page.screenshot({ path: `${shots}/nav${href.replaceAll("/", "_")}.png` });
  }
  await page.goto(base + "/", { waitUntil: "networkidle" });
  await page.getByRole("link", { name: "See it layer by layer" }).click();
  await page.waitForURL("**/latent/recall");
  if (!(await page.getByRole("heading", { name: /drops at 8B/ }).isVisible())) note("links", "recall page does not show the size comparison");
  await page.goto(base + "/", { waitUntil: "networkidle" });
  const outside = await page.locator("a[href^='http']").evaluateAll((a) => [...new Set(a.map((x) => x.href))]);
  for (const url of outside) {
    const r = await context.request.get(url).catch((e) => ({ status: () => e.message }));
    if (r.status() !== 200 && r.status() !== 429) note("home outside link", `${r.status()} ${url}`); // 429: the other site is rate limiting us
  }
  console.log("outside links checked:", outside.length);
  await context.close();
}
// 5. every page: console errors and failed requests are collected by the session
{
  const { context, page } = await session("all-pages", { viewport: { width: 1440, height: 900 } });
  const manifest = JSON.parse(await readFile(".next/prerender-manifest.json", "utf8"));
  const routes = Object.keys(manifest.routes).filter((r) => !r.startsWith("/_") && !/\.(txt|xml|svg|ico|png|jpg)$/.test(r));
  for (const route of routes) await page.goto(base + route, { waitUntil: "networkidle" });
  console.log("pages opened:", routes.length);
  await context.close();
}
await browser.close();
console.log(problems.length ? `PROBLEMS (${problems.length}):\n` + [...new Set(problems)].join("\n") : "NO PROBLEMS FOUND");
if (problems.length) process.exitCode = 1;
