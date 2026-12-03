/* Browser checks for site/public: axe (serious/critical), no horizontal scroll at 375 and wider, 44px targets,
   no console errors, drawers open and expand/collapse work, deep links open their drawers, reduced motion, print.
   Usage: NODE_PATH=<dir with puppeteer> AXE=<axe.min.js> node site/check.js [--links]
   Screenshots go to $SHOTS (default /tmp/dae-shots), never into the repo. External requests are blocked. */
const http = require("http"), fs = require("fs"), path = require("path");
const puppeteer = require("puppeteer");
const PUB = path.join(__dirname, "public"), SHOTS = process.env.SHOTS || "/tmp/dae-shots";
const AXE = process.env.AXE || "/home/brendan/Claude_sandbox/HW_System_Design_Explorer/node_modules/axe-core/axe.min.js";
const MIME = { ".html": "text/html", ".js": "text/javascript", ".css": "text/css", ".json": "application/json", ".svg": "image/svg+xml", ".png": "image/png" };
fs.mkdirSync(SHOTS, { recursive: true });
const srv = http.createServer((q, r) => {
  let p = decodeURIComponent(q.url.split("?")[0]); if (p === "/") p = "/index.html";
  const f = path.join(PUB, p);
  if (!f.startsWith(PUB) || !fs.existsSync(f)) { r.writeHead(404); return r.end(); }
  r.writeHead(200, { "content-type": MIME[path.extname(f)] || "application/octet-stream" }); fs.createReadStream(f).pipe(r);
});
let fails = 0;
const bad = (m) => { fails++; console.log("FAIL", m); };
const wait = (ms) => new Promise((r) => setTimeout(r, ms));
(async () => {
  await new Promise((ok) => srv.listen(0, "127.0.0.1", ok));
  const base = "http://127.0.0.1:" + srv.address().port + "/";
  const browser = await puppeteer.launch({ executablePath: process.env.CHROME || "/usr/bin/google-chrome", headless: "new", args: ["--no-sandbox", "--font-render-hinting=none"] });
  const hook = (page, tag) => {
    page.on("console", (m) => { if (m.type() === "error") bad(tag + " console: " + m.text()); });
    page.on("pageerror", (e) => bad(tag + " page error: " + e.message));
    return page.setRequestInterception(true).then(() => page.on("request", (rq) => rq.url().startsWith(base) || rq.url().startsWith("data:") ? rq.continue() : (bad(tag + " external request blocked: " + rq.url()), rq.abort())));
  };
  for (const scheme of ["light", "dark"]) for (const [w, hgt] of [[375, 812], [1280, 900]]) {
    const tag = `${scheme}-${w}`;
    const page = await browser.newPage(); await page.setViewport({ width: w, height: hgt });
    await page.emulateMediaFeatures([{ name: "prefers-color-scheme", value: scheme }]);
    await hook(page, tag);
    await page.goto(base, { waitUntil: "load" });
    await page.screenshot({ path: `${SHOTS}/${tag}-top.png` });
    const closed = await page.evaluate(() => [document.documentElement.scrollWidth, window.innerWidth]);
    if (closed[0] > closed[1] + 1) bad(`${tag} horizontal scroll (drawers closed) ${closed[0]} > ${closed[1]}`);
    await page.evaluate(() => document.querySelectorAll("details").forEach((d) => { d.open = true; }));
    await wait(300);
    const sw = await page.evaluate(() => [document.documentElement.scrollWidth, window.innerWidth]);
    if (sw[0] > sw[1] + 1) bad(`${tag} horizontal scroll (all drawers open) ${sw[0]} > ${sw[1]}`);
    await page.addScriptTag({ content: fs.readFileSync(AXE, "utf8") });
    const ax = await page.evaluate(async () => (await axe.run(document, { resultTypes: ["violations"] })).violations.map((v) => ({ id: v.id, impact: v.impact, n: v.nodes.length, first: v.nodes[0].target.join(" ") })));
    ax.forEach((v) => { console.log(`  axe ${tag}: ${v.id} (${v.impact}) x${v.n} e.g. ${v.first}`); if (v.impact === "serious" || v.impact === "critical") bad(`${tag} axe ${v.id}`); });
    // 44px targets: buttons, nav links, summaries (links inside running text are exempt)
    const small = await page.evaluate((w) => [...document.querySelectorAll("button,summary,nav a")].filter((e) => { const b = e.getBoundingClientRect(); return b.width > 0 && (b.height < 43.5 || b.width < 43.5) && !(e.closest("nav") && w <= 760 && getComputedStyle(e.closest("nav")).display === "none"); }).map((e) => (e.id || e.tagName) + ":" + Math.round(e.getBoundingClientRect().width) + "x" + Math.round(e.getBoundingClientRect().height)), w);
    if (small.length) bad(`${tag} targets under 44px: ${small.slice(0, 6).join(", ")}`);
    const empty = await page.$$eval("svg.chart", (a) => a.filter((s) => { const b = s.getBoundingClientRect(); return b.width < 50 || b.height < 30; }).length);
    if (empty) bad(`${tag} ${empty} chart(s) have no size`);
    // Chrome refuses a full-page capture past ~16,384 px; with every drawer open the page is taller, so clip to the top 16,000 px.
    try { await page.screenshot({ path: `${SHOTS}/${tag}-open-full.png`, fullPage: true }); }
    catch (e) { await page.screenshot({ path: `${SHOTS}/${tag}-open-full.png`, clip: { x: 0, y: 0, width: w, height: 16000 }, captureBeyondViewport: true }); }
    await page.close();
  }
  {
    const page = await browser.newPage(); await page.setViewport({ width: 1280, height: 900 }); await hook(page, "controls");
    await page.goto(base, { waitUntil: "load" });
    const nd = await page.$$eval("details.drawer", (d) => d.length);
    console.log(`  ${nd} drawers`);
    if (nd < 40) bad(`expected at least 40 drawers, found ${nd}`);
    await page.click('button[data-open="#verification"]');
    if ((await page.$$eval("#verification details", (d) => d.filter((x) => !x.open).length)) !== 0) bad("Expand all left a drawer closed");
    await page.click('button[data-close="#verification"]');
    if ((await page.$$eval("#verification details", (d) => d.filter((x) => x.open).length)) !== 0) bad("Collapse all left a drawer open");
    // theme toggle
    await page.click("#theme");
    const th = await page.evaluate(() => document.documentElement.getAttribute("data-theme"));
    if (!th) bad("theme toggle did nothing");
    // deep links
    for (const hash of ["REQ-FUN-5", "DEC-06", "bug-D11", "change-record"]) {
      const p2 = await browser.newPage(); await p2.setViewport({ width: 375, height: 812 }); p2.on("pageerror", (e) => bad("deep link: " + e.message));
      await p2.goto(base + "#" + hash, { waitUntil: "load" }); await wait(700);
      const r = await p2.evaluate((id) => { const t = document.getElementById(id); if (!t) return null; let closed = 0; for (let n = t; n; n = n.parentElement) if (n.tagName === "DETAILS" && !n.open) closed++; return { closed }; }, hash);
      if (!r) bad(`deep link #${hash}: no such id`); else if (r.closed) bad(`deep link #${hash}: ${r.closed} ancestor drawer(s) closed`);
      await p2.close();
    }
    // print opens everything and restores
    await page.evaluate(() => { window.dispatchEvent(new Event("beforeprint")); });
    if ((await page.$$eval("details", (d) => d.filter((x) => !x.open).length)) !== 0) bad("beforeprint left a drawer closed");
    await page.evaluate(() => { window.dispatchEvent(new Event("afterprint")); });
    await page.close();
  }
  {
    const page = await browser.newPage(); await page.emulateMediaFeatures([{ name: "prefers-reduced-motion", value: "reduce" }]);
    await page.goto(base, { waitUntil: "load" });
    const sb = await page.evaluate(() => getComputedStyle(document.documentElement).scrollBehavior);
    if (sb !== "auto") bad("reduced motion: smooth scrolling still on: " + sb);
    await page.close();
  }
  if (process.argv.includes("--links")) {
    const html = fs.readFileSync(path.join(PUB, "index.html"), "utf8");
    const urls = [...new Set([...html.matchAll(/href="(https:[^"]+)"/g)].map((m) => m[1].replace(/#.*/, "")))];
    for (const u of urls) { try { const r = await fetch(u, { method: "HEAD", redirect: "follow" }); if (!r.ok) console.log(`  note: link ${u} -> ${r.status} (expected for a private repository)`); } catch (e) { console.log(`  note: link ${u}: ${e.message}`); } }
    console.log("looked at", urls.length, "links");
  }
  await browser.close(); srv.close();
  console.log(fails ? `${fails} failure(s)` : "all checks passed"); process.exit(fails ? 1 : 0);
})();
