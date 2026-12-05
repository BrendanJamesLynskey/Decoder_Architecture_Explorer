/* Browser checks for site/public (every page): axe (serious/critical), no horizontal scroll at 375 and 1280 with
   drawers closed and open, 44px targets, no console errors, light and dark; drawers, expand/collapse, theme toggle,
   deep links across pages, print, reduced motion. Lever pages: every animation plays, steps, scrubs and resets, and
   its frames match the Python model (site/tests/expected.json) at several key frames; every calculator matches the
   Python model at three or more points; with reduced motion nothing plays by itself.
   Usage: NODE_PATH=<dir with puppeteer> AXE=<axe.min.js> node site/check.js [--links]
   Screenshots go to $SHOTS (default /tmp/dae-shots), never into the repo. External requests are blocked. */
const http = require("http"), fs = require("fs"), path = require("path");
const puppeteer = require("puppeteer");
const PUB = path.join(__dirname, "public"), SHOTS = process.env.SHOTS || "/tmp/dae-shots";
const AXE = process.env.AXE || "/home/brendan/Claude_sandbox/HW_System_Design_Explorer/node_modules/axe-core/axe.min.js";
const EXP = JSON.parse(fs.readFileSync(path.join(__dirname, "tests", "expected.json"), "utf8"));
const MIME = { ".html": "text/html", ".js": "text/javascript", ".css": "text/css", ".json": "application/json", ".svg": "image/svg+xml", ".png": "image/png" };
fs.mkdirSync(SHOTS, { recursive: true });
const srv = http.createServer((q, r) => {
  let p = decodeURIComponent(q.url.split("?")[0].split("#")[0]); if (p === "/") p = "/index.html";
  let f = path.join(PUB, p);
  if (f.startsWith(PUB) && !fs.existsSync(f) && fs.existsSync(f + ".html")) f += ".html";     // cleanUrls, as on Vercel
  if (!f.startsWith(PUB) || !fs.existsSync(f) || fs.statSync(f).isDirectory()) { r.writeHead(404); return r.end(); }
  r.writeHead(200, { "content-type": MIME[path.extname(f)] || "application/octet-stream" }); fs.createReadStream(f).pipe(r);
});
const LEVERS = fs.readdirSync(path.join(PUB, "levers")).map((f) => "/levers/" + f.replace(/\.html$/, ""));
const FULL = ["/levers/prefix-reuse", "/levers/park-resume", "/levers/token-mask"];
const MAIN = ["/", "/method", "/instrument", "/decisions", "/what-pays", "/gpu-check", "/hardware", "/architect", "/approaches", "/proposals", "/techniques", "/questions", "/references"].concat(FULL);
let fails = 0;
const bad = (m) => { fails++; console.log("FAIL", m); };
const wait = (ms) => new Promise((r) => setTimeout(r, ms));
const close = (a, b) => Math.abs(a - b) <= 1e-9 * Math.max(1, Math.abs(b));
const tagOf = (u) => (u === "/" ? "home" : u.slice(1).replace(/\//g, "_"));
(async () => {
  await new Promise((ok) => srv.listen(0, "127.0.0.1", ok));
  const base = "http://127.0.0.1:" + srv.address().port;
  const browser = await puppeteer.launch({ executablePath: process.env.CHROME || "/usr/bin/google-chrome", headless: "new", args: ["--no-sandbox", "--font-render-hinting=none"] });
  const hook = (page, tag) => {
    page.on("console", (m) => { if (m.type() === "error") bad(tag + " console: " + m.text()); });
    page.on("pageerror", (e) => bad(tag + " page error: " + e.message));
    return page.setRequestInterception(true).then(() => page.on("request", (rq) => rq.url().startsWith(base) || rq.url().startsWith("data:") ? rq.continue() : (bad(tag + " external request blocked: " + rq.url()), rq.abort())));
  };
  const matrix = [];
  for (const u of MAIN) for (const scheme of ["light", "dark"]) for (const w of [375, 1280]) matrix.push([u, scheme, w]);
  for (const u of LEVERS.filter((x) => !FULL.includes(x))) { matrix.push([u, "light", 375]); matrix.push([u, "dark", 1280]); }
  for (const [u, scheme, w] of matrix) {
    const tag = `${tagOf(u)}-${scheme}-${w}`;
    const page = await browser.newPage(); await page.setViewport({ width: w, height: w < 500 ? 812 : 900 });
    await page.emulateMediaFeatures([{ name: "prefers-color-scheme", value: scheme }]);
    await hook(page, tag);
    const resp = await page.goto(base + u, { waitUntil: "load" });
    if (!resp.ok()) { bad(`${tag} HTTP ${resp.status()}`); await page.close(); continue; }
    await wait(150);
    await page.screenshot({ path: `${SHOTS}/${tag}-top.png` });
    if (u === "/") { const hh = await page.evaluate(() => document.documentElement.scrollHeight), lim = w >= 1000 ? 4200 : 8000; if (hh > lim) bad(`${tag} home is ${hh}px tall, limit ${lim}px (site-11; 4200 at 1280 since the hero intro, 5 Dec; 8000 at 375: full answers on phones, planner 5 Dec after site-13g)`); }
    const closed = await page.evaluate(() => [document.documentElement.scrollWidth, window.innerWidth]);
    if (closed[0] > closed[1] + 1) bad(`${tag} horizontal scroll (drawers closed) ${closed[0]} > ${closed[1]}`);
    await page.evaluate(() => document.querySelectorAll("details").forEach((d) => { d.open = true; }));
    await wait(250);
    const sw = await page.evaluate(() => [document.documentElement.scrollWidth, window.innerWidth]);
    if (sw[0] > sw[1] + 1) bad(`${tag} horizontal scroll (all drawers open) ${sw[0]} > ${sw[1]}`);
    await page.addScriptTag({ content: fs.readFileSync(AXE, "utf8") });
    const ax = await page.evaluate(async () => (await axe.run(document, { resultTypes: ["violations"] })).violations.map((v) => ({ id: v.id, impact: v.impact, n: v.nodes.length, first: v.nodes[0].target.join(" ") })));
    ax.forEach((v) => { console.log(`  axe ${tag}: ${v.id} (${v.impact}) x${v.n} e.g. ${v.first}`); if (v.impact === "serious" || v.impact === "critical") bad(`${tag} axe ${v.id} e.g. ${v.first}`); });
    // 44px targets: buttons, nav links, summaries, sliders and selects (links inside running text are exempt)
    const small = await page.evaluate((w) => [...document.querySelectorAll("button,summary,nav a,input[type=range],select")].filter((e) => { const b = e.getBoundingClientRect(); return b.width > 0 && (b.height < 43.5 || b.width < 43.5) && !(e.closest("nav") && w <= 760 && getComputedStyle(e.closest("nav")).display === "none"); }).map((e) => (e.id || e.tagName) + ":" + Math.round(e.getBoundingClientRect().width) + "x" + Math.round(e.getBoundingClientRect().height)), w);
    if (small.length) bad(`${tag} targets under 44px: ${small.slice(0, 6).join(", ")}`);
    const empty = await page.$$eval("svg.chart,svg.diagram", (a) => a.filter((s) => { const b = s.getBoundingClientRect(); return s.closest(".only-wide,.only-narrow") && getComputedStyle(s.closest(".only-wide,.only-narrow")).display === "none" ? false : (b.width < 50 || b.height < 30); }).length);
    if (empty) bad(`${tag} ${empty} chart(s) or diagram(s) have no size`);
    try { await page.screenshot({ path: `${SHOTS}/${tag}-open-full.png`, fullPage: true }); }
    catch (e) { await page.screenshot({ path: `${SHOTS}/${tag}-open-full.png`, clip: { x: 0, y: 0, width: w, height: 16000 }, captureBeyondViewport: true }); }
    await page.close();
  }
  console.log(`  layout, axe and targets: ${matrix.length} page loads`);
  {
    const page = await browser.newPage(); await page.setViewport({ width: 1280, height: 900 }); await hook(page, "controls");
    await page.goto(base + "/instrument", { waitUntil: "load" });
    const nd = await page.$$eval("details.drawer", (d) => d.length);
    const ndec = await (async () => { const p2 = await browser.newPage(); await p2.goto(base + "/decisions", { waitUntil: "load" }); const n = await p2.$$eval("details.drawer", (d) => d.length); await p2.close(); return n; })();
    console.log(`  ${nd} drawers on /instrument, ${ndec} on /decisions`);
    if (nd + ndec < 40) bad(`expected at least 40 drawers, found ${nd + ndec}`);
    await page.click('button[data-open="#verification"]');
    if ((await page.$$eval("#verification details", (d) => d.filter((x) => !x.open).length)) !== 0) bad("Expand all left a drawer closed");
    await page.click('button[data-close="#verification"]');
    if ((await page.$$eval("#verification details", (d) => d.filter((x) => x.open).length)) !== 0) bad("Collapse all left a drawer open");
    await page.click("#theme");
    if (!(await page.evaluate(() => document.documentElement.getAttribute("data-theme")))) bad("theme toggle did nothing");
    for (const [u, hash] of [["/instrument", "REQ-FUN-5"], ["/decisions", "DEC-06"], ["/instrument", "bug-D11"], ["/instrument", "change-record"], ["/method", "g-ttft"], ["/instrument", "inv01-table"]]) {
      const p2 = await browser.newPage(); await p2.setViewport({ width: 375, height: 812 }); p2.on("pageerror", (e) => bad("deep link: " + e.message));
      await p2.goto(base + u + "#" + hash, { waitUntil: "load" }); await wait(700);
      const r = await p2.evaluate((id) => { const t = document.getElementById(id); if (!t) return null; let closed = 0; for (let n = t; n; n = n.parentElement) if (n.tagName === "DETAILS" && !n.open) closed++; return { closed }; }, hash);
      if (!r) bad(`deep link ${u}#${hash}: no such id`); else if (r.closed) bad(`deep link ${u}#${hash}: ${r.closed} ancestor drawer(s) closed`);
      await p2.close();
    }
    await page.evaluate(() => { window.dispatchEvent(new Event("beforeprint")); });
    if ((await page.$$eval("details", (d) => d.filter((x) => !x.open).length)) !== 0) bad("beforeprint left a drawer closed");
    await page.evaluate(() => { window.dispatchEvent(new Event("afterprint")); });
    await page.close();
  }
  // ---- animations and calculators against the Python model ----------------------------------------------------
  const setRange = (page, sel, v) => page.evaluate((sel, v) => { const i = document.querySelector(sel); i.value = String(v); i.dispatchEvent(new Event(i.tagName === "SELECT" ? "change" : "input", { bubbles: true })); }, sel, v);
  const attr = (page, sel, a) => page.$eval(sel, (e, a) => e.getAttribute(a), a);
  let frameChecks = 0, calcChecks = 0;
  // ---- /approaches: the map reveals class by class, the task chart sweeps; with reduced motion nothing plays by itself --------
  {
    let n = 0;
    for (const reduced of [false, true]) for (const scheme of ["light", "dark"]) for (const w of [1280, 390]) {
      const tag = `approaches-${reduced ? "reduced-" : ""}${scheme}-${w}`;
      const page = await browser.newPage(); await page.setViewport({ width: w, height: 900 });
      await page.emulateMediaFeatures([{ name: "prefers-color-scheme", value: scheme }, { name: "prefers-reduced-motion", value: reduced ? "reduce" : "no-preference" }]);
      await hook(page, tag);
      await page.goto(base + "/approaches", { waitUntil: "load" });
      const count = () => page.$eval("#ap-count", (e) => e.textContent);
      const shownMarks = () => page.$$eval("#ap-map [data-class]", (a) => a.filter((e) => !e.classList.contains("rv-off")).map((e) => +e.getAttribute("data-class")));
      const clipW = () => page.$eval("#ap-tl-clip-r", (e) => +e.getAttribute("width"));
      await page.$eval("#ap-map", (e) => e.scrollIntoView({ block: "center" })); await wait(1200);
      await page.waitForFunction(() => new Promise((r) => { const y = scrollY; setTimeout(() => r(scrollY === y), 250); }), { timeout: 10000 });
      if (reduced) {
        if ((await count()) !== "6 of 6 classes shown") bad(`${tag}: reduced motion: the map did not start fully shown (${await count()})`);
        if ((await page.$eval("#ap-play", (b) => b.getAttribute("aria-pressed"))) !== "false") bad(`${tag}: reduced motion: the map started playing`);
        if ((await page.$eval("#ap-tl-out", (e) => e.textContent)) !== "300 s") bad(`${tag}: reduced motion: the task chart did not start fully shown`);
      } else if ((await page.$eval("#ap-play", (b) => b.getAttribute("aria-pressed"))) !== "true" && (await count()) === "6 of 6 classes shown") bad(`${tag}: the map did not start playing when scrolled into view`);
      await page.click("#ap-all");
      if ((await count()) !== "6 of 6 classes shown" || (await shownMarks()).length === 0 || Math.min(...(await shownMarks())) < 1) bad(`${tag}: Show all`);
      const total = (await shownMarks()).length;
      await page.click("#ap-step");
      if ((await count()) !== "1 of 6 classes shown" || Math.max(...(await shownMarks())) !== 1) bad(`${tag}: Step did not show class 1 only (${await count()})`);
      await page.click("#ap-step"); await page.click("#ap-step");
      if ((await count()) !== "3 of 6 classes shown" || Math.max(...(await shownMarks())) !== 3) bad(`${tag}: three steps did not show classes 1 to 3`);
      await page.click("#ap-all");
      if ((await shownMarks()).length !== total) bad(`${tag}: Show all after steps lost markers`);
      const x0 = +(await attr(page, "#ap-tl", "data-x0")), x1 = +(await attr(page, "#ap-tl", "data-x1")), mx = +(await attr(page, "#ap-tl", "data-max"));
      for (const [v, secs] of [[0, 0], [500, mx / 2], [1000, mx]]) {
        await setRange(page, "#ap-tl-t", v);
        if (Math.abs((await clipW()) - (x0 + (x1 - x0) * v / 1000)) > 0.01 || (await page.$eval("#ap-tl-out", (e) => e.textContent)) !== Math.round(secs) + " s") bad(`${tag}: task chart at ${v}/1000 gives width ${await clipW()}`);
      }
      await page.click("#ap-tl-play"); await wait(500);
      if ((await page.$eval("#ap-tl-play", (b) => b.getAttribute("aria-pressed"))) !== "true") bad(`${tag}: the task chart's Play did not play`);
      await wait(300); await page.click("#ap-tl-play");
      if ((await page.$eval("#ap-tl-play", (b) => b.getAttribute("aria-pressed"))) !== "false") bad(`${tag}: the task chart's Pause did not pause`);
      await page.click("#ap-tl-reset");
      if ((await page.$eval("#ap-tl-out", (e) => e.textContent)) !== Math.round(mx) + " s") bad(`${tag}: Show all on the task chart`);
      n++; await page.close();
    }
    console.log(`  /approaches: ${n} reveal and sweep runs`);
  }
  // ---- /proposals: each diagram starts when scrolled to, replays, and with reduced motion shows one still state and no Replay button ------
  {
    let n = 0;
    for (const reduced of [false, true]) for (const scheme of ["light", "dark"]) for (const w of [1280, 390]) {
      const tag = `proposals-${reduced ? "reduced-" : ""}${scheme}-${w}`;
      const page = await browser.newPage(); await page.setViewport({ width: w, height: 900 });
      await page.emulateMediaFeatures([{ name: "prefers-color-scheme", value: scheme }, { name: "prefers-reduced-motion", value: reduced ? "reduce" : "no-preference" }]);
      await hook(page, tag);
      await page.goto(base + "/proposals", { waitUntil: "load" });
      const ids = await page.$$eval(".pdiag", (a) => a.map((e) => e.id));
      if (ids.length !== 4) bad(`${tag}: ${ids.length} diagrams, expected 4`);
      for (const id of ids) {
        await page.$eval("#" + id, (e) => e.scrollIntoView({ block: "center" })); await wait(900);
        const st = await page.$eval("#" + id, (e) => ({ run: e.classList.contains("pa-run"), btn: !e.querySelector(".preplay").hidden && getComputedStyle(e.querySelector(".preplay")).display !== "none", anim: e.getAnimations({ subtree: true }).length }));
        if (reduced) {
          if (st.run || st.btn || st.anim) bad(`${tag}: ${id}: reduced motion: animations ${st.anim}, run ${st.run}, Replay shown ${st.btn}`);
        } else {
          if (!st.run || !st.anim) bad(`${tag}: ${id}: did not start when scrolled to (run ${st.run}, animations ${st.anim})`);
          await page.click("#" + id + " .preplay"); await wait(200);
          const again = await page.$eval("#" + id, (e) => e.getAnimations({ subtree: true }).filter((x) => x.playState === "running").length);
          if (!again) bad(`${tag}: ${id}: Replay did not start an animation`);
          const w2 = await page.$eval("#" + id + " .preplay", (b) => b.getBoundingClientRect().height);
          if (w2 < 43.5) bad(`${tag}: ${id}: the Replay button is ${w2}px tall`);
        }
        n++;
      }
      await page.close();
    }
    console.log(`  /proposals: ${n} diagram runs`);
  }
  for (const [u, lever, aid, cid] of [["/levers/prefix-reuse", "prefix-reuse", "anim-prefix", "calc-prefix"], ["/levers/park-resume", "park-resume", "anim-park", "calc-park"], ["/levers/token-mask", "token-mask", "anim-mask", "calc-mask"]]) {
    for (const scheme of ["light", "dark"]) for (const w of [1280, 390]) {
      const tag = `anim-${lever}-${scheme}-${w}`;
      const page = await browser.newPage(); await page.setViewport({ width: w, height: 900 });
      await page.emulateMediaFeatures([{ name: "prefers-color-scheme", value: scheme }]);
      await hook(page, tag);
      await page.goto(base + u, { waitUntil: "load" });
      const A = "#" + aid;
      await page.$eval(A, (e) => e.scrollIntoView({ block: "center" })); await wait(900);
      await page.waitForFunction(() => new Promise((r) => { const y = scrollY; setTimeout(() => r(scrollY === y), 250); }), { timeout: 10000 }); await wait(300);  // smooth scroll settled, so a late in-view event cannot restart play after Reset
      if ((await attr(page, A, "data-playing")) !== "1") bad(`${tag}: did not start playing when scrolled into view`);
      await page.click(A + " .controls button:last-of-type");                                   // Reset
      if ((await attr(page, A, "data-frame")) !== "0" || (await attr(page, A, "data-playing")) === "1") bad(`${tag}: reset did not go to frame 0 and pause`);
      const btn = async (label) => page.$eval(`${A} button[aria-label="${label}"]`, (b) => b.click());
      await btn("Step forward"); await btn("Step forward");
      if ((await attr(page, A, "data-frame")) !== "2") bad(`${tag}: two steps forward gave frame ${await attr(page, A, "data-frame")}`);
      await btn("Step back");
      if ((await attr(page, A, "data-frame")) !== "1") bad(`${tag}: step back gave frame ${await attr(page, A, "data-frame")}`);
      await page.focus(A); await page.keyboard.press("ArrowRight");
      if ((await attr(page, A, "data-frame")) !== "2") bad(`${tag}: ArrowRight did not step`);
      await page.keyboard.press("Space"); await wait(800);
      if ((await attr(page, A, "data-playing")) !== "1" || +(await attr(page, A, "data-frame")) < 2) bad(`${tag}: Space did not play`);
      await page.keyboard.press("Space");
      if ((await attr(page, A, "data-playing")) !== "0") bad(`${tag}: Space did not pause`);
      const cap = await page.$eval(A + " .caption", (c) => c.textContent);
      if (!cap || cap.length < 20) bad(`${tag}: empty caption`);
      // key frames against the Python model, reached through the scrub bar
      if (lever === "token-mask") {
        for (const f of EXP[lever].frames) {
          await setRange(page, A + ' input[type=range]', f.frame);
          const got = { lm: +(await attr(page, A, "data-lm-cycles")), rows: +(await attr(page, A, "data-rows")), allowed: +(await attr(page, A, "data-allowed")) };
          if (got.lm !== f.lm_cycles || got.rows !== f.rows || got.allowed !== f.allowed) bad(`${tag}: frame ${f.frame} ${JSON.stringify(got)} against Python ${JSON.stringify(f)}`); else frameChecks++;
        }
      } else {
        for (const f of EXP[lever].frames) {
          const idx = await page.evaluate((aid, l, s) => window.LAB.anims[aid].stepEndFrame(l, s), aid, f.lane, f.step);
          if (idx < 0) { bad(`${tag}: no frame at the end of ${f.lane} step ${f.step}`); continue; }
          await setRange(page, A + ' input[type=range]', idx);
          const got = await page.$eval(`${A} text[data-lane="${f.lane}"]`, (t) => ({ c: +t.getAttribute("data-cycles"), e: +t.getAttribute("data-energy") }));
          const t = +(await attr(page, A, "data-t"));
          if (got.c !== f.cycles || !close(got.e, f.energy_j) || !close(t, f.wall_s)) bad(`${tag}: ${f.lane} end of call ${f.step + 1}: ${JSON.stringify(got)} t=${t} against Python cycles ${f.cycles} energy ${f.energy_j} t ${f.wall_s}`); else frameChecks++;
        }
      }
      const mid = Math.floor(+(await page.$eval(A + ' input[type=range]', (i) => i.max)) / 2);
      await setRange(page, A + ' input[type=range]', mid);
      const el = await page.$(A); await el.screenshot({ path: `${SHOTS}/${tag}-mid.png` });
      // calculator at every reference point
      const C = "#" + cid;
      for (const pt of EXP[lever].calc) {
        for (const [k, v] of Object.entries(pt.params)) await setRange(page, `${C} [name="${k}"]`, v);
        if (lever === "token-mask") {
          const m = +(await page.$eval(`${C} [data-out="masked-cycles"]`, (e) => e.getAttribute("data-v")));
          const um = +(await page.$eval(`${C} [data-out="unmasked-cycles"]`, (e) => e.getAttribute("data-v")));
          if (m !== pt.results.masked || um !== pt.results.unmasked) bad(`${tag}: calculator ${JSON.stringify(pt.params)} gave ${m}/${um} against Python ${pt.results.masked}/${pt.results.unmasked}`); else calcChecks++;
        } else {
          for (const [opt, want] of Object.entries(pt.results)) {
            const e = +(await page.$eval(`${C} [data-out="${opt}-energy"]`, (x) => x.getAttribute("data-v")));
            const wl = +(await page.$eval(`${C} [data-out="${opt}-wall"]`, (x) => x.getAttribute("data-v")));
            const cy = +(await page.$eval(`${C} [data-out="${opt}-engine"]`, (x) => x.getAttribute("data-cycles")));
            if (!close(e, want.energy_j) || !close(wl, want.wall_s) || cy !== want.cycles) bad(`${tag}: calculator ${JSON.stringify(pt.params)} ${opt}: ${e} J ${wl} s ${cy} cyc against Python ${want.energy_j} ${want.wall_s} ${want.cycles}`); else calcChecks++;
          }
        }
      }
      const cel = await page.$(C); await cel.screenshot({ path: `${SHOTS}/${tag}-calc.png` });
      const sw = await page.evaluate(() => [document.documentElement.scrollWidth, window.innerWidth]);
      if (sw[0] > sw[1] + 1) bad(`${tag} horizontal scroll after the calculator ran ${sw[0]} > ${sw[1]}`);
      await page.close();
    }
    // reduced motion: nothing plays by itself
    const page = await browser.newPage(); await page.setViewport({ width: 1280, height: 900 });
    await page.emulateMediaFeatures([{ name: "prefers-reduced-motion", value: "reduce" }]);
    await hook(page, "reduced-" + lever);
    await page.goto(base + u, { waitUntil: "load" });
    await page.$eval("#" + aid, (e) => e.scrollIntoView({ block: "center" })); await wait(1500);
    if ((await attr(page, "#" + aid, "data-playing")) === "1" || (await attr(page, "#" + aid, "data-frame")) !== "0") bad(`reduced motion: ${lever} animation played by itself`);
    if ((await page.evaluate(() => getComputedStyle(document.documentElement).scrollBehavior)) !== "auto") bad("reduced motion: smooth scrolling still on");
    await page.close();
  }
  console.log(`  ${frameChecks} key frames and ${calcChecks} calculator results matched the Python model`);
  if (process.argv.includes("--links")) {
    const urls = new Set();
    for (const f of fs.readdirSync(PUB, { recursive: true }).filter((f) => f.endsWith(".html"))) for (const m of fs.readFileSync(path.join(PUB, f), "utf8").matchAll(/href="(https:[^"]+)"/g)) urls.add(m[1].replace(/#.*/, ""));
    for (const u of urls) { try { const r = await fetch(u, { method: "HEAD", redirect: "follow" }); if (!r.ok) console.log(`  note: link ${u} -> ${r.status}`); } catch (e) { console.log(`  note: link ${u}: ${e.message}`); } }
    console.log("looked at", urls.size, "links");
  }
  await browser.close(); srv.close();
  console.log(fails ? `${fails} failure(s)` : "all checks passed"); process.exit(fails ? 1 : 0);
})();
