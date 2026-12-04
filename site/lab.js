/* Lever pages: model-driven animations and calculators.
   Every number comes from the R3 engine model: its coefficients are exported by site/lab.py at build time into the
   page (<script id="r3">) and never typed here. runTask() mirrors scripts/inv01_task_costs.py Runner.run_task line
   for line; site/check.js compares it with the Python model at several points (site/tests/expected.json).
   A frame is a pure function of (scenario, time): frame(state, t). Controls: play/pause, step, scrub, speed, reset;
   space and the arrow keys work when an animation has focus. With reduced motion nothing plays by itself. */
(function () {
  "use strict";
  var el = document.getElementById("r3");
  if (!el) return;
  var R3 = JSON.parse(el.textContent);
  var REDUCE = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  var SVGNS = "http://www.w3.org/2000/svg";
  var LAB = (window.LAB = { anims: {}, calcs: {}, R3: R3 });

  /* ---------------------------------------------------------------- model port ---------------------------------- */
  function tokCycles(pos, mode, nAllowed) {
    if (mode === "prefill") return R3.prefill0 + R3.per_pos * pos;
    var n = nAllowed == null ? R3.vocab : nAllowed;
    return R3.full0 + R3.per_pos * pos - R3.mask_saving_per_row * (R3.vocab - n);
  }
  function kvBytes(tokens) { return tokens * R3.kv_bytes_per_token; }
  function scenTask(s) {
    var steps = [], ctx = s.P;
    for (var k = 0; k < s.S; k++) {
      steps.push({ new_input_tokens: s.N, prefix_reused_tokens: ctx, output_tokens: s.O, tool_wait_ms: k < s.S - 1 ? s.W : 0, structured: false });
      ctx += s.N + s.O;
    }
    return { steps: steps };
  }
  /* lev: {prefill, mask, prefix, park: "recompute"|"keep"|"swap", link: "uart"|"ddr"}; idle: W or null */
  function runTask(task, lev, idle) {
    var f = R3.clock_hz, pa = R3.active_w, pi = idle == null ? R3.idle_w : idle, bw = R3.bandwidth[lev.link || "uart"];
    var ev = [], t = 0, cyc = 0, en = 0, link = 0, wait = 0, stepEnd = [];
    function push(kind, step, dur, cycles, extra) {
      if (dur <= 0) return;
      var e = kind === "prompt" || kind === "decode" ? pa * dur : pi * dur;
      var o = { kind: kind, step: step, t0: t, t1: t + dur, cycles: cycles || 0, energy: e };
      for (var k in extra || {}) o[k] = extra[k];
      ev.push(o); t += dur; cyc += o.cycles; en += e;
      o.cumCycles = cyc; o.cumEnergy = en;
    }
    var kvIn = 0, pending = 0, steps = task.steps;
    for (var si = 0; si < steps.length; si++) {
      var s = steps[si], ctx = s.prefix_reused_tokens, nw = s.new_input_tokens;
      if (si === 0) {
        if (lev.prefix) { var b0 = kvBytes(ctx); link += b0 / bw; push("restore", si, b0 / bw, 0, { bytes: b0, tokens: ctx }); kvIn = ctx; }
        else kvIn = 0;
      } else {
        if (lev.park === "keep") kvIn = ctx - pending;
        else if (lev.park === "swap") { var b = kvBytes(ctx - pending); link += b / bw; push("swapin", si, b / bw, 0, { bytes: b, tokens: ctx - pending }); kvIn = ctx - pending; }
        else kvIn = 0;
      }
      var todo = (ctx - kvIn) + nw, pos = kvIn, c = 0, nPre = 0;
      for (var j = 0; j < todo; j++) {
        var last = j === todo - 1;
        var mode = last || !lev.prefill ? "full" : "prefill";
        if (mode === "prefill") { c += tokCycles(pos, "prefill"); nPre++; }
        else c += tokCycles(pos, "full", last && lev.mask && s.structured ? lev.maskAllowed : null);
        pos++;
      }
      push("prompt", si, c / f, c, { tokens: todo, recomputed: ctx - kvIn, prefillTokens: nPre });
      var cd = 0;
      for (var o = 0; o < s.output_tokens - 1; o++) { cd += tokCycles(pos, "full", lev.mask && s.structured ? lev.maskAllowed : null); pos++; }
      push("decode", si, cd / f, cd, { tokens: s.output_tokens - 1 });
      stepEnd.push({ t: t, cycles: cyc, energy: en });
      pending = 1; kvIn = pos;
      var w = s.tool_wait_ms * 1e-3;
      if (lev.park === "swap" && si < steps.length - 1) { var bo = kvBytes(pos); link += bo / bw; push("swapout", si, bo / bw, 0, { bytes: bo, tokens: pos }); }
      wait += w; push("wait", si, w, 0, { ms: s.tool_wait_ms });
    }
    var engS = cyc / f;
    return { events: ev, stepEnd: stepEnd, totals: { cycles: cyc, engine_s: engS, link_s: link, wait_s: wait, wall_s: engS + link + wait, energy_j: pa * engS + pi * (wait + link) } };
  }
  LAB.model = { tokCycles: tokCycles, runTask: runTask, scenTask: scenTask };

  /* ---------------------------------------------------------------- lever sets ---------------------------------- */
  var SETS = {
    "prefix-reuse": function (link) {
      return [["recompute", "Recompute (no reuse)", { park: "recompute", link: link }], ["snapshot", "Snapshot", { prefix: true, park: "recompute", link: link }],
              ["keep", "Keep KV over waits", { park: "keep", link: link }], ["snapshot_keep", "Snapshot + keep", { prefix: true, park: "keep", link: link }]];
    },
    "park-resume": function () {
      return [["keep", "Keep", { prefill: true, park: "keep" }], ["swap_uart", "Swap over UART", { prefill: true, park: "swap", link: "uart" }],
              ["swap_ddr", "Swap over DDR (assumed)", { prefill: true, park: "swap", link: "ddr" }], ["recompute", "Recompute (prefill mode)", { prefill: true, park: "recompute" }]];
    }
  };
  var LANES = {
    "prefix-reuse": [["recompute", "Recompute", { park: "recompute", link: "uart" }], ["snapshot", "Snapshot, UART", { prefix: true, park: "recompute", link: "uart" }],
                     ["snapshot_ddr", "Snapshot, DDR", { prefix: true, park: "recompute", link: "ddr" }]],
    "park-resume": SETS["park-resume"]().map(function (x) { return [x[0], x[1].replace(" (assumed)", "").replace(" (prefill mode)", ""), x[2]]; })
  };

  /* ---------------------------------------------------------------- formatting ---------------------------------- */
  function fmt(v, nd) { return v.toLocaleString("en-GB", { minimumFractionDigits: nd || 0, maximumFractionDigits: nd || 0 }); }
  function ms(s) { return fmt(s * 1e3, s * 1e3 < 10 ? 2 : 1) + " ms"; }
  function mj(j) { return fmt(j * 1e3, j * 1e3 < 10 ? 2 : 1) + " mJ"; }
  function kb(b) { return b >= 1e6 ? fmt(b / 1e6, 2) + " MB" : fmt(b / 1e3, 1) + " kB"; }
  function h(tag, attrs, kids) {
    var n = document.createElement(tag);
    for (var k in attrs || {}) { if (k === "text") n.textContent = attrs[k]; else n.setAttribute(k, attrs[k]); }
    (kids || []).forEach(function (c) { n.appendChild(c); });
    return n;
  }
  function s(tag, attrs) { var n = document.createElementNS(SVGNS, tag); for (var k in attrs) { if (k === "text") n.textContent = attrs[k]; else n.setAttribute(k, attrs[k]); } return n; }

  /* ---------------------------------------------------------------- animation shell ----------------------------- */
  function Player(root, opts) {
    /* opts: frames() -> [t...], dur(), render(t, frameIndex), caption(frameIndex) */
    var self = this;
    self.root = root; self.opts = opts; self.t = 0; self.playing = false; self.speed = 1; self.idx = 0; self.seen = false;
    root.setAttribute("tabindex", "0");
    root.setAttribute("role", "group");
    root.setAttribute("aria-label", opts.label + ". Space plays or pauses; the arrow keys step.");
    self.stage = h("div", { class: "stage" });
    var bPlay = h("button", { type: "button", class: "play", "aria-label": "Play" , text: "Play" });
    var bBack = h("button", { type: "button", "aria-label": "Step back", text: "◀" });
    var bFwd = h("button", { type: "button", "aria-label": "Step forward", text: "▶" });
    var bReset = h("button", { type: "button", "aria-label": "Reset", text: "Reset" });
    var scrub = h("input", { type: "range", min: "0", max: "1", value: "0", step: "1", "aria-label": "Scrub through the steps" });
    var spd = h("select", { "aria-label": "Speed" });
    [0.25, 0.5, 1, 2, 4].forEach(function (v) { var o = h("option", { value: String(v), text: v + "×" }); if (v === 1) o.selected = true; spd.appendChild(o); });
    var cnt = h("span", { class: "fcount", "aria-hidden": "true" });
    self.cap = h("p", { class: "caption", "aria-live": "polite" });
    var ctl = h("div", { class: "controls" }, [bPlay, bBack, bFwd, scrub, spd, bReset, cnt]);
    root.innerHTML = "";
    root.appendChild(self.stage); root.appendChild(ctl); root.appendChild(self.cap);
    self.ui = { play: bPlay, scrub: scrub, cnt: cnt };
    bPlay.addEventListener("click", function () { self.toggle(); });
    bBack.addEventListener("click", function () { self.step(-1); });
    bFwd.addEventListener("click", function () { self.step(1); });
    bReset.addEventListener("click", function () { self.reset(); });
    scrub.addEventListener("input", function () { self.pause(); self.goFrame(+scrub.value); });
    spd.addEventListener("change", function () { self.speed = +spd.value; });
    root.addEventListener("keydown", function (e) {
      if (e.target !== root) return;
      if (e.key === " ") { e.preventDefault(); self.toggle(); }
      else if (e.key === "ArrowRight") { e.preventDefault(); self.step(1); }
      else if (e.key === "ArrowLeft") { e.preventDefault(); self.step(-1); }
      else if (e.key === "Home") { e.preventDefault(); self.reset(); }
    });
    if ("IntersectionObserver" in window) {
      new IntersectionObserver(function (es) {
        es.forEach(function (e) {
          if (!e.isIntersecting && self.playing) { self.pause(); self.autoPaused = true; }
          else if (e.isIntersecting && (self.autoPaused || (!self.seen && !REDUCE))) { self.seen = true; self.autoPaused = false; if (!REDUCE) self.play(); }
        });
      }, { threshold: 0.35 }).observe(root);
    }
    var rw = 0;
    window.addEventListener("resize", function () { if (root.clientWidth !== rw) { rw = root.clientWidth; self.draw(); } });
  }
  Player.prototype.rebuild = function () {
    this.frames = this.opts.frames();
    this.ui.scrub.max = String(this.frames.length - 1);
    this.t = Math.min(this.t, this.frames[this.frames.length - 1]);
    this.goFrame(0);
  };
  Player.prototype.frameAt = function (t) { var i = 0; while (i + 1 < this.frames.length && this.frames[i + 1] <= t + 1e-12) i++; return i; };
  Player.prototype.goFrame = function (i) { this.idx = Math.max(0, Math.min(this.frames.length - 1, i)); this.t = this.frames[this.idx]; this.draw(true); };
  Player.prototype.draw = function (capt) {
    var i = this.frameAt(this.t);
    var changed = i !== this.idx || capt;
    this.idx = i;
    this.opts.render(this.t, i);
    this.ui.scrub.value = String(i);
    this.ui.cnt.textContent = "step " + i + " of " + (this.frames.length - 1);
    this.root.setAttribute("data-frame", String(i));
    if (changed) this.cap.textContent = this.opts.caption(i);
  };
  Player.prototype.play = function () {
    var self = this;
    if (self.playing) return;
    if (self.idx >= self.frames.length - 1) self.goFrame(0);
    self.playing = true; self.ui.play.textContent = "Pause"; self.ui.play.setAttribute("aria-label", "Pause");
    self.root.setAttribute("data-playing", "1");
    var last = null, end = self.frames[self.frames.length - 1], rate = self.opts.rate();
    function tick(ts) {
      if (!self.playing) return;
      if (last !== null) {
        var dt = Math.min(0.1, (ts - last) / 1000);
        self.t = Math.min(end, self.t + dt * rate * self.speed);
        self.draw(false);
        if (self.t >= end) { self.pause(); self.draw(true); return; }
      }
      last = ts; requestAnimationFrame(tick);
    }
    requestAnimationFrame(tick);
  };
  Player.prototype.pause = function () { this.playing = false; this.ui.play.textContent = "Play"; this.ui.play.setAttribute("aria-label", "Play"); this.root.setAttribute("data-playing", "0"); };
  Player.prototype.toggle = function () { if (this.playing) this.pause(); else this.play(); };
  Player.prototype.step = function (d) {
    this.pause();
    var i = this.frameAt(this.t);
    if (d < 0 && this.t > this.frames[i] + 1e-12) d = 0;      /* between frames: back goes to the frame just passed */
    this.goFrame(i + d);
  };
  Player.prototype.reset = function () { this.pause(); this.goFrame(0); };

  /* ---------------------------------------------------------------- timeline animation -------------------------- */
  var KIND = { prompt: "prompt", decode: "decode", restore: "link", swapin: "link", swapout: "link", wait: "wait" };
  var KWORD = { prompt: "processes prompt tokens", decode: "generates output", restore: "restores the prefix snapshot", swapin: "swaps the KV cache back in",
                swapout: "swaps the KV cache out", wait: "waits for the tool" };
  function Timeline(root) {
    var self = this;
    self.root = root; self.lever = root.getAttribute("data-lever");
    self.scen = JSON.parse(root.getAttribute("data-scen"));
    self.lanes = LANES[self.lever];
    self.math = document.querySelector("#what .mathbox");
    self.compute();
    self.player = new Player(root, {
      label: "Timeline animation of one agent task for each option",
      frames: function () { return self.frames; },
      rate: function () { return self.tmax / 14; },
      render: function (t, i) { self.render(t, i); },
      caption: function (i) { return self.caption(i); }
    });
    self.player.rebuild();
    LAB.anims[root.id] = self;
  }
  Timeline.prototype.compute = function () {
    var task = scenTask(this.scen), self = this, ts = { 0: 1 };
    this.runs = this.lanes.map(function (l) { return runTask(task, l[2], self.scen.idle); });
    this.tmax = 0;
    this.runs.forEach(function (r) { r.events.forEach(function (e) { ts[e.t1] = 1; }); self.tmax = Math.max(self.tmax, r.totals.wall_s); });
    this.frames = Object.keys(ts).map(Number).sort(function (a, b) { return a - b; });
  };
  Timeline.prototype.setScen = function (sc) { this.scen = sc; this.compute(); this.player.pause(); this.player.rebuild(); };
  Timeline.prototype.state = function (t) {
    /* cumulative cycles and energy of each lane at time t (pure) */
    return this.runs.map(function (r) {
      var c = 0, e = 0, cur = null;
      for (var i = 0; i < r.events.length; i++) {
        var v = r.events[i];
        if (v.t1 <= t + 1e-12) { c = v.cumCycles; e = v.cumEnergy; }
        else if (v.t0 < t) { var f = (t - v.t0) / (v.t1 - v.t0); c = v.cumCycles - v.cycles * (1 - f); e = v.cumEnergy - v.energy * (1 - f); cur = v; break; }
        else break;
      }
      return { cycles: c, energy: e, active: cur, done: t >= r.totals.wall_s - 1e-12 };
    });
  };
  Timeline.prototype.stepEndFrame = function (lane, step) {
    var li = this.lanes.map(function (l) { return l[0]; }).indexOf(lane);
    var t = this.runs[li].stepEnd[step].t;
    for (var i = 0; i < this.frames.length; i++) if (Math.abs(this.frames[i] - t) < 1e-12) return i;
    return -1;
  };
  Timeline.prototype.render = function (t) {
    var W = Math.max(300, this.root.clientWidth - 2), narrow = W < 600;
    var L = narrow ? 8 : 130, R = narrow ? 8 : 150, laneH = 24, gap = narrow ? 50 : 22, top = 8;
    var iw = W - L - R, H = top + this.lanes.length * (laneH + gap) + 36;
    var X = function (v) { return L + iw * v / this.tmax; }.bind(this);
    var svg = s("svg", { class: "tl", viewBox: "0 0 " + W + " " + H, width: W, height: H, role: "img", "aria-label": "Timelines of the task under each option, up to the current time" });
    var defs = s("defs", {}), pat = s("pattern", { id: "tlw-" + this.root.id, width: 6, height: 6, patternUnits: "userSpaceOnUse", patternTransform: "rotate(45)" });
    pat.appendChild(s("line", { x1: 0, y1: 0, x2: 0, y2: 6, class: "hatch" })); defs.appendChild(pat); svg.appendChild(defs);
    var st = this.state(t), self = this;
    this.lanes.forEach(function (l, li) {
      var y = top + li * (laneH + gap) + (narrow ? 18 : 0), r = self.runs[li];
      svg.appendChild(s("text", { x: narrow ? L : L - 10, y: narrow ? y - 6 : y + 16, "text-anchor": narrow ? "start" : "end", class: "lab lname", text: l[1] }));
      svg.appendChild(s("rect", { x: L, y: y, width: X(r.totals.wall_s) - L, height: laneH, class: "lanebg" }));
      r.events.forEach(function (e) {
        var x0 = X(e.t0), x1 = X(e.t1), past = e.t1 <= t + 1e-12, now = e.t0 < t && !past;
        var cls = "ev " + KIND[e.kind] + (e.kind === "decode" ? " dec" : "") + (past ? " past" : now ? " now" : " future");
        svg.appendChild(s("rect", { x: x0, y: y, width: Math.max(0.8, x1 - x0), height: laneH, class: cls, fill: e.kind === "wait" ? "url(#tlw-" + self.root.id + ")" : null }));
        if (now) svg.appendChild(s("rect", { x: x0, y: y, width: Math.max(0.8, X(t) - x0), height: laneH, class: "ev " + KIND[e.kind] + " fill", fill: e.kind === "wait" ? "url(#tlw-" + self.root.id + ")" : null }));
      });
      var sv = st[li];
      var txt = fmt(Math.round(sv.cycles)) + " cycles · " + mj(sv.energy);
      var c = s("text", { x: narrow ? W - R : W - R + 10, y: narrow ? y + laneH + 16 : y + 16, "text-anchor": narrow ? "end" : "start", class: "val cnt", text: narrow ? txt : fmt(Math.round(sv.cycles / 1000)) + "k cyc · " + mj(sv.energy) });
      c.setAttribute("data-lane", l[0]); c.setAttribute("data-cycles", String(Math.round(sv.cycles))); c.setAttribute("data-energy", String(sv.energy));
      svg.appendChild(c);
      if (sv.done) svg.appendChild(s("text", { x: X(r.totals.wall_s) + 4, y: y + 16, class: "lab", text: narrow ? "" : "" }));
    });
    var ay = H - 24;
    svg.appendChild(s("line", { x1: L, x2: L + iw, y1: ay, y2: ay, class: "axis" }));
    var step = niceStep(this.tmax * 1e3, narrow ? 4 : 7);
    for (var v = 0; v <= this.tmax * 1e3 + 1e-9; v += step) {
      svg.appendChild(s("line", { x1: X(v / 1e3), x2: X(v / 1e3), y1: ay, y2: ay + 4, class: "axis" }));
      svg.appendChild(s("text", { x: X(v / 1e3), y: ay + 16, "text-anchor": "middle", class: "lab", text: fmt(v) }));
    }
    svg.appendChild(s("text", { x: L + iw, y: ay - 6, "text-anchor": "end", class: "lab", text: "ms" }));
    svg.appendChild(s("line", { x1: X(t), x2: X(t), y1: 2, y2: ay, class: "cursor" }));
    this.root.setAttribute("data-t", String(t));
    this.player.stage.innerHTML = "";
    this.player.stage.appendChild(svg);
    if (!this.legend) {
      this.legend = h("div", { class: "legend" });
      [["prompt", "prompt tokens"], ["decode", "output tokens"], ["link", "KV over the link"], ["wait", "tool wait"]].forEach(function (k) {
        self.legend.appendChild(h("span", {}, [h("i", { class: "sw ev-" + k[0] }), document.createTextNode(k[1])]));
      });
    }
    this.player.stage.appendChild(this.legend);
    if (this.math) {
      var kinds = {};
      st.forEach(function (x) { if (x.active) kinds[KIND[x.active.kind]] = 1; });
      Array.prototype.forEach.call(this.math.querySelectorAll("[data-hl]"), function (m) { m.classList.toggle("hl", !!kinds[m.getAttribute("data-hl")]); });
    }
  };
  function niceStep(span, n) { var s0 = Math.pow(10, Math.floor(Math.log10(span / n))); var m = [1, 2, 5, 10]; for (var i = 0; i < m.length; i++) if (span / (s0 * m[i]) <= n) return s0 * m[i]; return s0 * 10; }
  Timeline.prototype.caption = function (i) {
    var t = this.frames[i], self = this;
    if (i === 0) return "Start: " + this.lanes.length + " options, the same task of " + this.scen.S + " calls (prefix " + this.scen.P + " tokens, " + this.scen.N + " new and " + this.scen.O + " output tokens per call, " + this.scen.W + " ms tool waits).";
    var out = [];
    this.runs.forEach(function (r, li) {
      r.events.forEach(function (e) {
        if (Math.abs(e.t1 - t) < 1e-12) {
          var d = self.lanes[li][1] + ", call " + (e.step + 1) + ": " + KWORD[e.kind];
          if (e.kind === "prompt") d += " (" + e.tokens + " tokens, " + fmt(e.cycles) + " cycles, " + ms(e.t1 - e.t0) + ")";
          else if (e.kind === "decode") d += " (" + e.tokens + " more tokens, " + ms(e.t1 - e.t0) + ")";
          else if (e.kind === "wait") d += " (" + ms(e.t1 - e.t0) + ")";
          else d += " (" + kb(e.bytes) + " for " + e.tokens + " tokens, " + ms(e.t1 - e.t0) + ")";
          if (e === r.events[r.events.length - 1]) d += "; task done in " + ms(r.totals.wall_s) + ", " + mj(r.totals.energy_j);
          out.push(d);
        }
      });
    });
    return "t = " + ms(t) + ". " + out.join(". ") + ".";
  };

  /* ---------------------------------------------------------------- token-mask animation ------------------------ */
  function MaskAnim(root) {
    var self = this;
    self.root = root; self.scen = JSON.parse(root.getAttribute("data-scen"));
    self.math = document.querySelector("#what .mathbox");
    self.per = 16;
    self.compute();
    self.player = new Player(root, {
      label: "Animation of the LM head under a token mask",
      frames: function () { var f = []; for (var i = 0; i <= R3.vocab / self.per; i++) f.push(i); return f; },
      rate: function () { return (R3.vocab / self.per) / 12; },
      render: function (t, i) { self.render(t, i); },
      caption: function (i) { return self.caption(i); }
    });
    self.player.rebuild();
    LAB.anims[root.id] = self;
  }
  MaskAnim.prototype.compute = function () {
    var n = this.scen.n, V = R3.vocab;
    this.allowed = [];
    for (var i = 0; i < V; i++) this.allowed.push(Math.floor((i + 1) * n / V) > Math.floor(i * n / V));
  };
  MaskAnim.prototype.setScen = function (sc) { this.scen = sc; this.compute(); this.player.pause(); this.player.rebuild(); };
  MaskAnim.prototype.state = function (k) {
    var rows = Math.min(R3.vocab, Math.round(k * this.per)), a = 0;
    for (var i = 0; i < rows; i++) if (this.allowed[i]) a++;
    return { rows: rows, allowed: a, lm: a * R3.lm_row_allowed + (rows - a) * R3.lm_row_masked, unmasked: rows * R3.lm_row_allowed };
  };
  MaskAnim.prototype.render = function (t) {
    var W = Math.max(300, this.root.clientWidth - 2), cols = 32, rowsN = R3.vocab / cols;
    var cell = Math.min(18, Math.floor((W - 16) / cols)), gw = cell * cols, ox = Math.floor((W - gw) / 2);
    var H = rowsN * cell + 110, st = this.state(t), done = st.rows;
    var svg = s("svg", { class: "mk", viewBox: "0 0 " + W + " " + H, width: W, height: H, role: "img", "aria-label": "Vocabulary grid of 512 LM-head rows: computed, skipped and pending, with cycle bars" });
    var defs = s("defs", {}), pat = s("pattern", { id: "mkh-" + this.root.id, width: 5, height: 5, patternUnits: "userSpaceOnUse", patternTransform: "rotate(45)" });
    pat.appendChild(s("line", { x1: 0, y1: 0, x2: 0, y2: 5, class: "hatch" })); defs.appendChild(pat); svg.appendChild(defs);
    var cur0 = Math.floor(t) * this.per;
    for (var i = 0; i < R3.vocab; i++) {
      var x = ox + (i % cols) * cell, y = 4 + Math.floor(i / cols) * cell, a = this.allowed[i];
      var cls = "cell " + (i < done ? (a ? "on" : "off") : (a ? "pend on-p" : "pend")) + (i >= cur0 - this.per && i < done && done - cur0 <= this.per ? " cur" : "");
      svg.appendChild(s("rect", { x: x + 1, y: y + 1, width: cell - 2, height: cell - 2, rx: 2, class: cls, fill: i < done && !a ? "url(#mkh-" + this.root.id + ")" : null }));
    }
    var by = rowsN * cell + 22, bw = W - 32, max = R3.vocab * R3.lm_row_allowed;
    [["with the mask", st.lm, "bar-m"], ["without", st.unmasked, "bar-u"]].forEach(function (b, k) {
      var yy = by + k * 38;
      svg.appendChild(s("text", { x: 16, y: yy, class: "lab", text: b[0] + ": " + fmt(b[1]) + " cycles" }));
      svg.appendChild(s("rect", { x: 16, y: yy + 6, width: bw, height: 14, class: "lanebg" }));
      var r = s("rect", { x: 16, y: yy + 6, width: Math.max(0, bw * b[1] / max), height: 14, class: "mbar " + b[2] });
      svg.appendChild(r);
    });
    this.root.setAttribute("data-rows", String(st.rows)); this.root.setAttribute("data-allowed", String(st.allowed)); this.root.setAttribute("data-lm-cycles", String(st.lm));
    this.player.stage.innerHTML = ""; this.player.stage.appendChild(svg);
    if (this.math) Array.prototype.forEach.call(this.math.querySelectorAll("[data-hl]"), function (m) { m.classList.toggle("hl", t > 0 && t < R3.vocab / 16); });
  };
  MaskAnim.prototype.caption = function (k) {
    var st = this.state(k), n = this.scen.n, p = this.scen.p;
    if (k === 0) return "Start: a mask allowing " + n + " of " + R3.vocab + " tokens. Each allowed row costs " + R3.lm_row_allowed + " cycles, each masked row " + R3.lm_row_masked + ".";
    var prev = this.state(k - 1), a = st.allowed - prev.allowed, m = st.rows - prev.rows - a;
    var c = "Rows " + prev.rows + " to " + (st.rows - 1) + ": " + a + " allowed (" + fmt(a * R3.lm_row_allowed) + " cycles), " + m + " masked (" + fmt(m * R3.lm_row_masked) + "). LM head so far: " + fmt(st.lm) + " cycles with the mask, " + fmt(st.unmasked) + " without.";
    if (st.rows >= R3.vocab) {
      var tm = tokCycles(p, "full", n), tu = tokCycles(p, "full");
      c += " The whole token at position " + p + ": " + fmt(tm) + " cycles against " + fmt(tu) + ", " + fmt(100 * (1 - tm / tu), 1) + "% fewer.";
    }
    return c;
  };

  /* ---------------------------------------------------------------- calculators --------------------------------- */
  var SLIDERS = {
    "prefix-reuse": [["P", "Shared prefix (tokens)", 8, 96, 8], ["N", "New input per call (tokens)", 1, 16, 1], ["O", "Output per call (tokens)", 1, 12, 1], ["S", "Calls per task", 1, 4, 1], ["W", "Tool wait (ms)", 0, 1000, 10]],
    "park-resume": [["P", "Shared prefix (tokens)", 8, 64, 8], ["N", "New input per call (tokens)", 1, 16, 1], ["O", "Output per call (tokens)", 1, 12, 1], ["S", "Calls per task", 2, 6, 1], ["W", "Tool wait (ms)", 0, 2000, 10], ["idle", "Idle power (W, assumed)", 0.02, 0.418, 0.002]],
    "token-mask": [["n", "Allowed tokens n", 1, 512, 1], ["p", "Position p in the context", 0, 127, 1]]
  };
  function Calc(root) {
    var self = this;
    self.root = root; self.lever = root.getAttribute("data-calc");
    self.scen = JSON.parse(root.getAttribute("data-scen"));
    var form = h("div", { class: "cform" });
    SLIDERS[self.lever].forEach(function (d) {
      var id = root.id + "-" + d[0];
      var out = h("output", { for: id, id: id + "-o" });
      var inp = h("input", { type: "range", id: id, name: d[0], min: String(d[2]), max: String(d[3]), step: String(d[4]), value: String(self.scen[d[0]]) });
      inp.addEventListener("input", function () { self.scen[d[0]] = +inp.value; self.update(true); });
      form.appendChild(h("div", { class: "cfield" }, [h("label", { for: id }, [document.createTextNode(d[1] + " "), out]), inp]));
    });
    if (self.lever === "prefix-reuse") {
      var sel = h("select", { id: root.id + "-link", name: "link" });
      [["uart", "UART, about 92 kB/s (board)"], ["ddr", "DDR, 200 MB/s (assumed)"]].forEach(function (o) { var op = h("option", { value: o[0], text: o[1] }); if (o[0] === self.scen.link) op.selected = true; sel.appendChild(op); });
      sel.addEventListener("change", function () { self.scen.link = sel.value; self.update(true); });
      form.appendChild(h("div", { class: "cfield" }, [h("label", { for: sel.id, text: "Link for the snapshot" }), sel]));
    }
    self.res = h("div", { class: "cres", "aria-live": "polite" });
    self.note = h("p", { class: "cnote" });
    root.innerHTML = "";
    root.appendChild(form); root.appendChild(self.res); root.appendChild(self.note);
    LAB.calcs[root.id] = self;
    self.update(false);
  }
  Calc.prototype.set = function (params) {
    var self = this;
    Object.keys(params).forEach(function (k) {
      var i = self.root.querySelector('[name="' + k + '"]');
      if (i) { i.value = String(params[k]); self.scen[k] = i.tagName === "SELECT" ? i.value : +i.value; }
    });
    self.update(true);
  };
  Calc.prototype.update = function (propagate) {
    var self = this, sc = self.scen;
    SLIDERS[self.lever].forEach(function (d) { var o = document.getElementById(self.root.id + "-" + d[0] + "-o"); if (o) o.textContent = d[0] === "idle" ? fmt(sc[d[0]], 3) : fmt(sc[d[0]]); });
    if (self.lever === "token-mask") return self.updateMask(propagate);
    var task = scenTask(sc);
    var set = SETS[self.lever](sc.link);
    var rows = set.map(function (x) { return { key: x[0], name: x[1], r: runTask(task, x[2], sc.idle) }; });
    var base = self.lever === "prefix-reuse" ? rows[0].r.totals : null;
    var bestE = rows.reduce(function (a, b) { return b.r.totals.energy_j < a.r.totals.energy_j ? b : a; });
    var bestW = rows.reduce(function (a, b) { return b.r.totals.wall_s < a.r.totals.wall_s ? b : a; });
    var maxE = Math.max.apply(null, rows.map(function (x) { return x.r.totals.energy_j; }));
    var tb = h("table", { class: "ctab" });
    var hd = ["Option", "Engine time", "Wall time", "Energy per task"].concat(base ? ["Energy against recompute"] : []);
    tb.appendChild(h("thead", {}, [h("tr", {}, hd.map(function (x) { return h("th", { scope: "col", text: x }); }))]));
    var tbody = h("tbody");
    rows.forEach(function (x) {
      var t = x.r.totals, tags = [];
      if (x === bestE) tags.push("lowest energy"); if (x === bestW) tags.push("fastest");
      var name = h("th", { scope: "row" }, [document.createTextNode(x.name)].concat(tags.map(function (g) { return h("span", { class: "tag", text: g }); })));
      var e = h("td", {}, [h("span", { class: "ebar", style: "width:" + (60 * t.energy_j / maxE).toFixed(1) + "%" }), h("span", { "data-out": x.key + "-energy", "data-v": String(t.energy_j), text: mj(t.energy_j) })]);
      var cells = [name, h("td", { "data-out": x.key + "-engine", "data-v": String(t.engine_s), "data-cycles": String(t.cycles), text: ms(t.engine_s) }),
                   h("td", { "data-out": x.key + "-wall", "data-v": String(t.wall_s), text: ms(t.wall_s) }), e];
      if (base) { var d = 100 * (t.energy_j / base.energy_j - 1); cells.push(h("td", { text: (d < 0 ? "−" : "+") + fmt(Math.abs(d), 1) + "%" })); }
      tbody.appendChild(h("tr", {}, cells));
    });
    tb.appendChild(tbody);
    self.res.innerHTML = "";
    self.res.appendChild(h("div", { class: "tw", tabindex: "0", role: "region", "aria-label": "Results, scrolls sideways" }, [tb]));
    var ctxEnd = sc.P + sc.S * (sc.N + sc.O);
    self.note.textContent = "Context at the end of the task: " + ctxEnd + " tokens" + (ctxEnd > R3.context ? ", past the engine's built context of " + R3.context + ": these figures are a structural extrapolation of the model, not validated." : ", within the built context of " + R3.context + ".");
    self.note.className = "cnote" + (ctxEnd > R3.context ? " warn" : "");
    if (propagate) self.propagate();
  };
  Calc.prototype.updateMask = function (propagate) {
    var sc = this.scen, m = tokCycles(sc.p, "full", sc.n), u = tokCycles(sc.p, "full"), f = R3.clock_hz;
    var tb = h("table", { class: "ctab" });
    tb.appendChild(h("thead", {}, [h("tr", {}, ["Case", "Cycles per generated token", "Time at 50 MHz", "Energy (vectorless 0.418 W)"].map(function (x) { return h("th", { scope: "col", text: x }); }))]));
    var tbody = h("tbody");
    [["With the mask", m, "masked"], ["Without", u, "unmasked"]].forEach(function (r) {
      tbody.appendChild(h("tr", {}, [h("th", { scope: "row", text: r[0] }), h("td", { "data-out": r[2] + "-cycles", "data-v": String(r[1]), text: fmt(r[1]) }),
        h("td", { text: fmt(1e6 * r[1] / f, 1) + " µs" }), h("td", { text: fmt(1e6 * R3.active_w * r[1] / f, 1) + " µJ" })]));
    });
    tb.appendChild(tbody);
    this.res.innerHTML = "";
    this.res.appendChild(h("p", { class: "big", "data-out": "saving", "data-v": String(u - m), text: fmt(u - m) + " cycles saved per token: " + fmt(100 * (u - m) / u, 1) + "% fewer" }));
    this.res.appendChild(h("div", { class: "tw", tabindex: "0", role: "region", "aria-label": "Results, scrolls sideways" }, [tb]));
    this.note.textContent = "Saving = " + R3.mask_saving_per_row + " × (" + R3.vocab + " − n) cycles, from the model's LM-head rows: " + R3.lm_row_allowed + " cycles per allowed row, " + R3.lm_row_masked + " per masked row.";
    if (propagate) this.propagate();
  };
  Calc.prototype.propagate = function () {
    var self = this;
    Object.keys(LAB.anims).forEach(function (k) {
      var a = LAB.anims[k];
      if (a.root.getAttribute("data-lever") === self.lever) {
        var sc = {}; for (var q in self.scen) sc[q] = self.scen[q];
        a.setScen(sc);
      }
    });
  };

  /* ---------------------------------------------------------------- start --------------------------------------- */
  Array.prototype.forEach.call(document.querySelectorAll('[data-anim="timeline"]'), function (r) { new Timeline(r); });
  Array.prototype.forEach.call(document.querySelectorAll('[data-anim="mask"]'), function (r) { new MaskAnim(r); });
  Array.prototype.forEach.call(document.querySelectorAll("[data-calc]"), function (r) { new Calc(r); });
})();
