/* Approaches in the field: the class-by-class reveal of the map and the time sweep of the task chart.
   Everything is drawn in the HTML; this file only shows and hides it. Without scripts, or with reduced motion, all of it is shown
   and nothing plays by itself. */
(function () {
  "use strict";
  var $ = function (s, r) { return (r || document).querySelector(s); };
  var $$ = function (s, r) { return Array.prototype.slice.call((r || document).querySelectorAll(s)); };
  var reduce = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  /* ---- the map: classes 1 to 6 appear one by one ---- */
  var map = $("#ap-map");
  if (map) {
    var shown = 6, timer = null, started = false;
    var playBtn = $("#ap-play"), stepBtn = $("#ap-step"), allBtn = $("#ap-all"), count = $("#ap-count"), leg = $$("#ap-leg li");
    var items = $$("[data-class]", map);
    var render = function () {
      items.forEach(function (el) { el.classList.toggle("rv-off", Number(el.getAttribute("data-class")) > shown); });
      leg.forEach(function (li) { li.classList.toggle("on", shown > 0 && shown < 6 && Number(li.getAttribute("data-cap")) === shown); });
      if (count) count.textContent = shown + " of 6 classes shown";
    };
    var stop = function () { if (timer) { clearInterval(timer); timer = null; } if (playBtn) { playBtn.textContent = "Play"; playBtn.setAttribute("aria-pressed", "false"); } };
    var tick = function () { if (shown >= 6) { stop(); return; } shown += 1; render(); if (shown >= 6) stop(); };
    var play = function () {
      if (shown >= 6) { shown = 0; render(); }
      if (playBtn) { playBtn.textContent = "Pause"; playBtn.setAttribute("aria-pressed", "true"); }
      timer = setInterval(tick, 1500);
    };
    if (playBtn) playBtn.addEventListener("click", function () { if (timer) stop(); else play(); });
    if (stepBtn) stepBtn.addEventListener("click", function () { stop(); shown = shown >= 6 ? 1 : shown + 1; render(); });
    if (allBtn) allBtn.addEventListener("click", function () { stop(); shown = 6; render(); });
    render();
    if (!reduce && "IntersectionObserver" in window) {
      var io = new IntersectionObserver(function (es) {
        es.forEach(function (e) { if (e.isIntersecting && !started) { started = true; shown = 0; render(); play(); io.disconnect(); } });
      }, { threshold: 0.5 });
      io.observe(map);
    }
  }

  /* ---- the task chart: a clock sweeps along the common seconds scale ---- */
  var tl = $("#ap-tl");
  if (tl) {
    var x0 = Number(tl.getAttribute("data-x0")), x1 = Number(tl.getAttribute("data-x1")), mx = Number(tl.getAttribute("data-max"));
    var clip = $("#ap-tl-clip-r"), now = $("#ap-tl-now"), rng = $("#ap-tl-t"), out = $("#ap-tl-out"), pbtn = $("#ap-tl-play"), rbtn = $("#ap-tl-reset");
    var raf = null, t0 = 0, from = 0, dur = 9000, shownT = 1000, tstarted = false;
    var setT = function (v) {
      shownT = Math.max(0, Math.min(1000, v));
      var x = x0 + (x1 - x0) * shownT / 1000;
      if (clip) { clip.setAttribute("x", "0"); clip.setAttribute("width", String(x)); }
      if (now) { now.setAttribute("x1", String(x)); now.setAttribute("x2", String(x)); now.style.display = shownT >= 1000 ? "none" : ""; }
      if (rng) rng.value = String(Math.round(shownT));
      if (out) out.textContent = Math.round(mx * shownT / 1000) + " s";
    };
    var halt = function () { if (raf) { cancelAnimationFrame(raf); raf = null; } if (pbtn) { pbtn.textContent = "Play"; pbtn.setAttribute("aria-pressed", "false"); } };
    var frame = function (ts) {
      var v = from + (ts - t0) / dur * 1000;
      if (v >= 1000) { setT(1000); halt(); return; }
      setT(v); raf = requestAnimationFrame(frame);
    };
    var go = function () {
      if (shownT >= 1000) setT(0);
      from = shownT;
      if (pbtn) { pbtn.textContent = "Pause"; pbtn.setAttribute("aria-pressed", "true"); }
      raf = requestAnimationFrame(function (ts) { t0 = ts; frame(ts); });
    };
    if (pbtn) pbtn.addEventListener("click", function () { if (raf) halt(); else go(); });
    if (rbtn) rbtn.addEventListener("click", function () { halt(); setT(1000); });
    if (rng) rng.addEventListener("input", function () { halt(); setT(Number(rng.value)); });
    setT(1000);
    if (!reduce && "IntersectionObserver" in window) {
      var io2 = new IntersectionObserver(function (es) {
        es.forEach(function (e) { if (e.isIntersecting && !tstarted) { tstarted = true; setT(0); go(); io2.disconnect(); } });
      }, { threshold: 0.5 });
      io2.observe(tl);
    }
  }
})();
