/* Techniques page: the bracketing replay (play, step, show all) and the replay of the prediction chart.
   Everything is drawn in the HTML; this file only shows and hides it. Without scripts, or with reduced motion, all of it is shown
   and nothing plays by itself. */
(function () {
  "use strict";
  var $ = function (s, r) { return (r || document).querySelector(s); };
  var $$ = function (s, r) { return Array.prototype.slice.call((r || document).querySelectorAll(s)); };
  var reduce = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  /* ---- bracketing: probes 1..n appear one by one; the range bar shows where the answer lies ---- */
  var svg = $("#tq-br");
  if (svg) {
    var steps = $$("#tq-br-steps li"), total = steps.length, shown = total, timer = null, started = false;
    var playBtn = $("#tq-br-play"), stepBtn = $("#tq-br-step"), allBtn = $("#tq-br-all"), count = $("#tq-br-count");
    var groups = $$(".stp", svg);
    var render = function () {
      groups.forEach(function (g) {
        var n = Number(g.getAttribute("data-n")), only = g.getAttribute("data-only") === "1";
        g.classList.toggle("rv-off", only ? (n !== shown) : (n > shown));
      });
      steps.forEach(function (li) {
        var n = Number(li.getAttribute("data-n"));
        li.classList.toggle("rv-off", n > shown);
        li.classList.toggle("on", shown < total && n === shown);
      });
      if (count) count.textContent = shown + " of " + total + " probes shown";
    };
    var stop = function () { if (timer) { clearInterval(timer); timer = null; } if (playBtn) { playBtn.textContent = "Play"; playBtn.setAttribute("aria-pressed", "false"); } };
    var tick = function () { if (shown >= total) { stop(); return; } shown += 1; render(); if (shown >= total) stop(); };
    var play = function () {
      if (shown >= total) { shown = 0; render(); }
      if (playBtn) { playBtn.textContent = "Pause"; playBtn.setAttribute("aria-pressed", "true"); }
      timer = setInterval(tick, 1600);
    };
    if (playBtn) playBtn.addEventListener("click", function () { if (timer) stop(); else play(); });
    if (stepBtn) stepBtn.addEventListener("click", function () { stop(); shown = shown >= total ? 1 : shown + 1; render(); });
    if (allBtn) allBtn.addEventListener("click", function () { stop(); shown = total; render(); });
    render();
    if (!reduce && "IntersectionObserver" in window) {
      var io = new IntersectionObserver(function (es) {
        es.forEach(function (e) { if (e.isIntersecting && !started) { started = true; shown = 0; render(); play(); io.disconnect(); } });
      }, { threshold: 0.6 });
      io.observe(svg);
    }
  }

  /* ---- prediction against measurement: bands grow, then the dots appear (CSS does the motion, only when allowed) ---- */
  var rs = $("#tq-respec");
  if (rs) {
    var replay = function () {
      rs.classList.remove("play");
      void rs.getBoundingClientRect();
      rs.classList.add("play");
    };
    var btn = $("#tq-rs-play");
    if (btn) btn.addEventListener("click", replay);
    if (!reduce && "IntersectionObserver" in window) {
      var io2 = new IntersectionObserver(function (es) {
        es.forEach(function (e) { if (e.isIntersecting) { replay(); io2.disconnect(); } });
      }, { threshold: 0.6 });
      io2.observe(rs);
    }
  }
})();
