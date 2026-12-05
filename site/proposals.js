/* Proposals (site-13e): starts and replays the animations the page already draws. Everything is in the HTML and CSS; this file only
   adds the class that starts an animation. With reduced motion, or without scripts, each diagram shows one still state, nothing
   moves and the Replay buttons are hidden. */
(function () {
  "use strict";
  var $$ = function (s, r) { return Array.prototype.slice.call((r || document).querySelectorAll(s)); };
  var reduce = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  $$(".pdiag").forEach(function (d) {
    var btn = d.querySelector(".preplay");
    if (reduce) { if (btn) btn.hidden = true; return; }
    var run = function () { d.classList.remove("pa-run"); void d.getBoundingClientRect(); d.classList.add("pa-run"); };
    if (btn) btn.addEventListener("click", run);
    if ("IntersectionObserver" in window) {
      var io = new IntersectionObserver(function (es) {
        es.forEach(function (e) { if (e.isIntersecting) { run(); io.disconnect(); } });
      }, { threshold: 0.6 });
      io.observe(d);
    }
  });
})();
