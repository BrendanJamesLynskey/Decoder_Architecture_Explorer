/* Theme toggle, section menu on phones, nav highlight, deep links that open their drawers, drawers open for print. */
(function () {
  "use strict";
  var $ = function (s, r) { return (r || document).querySelector(s); };
  var $$ = function (s, r) { return Array.prototype.slice.call((r || document).querySelectorAll(s)); };

  var themeBtn = $("#theme");
  function applyTheme(t) { if (t) document.documentElement.setAttribute("data-theme", t); }
  if (themeBtn) themeBtn.addEventListener("click", function () {
    var cur = document.documentElement.getAttribute("data-theme");
    var dark = cur === "dark" || (!cur && window.matchMedia("(prefers-color-scheme: dark)").matches);
    var t = dark ? "light" : "dark"; applyTheme(t);
    try { localStorage.setItem("theme", t); } catch (e) { /* storage blocked: the choice lasts for this visit */ }
  });

  var mbtn = $("#menu"), nv = $("#nav");
  function closeMenu() { if (nv) { nv.classList.remove("open"); } if (mbtn) { mbtn.setAttribute("aria-expanded", "false"); } }
  if (mbtn && nv) {
    mbtn.addEventListener("click", function () { var o = nv.classList.toggle("open"); mbtn.setAttribute("aria-expanded", String(o)); });
    nv.addEventListener("click", function (e) { if (e.target.tagName === "A") closeMenu(); });
    document.addEventListener("keydown", function (e) { if (e.key === "Escape") closeMenu(); });
  }

  /* nav highlight: the section nearest the top of the window */
  var links = $$("nav a").filter(function (a) { return /^#[\w-]+$/.test(a.getAttribute("href")); }), secs = links.map(function (a) { return $(a.getAttribute("href")); });
  if ("IntersectionObserver" in window) {
    var io = new IntersectionObserver(function (es) {
      es.forEach(function (e) {
        if (e.isIntersecting) links.forEach(function (a) { a.setAttribute("aria-current", String(a.getAttribute("href") === "#" + e.target.id)); });
      });
    }, { rootMargin: "-20% 0px -70% 0px" });
    secs.forEach(function (s) { if (s) io.observe(s); });
  }

  /* a link to something inside a closed drawer opens the drawers around it */
  function openFor(id) {
    var t = id && document.getElementById(id);
    if (!t) return;
    for (var n = t; n; n = n.parentElement) if (n.tagName === "DETAILS") n.open = true;
    t.scrollIntoView();
  }
  window.addEventListener("hashchange", function () { openFor(decodeURIComponent(location.hash.slice(1))); });
  if (location.hash) openFor(decodeURIComponent(location.hash.slice(1)));
  document.addEventListener("click", function (e) {
    var a = e.target.closest && e.target.closest("a[href^='#']");
    if (a && a.getAttribute("href").length > 1) setTimeout(function () { openFor(a.getAttribute("href").slice(1)); }, 0);
  });

  /* the architect's decision rows are open in the HTML; on a phone each is a collapsed row */
  if (window.matchMedia && window.matchMedia("(max-width: 860px)").matches) {
    $$("details.decision").forEach(function (d) { if (!(location.hash && d.id === location.hash.slice(1))) d.open = false; });
  }

  /* expand / collapse all inside a section */
  $$("button[data-open],button[data-close]").forEach(function (b) {
    b.addEventListener("click", function () {
      var open = b.hasAttribute("data-open"), root = $(b.getAttribute(open ? "data-open" : "data-close"));
      $$("details", root).forEach(function (d) { d.open = open; });
    });
  });

  /* print: every drawer open, restored afterwards */
  var was = [];
  window.addEventListener("beforeprint", function () { was = $$("details").filter(function (d) { return !d.open; }); was.forEach(function (d) { d.open = true; }); });
  window.addEventListener("afterprint", function () { was.forEach(function (d) { d.open = false; }); was = []; });
})();
