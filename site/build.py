#!/usr/bin/env python3
"""Build site/public/ (the Inference Architecture Lab site) from the repository's documents, so the numbers cannot drift.

  python3 site/build.py            build site/public/ (fails on a bad fact, a missing evidence path, a number that is
                                   not in the data and evidence files, or a forbidden word)
  python3 site/build.py --check    build in memory; exit 1 if site/public is stale or any check fails (CI)

Reads: docs/*.md, docs/decisions.yaml, docs/levers.yaml, results/* (results/investigation/ included), spec/layer_norm/*,
model/precision_sweep.py, the R3 engine model, README.md and the CI workflow. Pages: site/src/home.html (/),
method.html, instrument.html, decisions.html and levers/<slug>.html (full lever pages; the others are generated from
docs/levers.yaml), each wrapped in site/src/layout.html. {{fact:key}} becomes a link to the document the figure came
from, and the build fails if the figure is not in that document. A link to #id that is on another page is rewritten
to that page; a link to an id or page that does not exist fails the build. site/lab.py exports the R3 model's
coefficients (public/r3.json, also embedded in the lever pages) and writes site/tests/expected.json, the Python
reference values that site/check.js compares the browser animations and calculators with. Every number in the visible text must occur in one of the
source files, be computed by the build from a source table, or be listed in site/numbers_allow.txt with a reason.
Python standard library and PyYAML only.
"""
import glob
import html
import os
import re
import hashlib
import json
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from mdlite import ROOT, blob_url, read  # noqa: E402
import r4  # noqa: E402
import sections  # noqa: E402
import lab  # noqa: E402
import arch  # noqa: E402
import drawers  # noqa: E402
import flow  # noqa: E402
import denylist  # noqa: E402
import approaches  # noqa: E402
import techniques  # noqa: E402
import cards  # noqa: E402
import entrant  # noqa: E402
import refs  # noqa: E402
import proposals  # noqa: E402
from facts import FACTS  # noqa: E402

PUBLIC = os.path.join(HERE, "public")
STATIC = ["style.css", "app.js", "approaches.js", "proposals.js", "techniques.js", "lab.js", "favicon.svg", "vercel.json"]
FORBIDDEN = ["added later", "post hoc", "post-hoc", "posthoc", "labelled as added", "ai coding assistant"]
# Names that must never appear are checked by hash, so this public file does not spell them out: SHA-256 (first 16 hex
# digits) of each lower-case word sequence of one to three words. Add one with hashlib.sha256(b"name").hexdigest()[:16].
FORBIDDEN_SHA = {"1d508b2a8c330d96", "039ddbf8683afd2c", "89815ade6d5de4c2"}
WORDS = re.compile(r"\b(we|our|us)\b", re.I)
SOURCES = ["docs/*.md", "docs/decisions.yaml", "results/*.md", "results/*.json", "results/ln_power/README.md", "results/ln_acceptance/README.md", "results/ln_acceptance/v21/README.md", "results/vivado_2026_1/README.md", "results/ooc_token_engine_20.0ns_summary.txt",
           "spec/layer_norm/spec.md", "spec/layer_norm/spec.yaml", "model/precision_sweep.py", "notebooks/precision_sweep_colab.ipynb", "README.md",
           ".github/workflows/regression.yml", "results/precision_sweep/*.json", "results/precision_sweep/*.md", "results/precision_sweep_3000/*.md",
           "results/investigation/*.md", "results/investigation/*.json", "site/references.yaml", "site/published_work.yaml"]
LEAD_Q = "Which improvements make agent workloads faster and cheaper, and where does each stop paying?"   # quoted on the landing card: byte for byte
HOME_DESC = (LEAD_Q + " Each is screened in a system simulation driven by real agent traces, checked on real GPUs against predictions committed in advance, "
             "and, where the hardware design decides the answer, measured as a mechanism on a test engine.")
H1 = "Optimising for agentic inference"
# The viewpoint the whole investigation is written from, stated once per page from this one constant (task site-13a).
def viewpoint_p():
    return (f'<p class="viewpoint"><b>Why this study.</b> Agent workloads load hardware differently from chat '
            f'{refs.cite(["tracelab", "copilot", "agentchar"])}. '
            f'<b>The question:</b> what would make a chip, and its system, optimal for them (designs here are simulated; GPUs are measured)?</p>')


NUM = re.compile(r"\d+(?:[.,]\d+)*")


def fact(key):
    disp, doc, needle = FACTS[key]
    if needle not in read(doc):
        sys.exit(f"build.py: fact '{key}': {needle!r} is not in {doc}")
    return f'<a class="fact" href="{blob_url(doc)}" title="source: {doc}">{html.escape(disp)}</a>'


def norm(tok):
    t = tok.replace(",", "")
    return str(int(t)) if t.isdigit() else t


def numbers_in(text):
    return {norm(m) for m in NUM.findall(text)}


def visible(page):
    page = re.sub(r"(?is)<(script|style)\b.*?</\1>", " ", page)
    page = re.sub(r"(?is)<head>.*?</head>", " ", page)
    page = re.sub(r"<[^>]+>", " ", page)
    return html.unescape(page)


def allowed():
    out = {}
    for line in read("site/numbers_allow.txt").splitlines():
        body, _, reason = line.partition("#")
        for tok in body.split():
            out[norm(tok)] = reason.strip()
        if body.strip() and not reason.strip():
            sys.exit("numbers_allow.txt: every entry needs a reason after '#'")
    return out


def check_page(page):
    errors = []
    text = visible(refs.strip_cites(page))
    low = page.lower()
    for w in FORBIDDEN:
        if w in low:
            errors.append(f"forbidden text: {w!r}")
    toks = re.findall(r"[a-z0-9]+", low)
    for n in (1, 2, 3):
        for i in range(len(toks) - n + 1):
            g = " ".join(toks[i:i + n])
            if hashlib.sha256(g.encode()).hexdigest()[:16] in FORBIDDEN_SHA:
                errors.append(f"forbidden name (hashed list), near: {' '.join(toks[max(0, i - 4):i])!r}")
    for m in WORDS.finditer(text):
        ctx = text[max(0, m.start() - 40):m.end() + 40].replace("\n", " ")
        errors.append(f"first-person word {m.group(0)!r}: ...{ctx}...")
    corpus = set()
    for pat in SOURCES:
        for f in glob.glob(os.path.join(ROOT, pat)):
            corpus |= numbers_in(open(f, encoding="utf-8", errors="replace").read())
    ok = corpus | set(allowed()) | {norm(k) for k in sections.DERIVED}
    bad = sorted({t for t in numbers_in(text) if t not in ok}, key=lambda s: [float(x) for x in s.split(".") if x] if s.count(".") > 1 else [float(s)])
    if bad:
        errors.append("numbers shown that are in no source file (add the source, or an entry with a reason to site/numbers_allow.txt): " + ", ".join(bad))
    return errors


NAV = [("answers", "Key results", False), ("/what-pays", "What pays", False), ("/gpu-check", "GPUs", False), ("/approaches", "Approaches", False), ("/proposals", "Proposals", False), ("/method", "Method", False), ("/techniques", "Techniques", False), ("/questions", "Questions", False), ("/instrument", "Test engine", False),
       ("/instrument#spec", "Specification", True), ("/instrument#verification", "Verification", True), ("/decisions", "Decisions", True)]
SUMMARY_PAGES = ["what-pays.html", "gpu-check.html", "hardware.html", "architect.html"]


def nav(page):
    out = []
    for href, lab_, key in NAV:
        if not href.startswith("/"):
            href = ("#" if page == "index.html" else "/#") + href
        cur = {"method.html": "/method", "instrument.html": "/instrument", "decisions.html": "/decisions", "approaches.html": "/approaches", "proposals.html": "/proposals", "techniques.html": "/techniques", "questions.html": "/questions", "what-pays.html": "/what-pays", "gpu-check.html": "/gpu-check"}.get(page)
        if page.startswith("levers/") and lab_ == "Levers":
            cur = href
        a = ' aria-current="page"' if href == cur else ""
        out.append(f'<a href="{href}"{" class=\"key\"" if key else ""}{a}>{lab_}</a>')
    return "".join(out)


def add_viewpoint(body):
    """Put the viewpoint line directly after the first lead paragraph that follows the h1 (the lead itself is not touched)."""
    h = body.find("<h1")
    m = re.compile(r'<p class="lead">.*?</p>', re.S).search(body, h) if h >= 0 else None
    if not m:
        sys.exit("build.py: no h1 + lead to put the viewpoint line after")
    return body[:m.end()] + viewpoint_p() + body[m.end():]


def url_of(page):
    return "/" if page == "index.html" else "/" + page[:-5]


def fill(tpl, parts):
    page = re.sub(r"\{\{fact:(\w+)\}\}", lambda m: fact(m.group(1)), tpl)
    for k, v in parts.items():
        page = page.replace("{{" + k + "}}", v)
    return page


def link_pass(pages):
    """Point #id links at the page that holds the id; fail on an id or page that does not exist."""
    ids = {p: set(re.findall(r'\sid="([^"]+)"', h)) for p, h in pages.items()}
    where = {}
    for p, s in ids.items():
        for i in s:
            where.setdefault(i, p)
    urls = {url_of(p): p for p in pages}
    errors = []
    out = {}
    for p, h in pages.items():
        def fix(m):
            href = m.group(1)
            if href.startswith("#") and len(href) > 1:
                i = href[1:]
                if i in ids[p]:
                    return m.group(0)
                if i in where:
                    return f'href="{url_of(where[i])}#{i}"'
                errors.append(f"{p}: link to #{i}, which is on no page")
            elif href.startswith("/") and not href.startswith("//"):
                path, _, frag = href.partition("#")
                if path == "/" and frag and frag not in ids["index.html"] and frag in where:   # the section moved to its own page
                    return f'href="{url_of(where[frag])}#{frag}"'
                if path not in urls and path not in ("/style.css", "/app.js", "/lab.js", "/approaches.js", "/proposals.js", "/techniques.js", "/favicon.svg", "/og.png", "/r3.json"):
                    errors.append(f"{p}: link to {href}: no such page")
                elif frag and path in urls and frag not in ids[urls[path]]:
                    errors.append(f"{p}: link to {href}: no id {frag!r} on that page")
            return m.group(0)
        out[p] = re.sub(r'href="([^"]*)"', fix, h)
    if errors:
        sys.exit("build.py: broken links:\n  " + "\n  ".join(errors))
    return out


def build():
    """Returns {path relative to site/: content} for every generated file."""
    r3 = lab.export()
    doc = lab.levers_doc()
    parts = sections.all_sections()
    sections.agents_consistency()
    layout = read("site/src/layout.html")
    bodies = {
        "index.html": ("Optimising for agentic inference: Inference Architecture Lab", HOME_DESC,
                       fill(read("site/src/home.html"), {**lab.home(doc), **arch.parts(doc)}).replace("{{answers}}", "{{answers}}"), False),
        "method.html": ("Method and glossary: Inference Architecture Lab", "How each figure is obtained: metrics, workload, the evidence ladder, calibration of the engine model, research questions, and a glossary of every term.",
                        fill(read("site/src/method.html"), {**lab.method(doc), **arch.method_parts()}), False),
        "instrument.html": ("The test engine, a decoder on an FPGA: Inference Architecture Lab",
                            "A two-layer decoder on an Artix-7 that measures what one mechanism costs in cycles and power: first results, number formats, LayerNorm designs and agent features, with the specification, verification, defects and the evidence behind each figure.",
                            fill(read("site/src/instrument.html"), {**parts, **lab.engine_results(doc)}), False),
        "decisions.html": ("Design decisions for a chip optimised for agentic workloads: Inference Architecture Lab", "What was asked, which options were weighed, what was chosen and by whom, and the evidence.",
                           fill(read("site/src/decisions.html"), parts), False),
    }
    bodies["approaches.html"] = approaches.entry()
    bodies["techniques.html"] = techniques.entry()
    bodies["proposals.html"] = proposals.entry()
    bodies["questions.html"] = entrant.questions_entry()
    bodies["references.html"] = refs.entry()
    sp = {"bottlenecks": entrant.bottlenecks_html(), "nohbm": entrant.nohbm_html(), "timedtrait": entrant.timed_trait(), "timeddrawers": entrant.timed_drawers(), "screenh1": cards.screen_h1(), "screenh2": cards.screen_h2(), "gpusign": cards.gpu_sign(), "archh1": arch.summary_line()}
    for name, title, desc in (("what-pays", "The simulation study: what each improvement adds, and whether it holds: Inference Architecture Lab", "Twelve levers run alone and stacked in a system simulation driven by agent traces: what each adds, which gains hold in every cell, and the workload that drives it."),
                              ("gpu-check", "The GPU check: predictions against measurements: Inference Architecture Lab", "Predictions committed before the first GPU run, set beside what was measured, with whether the sign agreed, the method and the caveats."),
                              ("hardware", "Where the hardware design matters: Inference Architecture Lab", "Three candidates where the answer depends on the hardware design, what the simulation says about each and what the test engine can measure."),
                              ("architect", "What an architect needs to know: Inference Architecture Lab", "The design decisions of a token-in, token-out inference system for agent workloads and where the evidence stands on each.")):
        bodies[name + ".html"] = (title, desc, fill(read(f"site/src/{name}.html"), {**lab.home(doc), **arch.parts(doc), **sp}), False)
    for path, pg in {**lab.lever_pages(doc, r3), **arch.pages(doc)}.items():
        bodies[path] = (pg["title"], pg["desc"], fill(pg["body"], {}), pg["script"])
    n_panel = refs.verify_numbers(SOURCES)
    print(f"published work: {n_panel} panel entries; every number in their lab text is in a results file")
    n_checked = r4.crosscheck()
    print(f"r4 crosscheck: {n_checked} distinct percentages equal the investigation document's")
    r3json = json.dumps(r3, sort_keys=True, separators=(",", ":"))
    pages = {}
    LEVER_SLUGS = {lv["slug"] for lv in doc["levers"]}
    for path, (title, desc, body, script) in bodies.items():
        if path == "index.html":
            body = (body.replace("{{answers}}", drawers.answers()).replace("{{herograph}}", flow.hero_graphic(doc))
                    .replace("{{topiccards}}", cards.topic_cards("approaches.html" in bodies)))
        body = drawers.drawerise(body)
        if path.startswith("levers/") and path[7:-5] in LEVER_SLUGS:
            body = drawers.fold_lever(body)
        if path in ("method.html", "instrument.html"):
            body = drawers.fold_sections(body)
        body = flow.flow(add_viewpoint(body), path)
        body = refs.inject_lever(path, body)
        scr = '<script src="/app.js"></script>'
        if path == "approaches.html":
            scr += '\n<script src="/approaches.js"></script>'
        if path == "techniques.html":
            scr += '\n<script src="/techniques.js"></script>'
        if path == "proposals.html":
            scr += '\n<script src="/proposals.js"></script>'
        if script:
            scr = f'<script type="application/json" id="r3">{html.escape(r3json, quote=False)}</script>\n<script src="/lab.js"></script>\n' + scr
        page = fill(layout, {"title": html.escape(title), "desc": html.escape(desc), "canon": url_of(path) if path != "index.html" else "",
                             "nav": nav(path), "body": body, "scripts": scr})
        left = re.findall(r"\{\{[^}]+\}\}", page)
        if left:
            sys.exit(f"build.py: {path}: unfilled placeholders {sorted(set(left))}")
        pages[path] = page
    pages = link_pass(pages)
    files = {"public/" + p: h for p, h in pages.items()}
    for n in STATIC:
        files["public/" + n] = read("site/" + n)
    files["public/r3.json"] = json.dumps(r3, indent=1, sort_keys=True) + "\n"
    files["tests/expected.json"] = json.dumps(lab.expected(), indent=1, sort_keys=True) + "\n"
    return files


def main():
    files = build()
    errs = []
    for p, c in files.items():
        if p.endswith(".html"):
            errs += [f"{p}: {e}" for e in check_page(c)]
            errs += [f"{p}: {e}" for e in flow.check(c, p[len("public/"):])]
            errs += [f"{p}: {e}" for e in refs.check_page(c, p)]
    for p, c in files.items():                              # leak guard: every generated public file, not only the pages
        if p.startswith("public/") and p.endswith((".html", ".js", ".css", ".svg", ".json")):
            errs += [f"{p}: {e}" for e in denylist.check(c, p)]
    if "--check" in sys.argv:                               # and what is on disk in site/public
        for f in glob.glob(os.path.join(PUBLIC, "**", "*"), recursive=True):
            if os.path.isfile(f) and f.endswith((".html", ".js", ".css", ".svg", ".json")):
                errs += [f"{os.path.relpath(f, HERE)}: {e}" for e in denylist.check(open(f, encoding="utf-8", errors="replace").read(), f)]
    idx = files["public/index.html"]
    lead_ok = f'<p class="lead">{LEAD_Q} ' in idx and f"<h1>{H1}</h1>" in idx and f'<meta property="og:description" content="{LEAD_Q} ' in idx
    errs += [f"architect.html: {e}" for e in arch.trace_check(files["public/architect.html"])]
    if not lead_ok:
        errs.append("index.html: the h1, the hero lead's first sentence or og:description differs from the text quoted on the landing card")
    for p, c in files.items():                              # the viewpoint line on the home page and every summary and lever page
        if p.endswith(".html") and viewpoint_p() not in c:
            errs.append(f"{p}: the framing line is missing")
        if p.endswith(".html"):
            for ph in ("the lab's chip", "our chip", "the lab&#x27;s chip", "the lab&#39;s chip"):
                if ph in c.lower():
                    errs.append(f"{p}: forbidden phrase {ph!r}")
    for w in sections.WARNINGS:
        print("warning:", w)
    if errs:
        print("\n".join("FAIL " + e for e in errs))
        sys.exit(1)
    if "--check" in sys.argv:
        stale = [n for n, c in files.items() if not os.path.exists(os.path.join(HERE, n)) or open(os.path.join(HERE, n), encoding="utf-8").read() != c]
        gone = [os.path.relpath(f, HERE) for f in glob.glob(os.path.join(PUBLIC, "**", "*.html"), recursive=True) if os.path.relpath(f, HERE) not in files]
        if stale or gone:
            sys.exit(f"site is stale: {', '.join(stale + gone)} differ from build.py's output; run python3 site/build.py")
        print(f"site/public is up to date ({sum(1 for n in files if n.endswith('.html'))} pages); numbers, facts, links, evidence paths and wording checked")
        return
    for f in glob.glob(os.path.join(PUBLIC, "**", "*.html"), recursive=True):
        if os.path.relpath(f, HERE) not in files:
            os.remove(f)
    for n, c in files.items():
        fp = os.path.join(HERE, n)
        os.makedirs(os.path.dirname(fp), exist_ok=True)
        with open(fp, "w", encoding="utf-8") as f:
            f.write(c)
    print("wrote", len(files), f"files ({sum(len(c) for c in files.values()) // 1024} KB); {len(sections.DERIVED)} derived numbers")


if __name__ == "__main__":
    main()
