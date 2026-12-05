"""What published work says (site-13d): the reference list, the panels that cite it and the /references page.

Every citation is defined once, in site/references.yaml; every panel is a list in site/published_work.yaml. This module
numbers the references in file order, renders a panel as a closed drawer or as the "Published work" row of a question card,
and builds /references. The build fails if

  - a panel cites an id that is not in references.yaml, or a reference is cited by no panel;
  - an entry lacks a field, or has a verdict or flag that is not in the lists below;
  - a number in an entry's `lab` text is in no results file, spec or document of the repository, and not in the `says` of
    the same entry (the lab's own figures are checked against the lab's own files, not against this yaml);
  - a leftover citation marker or an id in a rendered page points at a reference that does not exist (`check_page()`).

  panel_drawer(slot)   the closed "What published work says" drawer for a slot (levers, /hardware, /approaches)
  panel_rows(slot)     the <ul> of one slot, for a question card's drawer
  entry()              the /references page as build.py's `bodies` expects it
  cite(ids)            the numbered links [n] for reference ids
  inject_lever(path, body)   adds a lever page's drawer to its evidence section (after the flow pass)

Python standard library and PyYAML only.
"""
import glob
import html as _html
import os
import re
from html import escape

import yaml

from mdlite import ROOT, read

HERE = os.path.dirname(os.path.abspath(__file__))
VERDICT = {"agrees": "Agrees", "partly": "Partly agrees", "disagrees": "Disagrees", "adds": "Adds", "gap": "Gap in the lab"}
FLAG = {"vendor": "vendor self-report", "authors": "authors' own baseline", "sim": "simulation or model only", "abstract": "read at abstract level only",
        "single": "single author, not replicated", "secondary": "secondary source", "unchecked": "figure not checked against the paper's tables",
        "community": "community measurement"}
KIND = {"paper": "paper", "preprint": "preprint", "dataset": "dataset", "benchmark": "benchmark", "project": "open-source project", "blog": "blog or report",
        "docs": "project documentation", "discussion": "community discussion"}
NUM = re.compile(r"\d+(?:[.,]\d+)*")
CITE_RE = re.compile(r'<a class="cite"[^>]*>.*?</a>', re.S)

# where each slot is shown: label and link, for the "cited on" line of /references
SLOT_WHERE = {f"rq{n}": (f"RQ-{n}", f"/questions#rq{n}") for n in range(8, 23)}
SLOT_WHERE.update({"hardware": ("Hardware: bottlenecks", "/hardware#pw-hardware"), "park-resume": ("Lever: park and resume", "/levers/park-resume#pw-park-resume"),
                   "prefix-reuse": ("Lever: prefix reuse", "/levers/prefix-reuse#pw-prefix-reuse"), "idle-power": ("Lever: idle power", "/levers/idle-power#pw-idle-power"),
                   "approaches": ("Approaches", "/approaches#pw-approaches"), "gaps": ("Disagreements and gaps", "/questions#gaps")})
LEVER_SLOTS = ("park-resume", "prefix-reuse", "idle-power")

_CACHE = {}


def norm(tok):
    t = tok.replace(",", "")
    return str(int(t)) if t.isdigit() else t


def numbers_in(text):
    return {norm(m) for m in NUM.findall(text)}


def load():
    if "d" in _CACHE:
        return _CACHE["d"]
    refs_doc = yaml.safe_load(read("site/references.yaml"))
    pw = yaml.safe_load(read("site/published_work.yaml"))
    assert refs_doc["schema"] == "lab-references/1" and pw["schema"] == "lab-published-work/1", "site/references.yaml or published_work.yaml schema changed"
    refs = refs_doc["refs"]
    byid, order = {}, []
    for i, r in enumerate(refs, 1):
        for k in ("id", "group", "who", "title", "venue", "year", "url", "kind"):
            if k not in r or r[k] in (None, ""):
                raise SystemExit(f"refs.py: reference #{i} ({r.get('id')}) has no {k}")
        if r["id"] in byid:
            raise SystemExit(f"refs.py: reference id {r['id']!r} is defined twice")
        if r["kind"] not in KIND:
            raise SystemExit(f"refs.py: reference {r['id']}: kind {r['kind']!r} is not one of {sorted(KIND)}")
        if not r["url"].startswith("https://"):
            raise SystemExit(f"refs.py: reference {r['id']}: the url must be https")
        r["n"] = i
        byid[r["id"]] = r
        order.append(r["id"])
    used = {}
    for slot, items in pw["panels"].items():
        if slot not in SLOT_WHERE:
            raise SystemExit(f"refs.py: panel slot {slot!r} is not one the site shows")
        for j, e in enumerate(items):
            for k in ("refs", "verdict", "says", "lab"):
                if k not in e:
                    raise SystemExit(f"refs.py: panel {slot} entry {j + 1} has no {k}")
            if e["verdict"] not in VERDICT:
                raise SystemExit(f"refs.py: panel {slot} entry {j + 1}: verdict {e['verdict']!r} is not one of {sorted(VERDICT)}")
            for f_ in e.get("flags") or []:
                if f_ not in FLAG:
                    raise SystemExit(f"refs.py: panel {slot} entry {j + 1}: flag {f_!r} is not one of {sorted(FLAG)}")
            for rid in e["refs"]:
                if rid not in byid:
                    raise SystemExit(f"refs.py: panel {slot} entry {j + 1} cites {rid!r}, which is not in site/references.yaml")
                used.setdefault(rid, []).append(slot)
    unused = [r for r in order if r not in used]
    if unused:
        raise SystemExit(f"refs.py: references cited by no panel (drop them or cite them): {', '.join(unused)}")
    _CACHE["d"] = (byid, order, pw, used)
    return _CACHE["d"]


def verify_numbers(source_patterns):
    """Every number in a `lab` text must be in a results file or document of the repository (not in the two yaml files here)
    or in the `says` of the same entry."""
    byid, order, pw, used = load()
    corpus = set()
    skip = {os.path.join(ROOT, "site", "references.yaml"), os.path.join(ROOT, "site", "published_work.yaml")}
    for pat in source_patterns:
        for f in glob.glob(os.path.join(ROOT, pat)):
            if f not in skip:
                corpus |= numbers_in(open(f, encoding="utf-8", errors="replace").read())
    bad = []
    for slot, items in pw["panels"].items():
        for j, e in enumerate(items):
            ok = corpus | numbers_in(e["says"]) | {str(i) for i in range(10)}
            miss = sorted(t for t in numbers_in(e["lab"]) if t not in ok)
            if miss:
                bad.append(f"{slot} entry {j + 1}: {', '.join(miss)}")
    if bad:
        raise SystemExit("refs.py: numbers in a `lab` text that are in no results file of the repository:\n  " + "\n  ".join(bad))
    return sum(len(v) for v in pw["panels"].values())


def short_name(r):
    return f'{r["who"]} {r["year"]}'


def cite(ids):
    byid, _, _, _ = load()
    out = []
    for rid in sorted(ids, key=lambda i: byid[i]["n"]):
        r = byid[rid]
        out.append(f'<a class="cite" href="/references#ref-{rid}" aria-label="reference {r["n"]}: {escape(short_name(r))}, {escape(r["title"])}" title="{escape(short_name(r))}: {escape(r["title"])}">[{r["n"]}]</a>')
    return '<span class="cites">' + " ".join(out) + "</span>" if out else ""


def entry_li(e):
    flags = "".join(f'<span class="pwflag">{escape(FLAG[f_])}</span>' for f_ in (e.get("flags") or []))
    return (f'<li class="pw {e["verdict"]}"><span class="pwv {e["verdict"]}">{VERDICT[e["verdict"]]}</span> <span class="pws">{escape(e["says"])}</span> {cite(e["refs"])}{flags}'
            f'<span class="pwlab"><b>Against the lab.</b> {escape(e["lab"])}</span></li>')


def tally(items):
    from arch import calc
    c = {k: sum(1 for e in items if e["verdict"] == k) for k in VERDICT}
    parts = []
    for k, label in (("agrees", "agree"), ("partly", "partly agree"), ("disagrees", "disagree"), ("adds", "add a result the lab lacks"), ("gap", "show a gap in the lab")):
        if c[k]:
            parts.append(f'{calc(str(c[k]), "count of the entries of this panel in site/published_work.yaml")} {label}')
    return ", ".join(parts)


def panel_rows(slot):
    _, _, pw, _ = load()
    items = pw["panels"].get(slot)
    if not items:
        return ""
    return f'<ul class="pwlist">{"".join(entry_li(e) for e in items)}</ul>'


def panel_note():
    return ('<p class="src"><b>Method.</b> A literature search of 5 Dec 2026 (four research strands, then a synthesis); an arXiv entry was checked at export.arxiv.org. '
            'Numbers are the sources\' own, with the baseline and method they state. <a href="/techniques#t-literature">How the search was run, and what it cannot show</a>; '
            '<a href="/references">the references</a>.</p>')


def panel_drawer(slot, summary="What published work says"):
    _, _, pw, _ = load()
    items = pw["panels"][slot]
    lead = pw["lead"]["default"]
    return (f'<details class="drawer pwdrawer" id="pw-{slot}"><summary>{escape(summary)}</summary>'
            f'<p class="inshort"><b>In short.</b> Of {len(items)} published findings set beside this result, {tally(items)}.</p>'
            f'<p>{escape(lead)}</p><ul class="pwlist">{"".join(entry_li(e) for e in items)}</ul>{panel_note()}</details>')


def gap_list():
    """The visible bullets of where published work disagrees with the lab or flags a gap (the `gaps` panel)."""
    _, _, pw, _ = load()
    return f'<ul class="pwlist gaplist">{"".join(entry_li(e) for e in pw["panels"]["gaps"])}</ul>'


def inject_lever(path, body):
    """Add a lever page's drawer at the end of its evidence section. The page is already through the flow pass."""
    m = re.match(r"levers/(.+)\.html$", path)
    if not m or m.group(1) not in LEVER_SLOTS:
        return body
    slot = m.group(1)
    i = body.find('<section id="evidence"')
    j = body.find("</div></section>", i)
    if i < 0 or j < 0:
        raise SystemExit(f"refs.py: {path}: no evidence section to put the published-work drawer in")
    return body[:j] + panel_drawer(slot) + body[j:]


# ----------------------------------------------------------------------------------------------------------------------
# /references
# ----------------------------------------------------------------------------------------------------------------------
def cited_on(rid, used):
    seen, out = set(), []
    for slot in used[rid]:
        if slot in seen:
            continue
        seen.add(slot)
        lab_, href = SLOT_WHERE[slot]
        out.append(f'<a href="{href}">{escape(lab_)}</a>')
    return ", ".join(out)


def references_body():
    byid, order, pw, used = load()
    groups = []
    for rid in order:
        g = byid[rid]["group"]
        if not groups or groups[-1][0] != g:
            groups.append((g, []))
        groups[-1][1].append(byid[rid])
    from arch import calc
    n = len(order)
    hero = ('<section class="hero lhero" id="top"><div class="wrap"><p class="kicker"><a href="/techniques#t-literature">Techniques</a> · references</p>'
            '<h1>References: the published work the panels cite</h1>'
            f'<p class="lead">{calc(str(n), "count of references in site/references.yaml")} sources, each defined once and numbered; a panel named "What published work says" links to them. Academic papers, open-source serving projects, published datasets and benchmarks, and GPU makers\' own documentation as baselines.</p>'
            '<nav class="lnav" aria-label="On this page"><a href="#list">The list</a><a href="/techniques#t-literature">How the search was run →</a><a href="/questions#gaps">Where published work disagrees →</a></nav></div></section>')
    secs = []
    for gi, (g, rs) in enumerate(groups):
        lis = []
        for r in rs:
            lis.append(f'<li id="ref-{r["id"]}"><span class="refwho">{escape(r["who"])}</span>, <a href="{escape(r["url"])}">{escape(r["title"])}</a>. {escape(r["venue"])}, {r["year"]}. '
                       f'<span class="pwflag">{KIND[r["kind"]]}</span> <span class="refon">Cited on: {cited_on(r["id"], used)}.</span></li>')
        secs.append(f'<h3>{escape(g)}</h3><ol class="reflist" start="{rs[0]["n"]}">{"".join(lis)}</ol>')
    sec = ('<section id="list" data-name="the reference list"><div class="wrap"><h2>The reference list, by topic</h2>'
           '<p>The first author or the project, the title as linked, the venue and the year. A tag marks a non-peer-reviewed or non-academic source. The venue is the one the source states.</p>'
           + "".join(secs) +
           '<p class="src">Arrow numbers [n] in a panel are the numbers of this list. Titles were checked against arXiv on 5 Dec 2026; a result quoted from a paper body, not its abstract, is marked in the panel where the search read only the abstract.</p></div></section>')
    return hero + sec


def entry():
    return ("References: the published work the panels cite: Inference Architecture Lab",
            "The numbered list of papers, open-source projects, datasets and benchmarks that the what-published-work-says panels cite, each defined once.",
            references_body(), False)


def check_page(page, path):
    """Errors for a built page: a citation that points at no reference, or a reference number that is not the list's."""
    byid, _, _, _ = load()
    errs = []
    for m in re.finditer(r'<a class="cite" href="/references#ref-([^"]+)"[^>]*>\[(\d+)\]</a>', page):
        rid, n = m.group(1), int(m.group(2))
        if rid not in byid:
            errs.append(f"citation of an undefined reference {rid!r}")
        elif byid[rid]["n"] != n:
            errs.append(f"citation [{n}] of {rid!r} is number {byid[rid]['n']} in the list")
    for m in re.finditer(r'href="/references#ref-([^"]+)"', page):
        if m.group(1) not in byid and not page.startswith("<!--"):
            errs.append(f"link to /references#ref-{m.group(1)}, which is not defined")
    if "[[ref:" in page or "[?]" in page:
        errs.append("an unresolved citation marker")
    return errs


def strip_cites(page):
    """The page without its citation links, for the number trace: [n] is a list number, not a figure."""
    return CITE_RE.sub(" ", page)
