"""The page's sections, built from the repository's documents. Each function returns HTML (or a dict of HTML)."""
import ast
import json
import os
import re
from html import escape

import yaml

import charts
from mdlite import ROOT, REPO_URL, blob_url, blocks, inline, read, sections, slug, split_row, table_html, tables

DERIVED = {}   # number text -> why it is computed rather than quoted (these join the numbers check as allowed)
WARNINGS = []


def derived(n, why):
    DERIVED[str(n)] = why
    return str(n)


# ---- wording the owner's rules keep off the site: labels about when a requirement arrived -------------------------
PUB = [
    (r"\*\(added 2 Dec 2026, after the engine was built\)\* ", ""),
    (r" \(labelled as added later\)", ""),
    (r" ,", ","),
    (r"later on 2 Dec", "on 2 Dec"),
]


def pub(text):
    for pat, rep in PUB:
        text = re.sub(pat, rep, text)
    return text


# ---- statements in a source that a later change made out of date. Applied to the rendered text; each says why.
# A fixup whose old text is gone (the source was corrected) only warns: delete the entry then.
FIXUPS = []  # source corrections go into the source docs, not here


def fixup(text):
    for old, new, why in FIXUPS:
        if old in text:
            text = text.replace(old, new)
        else:
            WARNINGS.append(f"fixup no longer needed (source changed): {old[:60]}...  [{why}]")
    return text


def drawer(title, body, did=None, note="", open_=False):
    i = f' id="{did}"' if did else ""
    n = f' <span class="dr-n">{note}</span>' if note else ""
    return f'<details class="drawer"{i}{" open" if open_ else ""}><summary>{title}{n}</summary>{body}</details>'


def md_drawers(text, level=2, base="", prefix="", label="table"):
    """Each heading of `level` in text becomes a drawer; the text before the first is returned separately."""
    pre, items = sections(text, level)
    out = [drawer(inline(t, base), blocks(b.replace("\n## ", "\n#### "), base, t), did=prefix + slug(t) if prefix else None) for t, b in items]
    return pre, "".join(out)


def strip_title(text):
    lines = text.split("\n")
    if lines and lines[0].startswith("# "):
        lines = lines[1:]
    return "\n".join(lines).strip("\n")


def date_fmt(d):
    return f"{d.day} {d:%b} {d.year}"


def blob(path, text=None):
    p = path.rstrip("/")
    if not os.path.exists(os.path.join(ROOT, p)):
        raise SystemExit(f"evidence path does not exist: {path}")
    return f'<a href="{blob_url(p)}"><code>{escape(path)}</code></a>' if text is None else f'<a href="{blob_url(p)}">{text}</a>'


# ======================================================================================================================
# Decisions and investigations
# ======================================================================================================================


def load_decisions():
    d = yaml.safe_load(read("docs/decisions.yaml"))
    assert d["schema"] == "dae-decisions/1", "decisions.yaml schema changed"
    return d["entries"]


def entry_body(e):
    h = ['<dl class="rec">']
    def row(k, v):
        h.append(f"<dt>{k}</dt><dd>{v}</dd>")
    if e.get("question"):
        row("Asked", inline(pub(e["question"])))
    if e.get("options"):
        ch = e.get("chosen_options")
        rec = e.get("recommended_options", [])
        if ch is None or any(n >= len(e["options"]) for n in ch + rec) or (not ch and not (e.get("status") and rec)):
            raise SystemExit(f"site/sections.py: chosen_options for {e['id']} missing or out of range in docs/decisions.yaml "
                             "(an open proposal has chosen_options: [], recommended_options and a status)")
        tag = lambda n: (' <span class="tag">chosen</span>' if n in ch else ' <span class="tag">recommended</span>' if n in rec else "")
        li = "".join(f'<li{" class=\"chosen\"" if n in ch else ""}>{inline(o)}{tag(n)}</li>' for n, o in enumerate(e["options"]))
        row("Options", f"<ul class='opts'>{li}</ul>")
    if e.get("chosen"):
        row("Chosen", inline(pub(e["chosen"])))
    if e.get("decided_by"):
        row("Decided by", inline(e["decided_by"]))
    if e.get("finding"):
        row("Finding", inline(pub(e["finding"])))
    if e.get("status"):
        row("Status", f'<span class="st prog">{escape(e["status"])}</span>')
    if e.get("why"):
        w = e["why"]
        row("Why", "<ul>" + "".join(f"<li>{inline(pub(x))}</li>" for x in w) + "</ul>" if isinstance(w, list) else inline(pub(w)))
    if e.get("also_decided"):
        row("Also decided", inline(pub(e["also_decided"])))
    if e.get("hardware_cost"):
        row("Hardware cost", inline(pub(e["hardware_cost"])))
    if e.get("why_it_matters"):
        row("Why it matters", inline(pub(e["why_it_matters"])))
    ev = "".join(f"<li>{blob(p)}</li>" for p in e["evidence"])
    row("Evidence", f"<ul class='ev'>{ev}</ul>")
    h.append("</dl>")
    return "".join(h)


def entry_drawer(e, did=None):
    kind = "Decision" if e["kind"] == "decision" else "Investigation"
    st = (' <span class="st prog">' + ("proposed" if str(e.get("status", "")).startswith("proposed") else "in progress") + '</span>') if e.get("status") else ""
    by = f' <span class="dr-n">decided by {escape(e["decided_by"])}</span>' if e.get("decided_by") else ""
    summ = (f'<span class="did">{e["id"]}</span> <span class="kind {e["kind"]}">{kind}</span>{st} '
            f'{inline(pub(e["title"]))}{by}')
    return drawer(summ, entry_body(e), did=did or e["id"])


def decisions_html():
    es = load_decisions()
    rows, last = [], None
    for e in es:
        ds = date_fmt(e["date"])
        if ds != last:
            rows.append(f'<li class="tl-date" aria-hidden="true">{ds}</li>')
            last = ds
        rows.append(f'<li class="tl-item">{entry_drawer(e)}</li>')
    nd = sum(1 for e in es if e["kind"] == "decision")
    ni = len(es) - nd
    summ = f"{derived(nd, 'count of decision entries in docs/decisions.yaml')} decisions and {derived(ni, 'count of investigation entries in docs/decisions.yaml')} investigations"
    return f'<p class="lead-sub">{summ}, in date order. Each opens to what was asked, the options, what was chosen and by whom, why, and the evidence.</p><ol class="timeline">{"".join(rows)}</ol>', {e["id"]: e for e in es}


# ======================================================================================================================
# Specification
# ======================================================================================================================
STATUS = [("Met", "met"), ("Partly met", "part"), ("Not met", "not"), ("Pending", "pend"), ("In progress", "prog")]


def status_parts(s):
    for lab, cls in STATUS:
        if s.startswith(lab):
            rest = s[len(lab):].strip()
            rest = rest[1:].strip() if rest.startswith(":") else rest
            return lab, cls, rest
    raise SystemExit(f"specification.md: unknown status {s[:40]!r}")


def spec_html(dec):
    text = pub(read("docs/specification.md"))
    pre, items = sections(text, 2)
    rat = {}
    for t, b in sections(dict(items)["Rationale"], 3)[1]:
        m = re.match(r"(REQ-[A-Z0-9-]+): (.*)", t)
        rat[m.group(1)] = (m.group(2), b)
    groups, change, counts, nreq = [], None, {}, 0
    for head, hdr, rows in tables(text):
        if hdr[:2] == ["ID", "Requirement"]:
            groups.append((head, rows))
        elif hdr[0] == "Date":
            change = (hdr, rows)
    out = []
    for head, rows in groups:
        gc = {}
        trs = []
        for r in rows:
            rid, req, acc, m, st = r
            lab, cls, rest = status_parts(st)
            counts[lab] = counts.get(lab, 0) + 1
            gc[lab] = gc.get(lab, 0) + 1
            nreq += 1
            why = ""
            if rid in rat:
                extra = ' See <a href="#agents">Built for agents</a> for the cycle counts and the verification.' if rid in ("REQ-FUN-5", "REQ-FUN-6") else ""
                why = drawer("Why", blocks(rat[rid][1], "docs") + (f"<p>{extra.strip()}</p>" if extra else ""), did=f"why-{rid}", note=inline(rat[rid][0]))
            badge = f'<span class="st {cls}">{lab}</span>' + (f' <span class="stnote">{inline(rest, "docs")}</span>' if rest else "")
            trs.append(f'<tr id="{rid}"><th scope="row">{rid}</th><td>{inline(req, "docs")}{why}</td><td>{inline(acc, "docs")}</td><td>{m}</td><td>{badge}</td></tr>')
        gsum = ", ".join(f"{derived(n, 'count of requirements with this status in docs/specification.md')} {lab.lower()}" for lab, _ in STATUS for n in [gc.get(lab, 0)] if n)
        tbl = (f'<div class="tw" tabindex="0" role="region" aria-label="{escape(head)} requirements, scrolls sideways"><table class="req">'
               '<thead><tr><th scope="col">ID</th><th scope="col">Requirement</th><th scope="col">Acceptance criterion</th><th scope="col">M</th><th scope="col">Status</th></tr></thead><tbody>'
               + "".join(trs) + "</tbody></table></div>")
        out.append(drawer(escape(head), tbl, did="spec-" + slug(head), note=f"{derived(len(rows), 'requirement count of this group')} requirements: {gsum}"))
    hdr, rows = change
    ct = table_html(hdr, rows, "Change record", "docs")
    out.append(drawer("Change record", '<p>Every change to a requirement or target is recorded here with the original, the revision, the reason and the evidence. A failed result is never relabelled as a pass.</p>' + ct,
                      did="change-record", note=f"{derived(len(rows), 'row count of the change record')} entries"))
    summ = ", ".join(f"{derived(counts[lab], 'count of requirements with this status in docs/specification.md')} {lab.lower()}" for lab, _ in STATUS if lab in counts)
    # the specification's own explanation of its words
    words = ('<dl class="rec words"><dt><span class="st met">Met</span></dt><dd>a measurement, proof or CI job in this repository backs it</dd>'
             '<dt><span class="st part">Partly met</span></dt><dd>met in part, or checked to a bound; the gap is stated</dd>'
             '<dt><span class="st not">Not met</span></dt><dd>the design does not meet it today</dd>'
             '<dt><span class="st pend">Pending</span></dt><dd>specified, not built or not run</dd>'
             '<dt><span class="st prog">In progress</span></dt><dd>started, with the state stated</dd></dl>')
    return {"specsummary": f"{derived(nreq, 'count of requirements in docs/specification.md')} requirements: {summ}", "specwords": words, "specgroups": "".join(out)}


# ======================================================================================================================
# The engine
# ======================================================================================================================
def engine_html():
    ppa = pub(read("results/engine_ppa_2026-12-02.md"))
    pre, d = md_drawers(strip_title(ppa), 2, "results", "engine-")
    note = blocks("\n".join(l for l in pre.split("\n")), "results")
    acc = drawer("Accuracy against the float model: the measure, the five steps and the QAT runs", blocks(strip_title(read("results/accuracy_2026-12-02.md")), "results", "accuracy"), did="engine-accuracy")
    qw = read("results/quickwin_2026-12-01.md")
    qpre, qitems = sections(strip_title(qw), 2)
    qbody = blocks(qpre, "results") + "".join(f'<h3 class="sub">' + inline(t) + "</h3>" + blocks(b, "results", t) for t, b in qitems)
    quick = drawer("First characterisation of one decoder layer, 1 Dec 2026", qbody, did="engine-quickwin")
    sample = drawer("Sample text: the engine against the float model", blocks(strip_title(read("results/sample_text_2026-12-02.md")), "results") +
                    "<p>The first prompt matches for all 40 tokens. The second diverges at the fourth token: agreement on text is the measure REQ-ACC-3 bounds, not identical prose.</p>", did="engine-sample")
    return {"enginenote": note, "enginedrawers": d + acc + quick + sample}


def charts_engine():
    j = json.load(open(os.path.join(ROOT, "results/agent_features_2026-12-04.json")))
    c = j["cycles"]
    acc = charts.hbar([("As built (D9 fixed)", 59.9, "59.9%", "c1"), ("After D7, D8, D11", 93.2, "93.2%", "c2"), ("After QAT", 95.7, "95.7%", "c3")],
                      100, "%", "Greedy agreement with the float model for the Q8.8 engine: 59.9 percent as built, 93.2 percent after defect fixes, 95.7 percent after quantisation-aware fine-tuning; target 95 percent",
                      target=95, target_label="REQ-ACC-3: 95%")
    fmax = charts.hbar([("1 Dec, one layer", 30.5, "30.5 MHz", "c1"), ("2 Dec, first fit", 33.2, "33.2 MHz", "c1"), ("LayerNorm piped", 46.2, "46.2 MHz", "c2"),
                        ("Softmax split", 49.0, "49.0 MHz", "c2"), ("Sampler staged", 50.2, "50.2 MHz", "c3")],
                       55, "MHz", "Estimated Fmax of the engine out of context after each timing change, against the 50 MHz target", target=50, target_label="REQ-PERF-1: 50 MHz")
    cyc = charts.lines([("full token", c["full_token_pos0"], c["full_token_pos127"], "c1", f"{c['full_token_pos0']:,}", f"{c['full_token_pos127']:,}"),
                        ("prefill token", c["prefill_token_pos0"], c["prefill_token_pos127"], "c2", f"{c['prefill_token_pos0']:,}", f"{c['prefill_token_pos127']:,}")],
                       127, 60000, 170000, "Cycles per token against position: a full token and a prefill token, against the 100,000-cycle limit of REQ-PERF-2",
                       hline=100000, hline_label="REQ-PERF-2 limit: 100,000 (not met)")
    return {"chart_acc": acc, "chart_fmax": fmax, "chart_cycles": cyc}


# ======================================================================================================================
# Built for agents
# ======================================================================================================================
def agents_html():
    text = pub(read("docs/site_agent_features.md"))
    _, items = sections(text, 2)
    lead = dict(items)[[t for t, _ in items if t.startswith("Lead")][0]]
    sub = dict(items)[[t for t, _ in items if t.startswith("Sub-page")][0]]
    # lead: paragraphs, then the three tiles
    m = re.search(r"\n(Three headline tiles[^\n]*)\n((?:- .*\n?(?:  .*\n?)*)+)", "\n" + lead + "\n")
    tiles = []
    for it in re.split(r"\n- ", "\n" + m.group(2).strip()):
        if it.strip():
            mm = re.match(r"\*\*(.+?)\*\*\s*(.*)", " ".join(it.split()))
            tiles.append(f'<div class="stat"><div class="n">{inline(mm.group(1).rstrip("."))}</div><div class="l">{inline(mm.group(2))}</div></div>')
    leadmd = lead[:lead.index("Three headline tiles")].strip()
    leadhtml = blocks(leadmd)
    # sub-page: a drawer per numbered section; "Drawer, *x*: ..." paragraphs become nested drawers
    drs = []
    for t, body in sections(sub, 3)[1]:
        chunks, buf, outp = re.split(r"\n\n+", body), [], []
        def fl():
            if buf:
                outp.append(blocks("\n\n".join(buf), "docs", t))
                buf.clear()
        for ch in chunks:
            md = re.match(r"Drawer, \*(.+?)\*: (.*)", ch, re.S)
            if md:
                fl()
                outp.append(drawer(inline(md.group(1)[0].upper() + md.group(1)[1:]), blocks(md.group(2), "docs")))
            else:
                buf.append(ch)
        fl()
        drs.append(drawer(inline(t), "".join(outp), did="agents-" + slug(t)))
    return {"agentlead": leadhtml, "agenttiles": "".join(tiles), "agentdrawers": "".join(drs)}


def agents_consistency():
    """The copy and the JSON must say the same: fail the build if a figure in one is not in the other."""
    j = json.load(open(os.path.join(ROOT, "results/agent_features_2026-12-04.json")))
    doc = read("docs/site_agent_features.md")
    c, ppa, miss = j["cycles"], j["ppa"], []
    need = [c["full_token_pos0"], c["full_token_pos127"], c["prefill_token_pos0"], c["prefill_token_pos127"], c["prefill_saving"], c["per_position"], c["mask_saving_per_masked_token"],
            ppa["before"]["lut"], ppa["after"]["lut"], ppa["before"]["ff"], ppa["after"]["ff"], ppa["delta"]["lut"], ppa["delta"]["ff"]]
    for v in need:
        if f"{v:,}" not in doc and str(v) not in doc:
            miss.append(str(v))
    for v in (ppa["before"]["wns_ns"], ppa["after"]["wns_ns"]):
        if f"+{v:.3f} ns" not in doc:
            miss.append(f"WNS {v}")
    if f"{j['bit_exact']['tokens']} tokens, {j['bit_exact']['mismatches']} mismatches" not in doc:
        miss.append("bit-exact count")
    for ex in c["masked_examples"]:
        assert ex["cycles"] == ex["full_cycles"] - 64 * (512 - ex["allowed"]), ex
    for ex in c["masked_examples"]:
        if (ex["allowed"], ex["pos"]) in ((5, 0), (9, 23), (264, 22)) and f"{ex['cycles']:,}" not in doc:
            miss.append(f"masked example {ex}")
    assert c["full_token_pos0"] - c["prefill_token_pos0"] == c["prefill_saving"] and c["full_token_pos127"] - c["prefill_token_pos127"] == c["prefill_saving"]
    assert c["full_token_pos0"] + 127 * c["per_position"] == c["full_token_pos127"]
    if miss:
        raise SystemExit("site: docs/site_agent_features.md and results/agent_features_2026-12-04.json disagree on: " + ", ".join(miss))
    return j


# ======================================================================================================================
# Verification
# ======================================================================================================================
def ci_steps():
    steps = re.findall(r"- name: (.*)\n\s+run: (.*)", read(".github/workflows/regression.yml"))
    li = "".join(f"<li>{inline(n)}<br><code>{escape(r)}</code></li>" for n, r in steps)
    return f"<ol class='ci'>{li}</ol>"


def verification_html():
    plan = pub(read("docs/verification_plan.md"))
    pre, d = md_drawers(strip_title(plan), 2, "docs", "ver-")
    ci = drawer("What runs on every push (CI)", "<p>Each step is a step of <a href=\"" + blob_url(".github/workflows/regression.yml") + "\"><code>.github/workflows/regression.yml</code></a>. A step that fails stops the push being green.</p>" + ci_steps(), did="ver-ci",
                note=f"{derived(len(re.findall('- name:', read('.github/workflows/regression.yml'))), 'count of steps in .github/workflows/regression.yml')} steps")
    return {"verintro": blocks(pre, "docs"), "verdrawers": ci + d}


# ======================================================================================================================
# Bugs found
# ======================================================================================================================
def bugs_html():
    text = fixup(read("docs/defect_log.md"))
    head, items = sections(text, 2)
    tab = tables(text)[0]
    hdr, rows = tab[1], tab[2]
    intro = head.split("| ID |")[0]
    intro = strip_title(intro)
    short = lambda s: re.split(r"[(:;]", s)[0].strip()
    nfix = sum(1 for r in rows if r[6].startswith("Fixed"))
    summary = (f"{derived(len(rows), 'count of defects in docs/defect_log.md')} defects found, {derived(nfix, 'count of defects whose status starts with Fixed')} fixed in the RTL and the golden model together. "
               "A defect is closed only when the golden model and the RTL agree again and the regression that would have caught it runs in CI.")
    vis = ['<div class="tw" tabindex="0" role="region" aria-label="Defect table, scrolls sideways"><table class="defects"><thead><tr><th scope="col">ID</th><th scope="col">Severity</th><th scope="col">Where</th><th scope="col">Status</th></tr></thead><tbody>']
    ds = []
    for r in rows:
        i, sev, where, defect, effect, fix, st = [pub(c) for c in r]
        vis.append(f'<tr><th scope="row"><a href="#bug-{i}">{i}</a></th><td>{sev}</td><td>{inline(where)}</td><td><span class="st met">{escape(short(st))}</span></td></tr>')
        body = (f'<dl class="rec"><dt>Defect</dt><dd>{inline(defect)}</dd><dt>Effect</dt><dd>{inline(effect)}</dd>'
                f'<dt>Fix</dt><dd>{inline(fix)}</dd><dt>Status</dt><dd>{inline(st)}</dd></dl>')
        ds.append(drawer(f'<span class="did">{i}</span> {escape(sev)}: {inline(where)}', body, did=f"bug-{i}"))
    vis.append("</tbody></table></div>")
    ev = []
    for t, b in items:
        if t.startswith(("Evidence", "D9 and D10", "Accuracy budget", "D7, D8")):
            ev.append(drawer(inline(t), blocks(b.replace("\n## ", "\n#### "), "docs", t), did="evid-" + slug(t)[:30]))
    return {"bugintro": blocks(intro, "docs") + f"<p>{summary}</p>", "bugtable": "".join(vis), "bugdrawers": "".join(ds), "bugevidence": "".join(ev)}


# ======================================================================================================================
# Power and LayerNorm
# ======================================================================================================================
def power_html(ents):
    text = read("results/ln_power/README.md")
    base = "results/ln_power"
    pre, _ = sections(text, 2)
    tabs = tables(text)
    act = [t for t in tabs if t[1][0] == "Activity"][0][2]
    def mw(s):
        return float(re.match(r"[\d.]+", s).group(0))
    parts = [("Clock", "p1"), ("Logic", "p2"), ("Signals", "p3"), ("DSP", "p4")]
    rows = [(r[0].split(":")[0], r[1], [mw(r[2]), mw(r[3]), mw(r[4]), mw(r[5])]) for r in act]
    a3 = [t for t in tabs if t[1][0] == "Activity (candidate A3)"][0][2]
    rows = [("Fallback " + lab.lower(), tot, v) for lab, tot, v in rows] + \
           [("A3 " + r[0].lower(), r[1], [mw(r[2]), mw(r[3]), mw(r[4]), mw(r[5])]) for r in a3]
    alt = "; ".join(f"{lab} {mw(tot):.2f}" for lab, tot, _ in rows)
    chart = charts.stacked([(lab, tot, vals) for (lab, tot, vals) in rows], parts, 20, "Dynamic power at 50 MHz of the fallback LayerNorm and FPGA Force candidate A3, split into clock, logic, signals and DSP, in milliwatts: " + alt)
    legend = "".join(f'<span><i class="sw {c}"></i>{n}</span>' for n, c in parts)
    body = blocks(strip_title(text), base, "Fallback LayerNorm figures")
    method = drawer("Method and scripts", blocks(strip_title(pre), base) + "<p>Scripts: " + blob("scripts/ln_power/") + ".</p>", did="power-method")
    full = drawer("The measurements in full", body, did="power-full")
    cards = drawer(f'<span class="did">INV-06</span> The two activity files, and what was discarded', entry_body(ents["INV-06"]), did="power-inv06") + \
        drawer(f'<span class="did">DEC-06</span> Clock gating with one BUFGCE', entry_body(ents["DEC-06"]), did="power-dec06")
    return {"powerchart": chart + f'<div class="legend">{legend}</div>', "powerdrawers": method + full + cards}


def ln_html(ents):
    text = read("spec/layer_norm/spec.md")
    pre, items = sections(text, 2)
    base = "spec/layer_norm"
    status = blocks(re.sub(r"^# .*\n", "", pre).strip(), base)
    targets = [t for t in tables(text) if t[1][0] == "Item"][0]
    ttab = table_html(targets[1], targets[2], "LayerNorm v2 targets against the fallback", base, cls="targets")
    d = []
    for t, b in items:
        if t == "Targets":
            continue
        d.append(drawer(inline(t), blocks(b, base, t), did="ln-" + slug(t)))
    d.append(drawer('<span class="did">DEC-05</span> Keep the targets when fixing the sub-specification', entry_body(ents["DEC-05"]), did="ln-dec05"))
    acc = read("results/ln_acceptance/README.md")
    d.append(drawer("Acceptance of candidate A3, item by item", blocks(strip_title(acc), "results/ln_acceptance", "Acceptance of candidate A3"), did="ln-accept"))
    d.append(drawer('<span class="did">INV-09</span> Every check passes except power', entry_body(ents["INV-09"]), did="ln-inv09"))
    d.append(drawer('<span class="did">DEC-11</span> How to judge the block\'s power', entry_body(ents["DEC-11"]), did="ln-dec11"))
    acc21 = read("results/ln_acceptance/v21/README.md")
    d.append(drawer("Acceptance of version 2.1, at both EPS_SHIFT values", blocks(strip_title(acc21), "results/ln_acceptance/v21", "Acceptance of version 2.1"), did="ln-accept21"))
    d.append(drawer('<span class="did">INV-10</span> Version 2.1 passes its acceptance', entry_body(ents["INV-10"]), did="ln-inv10"))
    d.append(drawer('<span class="did">INV-12</span> In the engine it misses 50 MHz', entry_body(ents["INV-12"]), did="ln-inv12"))
    d.append(drawer('<span class="did">DEC-12</span> Back out, and a v2.2 specification', entry_body(ents["DEC-12"]), did="ln-dec12", open_=True))
    return {"lnstatus": status, "lntargets": ttab, "lndrawers": "".join(d)}


def ln272_html():
    """Engine-build history: the v2.3 LayerNorm acceptance and the top-k timing fix (INV-14, DEC-15)."""
    vt = read("results/vivado_2026_1/README.md")
    _, items = sections(vt, 2)
    body = dict(items)[[t for t, _ in items if t.startswith("LN-272")][0]]
    _, hdr, rows = tables(body)[0]
    keep = [hdr.index(c) for c in ("Build", "Placement", "WNS", "WHS", "LUT", "FF", "Worst path (setup)")]
    cols = ["Build", "Placement", "Worst setup slack", "Worst hold slack", "LUT", "FF", "Worst setup path"]
    rows = [[r[i] for i in keep] for r in rows]
    tab = table_html(cols, rows, "Four builds of the whole engine after the top-k fix", "results/vivado_2026_1", cls="builds")
    links = " ".join(f"<li>{blob(p)}</li>" for p in (
        "results/ln_acceptance/v23/README.md", "results/vivado_2026_1/README.md", "results/agent_features_2026-12-04.md",
        "results/ln_acceptance/v23/wired_engine_vs_rtl_agent.log", "rtl/decoder/PROVENANCE.md", "docs/decisions.yaml"))
    return {"ln272tab": tab, "ln272links": f"<ul class='ev'>{links}</ul>"}


# ======================================================================================================================
# Number formats
# ======================================================================================================================
def formats_html(ents):
    src = read("model/precision_sweep.py")
    cfgs = re.findall(r'^\s+"(\w+)":\s+\(.*?,\s*"([^"]+)"\),$', src.split("CONFIGS = {")[1].split("}")[0], re.M)
    assert len(cfgs) == 11, f"expected 11 configurations in model/precision_sweep.py, found {len(cfgs)}"
    tbl = table_html(["Configuration", "What it is"], [[f"`{n}`", d] for n, d in cfgs], "The eleven precision configurations", "model")
    summ = os.path.join(ROOT, "results/precision_sweep/summary.json")
    if os.path.exists(summ):
        rows = json.load(open(summ))
        pc = lambda v: f"{100 * v[0]:.1f}% ± {100 * v[1]:.1f}"
        rt = [[f"`{r['config']}`", pc(r["ptq_agree"]), pc(r["qat_agree"]), pc(r["qat_ppl_rise"]), str(r["proxies"]["weight_kbytes"]), str(r["proxies"]["kv_bytes_per_token"]), r["proxies"]["multiply"]] for r in rows]
        res = (f'<p class="st-line"><span class="st met">Results</span> Fake quantisation in PyTorch, mean ± standard deviation over seeds, against the float model on {rows[0]["positions"]:,} held-out positions (simulation of the numerics on a GPU, not hardware).</p>'
               + table_html(["Configuration", "Agreement, as is (PTQ)", "Agreement after QAT", "Perplexity rise after QAT", "Weights (KB)", "KV bytes per token", "Multiply"], rt, "Precision sweep results", "results/precision_sweep"))
    else:
        res = '<p><span class="st prog">In progress</span> The full run is on the owner\'s personal Colab. Its results table appears here when <code>results/precision_sweep/summary.json</code> is in the repository.</p>'
    chart, find = "", ""
    if os.path.exists(summ):
        from charts import hbar
        cls = {"q88_hw": "c1", "w8a8": "c3"}
        bars = [(r["config"], 100 * r["qat_agree"][0], f'{100 * r["qat_agree"][0]:.1f}%', cls.get(r["config"], "c2")) for r in rows if r["config"] != "float"]
        chart = ('<div class="fig">' + hbar(bars, 100, "%", "Agreement with the float model after fine-tuning, per configuration", width=560)
                 + '<p class="src">Agreement after 300-step quantisation-aware fine-tuning, mean of 3 seeds, 32,768 positions. Q8.8 as built in light blue, INT8 with scales in green. Simulation of the numerics on a GPU.</p></div>')
        pre, dr = md_drawers(strip_title(read("results/precision_sweep/README.md")), 2, "results/precision_sweep", "fmt-")
        find = dr
        if os.path.exists(os.path.join(ROOT, "results/precision_sweep_3000/README.md")):
            find += drawer("Follow-up: a ten times longer fine-tune (CPU, this PC)", blocks(strip_title(read("results/precision_sweep_3000/README.md")), "results/precision_sweep_3000", "Follow-up"), did="fmt-3000")
            find += drawer('<span class="did">INV-11</span> 4-bit weights do not recover', entry_body(ents["INV-11"]), did="fmt-inv11")
    # Integer arithmetic (bit-exact golden models, 8,192 positions, window seed 31, 3 fine-tune seeds each)
    from charts import hbar
    def mean_agree(pat):
        v = [json.load(open(os.path.join(ROOT, pat % i)))["greedy_agreement"] for i in (1, 2, 3)]
        return 100 * sum(v) / len(v)
    ib = [("Q8.8 as built", mean_agree("results/engine_vs_float_qat_s%d_8192pos_seed31.json"), "c1"),
          ("INT8 as specified", mean_agree("results/engine_vs_float_w8a8_w8a8_s%d_8192pos_seed31.json"), "c2"),
          ("INT8, residual x4", mean_agree("results/engine_vs_float_w8a8_x4_s%d_8192pos_seed31.json"), "c3")]
    lo = 93.0
    intchart = ('<div class="fig">' + hbar([(n, v - lo, f"{v:.2f}%", c) for n, v, c in ib], 4.0, "%",
                "Agreement with the float model after fine-tuning, bit-exact integer engines", target=95.0 - lo,
                target_label="REQ-ACC-3: at least 95%", width=560)
                + f'<p class="src">Bit-exact integer golden models, mean of 3 fine-tune seeds, 8,192 held-out positions. The bars start at {lo:.0f}%. Simulation, not hardware.</p></div>')
    _, idr = md_drawers(strip_title(read("results/w8a8_accuracy_2026-12-03.md")), 2, "results", "w8-")
    return {"fmtchart": chart, "fmtfind": find, "fmtresults": res, "fmttable": tbl, "fmtdec": entry_body(ents["DEC-07"]), "fmtinv": entry_body(ents["INV-07"]), "fmtdec9": entry_body(ents["DEC-09"]),
            "fmtintchart": intchart, "fmtinv8": entry_body(ents["INV-08"]), "fmtdec10": entry_body(ents["DEC-10"]), "fmtintfind": idr}


def all_sections():
    dec_html, ents = decisions_html()
    out = {"decisions": dec_html}
    for f in (lambda: spec_html(ents), engine_html, charts_engine, agents_html, verification_html, bugs_html, lambda: power_html(ents), lambda: ln_html(ents), ln272_html, lambda: formats_html(ents)):
        out.update(f())
    return out
