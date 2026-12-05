"""The investigation pages: home, method, one page per lever, plus the R3 model export that the browser calculators and
animations run on. Everything numeric is computed here from the model (model/engine_cost_model.py, the INV-01 task
runner) or read from a results file; nothing is retyped into the JavaScript.

  export()         coefficients of the R3 model for site/lab.js (written to public/r3.json and embedded)
  expected()       reference values from the Python model for site/check.js (frame tests and calculator points)
  home(), method(), lever_pages()   page bodies
"""
import json
import math
import os
import re
import sys
from html import escape

import yaml

import flow
import r4
import sections
from mdlite import ROOT, blob_url, blocks, inline, read, tables, table_html

sys.path.insert(0, os.path.join(ROOT, "model"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import engine_cost_model as ecm  # noqa: E402
import inv01_task_costs as itc  # noqa: E402

D = sections.derived
INV = "results/investigation"


def levers_doc():
    d = yaml.safe_load(read("docs/levers.yaml"))
    assert d["schema"] == "lab-levers/1", "docs/levers.yaml schema changed"
    return d


def glossary():
    g = yaml.safe_load(read("site/glossary.yaml"))
    return g, {t["id"]: t for grp in g["groups"] for t in grp["terms"]}


def jload(rel):
    return json.load(open(os.path.join(ROOT, rel)))


def blob(path, text=None):
    if not os.path.exists(os.path.join(ROOT, path.rstrip("/"))):
        raise SystemExit(f"evidence path does not exist: {path}")
    return f'<a href="{blob_url(path.rstrip("/"))}">{text or "<code>" + escape(path) + "</code>"}</a>'


def fnum(v, nd=1, why="computed by site/lab.py from a results file or the R3 model"):
    s = f"{v:,.{nd}f}"
    for tok in re.findall(r"\d+(?:[.,]\d+)*", s):
        D(tok.replace(",", "") if tok.replace(",", "").isdigit() else tok.replace(",", ""), why)
    return s


def pct(v, nd=1, why="percentage computed from a results file"):
    s = fnum(abs(v), nd, why)
    return ("−" if v < 0 else "+") + s + "%"


# ======================================================================================================================
# R3 model export
# ======================================================================================================================
MASK_DEMO_POS = 0


def export():
    """Coefficients of the R3 model, checked against the model at every position of the built context."""
    m = ecm.EngineModel()
    c = m.cfg
    full0, prefill0 = m.token_cycles(0, "full"), m.token_cycles(0, "prefill")
    per_pos = m.token_cycles(1, "full") - full0
    saving = m.token_cycles(0, "full", c.vocab - 1) - m.token_cycles(0, "full", c.vocab - 2)
    row_allowed = m.stage_cycles(0, "full", 1)["lmhead_row"]
    row_masked = m.stage_cycles(0, "full", c.vocab - 1)["lmhead_masked"]
    for p in range(c.context):
        assert m.token_cycles(p, "full") == full0 + per_pos * p, p
        assert m.token_cycles(p, "prefill") == prefill0 + per_pos * p, p
        for n in (1, 2, 5, 40, 264, 511, c.vocab):
            assert m.token_cycles(p, "full", n) == full0 + per_pos * p - saving * (c.vocab - n), (p, n)
    for n in (1, 5, 40, 511):
        st = m.stage_cycles(0, "full", n)
        assert st["lmhead_row"] == n * row_allowed and st["lmhead_masked"] == (c.vocab - n) * row_masked
    assert row_allowed - row_masked == saving
    chk = jload(f"{INV}/inv01_model_check.json")
    return {
        "source": "model/engine_cost_model.py (R3), calibration results/investigation/inv01_calibration.json",
        "clock_hz": c.clock_mhz * 1e6, "vocab": c.vocab, "context": c.context, "d_model": c.d_model,
        "full0": full0, "prefill0": prefill0, "per_pos": per_pos, "mask_saving_per_row": saving,
        "lm_row_allowed": row_allowed, "lm_row_masked": row_masked,
        "kv_bytes_per_token": m.kv_bytes(1), "active_w": m.power.active_w, "idle_w": m.power.idle_w,
        "power_source": m.power.source, "bandwidth": {k: v for k, v in ecm.BANDWIDTH.items() if k in ("uart", "ddr")},
        "heldout_tokens": chk["runs"]["long_w1"]["heldout"]["tokens"], "heldout_err_cycles": chk["max_heldout_total_err_cycles"],
        "r4": None,
    }


# Scenario defaults shared by the page (calculator and animation) and the reference values for check.js
SCEN = {
    "prefix-reuse": {"P": 48, "N": 6, "O": 4, "S": 3, "W": 100, "link": "uart"},
    "park-resume": {"P": 24, "N": 6, "O": 4, "S": 4, "W": 100, "idle": 0.144},
    "token-mask": {"n": 40, "p": 0},
}


def scen_task(P, N, O, S, W, structured=False):
    steps, ctx = [], P
    for k in range(S):
        steps.append({"new_input_tokens": N, "prefix_reused_tokens": ctx, "output_tokens": O,
                      "tool_wait_ms": float(W) if k < S - 1 else 0.0, "structured": structured})
        ctx += N + O
    return {"task": 0, "steps": steps}


def run_py(task, lev, idle=None):
    r = itc.Runner(lev)
    if idle is not None:
        r.m.power = ecm.Power(active_w=r.m.power.active_w, idle_w=idle)
    res = r.run_task(task)
    return {k: res[k] for k in ("cycles", "engine_s", "link_s", "wait_s", "wall_s", "energy_j")}


def prefix_options(link):
    L = itc.Levers
    return {"recompute": L(), "snapshot": L(prefix_reuse=True, link=link), "keep": L(park="keep"),
            "snapshot_keep": L(prefix_reuse=True, park="keep", link=link)}


def park_options():
    L = itc.Levers
    return {"keep": L(prefill=True, park="keep"), "swap_uart": L(prefill=True, park="swap", link="uart"),
            "swap_ddr": L(prefill=True, park="swap", link="ddr"), "recompute": L(prefill=True)}


# Animation lanes (the same lever sets as the calculator rows they mirror)
LANES = {"prefix-reuse": ["recompute", "snapshot", "snapshot_ddr"], "park-resume": ["keep", "swap_uart", "swap_ddr", "recompute"]}


def lane_levers(slug, lane):
    if slug == "prefix-reuse":
        L = itc.Levers
        return {"recompute": L(), "snapshot": L(prefix_reuse=True, link="uart"),
                "snapshot_ddr": L(prefix_reuse=True, link="ddr")}[lane]
    return park_options()[lane]


def mask_allowed(n, V):
    """Which vocabulary rows a mask of n allowed tokens lets through in the animation: n rows spread evenly."""
    return [(i + 1) * n // V > i * n // V for i in range(V)]


def expected():
    """Reference values from the Python model for site/check.js."""
    out = {}
    # prefix reuse: calculator at four points, frames at the end of each step's output
    pts = [dict(SCEN["prefix-reuse"]), {"P": 16, "N": 4, "O": 2, "S": 2, "W": 0, "link": "uart"},
           {"P": 80, "N": 8, "O": 6, "S": 4, "W": 500, "link": "ddr"}, {"P": 64, "N": 12, "O": 1, "S": 1, "W": 250, "link": "uart"}]
    calc = []
    for p in pts:
        t = scen_task(p["P"], p["N"], p["O"], p["S"], p["W"])
        calc.append({"params": p, "results": {k: run_py(t, lev) for k, lev in prefix_options(p["link"]).items()}})
    out["prefix-reuse"] = {"calc": calc, "frames": frames_ref("prefix-reuse")}
    pts = [dict(SCEN["park-resume"]), {"P": 16, "N": 4, "O": 3, "S": 3, "W": 1000, "idle": 0.05},
           {"P": 40, "N": 10, "O": 6, "S": 3, "W": 20, "idle": 0.418}, {"P": 8, "N": 2, "O": 1, "S": 2, "W": 0, "idle": 0.144}]
    calc = []
    for p in pts:
        t = scen_task(p["P"], p["N"], p["O"], p["S"], p["W"])
        calc.append({"params": p, "results": {k: run_py(t, lev, p["idle"]) for k, lev in park_options().items()}})
    out["park-resume"] = {"calc": calc, "frames": frames_ref("park-resume")}
    m = ecm.EngineModel()
    calc = []
    for n, p in ((40, 0), (5, 0), (264, 22), (1, 127), (512, 60)):
        calc.append({"params": {"n": n, "p": p}, "results": {"masked": m.token_cycles(p, "full", n), "unmasked": m.token_cycles(p, "full")}})
    V = m.cfg.vocab
    n = SCEN["token-mask"]["n"]
    allowed = mask_allowed(n, V)
    frames = []
    for k in (1, 8, 20, 32):           # frame k has processed rows 0 .. 16k - 1
        rows = 16 * k
        a = sum(allowed[:rows])
        st_a = ecm.structural(m.cfg, "lmhead_row", 0, a) if a else 0      # n_allowed rows at (d + 1) cycles
        st_m = ecm.structural(m.cfg, "lmhead_masked", 0, V - (rows - a)) if rows - a else 0
        frames.append({"frame": k, "rows": rows, "allowed": a, "lm_cycles": st_a + st_m, "unmasked": ecm.structural(m.cfg, "lmhead_row", 0, rows)})
    st = m.stage_cycles(MASK_DEMO_POS, "full", n)
    assert frames[-1]["lm_cycles"] == st["lmhead_row"] + st["lmhead_masked"]
    out["token-mask"] = {"calc": calc, "frames": frames, "token": {"masked": m.token_cycles(MASK_DEMO_POS, "full", n), "unmasked": m.token_cycles(MASK_DEMO_POS, "full")}}
    return out


def frames_ref(slug):
    s = SCEN[slug]
    t = scen_task(s["P"], s["N"], s["O"], s["S"], s["W"])
    rows = []
    for lane in LANES[slug]:
        for j in range(len(t["steps"])):
            tr = {"task": 0, "steps": [dict(x) for x in t["steps"][:j + 1]]}
            tr["steps"][-1]["tool_wait_ms"] = 0.0
            r = run_py(tr, lane_levers(slug, lane), s.get("idle"))
            rows.append({"lane": lane, "step": j, **r})
    return rows


# ======================================================================================================================
# Small pieces
# ======================================================================================================================
RUNG_WORD = {"done": "reached", "partly": "partly", "planned": "not yet measured", "maybe": "maybe", "none": "does not apply"}
STATUS_CLS = {"modelled-r4": "prog", "simulated": "prog", "accuracy": "part", "measured": "met", "modelled": "prog", "in progress": "part", "not started": "pend", "done": "met"}
STATUS_WORD = {"modelled-r4": "Modelled (R3, R4)", "simulated": "Simulated (R4)", "accuracy": "Accuracy only (GPU emulation)", "measured": "Measured in simulation", "modelled": "Modelled (R3)", "in progress": "In progress", "not started": "Not started", "done": "Done"}


def rung_chips(r):
    out = []
    for k in ("R1", "R2", "R3", "R4"):
        v = r[k]
        out.append(f'<span class="rc rc-{v}" title="{k}: {RUNG_WORD[v]}"><span class="sr">{k}: {RUNG_WORD[v]}</span><span aria-hidden="true">{k}</span></span>')
    return f'<span class="rchips">{"".join(out)}</span>'


def rung_legend():
    items = [("done", "result at this rung"), ("partly", "partly"), ("planned", "reachable, not yet measured"), ("maybe", "maybe reachable"), ("none", "does not apply")]
    return '<p class="rlegend">' + "".join(f'<span><span class="rc rc-{k}" aria-hidden="true">R</span> {w}</span>' for k, w in items) + "</p>"


def mtag(rung, text=""):
    cls = {"R1": "r1", "R2": "r2", "R3": "r3", "R4": "r4"}.get(rung, "rn")
    lab = {"R1": "R1 board", "R2": "R2 RTL simulation", "R3": "R3 model", "R4": "R4 system sim", "numerics": "numerics only"}.get(rung, rung)
    return f'<span class="mtag {cls}">{lab}</span>' + (f' <span class="mtext">{text}</span>' if text else "")


def status_chip(s):
    return f'<span class="st {STATUS_CLS[s]}">{STATUS_WORD[s]}</span>'


def term_link(tid, label=None):
    _, gl = glossary()
    if tid not in gl:
        raise SystemExit(f"glossary: no term {tid!r} (site/glossary.yaml)")
    return f'<a class="term" href="/method#g-{tid}">{escape(label or gl[tid]["term"])}</a>'


def wrap_svg(svg, label, cls="chartwrap"):
    return f'<div class="tw {cls}" tabindex="0" role="region" aria-label="{escape(label)}, scrolls sideways on a narrow screen">{svg}</div>'


def text_lines(s, width):
    words, lines, cur = s.split(), [], ""
    for w in words:
        if len(cur) + len(w) + 1 > width and cur:
            lines.append(cur)
            cur = w
        else:
            cur = (cur + " " + w).strip()
    if cur:
        lines.append(cur)
    return lines


# ======================================================================================================================
# Diagrams (hand-placed SVG)
# ======================================================================================================================
def ladder_svg(doc, narrow=False):
    rungs = {r["id"]: r for r in doc["rungs"]}
    chk = jload(f"{INV}/inv01_model_check.json")
    links = {("R1", "R2"): "must match cycle for cycle: not yet run",
             ("R2", "R3"): f"{chk['max_heldout_total_err_cycles']} cycles of error on {chk['runs']['long_w1']['heldout']['tokens']} held-out tokens",
             ("R3", "R4"): r4.ladder_link()}
    W = 360 if narrow else 760
    cardx = 64 if narrow else 150
    cardw = W - cardx - 8
    wrapc = 40 if narrow else 78
    gap = 46
    ys, y = {}, 10
    blocks_ = []
    for rid in ("R4", "R3", "R2", "R1"):
        r = rungs[rid]
        body = text_lines(r["what"] + ".", wrapc) + text_lines("Gives: " + r["gives"] + ".", wrapc)
        status = text_lines(r["status"] + ".", wrapc)
        h = 30 + 18 * (len(body) + len(status)) + 14
        ys[rid] = (y, h)
        blocks_.append((rid, r, body, status, y, h))
        y += h + gap
    H = y - gap + 10
    s = [f'<svg class="diagram ladder{" narrow" if narrow else ""}" viewBox="0 0 {W} {H}" role="img" aria-label="The evidence ladder: R1 board at the bottom, R2 RTL simulation, R3 calibrated engine model, R4 system simulation at the top; each rung is checked against the one below">']
    s.append('<defs><pattern id="hatch-%s" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><line x1="0" y1="0" x2="0" y2="6" class="hatch"/></pattern>'
             '<marker id="arr-%s" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" class="arrhead"/></marker></defs>' % (("n", "n") if narrow else ("w", "w")))
    rl, rr = (14, 44) if narrow else (34, 104)
    s.append(f'<line x1="{rl}" y1="4" x2="{rl}" y2="{H - 4}" class="rail"/><line x1="{rr}" y1="4" x2="{rr}" y2="{H - 4}" class="rail"/>')
    for rid, r, body, status, y0, h in blocks_:
        cy = y0 + 24
        s.append(f'<line x1="{rl}" y1="{cy}" x2="{rr}" y2="{cy}" class="rung st-{r["state"]}"/>')
        s.append(f'<line x1="{rr}" y1="{cy}" x2="{cardx}" y2="{cy}" class="tie"/>')
        s.append(f'<rect x="{cardx}" y="{y0}" width="{cardw}" height="{h}" rx="8" class="card st-{r["state"]}"/>')
        s.append(f'<text x="{cardx + 14}" y="{y0 + 24}" class="t-h">{rid} · {escape(r["name"])}</text>')
        if not narrow:
            s.append(f'<text x="{cardx + cardw - 14}" y="{y0 + 24}" text-anchor="end" class="t-m">{escape(r["scale"])}</text>')
        yy = y0 + 44
        for ln in body:
            s.append(f'<text x="{cardx + 14}" y="{yy}" class="t-b">{escape(ln)}</text>')
            yy += 18
        for ln in status:
            s.append(f'<text x="{cardx + 14}" y="{yy}" class="t-s">{escape(ln)}</text>')
            yy += 18
    order = ["R4", "R3", "R2", "R1"]
    for lo, hi in (("R1", "R2"), ("R2", "R3"), ("R3", "R4")):
        yl, hl = ys[lo]
        yh, hh = ys[hi]
        ax = cardx + (28 if narrow else 40)
        s.append(f'<line x1="{ax}" y1="{yl - 2}" x2="{ax}" y2="{yh + hh + 4}" class="chk" marker-end="url(#arr-{"n" if narrow else "w"})"/>')
        s.append(f'<text x="{ax + 12}" y="{(yl + yh + hh) / 2 + 5}" class="t-c">{"checked: " if narrow else "checks " + hi + ": "}{escape(links[(lo, hi)])}</text>')
    if not narrow:
        s.append(f'<text x="18" y="{H / 2}" class="t-m" transform="rotate(-90 18 {H / 2})" text-anchor="middle">larger scale ↑ · more real ↓</text>')
    s.append("</svg>")
    return "".join(s)


def ladder(doc):
    return ('<figure class="fig diag"><div class="only-wide">' + ladder_svg(doc) + '</div><div class="only-narrow">' + ladder_svg(doc, True) + "</div>"
            '<figcaption class="src">Each lever is measured on the lowest rung it can reach. A rung\'s numbers are used only after they have been checked against the rung below; '
            'every figure from R3 or R4 prints that check\'s error beside it. Solid edge: a result exists; dashed: not yet run.</figcaption></figure>')


def hero_prefix():
    return """<svg class="diagram hero" viewBox="0 0 520 300" role="img" aria-label="Call 1 processes the shared prefix and saves its KV as a snapshot; call 2 restores the snapshot over the link and processes only its new tokens">
<defs><pattern id="hp-h" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><line x1="0" y1="0" x2="0" y2="6" class="hatch"/></pattern>
<marker id="hp-a" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" class="arrhead"/></marker></defs>
<text x="10" y="22" class="t-h">Call 1</text>
<rect x="80" y="8" width="200" height="24" rx="3" class="tk pre"/><text x="180" y="25" text-anchor="middle" class="t-in">shared prefix: P tokens</text>
<rect x="282" y="8" width="48" height="24" rx="3" class="tk new"/><text x="306" y="25" text-anchor="middle" class="t-in">new</text>
<rect x="332" y="8" width="36" height="24" rx="3" class="tk out"/><text x="350" y="25" text-anchor="middle" class="t-in">out</text>
<text x="80" y="50" class="t-s">every prefix token computed: P passes through the engine</text>
<path d="M180,58 C180,96 250,96 300,112" class="flow" marker-end="url(#hp-a)"/><text x="130" y="96" class="t-c">save KV</text>
<rect x="300" y="98" width="200" height="56" rx="8" class="mem"/><text x="400" y="121" text-anchor="middle" class="t-h">snapshot store</text>
<text x="400" y="141" text-anchor="middle" class="t-s">512 bytes of KV per token</text>
<text x="10" y="216" class="t-h">Call 2</text>
<rect x="80" y="202" width="200" height="24" rx="3" class="tk pre" fill="url(#hp-h)"/><rect x="80" y="202" width="200" height="24" rx="3" class="tk ghost"/><text x="180" y="219" text-anchor="middle" class="t-dk">prefix: restored, not computed</text>
<rect x="282" y="202" width="84" height="24" rx="3" class="tk hist"/><text x="324" y="219" text-anchor="middle" class="t-in">history</text>
<rect x="368" y="202" width="48" height="24" rx="3" class="tk new"/><text x="392" y="219" text-anchor="middle" class="t-in">new</text>
<rect x="418" y="202" width="36" height="24" rx="3" class="tk out"/><text x="436" y="219" text-anchor="middle" class="t-in">out</text>
<path d="M400,158 C400,184 240,178 200,198" class="flow link" marker-end="url(#hp-a)"/><text x="330" y="186" class="t-c">restore over the link</text>
<text x="80" y="250" class="t-s">pays only if moving 512 × P bytes takes less time</text>
<text x="80" y="268" class="t-s">than computing P tokens (about 2.4 ms each at 50 MHz)</text>
</svg>"""


def hero_park():
    return """<svg class="diagram hero" viewBox="0 0 520 300" role="img" aria-label="Three ways to handle the KV cache over a tool wait: keep it in the engine, swap it out and back over a link, or drop it and recompute the context on resume">
<defs><pattern id="hk-w" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><line x1="0" y1="0" x2="0" y2="6" class="hatch"/></pattern></defs>
<text x="10" y="18" class="t-m">call k</text><text x="196" y="18" class="t-m">tool wait</text><text x="380" y="18" class="t-m">call k + 1</text>
<text x="10" y="58" class="t-h">Keep</text>
<rect x="80" y="40" width="80" height="26" rx="3" class="ev prompt"/><rect x="160" y="40" width="150" height="26" class="ev wait" fill="url(#hk-w)"/><rect x="310" y="40" width="60" height="26" rx="3" class="ev prompt"/>
<rect x="160" y="70" width="150" height="10" rx="2" class="kvheld"/><text x="320" y="80" class="t-s">KV stays in the engine: memory held</text>
<text x="10" y="138" class="t-h">Swap</text>
<rect x="80" y="120" width="80" height="26" rx="3" class="ev prompt"/><rect x="160" y="120" width="40" height="26" class="ev link"/><rect x="200" y="120" width="110" height="26" class="ev wait" fill="url(#hk-w)"/><rect x="310" y="120" width="40" height="26" class="ev link"/><rect x="350" y="120" width="60" height="26" rx="3" class="ev prompt"/>
<text x="160" y="164" class="t-s">KV out and back over the link: link time</text>
<text x="10" y="218" class="t-h">Recompute</text>
<rect x="80" y="200" width="80" height="26" rx="3" class="ev prompt"/><rect x="160" y="200" width="150" height="26" class="ev wait" fill="url(#hk-w)"/><rect x="310" y="200" width="130" height="26" rx="3" class="ev redo"/><rect x="440" y="200" width="60" height="26" rx="3" class="ev prompt"/>
<text x="310" y="244" class="t-s">whole context processed again: engine time</text>
<text x="80" y="284" class="t-c">idle power is paid through every wait, whichever option is chosen</text>
</svg>"""


def hero_mask():
    rows = [1, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 0]
    s = ['<svg class="diagram hero" viewBox="0 0 520 320" role="img" aria-label="The LM head as one row per vocabulary entry; the token mask holds one bit per row; a masked row is skipped in one cycle, an allowed row costs a dot product of d_model multiply-accumulates">',
         '<defs><pattern id="hm-h" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><line x1="0" y1="0" x2="0" y2="6" class="hatch"/></pattern>'
         '<marker id="hm-a" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" class="arrhead"/></marker></defs>',
         '<text x="20" y="20" class="t-m">mask</text><text x="130" y="20" class="t-m">LM head: one row of d_model weights per token</text>']
    for i, a in enumerate(rows):
        y = 30 + i * 20
        s.append(f'<rect x="24" y="{y}" width="22" height="16" rx="2" class="bit {"on" if a else "off"}"/><text x="35" y="{y + 12}" text-anchor="middle" class="t-in">{a}</text>')
        if a:
            s.append(f'<rect x="70" y="{y}" width="300" height="16" rx="2" class="row on"/>')
            s.append(f'<text x="380" y="{y + 12}" class="t-s">d + 1 cycles</text>')
        else:
            s.append(f'<rect x="70" y="{y}" width="300" height="16" rx="2" class="row off" fill="url(#hm-h)"/>')
            s.append(f'<text x="380" y="{y + 12}" class="t-s">1 cycle</text>')
    s.append('<text x="70" y="290" class="t-c">only rows with a 1 are computed; only they can be sampled</text>')
    s.append('<path d="M460,140 L500,140" class="flow" marker-end="url(#hm-a)"/><text x="470" y="128" class="t-s">sampler</text>')
    s.append("</svg>")
    return "".join(s)


HEROES = {"prefix-reuse": hero_prefix, "park-resume": hero_park, "token-mask": hero_mask}


# ======================================================================================================================
# Charts from results files
# ======================================================================================================================
def nice_ticks(lo, hi, n=5):
    span = hi - lo
    step = 10 ** math.floor(math.log10(span / n))
    for m in (1, 2, 2.5, 5, 10):
        if span / (step * m) <= n:
            step *= m
            break
    t = math.floor(lo / step) * step
    out = []
    while True:
        out.append(round(t, 10))
        if t >= hi - 1e-9:
            break
        t += step
    return out


def tick_txt(v):
    s = f"{v:g}" if abs(v) < 1e6 else f"{v:.3g}"
    for tok in re.findall(r"\d+(?:\.\d+)?", s):
        D(tok, "axis tick of a chart drawn by site/lab.py")
    return s.replace("-", "−")


def line_chart(series, xlabel, ylabel, label, xlog=False, ylog=False, width=560, height=300, xticks=None, yticks=None, R=168):
    """series: (name, [(x, y)], css class, dashed). Lines are labelled at their right end (no legend needed)."""
    L, T, B = 64, 14, 46
    iw, ih = width - L - R, height - T - B
    xs = [x for _, pts, *_ in series for x, _ in pts]
    ys = [y for _, pts, *_ in series for _, y in pts]
    tx = (lambda v: math.log10(v)) if xlog else (lambda v: v)
    ty = (lambda v: math.log10(v)) if ylog else (lambda v: v)
    if xticks is None:
        xticks = nice_ticks(min(xs), max(xs))
    if yticks is None:
        yticks = nice_ticks(min(0, min(ys)) if not ylog else min(ys), max(ys))
    x0, x1 = tx(min(xticks + [min(xs)])), tx(max(xticks + [max(xs)]))
    y0, y1 = ty(min(yticks + [min(ys)])), ty(max(yticks + [max(ys)]))
    X = lambda v: L + iw * (tx(v) - x0) / (x1 - x0)
    Y = lambda v: T + ih * (1 - (ty(v) - y0) / (y1 - y0))
    s = [f'<svg class="chart" viewBox="0 0 {width} {height}" role="img" aria-label="{escape(label)}">']
    for v in yticks:
        s.append(f'<line x1="{L}" x2="{L + iw}" y1="{Y(v):.1f}" y2="{Y(v):.1f}" class="grid"/><text x="{L - 6}" y="{Y(v) + 4:.1f}" text-anchor="end" class="lab">{tick_txt(v)}</text>')
    for v in xticks:
        s.append(f'<text x="{X(v):.1f}" y="{T + ih + 16}" text-anchor="middle" class="lab">{tick_txt(v)}</text>')
    s.append(f'<line x1="{L}" x2="{L + iw}" y1="{T + ih}" y2="{T + ih}" class="axis"/><line x1="{L}" x2="{L}" y1="{T}" y2="{T + ih}" class="axis"/>')
    s.append(f'<text x="{L + iw / 2}" y="{height - 6}" text-anchor="middle" class="lab">{escape(xlabel)}</text>')
    s.append(f'<text x="14" y="{T + ih / 2}" text-anchor="middle" class="lab" transform="rotate(-90 14 {T + ih / 2})">{escape(ylabel)}</text>')
    ends = []
    for name, pts, cls, dash in series:
        cls = "s" + cls[1:]
        d = " ".join(f"{'M' if i == 0 else 'L'}{X(x):.1f},{Y(y):.1f}" for i, (x, y) in enumerate(pts))
        s.append(f'<path d="{d}" class="ln {cls}{" dash" if dash else ""}"/>')
        for x, y in pts:
            s.append(f'<circle cx="{X(x):.1f}" cy="{Y(y):.1f}" r="3" class="pt {cls}"/>')
        ends.append([Y(pts[-1][1]), name, cls, X(pts[-1][0])])
    ends.sort()
    for i in range(1, len(ends)):                       # keep end labels apart
        if ends[i][0] - ends[i - 1][0] < 14:
            ends[i][0] = ends[i - 1][0] + 14
    for yv, name, cls, xv in ends:
        s.append(f'<text x="{xv + 8:.1f}" y="{yv + 4:.1f}" class="lab endl {cls}">{escape(name)}</text>')
    s.append("</svg>")
    return wrap_svg("".join(s), label)


def diverging(rows, label, width=560, L=168, nd=1):
    """rows: (name, value %, (lo, hi) or None, css class). Bars from zero; whiskers give the sensitivity range."""
    R, bh, gap, T = 64, 20, 8, 24
    vals = [v for _, v, rg, _ in rows] + [x for _, _, rg, _ in rows if rg for x in rg]
    lo, hi = min(-100, min(vals)), max(0, max(vals))
    ticks = nice_ticks(lo, hi, 6)
    lo, hi = min(ticks), max(ticks)
    iw = width - L - R
    X = lambda v: L + iw * (v - lo) / (hi - lo)
    h = T + len(rows) * (bh + gap) + 24
    s = [f'<svg class="chart" viewBox="0 0 {width} {h}" role="img" aria-label="{escape(label)}">']
    for v in ticks:
        s.append(f'<line x1="{X(v):.1f}" x2="{X(v):.1f}" y1="{T - 6}" y2="{h - 22}" class="grid"/><text x="{X(v):.1f}" y="{T - 10}" text-anchor="middle" class="lab">{tick_txt(v)}%</text>')
    s.append(f'<line x1="{X(0):.1f}" x2="{X(0):.1f}" y1="{T - 6}" y2="{h - 22}" class="axis"/>')
    for i, (name, v, rg, cls) in enumerate(rows):
        y = T + i * (bh + gap)
        a, b = sorted((X(0), X(v)))
        s.append(f'<text x="{L - 8}" y="{y + bh / 2 + 4}" text-anchor="end" class="lab">{escape(name)}</text>')
        s.append(f'<rect x="{a:.1f}" y="{y}" width="{max(1.5, b - a):.1f}" height="{bh}" rx="2" class="bar {cls}"/>')
        if rg:
            r0, r1 = sorted(rg)
            s.append(f'<line x1="{X(r0):.1f}" x2="{X(r1):.1f}" y1="{y + bh / 2}" y2="{y + bh / 2}" class="whisk"/>'
                     f'<line x1="{X(r0):.1f}" x2="{X(r0):.1f}" y1="{y + 4}" y2="{y + bh - 4}" class="whisk"/><line x1="{X(r1):.1f}" x2="{X(r1):.1f}" y1="{y + 4}" y2="{y + bh - 4}" class="whisk"/>')
        tx = (max(b, X(max(rg)) if rg else b) + 6) if v >= 0 else (min(a, X(min(rg)) if rg else a) - 6)
        s.append(f'<text x="{tx:.1f}" y="{y + bh / 2 + 4}" text-anchor="{"start" if v >= 0 else "end"}" class="val">{pct(v, nd)}</text>')
    s.append(f'<text x="{X(0):.1f}" y="{h - 6}" text-anchor="{"end" if hi == 0 else "middle"}" class="lab">change against the baseline</text>')
    s.append("</svg>")
    return wrap_svg("".join(s), label)


def diverging_groups(groups, label, width=360, nd=0):
    """Narrow-screen bar chart: groups of (title, [(value %, css class, what)]). The group title sits above its bars, so row labels
    never share a line with the bars; value labels sit at the bar end. Same data as a one-row-per-bar chart."""
    T, bh, gap, head, ggap = 26, 16, 4, 16, 12
    vals = [v for _, bars in groups for v, _, _ in bars]
    ticks = nice_ticks(min(0, min(vals)), max(0, max(vals)), 4)
    lo, hi = min(ticks), max(ticks)
    L, R = 52, 52
    iw = width - L - R
    X = lambda v: L + iw * (v - lo) / (hi - lo)
    gh = head + len(groups[0][1]) * (bh + gap)
    h = T + len(groups) * (gh + ggap) + 18
    s = [f'<svg class="chart narrow" viewBox="0 0 {width} {h}" role="img" aria-label="{escape(label)}">']
    for v in ticks:
        s.append(f'<line x1="{X(v):.1f}" x2="{X(v):.1f}" y1="{T - 6}" y2="{h - 22}" class="grid"/><text x="{X(v):.1f}" y="{T - 10}" text-anchor="middle" class="lab">{tick_txt(v)}%</text>')
    s.append(f'<line x1="{X(0):.1f}" x2="{X(0):.1f}" y1="{T - 6}" y2="{h - 22}" class="axis"/>')
    for i, (title, bars) in enumerate(groups):
        y0 = T + i * (gh + ggap)
        s.append(f'<text x="2" y="{y0 + 11}" class="lab glab">{escape(title)}</text>')
        for j, (v, cls, what) in enumerate(bars):
            y = y0 + head + j * (bh + gap)
            a, b = sorted((X(0), X(v)))
            s.append(f'<rect x="{a:.1f}" y="{y}" width="{max(1.5, b - a):.1f}" height="{bh}" rx="2" class="bar {cls}"><title>{escape(what)}</title></rect>')
            tx = b + 5 if v >= 0 else a - 5
            s.append(f'<text x="{tx:.1f}" y="{y + bh / 2 + 4}" text-anchor="{"start" if v >= 0 else "end"}" class="val">{pct(v, nd)}</text>')
    s.append(f'<text x="{X(0):.1f}" y="{h - 6}" text-anchor="{"end" if hi == 0 else "middle"}" class="lab">change against the baseline</text>')
    s.append("</svg>")
    return wrap_svg("".join(s), label)


def inv01_rows():
    tc = jload(f"{INV}/inv01_task_costs.json")
    doc = levers_doc()
    short = doc["inv01_short"]
    assert len(short) == len(tc["levers"]), "docs/levers.yaml inv01_short must name every INV-01 lever row"
    return tc, list(zip(short, tc["levers"]))


def inv01_charts():
    tc, rows = inv01_rows()
    cls = lambda r: "c2" if r["rung"].startswith("R2") else ("c4" if r["lever"].startswith("Stack") else "c1")
    e = diverging([(n, r["d_energy_pct"], r["sens_energy_pct"], cls(r)) for n, r in rows], "Energy per task against no levers, per lever, tiny agent traces")
    w = diverging([(n, r["d_wall_pct"], r["sens_wall_pct"], cls(r)) for n, r in rows], "Wall time per task against no levers, per lever, tiny agent traces")
    return e, w


def chart_prefix():
    tc = jload(f"{INV}/inv01_task_costs.json")
    pe = tc["sweeps"]["prefix_energy"]
    ser = [("No levers", "baseline", "c5", False), ("Keep KV", "keep", "c4", True), ("Snapshot, UART", "prefix_uart", "c1", False),
           ("Snapshot, DDR", "prefix_ddr", "c2", False), ("Snapshot + keep", "prefix_uart_keep", "c3", False)]
    return line_chart([(n, [(r["prefix"], r[k] * 1e3) for r in pe], c, d) for n, k, c, d in ser],
                      "shared prefix (system prompt and tool definitions), tokens", "energy per task, mJ",
                      "Energy per task against shared-prefix length for five lever settings, R3 model")


def chart_wait(metric):
    tc = jload(f"{INV}/inv01_task_costs.json")
    wt = tc["sweeps"]["wait"]
    ser = [("Keep", "keep", "c4", True), ("Swap, UART", "swap_uart", "c1", False), ("Swap, DDR", "swap_ddr", "c2", False),
           ("Recompute, prefill", "recompute_prefill", "c3", False), ("Recompute, full", "recompute_full", "c5", False)]
    k, yl = ("wall_s", "wall time per task, ms") if metric == "wall" else ("energy_j", "energy per task, mJ")
    return line_chart([(n, [(r["wait_fraction"] * 100, r[key][k] * 1e3) for r in wt], c, d) for n, key, c, d in ser],
                      "tool-wait share of wall time (keep), %", yl,
                      f"{'Wall time' if metric == 'wall' else 'Energy'} per task against the tool-wait share for keep, swap and recompute, R3 model", ylog=True,
                      yticks=[30, 100, 300, 1000, 3000, 10000] if metric == "wall" else [30, 100, 300, 1000])


def chart_concurrency():
    tc = jload(f"{INV}/inv01_task_costs.json")
    cc = tc["concurrency"]
    ser = [("Bank per session, no waits", "banks_nowait", "c5", False), ("Bank per session", "banks", "c2", False),
           ("One bank, swap DDR", "swap_ddr", "c4", True), ("One bank, swap UART", "swap_uart", "c1", False)]
    return line_chart([(n, [(r["aggregate_tps"], r["per_user_tps"]) for r in cc[k]], c, d) for n, k, c, d in ser],
                      "aggregate output tokens/s (engine)", "tokens/s per user", "Interactivity against throughput for 1 to 8 sessions on one engine, R3 model",
                      xlog=True, ylog=True, xticks=[1, 3, 10, 30, 100, 300], yticks=[1, 3, 10, 30, 100])


def chart_mask():
    m = ecm.EngineModel()
    ns = [1, 8, 16, 32, 64, 128, 192, 256, 320, 384, 448, 512]
    ser = []
    for p, cls in ((0, "c2"), (127, "c1")):
        full = m.token_cycles(p, "full")
        ser.append((f"position {p}", [(n, 100 * (1 - m.token_cycles(p, "full", n) / full)) for n in ns], cls, p == 127))
    return line_chart(ser, "allowed tokens n (of 512)", "cycles saved per generated token, %",
                      "Share of a generated token's cycles saved by the mask against the number of allowed tokens, at positions 0 and 127, R3 model equal to R2",
                      xticks=[0, 128, 256, 384, 512], yticks=[0, 5, 10, 15, 20, 25, 30])


def chart_workload():
    st = jload(f"{INV}/inv03_trace_stats.json")["classes"]
    order = [("interactive", "Interactive coding"), ("unattended", "Unattended coding"), ("subagent", "Sub-agents"), ("eda_headless", "Hardware-design agent")]
    rows = [(lab, 100 * st[k]["cached_share_token_weighted"], f'{100 * st[k]["cached_share_token_weighted"]:.1f}%', "c2") for k, lab in order]
    for _, _, t, _ in rows:
        D(t.rstrip("%"), "INV-03 cached share, from inv03_trace_stats.json")
    import charts
    a = charts.hbar(rows, 100, "%", "Share of each step's input served from the prefix cache, token-weighted, by kind of agent (INV-03)", width=520)
    rows2 = [(lab, st[k]["tool_wait_vs_model_time"]["total_wait_over_total_model"], f'{st[k]["tool_wait_vs_model_time"]["total_wait_over_total_model"]:.1f}×', "c3") for k, lab in order]
    for _, v, t, _ in rows2:
        D(t.rstrip("×"), "INV-03 total tool wait over total model time, from inv03_trace_stats.json")
    b = charts.hbar(rows2, 8, "x", "Total tool wait over total model time, by kind of agent (INV-03)", target=1, target_label="wait = model time", width=520)
    return a, b


# ======================================================================================================================
# Home page parts
# ======================================================================================================================
def lever_grid(doc, tiles=False):
    out = []
    for lv in doc["levers"]:
        full = lv["page"] == "full"
        if tiles:
            out.append(f'<li class="lcard tile{" full" if full else ""}"><a href="/levers/{lv["slug"]}" title="{escape(lv["short"])}"><b>{escape(lv["name"])}</b></a>'
                       f'{status_chip(lv["status"])}{rung_chips(lv["rungs"])}</li>')
            continue
        out.append(f'<li class="lcard{" full" if full else ""}"><a href="/levers/{lv["slug"]}"><b>{escape(lv["name"])}</b></a>'
                   f'<span class="lshort">{escape(lv["short"])}</span>{status_chip(lv["status"])}{rung_chips(lv["rungs"])}'
                   f'<span class="lmoves">Moves: {escape(", ".join(lv["metrics"]))}</span>'
                   f'{"<span class=lpage>Full page</span>" if full else ""}</li>')
    return f'<ul class="lgrid{" tiles" if tiles else ""}">{"".join(out)}</ul>'


def lever_table(doc):
    tc, rows = inv01_rows()
    r3 = {}
    for slug, idx in doc["inv01_rows"].items():
        r3[slug] = [rows[i - 1] for i in idx]
    ev = doc.get("evidence", {})
    trs = []
    for lv in doc["levers"]:
        res = []
        for e in ev.get(lv["slug"], []):
            if e["rung"] in ("R1", "R2", "numerics"):
                res.append(f'{mtag(e["rung"])} {inline(e["result"])}')
        for n, r in r3.get(lv["slug"], []):
            res.append(f'{mtag("R3")} {escape(n)}: energy per task {pct(r["d_energy_pct"])}, wall time {pct(r["d_wall_pct"])}')
        if not res:
            for e in ev.get(lv["slug"], []):
                res.append(f'{mtag(e["rung"])} {inline(e["result"])}')
        if r4.table_line(lv["slug"]):
            res.append(r4.table_line(lv["slug"]))
        cell = "<br>".join(res) if res else '<span class="nym">Not yet measured</span>'
        rc = "".join(f'<td class="rcell">{_one(lv["rungs"][k], k)}</td>' for k in ("R1", "R2", "R3", "R4"))
        trs.append(f'<tr><th scope="row"><a href="/levers/{lv["slug"]}">{escape(lv["name"])}</a></th><td>{escape(", ".join(lv["metrics"]))}</td>{rc}<td>{status_chip(lv["status"])}</td><td class="res">{cell}</td></tr>')
    return ('<div class="tw" tabindex="0" role="region" aria-label="Lever table, scrolls sideways"><table class="levers"><thead><tr><th scope="col">Lever</th><th scope="col">Moves</th>'
            '<th scope="col">R1</th><th scope="col">R2</th><th scope="col">R3</th><th scope="col">R4</th><th scope="col">Status</th><th scope="col">Result so far, with its rung</th></tr></thead><tbody>'
            + "".join(trs) + "</tbody></table></div>")


SYM = {"done": "\u2713", "partly": "\u25d0", "planned": "\u25cb", "maybe": "?", "none": "\u2013"}


def _one(v, k):
    return f'<span class="rc rc-{v}" title="{k}: {RUNG_WORD[v]}"><span class="sr">{RUNG_WORD[v]}</span><span aria-hidden="true">{SYM[v]}</span></span>'


def phases(doc):
    cls = {"done": "met", "in progress": "prog", "not started": "pend"}
    items = "".join(f'<li><b>{p["id"]}</b><span class="st {cls[p["status"]]}">{escape(p["status"].capitalize())}</span> <span class="prung">{escape(p["rungs"])}</span><br>{escape(p["work"])}'
                    + (f'<span class="pnote">{inline(p["note"])}</span>' if p.get("note") and p["status"] != "in progress" else "") + "</li>" for p in doc["phases"])
    side = "".join(f'<li><b>{s["id"]}</b> <span class="st {cls.get(s["status"], "prog")}">{escape(s["status"].capitalize())}</span> {escape(s["what"])}.'
                   + (f' {escape(s["note"])}.' if s.get("note") else "") + f' {blob(s["source"], "Source")}</li>' for s in doc["side_studies"])
    tools = "".join(f'<tr><th scope="row">{escape(t["need"])}</th><td>{escape(t["tool"])}</td><td>{escape(t["state"])}</td></tr>' for t in doc["tools"])
    return {"phases": f'<ol class="phases">{items}</ol>', "sidestudies": f'<ul class="side">{side}</ul>',
            "toolset": '<div class="tw" tabindex="0" role="region" aria-label="Toolset, scrolls sideways"><table><thead><tr><th scope="col">Need</th><th scope="col">Tool</th><th scope="col">State</th></tr></thead><tbody>' + tools + "</tbody></table></div>"}


def inv01_method_line():
    tc = jload(f"{INV}/inv01_task_costs.json")
    w = tc["workload"]
    return (f'{mtag("R3", "")} Tiny agent traces (<code>model/agent_traces.py</code>, preset tiny, seed {w["seed"]}, {w["tasks"]} tasks, {w["steps"]} steps), '
            f'R3 engine model at 50 MHz. Active power: Vivado 2025.2 vectorless estimate, 0.418 W. Idle power 0.144 W and the link bandwidths are assumptions. '
            f'Cycles: 0 cycles of error against R2 on 117 held-out tokens. Prefill mode and the token mask are built in RTL (R2-measured mechanism); every other row is modelled only. '
            f'Whiskers: link bandwidth halved and doubled. Source: {blob(INV + "/inv01_lever_table.md")}.')


def home(doc):
    import screen
    wa, wb = chart_workload()
    inv03 = [t for t in tables(read(f"{INV}/inv03_real_traces.md")) if t[1][0] == "class"][0]
    t3 = table_html(inv03[1], inv03[2], "Real agent workloads, INV-03", INV)
    return {"levergrid": lever_grid(doc, True), "rlegend": rung_legend(), "wlcached": wa, "wlwait": wb, "inv03table": t3, "inv03models": flow.inv03_models(),
            "findings": r4.findings(), "paretochart": r4.pareto_chart(), "r4method": r4.method_line(), **screen.home_parts()}


def engine_results(doc):
    """The INV-01 results on the tiny engine: the first section of the test-engine page."""
    e, w = inv01_charts()
    tc, rows = inv01_rows()
    tbl = [t for t in tables(read(f"{INV}/inv01_lever_table.md")) if t[1][0] == "Lever"][0]
    full_tbl = table_html(tbl[1], tbl[2], "INV-01 lever table", INV)
    return {"inv01energy": e, "inv01wall": w, "inv01method": inv01_method_line(), "inv01table": full_tbl,
            "chartprefix": chart_prefix(), "chartwaitwall": chart_wait("wall"), "chartwaitenergy": chart_wait("energy"), "chartconc": chart_concurrency()}


# ======================================================================================================================
# Method page
# ======================================================================================================================
def method(doc):
    g, _ = glossary()
    inv = read("docs/investigation.md")
    rq = [t for t in tables(inv) if t[1][0] == "ID" and t[1][1] == "Lever"][0]
    acc = [t for t in tables(inv) if t[1][0] == "ID" and t[1][1] == "Requirement"][0]
    cal = jload(f"{INV}/inv01_model_check.json")
    gl = []
    for grp in g["groups"]:
        items = "".join(f'<dt id="g-{t["id"]}">{escape(t["term"])}</dt><dd>{inline(" ".join(t["def"].split()))}</dd>' for t in grp["terms"])
        gl.append(f'<h3>{escape(grp["name"])}</h3><dl class="gloss">{items}</dl>')
    ph = phases(doc)
    return {"levertable": lever_table(doc), "rlegend": rung_legend(), "screensrc": blob(f"{INV}/inv06_screening.md"), "devsrc": blob("scripts/device_bench/"), **ph,
            "ladder": ladder(doc), "rqtable": table_html(rq[1], rq[2], "Research questions", "docs"),
            "invacc": table_html(acc[1], acc[2], "Investigation acceptance rows", "docs"),
            "glossary": "".join(gl), "calheld": D(cal["runs"]["long_w1"]["heldout"]["tokens"], "held-out tokens, inv01_model_check.json"),
            "calfit": D(cal["fit_tokens"], "fit tokens, inv01_model_check.json"), "calerr": D(cal["max_heldout_total_err_cycles"], "held-out error, inv01_model_check.json"),
            "calsrc": blob(f"{INV}/README.md"), "invdoc": blob("docs/investigation.md"), "r4section": r4.method_section()}


# ======================================================================================================================
# Lever pages
# ======================================================================================================================
def reading_html(doc, lv):
    for k in lv["reading"]:
        D(doc["reading"][k]["id"], "arXiv identifier of a cited paper (docs/levers.yaml)")
    papers = "".join(f'<li><a href="https://arxiv.org/abs/{doc["reading"][k]["id"]}">{escape(doc["reading"][k]["title"])}</a> <span class="src">arXiv:{doc["reading"][k]["id"]}</span></li>' for k in lv["reading"])
    bg = "".join(f'<li><a href="{b["url"]}">{escape(b["title"])}</a> <span class="src">{escape(b["what"])}</span></li>' for b in doc["background"])
    p = f'<h3>Papers</h3><ul class="reading">{papers}</ul>' if papers else '<p class="src">No paper is listed for this lever yet.</p>'
    return p + f'<h3>Background, on the author\'s explainer sites</h3><ul class="reading">{bg}</ul>'


def evidence_html(doc, lv):
    import screen
    tc, rows = inv01_rows()
    by = {"R1": [], "R2": [], "R3": [], "R4": [], "numerics": []}
    for e in doc.get("evidence", {}).get(lv["slug"], []):
        by[e["rung"]].append((inline(e["result"]), inline(e["method"]), inline(e["error"]), blob(e["source"], "source")))
    by["R4"] += screen.evidence_rows(lv["slug"]) + r4.evidence(lv["slug"])
    tbl = [t for t in tables(read(f"{INV}/inv01_lever_table.md")) if t[1][0] == "Lever"][0][2]
    for i in doc["inv01_rows"].get(lv["slug"], []):
        n, r = rows[i - 1]
        row = tbl[i - 1]
        by["R3"].append((f'{escape(row[0])}: engine time {pct(r["d_engine_pct"])}, wall time {pct(r["d_wall_pct"])}, energy per task {pct(r["d_energy_pct"])} against no levers',
                         f'{escape(row[1])}; tiny agent traces (seed 1, 40 tasks); vectorless 0.418 W active, idle 0.144 W assumed',
                         escape(row[5]), blob(f"{INV}/inv01_lever_table.md", "source")))
    out = []
    for k in ("R4", "R1", "R2", "R3", "numerics"):
        if k == "numerics" and not by[k]:
            continue
        if by[k]:
            for res, meth, err, src in by[k]:
                out.append(f'<tr><th scope="row">{mtag(k)}</th><td>{res}</td><td>{meth}</td><td>{err}</td><td>{src}</td></tr>')
        else:
            v = lv["rungs"][k]
            out.append(f'<tr class="nym-row"><th scope="row">{mtag(k)}</th><td colspan="4"><span class="nym">{"Not yet measured" if v != "none" else "Does not apply at this rung"}</span>'
                       + (f' (reachable; phase {escape(str(lv["phase"]))})' if v in ("planned", "maybe", "partly") else "") + "</td></tr>")
    return ('<div class="tw" tabindex="0" role="region" aria-label="Evidence by rung, scrolls sideways"><table class="evid"><thead><tr><th scope="col">Rung</th><th scope="col">Result</th>'
            '<th scope="col">Method</th><th scope="col">Error or sensitivity</th><th scope="col">Evidence</th></tr></thead><tbody>' + "".join(out) + "</tbody></table></div>")


def terms_html(lv):
    return '<p class="terms">Terms on this page: ' + ", ".join(term_link(t) for t in lv["terms"]) + ".</p>"


def why_html(lv, moves=True):
    if not moves:
        return f'<p>{escape(" ".join(lv["why"].split()))}</p>'
    return f'<p>{escape(" ".join(lv["why"].split()))}</p><p class="moves">Metrics it moves: ' + ", ".join(
        f'<b>{escape(mm)}</b>' for mm in lv["metrics"]) + ".</p>"


def lever_nav(doc, lv):
    ls = doc["levers"]
    i = [x["slug"] for x in ls].index(lv["slug"])
    prev, nxt = ls[i - 1], ls[(i + 1) % len(ls)]
    return (f'<nav class="lnav" aria-label="Other levers"><a href="/levers/{prev["slug"]}">← {escape(prev["name"])}</a>'
            f'<a href="/#levers">All levers</a><a href="/levers/{nxt["slug"]}">{escape(nxt["name"])} →</a></nav>')


def stub_page(doc, lv):
    import screen
    trend = {"concurrency": chart_concurrency()}.get(lv["slug"])
    r4t = r4.trend_html(lv["slug"])
    eng = ('<p class="caveat"><b>Scale limit.</b> The test engine has a two-layer, 140,544-parameter model and a context of 128 tokens, so what it shows is the cost of a mechanism on a small engine, not a system-level gain.</p>'
           + (f'<figure class="fig"><figcaption><b>Interactivity against throughput, one engine, 1 to 8 sessions (R3)</b></figcaption>{trend}<p class="src">{inv01_method_line()}</p></figure>' if trend
              else '<p class="nym">Not yet measured on the test engine; the animation and calculator for this lever arrive with phase ' + escape(str(lv["phase"])) + '.</p>'))
    sec = [f'<section id="what"><div class="wrap"><h2>1. What it is</h2><p>{escape(" ".join(lv["what"].split()))}</p>{terms_html(lv)}</div></section>',
           f'<section id="why"><div class="wrap"><h2>2. Why agentic workloads care</h2>{why_html(lv)}</div></section>',
           f'<section id="screen"><div class="wrap"><h2>3. What the system simulation and GPUs say</h2>{screen.lever_screen(lv["slug"])}{r4t}</div></section>',
           f'<section id="trend"><div class="wrap"><h2>4. On the test engine</h2>{eng}</div></section>',
           f'<section id="evidence" class="keysec"><div class="wrap"><h2>5. The evidence, rung by rung</h2>{evidence_html(doc, lv)}</div></section>',
           f'<section id="reading"><div class="wrap"><h2>6. Further reading</h2>{reading_html(doc, lv)}</div></section>']
    return "".join(sec)


def full_page(doc, lv, r3):
    import screen
    tpl = read(f"site/src/levers/{lv['slug']}.html")
    trend = {"prefix-reuse": lambda: f'<figure class="fig"><figcaption><b>Energy per task against shared-prefix length</b> (3 calls per task, short structured replies)</figcaption>{chart_prefix()}<p class="src">{inv01_method_line()}</p></figure>',
             "park-resume": lambda: f'<div class="grid2"><figure class="fig"><figcaption><b>Wall time per task</b> against the tool-wait share</figcaption>{chart_wait("wall")}</figure><figure class="fig"><figcaption><b>Energy per task</b>, idle power assumed 0.144 W</figcaption>{chart_wait("energy")}</figure></div><p class="src">{inv01_method_line()}</p>',
             "token-mask": lambda: f'<figure class="fig"><figcaption><b>Cycles saved per generated token</b> against the number of allowed tokens</figcaption>{chart_mask()}<p class="src">{mtag("R2", "")} The R3 model equals the R2 cycle formula 119,626 + 304 p − 64 (512 − n) at every position and mask size checked (0 cycles of error on 117 held-out tokens, masks of 1 to 511 allowed tokens among them). Source: {blob("results/agent_features_2026-12-04.md")}.</p></figure>'}[lv["slug"]]()
    parts = {"hero": HEROES[lv["slug"]](), "terms": terms_html(lv), "why": why_html(lv, False), "trend": trend, "evidence": evidence_html(doc, lv), "r4trend": r4.trend_html(lv["slug"]), "screen": screen.lever_screen(lv["slug"]),
             "reading": reading_html(doc, lv), "scen": escape(json.dumps(SCEN[lv["slug"]]), quote=True),
             "heldout": D(r3["heldout_tokens"], "held-out tokens"), "heldouterr": D(r3["heldout_err_cycles"], "held-out error")}
    for k, v in parts.items():
        tpl = tpl.replace("{{" + k + "}}", v)
    return tpl


def lever_pages(doc, r3):
    pages = {}
    for lv in doc["levers"]:
        for t in lv["terms"]:
            term_link(t)
        for k in lv["reading"]:
            assert k in doc["reading"], f"docs/levers.yaml: no reading entry {k!r}"
        head = (f'<section class="hero lhero"><div class="wrap"><p class="kicker"><a href="/#levers">Levers</a> · {status_chip(lv["status"])} {rung_chips(lv["rungs"])}</p>'
                f'<h1>{escape(lv["name"])}</h1><p class="lead">{escape(lv["short"])}.</p>{lever_nav(doc, lv)}</div></section>')
        import screen
        body = screen.lever_summary(lv["slug"], lv, doc) + (full_page(doc, lv, r3) if lv["page"] == "full" else stub_page(doc, lv))
        pages[f"levers/{lv['slug']}.html"] = {"title": f"{lv['name']}: Inference Architecture Lab", "desc": f"{lv['short']}: what it is, why agentic workloads care, and the evidence on each rung.",
                                              "body": head + body, "script": lv["page"] == "full"}
    return pages
