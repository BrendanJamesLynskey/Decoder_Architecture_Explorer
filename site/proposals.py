"""Systems a new entrant could build for agentic inference (site-13e): four proposals, each with what it optimises, why, its
diagram (inline SVG in the site's palette, animated where the animation explains something), its evidence with the rung it rests
on, and what is not yet known. A terms panel (read from site/glossary.yaml) and a comparison table close the page.

Every figure is read from the lab's result files by this module (nothing is typed in), or is a sentence quoted word for word
(`quote()` fails the build if the sentence is not in the file it names). The proposals are the entrant's candidate designs, so
each is labelled a proposal; a statement that is judgement, not a result, carries the judgement tag. Literature is cited through
site/references.yaml (`refs.cite`), reused from the site-13d panels, never duplicated.

  entry()   the page as build.py's `bodies` expects it: (title, description, body, script flag)

proposals.js only starts and replays the animations already drawn here; with reduced motion, or without scripts, every diagram
shows one still state and nothing moves. Python standard library only (PyYAML through lab.glossary).
"""
import glob
import os
import re
from html import escape

import entrant
import flow
import lab
import refs
from arch import J, blob, calc, tag
from mdlite import ROOT, blob_url, read

INV = "results/investigation"
MD20 = f"{INV}/inv20_corrected_crossover.md"
MD24 = f"{INV}/inv24_usage_mix.md"
MD23 = f"{INV}/inv23_timed_public_traces.md"
MD25 = f"{INV}/inv25_reference_bottlenecks.md"
J25 = f"{INV}/inv25_reference_bottlenecks.json"
MD26 = f"{INV}/inv26_memory_without_hbm.md"
J26 = f"{INV}/inv26_memory_without_hbm.json"
MD27 = f"{INV}/inv27_physical_feasibility.md"
MD27B = f"{INV}/inv27b_routing_and_power.md"
MD22C = f"{INV}/inv22c_lookup_real_text.md"
MD4 = f"{INV}/inv04_gpu_energy_l4.md"
MD6 = f"{INV}/inv06_screening.md"
MD8 = f"{INV}/inv08_memory_hierarchy.md"
J24 = entrant.J24
DOC = "docs/investigation.md"

JT = '<span class="jt">judgement</span>'
LIT = '<span class="mtag rn" title="From published work, not from the lab\'s own runs">literature</span>'
R1G = '<span class="mtag r1">R1 GPU measured</span>'
FE = '<span class="jt" title="A reasoned first estimate for the owner\'s board review, not a measurement">first estimate</span>'
FIRST = '<span class="jt" title="A reasoned first estimate for the owner\'s board review, not a measurement">first estimate, pending board review</span>'


def quote(path, text):
    return entrant.quote(path, text)


def cite(*ids):
    return refs.cite(list(ids))


def rq(n):
    return f'<a class="rql" href="/questions#q-rq{n}">RQ-{n}</a>'


def dec(*ids):
    return entrant.dec_links(ids)


# ----------------------------------------------------------------------------------------------------------------------
# Terms: read from site/glossary.yaml, never retyped here
# ----------------------------------------------------------------------------------------------------------------------
TERMS = ["capacity-first", "speed-first", "session", "kv-cache", "prefix-reuse", "parked-kv", "tool-wait", "sessions-in-flight",
         "cost-per-task", "ttft", "tpot", "hbm", "lpddr", "v-star"]
_USED = set()


def T(tid, text=None):
    """A term on this page: a link to its entry in the terms panel on first use, plain text after that."""
    _, gl = lab.glossary()
    if tid not in gl:
        raise SystemExit(f"proposals.py: no glossary term {tid!r} (site/glossary.yaml)")
    text = text or gl[tid]["term"].split(" (")[0].lower()
    if tid in _USED or tid not in TERMS:
        return text
    _USED.add(tid)
    return f'<a class="term" href="#t-{tid}">{text}</a>'


def _ic(body):
    return f'<svg class="tic" viewBox="0 0 32 32" aria-hidden="true" focusable="false">{body}</svg>'


def _sq(x, y, cls="", w=6):
    return f'<rect x="{x}" y="{y}" width="{w}" height="{w}" rx="1" class="{cls}"/>'


ICONS = {
    # a wide store with many small blocks: many sessions held
    "capacity-first": _ic('<rect x="3" y="6" width="26" height="20" rx="3" class="o c"/>' + "".join(_sq(6 + i * 6, 9 + j * 6, "f b") for i in range(4) for j in range(3))),
    # a small box and a forward arrow: one user, fast
    "speed-first": _ic('<rect x="3" y="9" width="12" height="14" rx="2" class="o c"/><path d="M18 10 L27 16 L18 22 Z" class="f w"/><path d="M15 16 H20" class="o"/>'),
    "session": _ic('<rect x="3" y="5" width="26" height="9" rx="3" class="o"/><rect x="3" y="18" width="26" height="9" rx="3" class="o"/><circle cx="8" cy="9.5" r="1.8" class="f b"/><circle cx="8" cy="22.5" r="1.8" class="f g"/>'),
    "kv-cache": _ic("".join(_sq(4 + i * 7, 6 + j * 7, "f b", 6) for i in range(4) for j in range(3))),
    # first three blocks are reused: stored, read back with an arrow
    "prefix-reuse": _ic("".join(_sq(3 + i * 7, 7, "f g", 6) for i in range(3)) + _sq(24, 7, "f b", 6) + '<path d="M6 17 V22 H20" class="o"/><path d="M17 19 L21 22 L17 25" class="o"/>' + "".join(_sq(3 + i * 7, 24, "f g", 5) for i in range(1))),
    # parked: blocks in a host box, with a down arrow to it
    "parked-kv": _ic('<rect x="3" y="3" width="26" height="8" rx="2" class="o c"/><path d="M16 12 V19 M12 16 L16 20 L20 16" class="o"/><rect x="3" y="22" width="26" height="8" rx="2" class="o a"/>' + "".join(_sq(6 + i * 7, 24, "f a", 4) for i in range(3))),
    "tool-wait": _ic('<circle cx="16" cy="16" r="11" class="o"/><path d="M16 9 V16 L21 19" class="o"/>'),
    "sessions-in-flight": _ic('<circle cx="10" cy="12" r="5" class="o b"/><circle cx="19" cy="12" r="5" class="o g"/><circle cx="15" cy="20" r="5" class="o d"/>'),
    "cost-per-task": _ic('<circle cx="16" cy="16" r="12" class="o"/><text x="16" y="21" text-anchor="middle" class="ig">$</text>'),
    "ttft": _ic(_sq(3, 11, "f w", 10) + "".join(_sq(15 + i * 6, 11, "o", 5) for i in range(3)) + '<path d="M3 24 H13" class="o"/><path d="M3 21 V27 M13 21 V27" class="o"/>'),
    "tpot": _ic("".join(_sq(3 + i * 7, 8, "f b", 5) for i in range(4)) + '<path d="M5 22 H26" class="o"/><path d="M5 19 V25 M12 19 V25" class="o"/><path d="M12 22 H26" class="o d"/>'),
    "hbm": _ic('<rect x="19" y="8" width="10" height="16" rx="2" class="o c"/>' + "".join(f'<rect x="3" y="{8 + i * 4}" width="13" height="3" rx="1" class="f d"/>' for i in range(4))),
    "lpddr": _ic('<rect x="6" y="9" width="20" height="14" rx="2" class="o a"/>' + "".join(f'<path d="M{9 + i * 4} 9 V5 M{9 + i * 4} 23 V27" class="o"/>' for i in range(5))),
    "v-star": _ic('<text x="16" y="23" text-anchor="middle" class="ig big">v*</text>'),
}


def terms_panel():
    _, gl = lab.glossary()
    items = []
    for tid in TERMS:
        t = gl[tid]
        d = " ".join((t.get("short") or t["def"]).split())
        items.append(f'<div class="term" id="t-{tid}">{ICONS[tid]}<dt>{escape(t["term"])}</dt><dd>{escape(d)}</dd></div>')
    return ('<div class="termspanel"><dl class="terms">' + "".join(items) + '</dl></div>'
            '<p class="src">These definitions are the entries of the <a href="/method#g-capacity-first">glossary on the method page</a>; the panel reads them from there.</p>')


# ----------------------------------------------------------------------------------------------------------------------
# Diagrams: one visual language (chip blue, memory tiers amber, sessions in four colours), no glow
# ----------------------------------------------------------------------------------------------------------------------
W, H = 400, 300


def _svg(did, title, desc, body, defs=""):
    return (f'<svg class="diagram pdg" viewBox="0 0 {W} {H}" role="img" aria-labelledby="{did}-t {did}-d">'
            f'<title id="{did}-t">{escape(title)}</title><desc id="{did}-d">{escape(desc)}</desc>'
            f'<defs><marker id="{did}-ah" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L8,4 L0,8 z" class="ah"/></marker>{defs}</defs>'
            f'{body}</svg>')


def _t(x, y, s, cls="", anchor=""):
    a = f' text-anchor="{anchor}"' if anchor else ""
    c = f' class="{cls}"' if cls else ""
    return f'<text x="{x}" y="{y}"{c}{a}>{escape(s)}</text>'


def _diag(did, n, svg, still, legend=""):
    return (f'<div class="pdiag" id="{did}" data-anim="{did}">{svg}'
            f'<div class="pdctl"><button type="button" class="preplay" aria-label="Replay the animation of proposal {n}">Replay</button>'
            f'<span class="fcount">{escape(still)}</span></div>{legend}</div>')


def diagram1():
    """Parking a session's KV during its tool wait, on the capacity-first server (one still state: A parked)."""
    ry = [100, 134, 168]
    body = []
    body.append('<rect class="chip" x="12" y="24" width="178" height="190" rx="8"/>')
    body.append(_t(22, 44, "Capacity-first chip", "b"))
    body.append('<rect class="wgt" x="24" y="52" width="154" height="22" rx="4"/>' + _t(32, 67, "weights, resident", "s"))
    body.append(_t(24, 91, "HBM: live KV", "s mut"))
    body.append('<rect class="host" x="232" y="24" width="156" height="190" rx="8"/>')
    body.append(_t(242, 44, "Host DRAM tier", "b"))
    body.append(_t(242, 91, "parked KV, cheap", "s mut"))
    body.append('<g class="a1L"><path class="lnk" d="M192 142 H230" marker-start="url(#d1-ah)" marker-end="url(#d1-ah)"/>' + _t(211, 134, "copy", "s mut", "middle") + '</g>')

    def row(letter, cls, y, x0, extra, i0=0):
        out = [f'<g class="{extra}" style="--i:{i0}">' + _t(x0 - 10, y + 18, letter, "ltr", "middle") + '</g>']
        for i in range(4):
            out.append(f'<rect class="kb {cls} {extra}" style="--i:{i + 1}" x="{x0 + i * 29}" y="{y}" width="26" height="26" rx="3"/>')
        return "".join(out)
    body.append(row("A", "sA", ry[0], 44, "a1A"))
    body.append(row("B", "sB", ry[1], 44, "a1B"))
    body.append(row("C", "sC", ry[2], 44, "a1C"))
    body.append(row("E", "sE", ry[0], 44, "a1E"))
    body.append('<rect class="ring a1P" x="42" y="132" width="30" height="30" rx="5"/>')
    body.append(_t(252, 146, "waiting on a tool", "s mut a1W"))
    body.append('<g class="a1Q"><rect class="slot" x="44" y="226" width="113" height="26" rx="3"/>' + _t(34, 244, "E", "ltr", "middle") + _t(166, 244, "new session: no room", "s mut") + '</g>')
    caps = ["A is mid-call: its KV is in HBM.", "A waits on a tool: its KV is parked; E takes the slot.", "B finishes and frees a slot.", "Tool result back: A's KV returns layer by layer."]
    for k, c in enumerate(caps, 1):
        body.append(_t(200, 284, c, f"cap a1c{k}", "middle"))
    svg = _svg("d1", "A session's KV parked during a tool wait", "A capacity-first chip with weights and the KV of sessions A, B and C in HBM, a host memory tier beside it. While A waits for a tool its four KV blocks move to the host tier and a new session E takes the slot; when the tool returns and B has finished, A's blocks copy back layer by layer.", "".join(body))
    return _diag("pd1", 1, svg, "Still: A parked. Illustration, not to scale.")


def _pill(x, y, w, cls, text, extra="", style=""):
    return (f'<g class="{extra}" style="{style}"><rect class="pl {cls}" x="{x}" y="{y}" width="{w}" height="15" rx="7.5"/>'
            f'<text x="{x + w / 2}" y="{y + 11}" class="pt" text-anchor="middle">{text}</text></g>')


def diagram2():
    """The router sends a person's turn to the speed pool and agent calls to the capacity pool."""
    body = []
    body.append('<circle cx="30" cy="60" r="8" class="ico"/><path d="M14 92 Q14 74 30 74 Q46 74 46 92 Z" class="ico"/>' + _t(30, 110, "person", "s", "middle"))
    body.append('<rect x="14" y="184" width="32" height="24" rx="6" class="ico"/><circle cx="24" cy="196" r="2.5" class="icof"/><circle cx="36" cy="196" r="2.5" class="icof"/><path d="M30 184 V177" class="ico"/>' + _t(30, 226, "agents", "s", "middle"))
    for d in ("M48 78 L118 132", "M48 196 L118 158"):
        body.append(f'<path class="lnk" d="{d}"/>')
    body.append('<path class="lnk" d="M222 132 L258 84" marker-end="url(#d2-ah)"/><path class="lnk" d="M222 158 L258 206" marker-end="url(#d2-ah)"/>')
    body.append('<rect class="chip" x="262" y="26" width="126" height="84" rx="8"/>' + _t(272, 45, "Speed pool", "b") + _t(272, 59, "few chips,", "s mut") + _t(272, 72, "weights in SRAM", "s mut"))
    body.append('<rect class="host" x="262" y="146" width="126" height="118" rx="8"/>' + _t(272, 165, "Capacity pool", "b") + _t(272, 179, "many sessions,", "s mut") + _t(272, 192, "cheap KV", "s mut"))
    slots_s = [(272, 85), (326, 85)]
    slots_c = [(272, 204), (326, 204), (272, 223), (326, 223), (272, 242), (326, 242)]
    for x, y in slots_s + slots_c:
        body.append(f'<rect class="slot" x="{x}" y="{y}" width="50" height="15" rx="7.5"/>')
    seq = [("t", slots_s[0]), ("c", slots_c[0]), ("c", slots_c[1]), ("t", slots_s[1]), ("c", slots_c[2]), ("c", slots_c[3]), ("c", slots_c[4])]
    for k, (kind, (x, y)) in enumerate(seq):
        sx, sy = (50, 56) if kind == "t" else (50, 180)
        mx, my = 120, 136
        style = f"--sx:{sx - x}px;--sy:{sy - y}px;--mx:{mx - x}px;--my:{my - y}px;--d:{k * 0.9:.1f}s"
        body.append(_pill(x, y, 50, "pT" if kind == "t" else "pC", "turn" if kind == "t" else "call", "a2p", style))
    body.append('<rect class="router" x="120" y="116" width="100" height="56" rx="10"/>' + _t(170, 140, "router", "b", "middle") + _t(170, 158, "assigns by class", "s mut", "middle"))
    body.append(_pill(12, 258, 44, "pT", "turn") + _t(62, 270, "a turn a person waits on", "s") + _pill(12, 278, 44, "pC", "call") + _t(62, 290, "an agent call", "s"))
    body.append('<rect class="nb" x="214" y="274" width="180" height="22" rx="4"/>' + _t(304, 289, "Not yet simulated as one fleet", "s mut", "middle"))
    svg = _svg("d2", "A router sends turns to a speed pool and agent calls to a capacity pool", "A person's turns and an agent's calls enter a router. Turns go to a small speed-first pool of few chips with weights in SRAM; agent calls go to a capacity pool that holds many sessions on cheap KV. The two-pool fleet is a proposal, not yet simulated as one system.", "".join(body))
    return _diag("pd2", 2, svg, "Still: all calls placed. Illustration, not to scale.")


def diagram3():
    """One read of the weights from eight LPDDR5X packages serves every session in the batch."""
    body = [_t(200, 22, "8 LPDDR5X packages: 128 GB, 0.61 TB/s", "b", "middle"), _t(200, 38, "no HBM, no interposer", "s mut", "middle")]
    pk = [(146, 52), (210, 52), (146, 198), (210, 198), (84, 104), (84, 148), (272, 104), (272, 148)]
    ends = [(168, 96), (232, 96), (168, 184), (232, 184), (136, 117), (136, 161), (264, 117), (264, 161)]
    for (x, y), (ex, ey) in zip(pk, ends):
        cx, cy = x + 22, y + 13
        body.append(f'<path class="conn" d="M{cx} {cy} L{ex} {ey}"/>')
    body.append('<rect class="chip" x="136" y="96" width="128" height="88" rx="8"/>' + _t(200, 122, "SoC", "b", "middle") + _t(200, 140, "8B-class model", "s", "middle") + _t(200, 156, "FP8 weights and KV", "s mut", "middle"))
    for (x, y) in pk:
        body.append(f'<rect class="host pk" x="{x}" y="{y}" width="44" height="26" rx="4"/>' + _t(x + 22, y + 17, "LPDDR", "pkt", "middle"))
    for k, ((x, y), (ex, ey)) in enumerate(zip(pk, ends)):
        cx, cy = x + 22, y + 13
        body.append(f'<circle class="dot a3d" r="3.5" cx="{ex}" cy="{ey}" style="--sx:{cx - ex}px;--sy:{cy - ey}px"/>')
    xs = [116, 172, 228, 284]
    for i, x in enumerate(xs):
        body.append(f'<rect class="kb sT a3t" style="--i:{i}" x="{x - 6}" y="240" width="12" height="12" rx="2"/>')
        body.append(f'<circle class="sess" cx="{x}" cy="268" r="11"/>' + _t(x, 272, f"s{i + 1}", "s", "middle"))
    body.append(_t(12, 258, "sessions in", "s mut") + _t(12, 272, "the batch", "s mut"))
    body.append(_t(200, 296, "One read of the weights gives every session a token.", "cap2", "middle"))
    svg = _svg("d3", "One read of the weights serves every session", "Eight LPDDR5X packages around one system-on-chip holding an 8B-class model. Data pulses stream from the packages to the chip, and each pass produces one token for each of four sessions.", "".join(body))
    return _diag("pd3", 3, svg, "Still: tokens delivered. Illustration, not to scale.")


def diagram4():
    """Cache-aware routing returns each session's second turn to the replica that holds its prefix."""
    body = []
    body.append('<rect class="router" x="12" y="112" width="72" height="76" rx="10"/>' + _t(48, 144, "router", "b", "middle") + _t(48, 162, "cache-aware", "s mut", "middle"))
    cls = ["sA", "sB", "sC"]
    ys = [14, 106, 198]
    t1 = [0.4, 3.2, 6.0]
    t2 = [8.2, 9.4, 10.6]
    for r in range(3):
        y = ys[r]
        cy = y + 38
        body.append(f'<path class="lnk" d="M86 150 L174 {cy}" marker-end="url(#d4-ah)"/>')
        body.append(f'<rect class="host" x="176" y="{y}" width="212" height="76" rx="8"/>')
        body.append(_t(186, y + 20, f"Replica {r + 1}", "b"))
        body.append(_t(378, y + 20, "computed", "s mut a4tA", "end").replace('class="s mut a4tA"', f'class="s mut a4tA" style="--dA:{t1[r] + 1.0}s;--dB:{t2[r] + 0.6}s"'))
        body.append(_t(378, y + 20, "hit: reused", "s hit a4tB", "end").replace('class="s hit a4tB"', f'class="s hit a4tB" style="--d:{t2[r] + 0.6}s"'))
        for i in range(6):
            body.append(f'<rect class="slot" x="{186 + i * 26}" y="{y + 36}" width="22" height="22" rx="3"/>')
        for i in range(4):
            body.append(f'<rect class="kb {cls[r]} a4b" style="--d:{t1[r] + 1.0 + i * 0.12:.2f}s" x="{186 + i * 26}" y="{y + 36}" width="22" height="22" rx="3"/>')
        body.append(f'<rect class="kb {cls[r]} nt a4b" style="--d:{t2[r] + 0.8:.2f}s" x="{186 + 4 * 26}" y="{y + 36}" width="22" height="22" rx="3"/>')
        body.append(f'<rect class="ring a4r" style="--d:{t2[r] + 0.6}s" x="184" y="{y + 34}" width="106" height="26" rx="4"/>')
        for k, (turn, dl) in enumerate((("turn 1", t1[r]), ("turn 2", t2[r]))):
            ex, ey = 134, cy - 7
            sx, sy = 88, 143
            body.append(_pill(ex, ey, 40, f"p{'ABC'[r]}", turn, "a4p", f"--sx:{sx - ex}px;--sy:{sy - ey}px;--d:{dl}s"))
    body.append(_t(200, 292, "Turn 1: each session's prefix is computed once.", "cap a4c1", "middle"))
    body.append(_t(200, 292, "Turn 2: the router sends it back; its prefix is a hit.", "cap a4c2", "middle"))
    svg = _svg("d4", "Turns return to the replica that holds their prefix", "Three sessions each send a first turn through a cache-aware router to a replica, which computes and stores the prefix. Each second turn is routed back to the same replica, where its prefix is found stored.", "".join(body))
    return _diag("pd4", 4, svg, "Still: second turns served as hits. Illustration, not to scale.")


# ----------------------------------------------------------------------------------------------------------------------
# The evidence, read from the results
# ----------------------------------------------------------------------------------------------------------------------
def md_row(path, label):
    for line in read(path).splitlines():
        if line.startswith(f"| {label} |"):
            return [c.strip() for c in line.strip().strip("|").split(" | ")]
    raise SystemExit(f"proposals.py: no row {label!r} in {path}")


def f_cap():
    f = entrant.facts24()
    w20 = "cells of the 70B map, " + MD20
    mx = f["mx"]
    kv = [mx[k]["capacity"]["kv_waiting_gb_per_100_sessions"] for k in ("mix-int80", "mix-unatt80")]
    d25 = J(J25)
    tested = [c for c in d25["cells"] if c["binding_measured"] != "n/a"]
    first_bw = sum(1 for c in tested if c["binding_measured"] == "HBM bandwidth")
    kv_also = sum(1 for c in tested if c["cf_verdict"]["recovers"]["kvcap"])
    swaps = sum(1 for c in d25["cells"] if c["task_budget_share"]["host"] > 0.05)
    assert (len(tested), first_bw, kv_also, swaps) == (12, 9, 6, 5), "INV-25: the binding counts changed; the proposal text needs rewording"
    return dict(f=f, w20=w20, kv=kv, nt=len(tested), bw=first_bw, kv_also=kv_also, swaps=swaps, ncells=len(d25["cells"]))


def card1():
    c = f_cap()
    f, w20 = c["f"], c["w20"]
    r = f["ratios"]
    n36 = calc("36", c["w20"])
    gate = md_row(MD24, "idle gating on energy per task")
    cost = md_row(MD24, "idle gating on cost per success")
    assert len(set(cost[1:7])) == 1 and cost[1] == "+0.0%", "INV-24: idle gating now changes cost per success; the text needs rewording"
    e_int, e_un = gate[4], gate[5]
    idle = quote(MD4, "Between 45% and 73% of the energy of a task was idle power.")
    wake = quote(MD27B, "The staged wake and release together cost 0.049% of a 30 ms token and 0.00073% of a 2 s first token, once per wake.")
    opt = (f'Cost per successful agent task, by holding many {T("session", "sessions")}\' {T("kv-cache", "KV")} cheaply: a large {T("hbm", "HBM")} memory, a cheap host tier for '
           f'{T("parked-kv", "parked KV")} and a runtime that decides per session whether to keep, park or drop.')
    why = (f'{T("capacity-first", "Capacity-first")} is cheaper per successful task in {n36} of {n36} cells of the 70B map, by 1.3x to 47x ({tag("R4")}); '
           f'the KV of waiting sessions grows from {entrant.nm(c["kv"][0])} to {entrant.nm(c["kv"][1])} GB per 100 sessions in flight as use turns unattended.')
    bullets = [
        f'<a href="/levers/speed-vs-capacity">INV-20 and INV-24</a>: capacity-first is cheaper in every one of the 72 cell-seeds; the lead narrows from {entrant.fx(r["mix-int80"])} to {entrant.fx(r["mix-unatt80"])} as sessions move from 80% interactive to 80% unattended.',
        f'<a href="/hardware#bottlenecks">INV-25</a>: HBM bandwidth binds first in {c["bw"]} of {c["nt"]} tested cells and KV capacity also regains the target in {c["kv_also"]}; serial KV swaps cost over 5% of task time in {c["swaps"]} of {c["ncells"]} cells, which an overlapped copy removes.',
        f'<a href="/levers/idle-power">Idle power</a>: gating idle logic saves {e_int.lstrip("+")} of energy per task interactive and {e_un.lstrip("+")} unattended and changes cost per task by {cost[1].lstrip("+")} (INV-24, {tag("R4")}); on an L4 idle power was 45% to 73% of a task\'s energy ({R1G}).',
    ]
    key = ("36 of 36", f'map cells where capacity-first is cheaper per successful task (70B); not short interactive turns of a large model', tag("R4"))
    how = ['A chip with four HBM stacks and a large memory (the INV-20 capacity-first design)',
           'A host-DRAM or CXL tier that holds parked KV, with a layer-ordered copy engine that overlaps the copy with compute',
           'Paged KV attention and FP8 KV',
           f'Power states that keep the weights and parked KV and gate the logic through a tool wait, with staged tile wake and release ({FIRST})',
           'A session-aware runtime that keeps, parks or drops a session\'s KV from its predicted wait']
    ev = [f'INV-20 and INV-24 give the cost lead and the interactive exception; INV-25 names the first and second limit; INV-08 puts the cost of parking KV to host memory at {quote(MD25, "+3% median")}; {blob(MD24)} gives the waiting-session KV.',
          f'{wake} A 12 V buck falls 15 times slower than it rises, so tiles are ramped in turn: {FIRST}.',
          f'Published work {LIT}: InferCept chooses preserve, discard or swap per tool interception {cite("infercept")}; Continuum pins KV for a time-to-live learned from tool durations {cite("continuum")}; MORI keeps the least idle programs in HBM and offloads the rest {cite("mori")}; layer-by-layer overlapped loading from host memory cut time to first token by 87% on ShareGPT, a best case {cite("cachedattention", "pensieve")}; copy layout matters, 4 GB/s at 64 KB messages against 46 to 49 GB/s at 10 to 100 MB {cite("lmcache")}.']
    nofix = ['Short interactive turns of a large model: there speed-first costs 0.8x (proposal 2).',
             'The tail of tool latency and the person\'s think time.',
             'Per-user speed: bandwidth binds first, so more KV capacity does not raise tokens per second for one user.']
    risks = [f'HBM and interposer supply are reported committed to a few large buyers, and no public statement says a small buyer is refused or served ({FIRST}, INV-27, {rq(25)}).',
             f'Heat: the four-stack chip reaches 137 W/cm2 at its 481 W limit on 350 mm2, above the 50 to 90 W/cm2 of shipped accelerators, so a cold plate, or a vapour chamber if the limit is not held ({FIRST}, {rq(24)}).',
             f'Power delivery: an unstaged release of 524 A needs 199 mF of decoupling against about 10.5 mF on the board; staged release takes 11.6 µs at class A ({FIRST}).',
             'No independent study compares keep, park and recompute on identical hardware, so the policy is the lab\'s to prove.']
    nxt = ['Next: simulate a keep, park or drop policy with a measured copy rate and layout, against INV-20\'s design (R4).',
           f'Measure a layer-ordered, overlapped copy of parked KV on a GPU host, for the resume time it gives ({R1G}, not yet run).']
    return dict(n=1, id="p-capacity", title="A capacity-first agent server", opt=opt, why=why, key=key, bullets=bullets,
                diag=diagram1(), short=('A chip and runtime built to hold many sessions cheaply. It parks the KV of sessions in a tool wait in cheap host memory and returns it layer by layer when the tool answers. '
                                        'It optimises cost per successful task, not the speed of one session. The idle-power measure sits here: gating saves energy, not cost per task.'),
                how=how, ev=ev, nofix=nofix, risks=risks, nxt=nxt, dec=(3, 4, 6, 8, 12), rqs=(15, 17, 24, 25), tags=tag("R4") + " " + R1G + " " + LIT + " " + JT)


def card2():
    f = entrant.facts24()
    f10, mx = f["f10"], f["mx"]
    w20 = "cells of the 70B map, " + MD20
    vtext = quote(MD20, "The break-even value of time is $1.38 to $71 an hour at 70B and $0.97 to $8.90 at 8B: the faster design has the lower total cost for someone waiting at a developer's wage, and not for an unattended agent.")
    wages = quote(MD20, "At a loaded developer cost of $57, $93 and $147 an hour speed-first has the lower total in 38, 39 and 39 of 39 points.")
    full = quote(MD20, "The speed-first cost holds only if its cluster is kept at 534 to 3,308 sessions in progress")
    r = f["ratios"]
    opt = (f'Cost per successful task across a mixed load: the turns a person waits on are served from a small {T("speed-first", "speed-first")} pool, everything else from a {T("capacity-first", "capacity-first")} pool, '
           f'with a router that assigns each call by class.')
    why = (f'On short interactive turns of a 70B model speed-first costs {entrant.fx(f10["cost_ratio"])} what capacity-first does ({tag("R4")}, assuming {calc("10", J24)} s for a session\'s first call), '
           f'while capacity-first wins the rest of the map.')
    bullets = [
        f'<a href="/levers/speed-vs-capacity#exception">INV-24</a>: with 10 s allowed for a first call, capacity-first holds about {entrant.nm(f10["in_flight_capacity"])} sessions and speed-first is {entrant.fx(f10["cost_ratio"])} the cost ({entrant.fx(f["steady"][0])} to {entrant.fx(f["steady"][1])} at steady arrivals); at 8B capacity-first still wins by {entrant.fx(f["eight"]["cost_ratio"])}.',
        f'INV-20 (correcting INV-17): {vtext.split(": ")[0].replace("The break-even value of time", "the break-even value of waiting time")}; speed-first has the lower total at wages of $57 to $147 an hour in 38 to 39 of 39 points, not for an unattended agent.',
        f'INV-24 mixes: the capacity lead narrows from {entrant.fx(r["mix-int80"])} to {entrant.fx(r["mix-unatt80"])} as work turns unattended, so pool sizes follow the mix; speed-first only pays while its pool is kept full.',
    ]
    key = (entrant.fx(f10["cost_ratio"]), f'cost of speed-first against capacity-first on short interactive 70B turns (assumes 10 s for a first call); the two-pool fleet is not yet simulated', tag("R4") + " " + JT)
    how = [f'A small speed-first pool: few chips with the weights in on-chip SRAM, sized for the turns a person waits on',
           'A capacity pool as in proposal 1, for agent sub-calls and unattended work',
           'A router that assigns each call by class (a person is waiting, or not), from a flag the harness sets or from the call\'s history',
           'A shared prefix store, so a session can move pools without recomputing its context']
    ev = [f'{vtext} {wages}', f'{full} (INV-20), so the speed pool must be sized to stay busy.',
          f'Published work {LIT}: in a mixed pool, one 128K-token background request raised the decode time per token of short requests by 38.3% and two by 79.7%, a reason not to mix the classes {cite("agentsysbench")}; about 86% to 87% of Copilot\'s calls are agent-initiated inside a turn a person started {cite("copilot")}.']
    nofix = ['A call the router cannot classify: the harness has to say whether a person is waiting.',
             'The first-token target is an assumption; at a longer allowance capacity-first wins again.',
             'Tool latency tails and think time, as for every proposal.']
    risks = [f'Pools sized for a mix that moves: the capacity lead changes by {entrant.fx(r["mix-int80"])} to {entrant.fx(r["mix-unatt80"])} across usage mixes (INV-24).',
             f'The speed pool\'s die is near the reticle limit (814 mm2 of 830 mm2) ({FIRST}, {rq(25)}); its package limit is 458 W at 56 W/cm2, an air-cooled class with a vapour chamber ({FIRST}, {rq(24)}).',
             'The cost of the whole fleet has not been simulated; one seed per mix; one corpus of 52 users.']
    nxt = ['Next: simulate a routed two-pool fleet with INV-24\'s usage mixes, finding the pool split and the break-even mix (R4).',
           'Measure how often a harness can label a call as one a person waits on.']
    return dict(n=2, id="p-split", title="A split fleet: speed for people, capacity for agents", opt=opt, why=why, key=key, bullets=bullets,
                diag=diagram2(), short=('Two pools behind one router. A small speed-first pool serves the first token of a turn a person waits on; the capacity pool serves agent sub-calls and unattended work. '
                                        'The exception it exploits is simulated; the fleet as one system is not.'),
                how=how, ev=ev, nofix=nofix, risks=risks, nxt=nxt, dec=(3, 4, 12), rqs=(15, 17), tags=tag("R4") + " " + LIT + " " + JT)


def card3():
    d26 = J(J26)
    r_gpu8 = [c["no_hbm_over_gpu"] for c in d26["verdict"]["cells"] if c["size"] == "8b" and c["no_hbm_over_gpu"] is not None]
    assert len(r_gpu8) == 2 and min(r_gpu8) > 1, "INV-26: a no-HBM design beats the best GPU at 8B; the text needs rewording"
    lo, hi = entrant.fx(min(r_gpu8), 1, J26), entrant.fx(max(r_gpu8), 1, J26)
    inv26 = quote(MD26, "At 8B the best no-HBM design costs 1.8x to 2.7x the four-HBM-stack chip and 1.5x to 2.3x the best GPU.")
    bw = quote(MD26, "In the 30 bracketed no-HBM cells (BF16 and FP8) the doubling test names memory bandwidth in 30.")
    n70 = quote(MD26, "At 70B no BF16 variant meets the latency target (0 of 20 cells)")
    sub84 = md_row(MD24, "author, sub-agent")[1]
    must_ = read(MD27)
    for needle in ("4-channel", "128 GB", "0.61 TB/s", "610 mm2", "1.09 TB/s", "8,533 MT/s", "interactive at 2 chips 2.34x", "public at 8 chips 1.31x", "interactive at 4 chips 3.20x"):
        if needle not in must_:
            raise SystemExit(f"proposals.py: {needle!r} is not in {MD27}")
    lk = quote(MD22C, "the mean acceptance length on drafting steps is 2.79")
    gb10 = sorted(glob.glob(os.path.join(ROOT, INV, "inv26b_gb10_score.*")))
    if gb10:
        gb = f'The GB10 run is scored: <a href="{blob_url(INV + "/" + os.path.basename(gb10[0]))}">{os.path.basename(gb10[0])}</a>.'
    else:
        gb = f'A measurement on a 128 GB LPDDR5X workstation board (GB10) against a prediction committed on 5 Dec is {blob(INV + "/inv26_gb10_run_plan.md", "running")}; it is not in this page.'
    opt = (f'Buildability and cost per task for 8B-class tool-calling models without {T("hbm", "HBM")} or an interposer: eight {T("lpddr", "LPDDR5X")} packages on one die, FP8 weights and KV, and prompt lookup as a cheap extra.')
    why = (f'A sub-agent spends {sub84} of its task waiting on tools, so cost is set by cheap memory, not speed; without HBM the best design still costs {lo} to {hi} the best GPU at 8B ({tag("R4")}): a niche.')
    bullets = [
        f'<a href="/hardware#no-hbm">INV-26</a>: {inv26} {bw}',
        f'INV-27 ({FIRST}): the buildable form is the 4-channel chip, 8 packages, 128 GB, 0.61 TB/s, on one die; the 8-channel chip needs two dies, about 610 mm2 or a 70 mm board package at 8,533 MT/s (1.09 TB/s). On INV-26\'s own runs the 4-channel chip costs 1.31x to 3.20x the 8-channel chip per task at 8B.',
        f'<a href="/levers/speculative">INV-22c</a>: {lk} on {calc("71,786", MD22C)} recorded assistant turns, so lookup is a cheap block, not a reason to buy the chip. {gb}',
    ]
    key = (f"{lo} to {hi}", 'dearer per successful task than the best GPU at 8B; at 70B no BF16 variant meets the latency target', tag("R4") + " " + JT)
    how = ['One SoC with 8 LPDDR5X packages beside it on an organic package: 128 GB at 0.61 TB/s, the 4-channel form that fits one die',
           'An 8B-class model with FP8 weights and FP8 KV; a prompt-lookup block as a cheap extra for tool-call text',
           f'Board: the memory ring needs 17 to 23 layers at 2.35 to 3.28 mm for the 9-package ring at 55 mm, outside a PCIe CEM card ({FIRST})',
           'Sessions are small and many, so one read of the weights serves every session in the batch']
    ev = [f'{inv26} {n70}. {bw}',
          f'INV-27 ({FIRST}): an organic substrate with on-package LPDDR5X needs no interposer or HBM allocation; the 8-channel chip does not build on one die; the 4-channel cost against the 8-channel chip is {quote(MD27, "interactive at 2 chips 2.34x")}, {quote(MD27, "interactive at 4 chips 3.20x")} and {quote(MD27, "public at 8 chips 1.31x")} at 8B.',
          f'Published work {LIT}: an analytical model puts HBM 12% to 15% ahead of GDDR7 and 25% to 29% ahead of LPDDR5X on tokens per joule at matched bandwidth {cite("tokenjoule")}; community measurements on a 273 GB/s LPDDR5X workstation give about 43 tokens/s for a 120B mixture-of-experts model {cite("gb10llamacpp")}.']
    nofix = ['Bandwidth: it binds in 30 of 30 bracketed cells, so more LPDDR capacity adds nothing.',
             'Interactive 70B-class models, which no BF16 variant serves within the latency target.',
             'Any case where a GPU is available: the best GPU is 1.5x to 2.3x cheaper at 8B.']
    risks = [f'Heat: the 4-channel chip is at 98 W/cm2 at its 342 W limit on 350 mm2, above the shipped 50 to 90 W/cm2, with 62 W per device at the simulated load: a cold plate, or a vapour chamber if the limit is not held ({FIRST}, {rq(24)}).',
             f'Assembly: memory-on-package yield and handling of known-good memory is a partner question; no public per-unit substrate price was found ({FIRST}, {rq(25)}).',
             'Routing at 8,533 MT/s over 17 to 23 layers is the board\'s first test: the layer count is a first-order model, not a stack-up tool.']
    nxt = ['Next: re-run INV-26 as the 4-channel chip (R4), so the cost is simulated, not scaled.',
           f'The GB10 measurement ({"scored" if gb10 else "running"}); then a lookup run on a model at the chip\'s size ({R1G}).']
    return dict(n=3, id="p-lpddr", title="A small-model appliance on LPDDR, without HBM", opt=opt, why=why, key=key, bullets=bullets,
                diag=diagram3(), short=('A package of eight LPDDR5X parts around one chip, serving 8B-class sub-agents and tool-calling models. It is the proposal that needs no HBM, '
                                        'and the lab says plainly that it costs more than the best GPU at that size: it is for a buyer who cannot get HBM, or who wants no interposer.'),
                how=how, ev=ev, nofix=nofix, risks=risks, nxt=nxt, dec=(3, 4, 9, 12), rqs=(19, 23, 24, 25), tags=tag("R4") + " " + LIT + " " + JT)


def card4():
    qp = quote(MD4, "Prefix caching cut the energy of a task by 15% at concurrency 2 and 36% at concurrency 8, with the same output.")
    cache = quote(MD23, "The token-weighted cached share of input is 95.2% (Claude interactive), 96.3% (Claude unattended) and 96.5% (Codex interactive), against 98.5% for the author.")
    pc = md_row(MD24, "prefix caching cuts cost per success")
    assert pc[7] == "yes", "INV-24: prefix caching's sign no longer holds on every workload"
    vals = [float(x.strip("+%")) for x in pc[1:7]]
    dis = md_row(MD6, "23")
    assert dis[1] == "`disagg`" and "not robust" in dis[5], "INV-06: disaggregation's row changed"
    opt = (f'Cost and energy per task where nearly all input is a repeated prefix: {T("prefix-reuse", "cache-aware routing")} back to the replica that holds the prefix, a shared tiered KV pool, and prefill and decode kept together.')
    why = (f'Prefix caching cut a measured GPU task\'s energy by 15% to 36% ({R1G}, one L4), and 95.2% to 98.5% of input in recorded sessions is a reused prefix.')
    bullets = [
        f'<a href="/gpu-check">INV-04</a>: {qp} Cache hit rate was 84% to 85%.',
        f'<a href="/levers/prefix-reuse">INV-24 and INV-06</a>: prefix caching keeps its sign on all five workloads and cuts cost per success by {pc[4].lstrip("+")} to {pc[1].lstrip("+")} ({tag("R4")}); it is one of the single levers that hold their sign in every cell and under every moved input (INV-06).',
        f'<a href="/what-pays#workload">INV-23</a>: the cached share of input is 95.2% (Claude interactive) to 98.5% (the author). SGLang\'s cache-aware balancer raised a hit rate from 20% to 75% {cite("preble", "sglang04")}.',
    ]
    key = ("15% to 36%", 'less energy per task from prefix caching, measured on a real L4 GPU (1B model, one repeat); R4 simulations agree in sign on all five workloads', R1G + " " + tag("R4"))
    how = ['Cache-aware routing: a session\'s next turn goes to the replica that holds its prefix, with load as the tie-break',
           'A shared, tiered KV pool (device, host, SSD) so a replica can read a prefix another replica built',
           'Prefill and decode kept on the same replica while hit rates are high, so only the new tokens are prefilled (judgement)',
           'A harness contract that keeps the prefix stable: append-only context, no reordering, no silent truncation']
    ev = [f'{qp} The simulator predicted 18.5% and 26.9%; the six clean rows of that run miss by 3.7 percentage points (median).',
          f'{cache} Prefix caching survives on all five workloads for latency, energy and cost (INV-24).',
          f'Disaggregation alone is not a gain in the lab\'s simulation study: the median change is {dis[2].split(" ")[0]} in task latency, {dis[3].split(" ")[0]} in energy and {dis[4].split(" ")[0]} in cost (positive is better), and its sign changes under moved inputs (INV-06, {tag("R4")}).',
          f'Published work {LIT}: Preble\'s scheduler cut average latency 1.5x to 14.5x against SGLang and vLLM {cite("preble")}; a serving stack reports 85% to 97% hit rates on repeat calls to one worker, and without cache-aware routing turn 2 reaches the right worker with probability about 1 in N {cite("dynamodocs")}; Mooncake\'s KV-centric pool handled 75% more requests (self-reported) {cite("mooncake")}; ThunderAgent argues splitting prefill from decode worsens KV thrashing for agent contexts {cite("thunderagent")}.']
    nofix = ['A harness that truncates or reorders context: the hit ratio falls from about 85% to 45% in one production report, and to 6% after a model switch in another.',
             'Decode: bandwidth still sets the speed of every output token.',
             'Tool latency tails and think time.']
    risks = ['The 15% to 36% is one repeat of a 1B model on one small GPU, with synthetic sessions sharing a 2,887-token prompt by construction.',
             'Routing hot spots: a popular prefix makes its replica the busy one, and a replica that thrashes loses its hits (98% to 16% to 26% in one characterisation).',
             'Co-location against disaggregation is judgement: the lab found disaggregation not robust but did not simulate a cache-aware cluster.']
    nxt = ['Next: simulate cache-aware routing over several replicas at the measured hit rates (R4), with and without disaggregation.',
           f'Repeat INV-04\'s prefix-caching run with two replicas and a routing policy, with a spread ({R1G}, not yet run).']
    return dict(n=4, id="p-prefix", title="A prefix-reuse cluster", opt=opt, why=why, key=key, bullets=bullets,
                diag=diagram4(), short=('Many replicas behind a router that sends each turn to the replica holding its prefix, with one shared KV pool behind them. '
                                        'It optimises cost and energy where input is nearly all repeated prefix. Its evidence is the strongest of the four because part of it is measured on a GPU.'),
                how=how, ev=ev, nofix=nofix, risks=risks, nxt=nxt, dec=(1, 3, 4, 6), rqs=(13, 15), tags=R1G + " " + tag("R4") + " " + LIT + " " + JT)


# ----------------------------------------------------------------------------------------------------------------------
# Cards, table, page
# ----------------------------------------------------------------------------------------------------------------------
def card_html(c):
    big, lab_, rung = c["key"]
    bl = "".join(f"<li>{b}</li>" for b in c["bullets"])
    li = lambda xs: "<ul>" + "".join(f"<li>{x}</li>" for x in xs) + "</ul>"
    def once(h):
        i = h.find(FIRST)
        return h[:i + len(FIRST)] + h[i + len(FIRST):].replace(FIRST, FE) if i >= 0 else h
    drawer = (f'<details class="drawer" id="{c["id"]}-more"><summary>How it works, evidence, what it does not fix, risks and the next test</summary>'
              f'<p class="inshort"><b>In short.</b> {c["short"]}</p>'
              f'<dl class="rec"><dt>How it works</dt><dd>{li(c["how"])}</dd>'
              f'<dt>Evidence</dt><dd>{li(c["ev"])}</dd>'
              f'<dt>What it does not fix</dt><dd>{li(c["nofix"])}</dd>'
              f'<dt>Risks</dt><dd>{li(c["risks"])}</dd>'
              f'<dt>What would test it next</dt><dd>{li(c["nxt"])}</dd>'
              f'<dt>Draws on</dt><dd>{dec(*c["dec"])} of <a href="/architect">the 14</a>; {", ".join(rq(n) for n in c["rqs"])} on <a href="/questions">Questions</a>.</dd></dl></details>')
    drawer = once(drawer)
    return (f'<li class="lcard pcard" id="{c["id"]}"><p class="qid">PROPOSAL {c["n"]}</p><h3>{escape(c["title"])}</h3>'
            f'<div class="pbody"><div class="ptop">'
            f'<p class="pline"><b class="pl-k">What is optimised</b> {c["opt"]}</p>'
            f'<p class="pline"><b class="pl-k">Why</b> {c["why"]}</p>'
            f'<p class="qkey"><span class="kn">{big}</span><span class="kl">{lab_}</span></p>'
            f'<p class="qstat">{rung}</p></div>{c["diag"]}'
            f'<ul class="pev">{bl}</ul></div>{drawer}</li>')


def table(cards):
    rows = [
        ("1. Capacity-first agent server", "Cost per successful task, by holding many sessions' KV cheaply",
         f'Cheaper in {calc("36", MD20)} of {calc("36", MD20)} cells of the 70B map (INV-20)',
         "Long and unattended agent work on large models, with many waiting sessions", tag("R4") + " " + LIT, "HBM and interposer access; heat and staged power ramps (first estimate)", "Simulate keep, park or drop with a measured copy rate"),
        ("2. Split fleet", "Cost per successful task across a mix of people waiting and agents running",
         f'Speed-first costs {entrant.fx(entrant.facts24()["f10"]["cost_ratio"])} on short interactive 70B turns (INV-24)',
         "A service with people waiting and agents running together", tag("R4") + " " + JT, "Pools sized for a mix that moves; the fleet is not simulated", "Simulate a routed two-pool fleet"),
        ("3. LPDDR appliance", "Buildability and cost per task of small models without HBM",
         f'Best no-HBM design costs {entrant.fx(min([c["no_hbm_over_gpu"] for c in J(J26)["verdict"]["cells"] if c["size"] == "8b" and c["no_hbm_over_gpu"]]), 1, J26)} to {entrant.fx(max([c["no_hbm_over_gpu"] for c in J(J26)["verdict"]["cells"] if c["size"] == "8b" and c["no_hbm_over_gpu"]]), 1, J26)} the best GPU at 8B (INV-26)',
         "Sub-agents and small tool-calling models, where no one waits on first-token speed", tag("R4") + " " + JT, "Bandwidth binds; 8 channels do not build on one die", "Re-run INV-26 as the 4-channel chip; the GB10 measurement"),
        ("4. Prefix-reuse cluster", "Cost and energy per task, through reused prefixes",
         "Energy per task 15% to 36% lower with prefix caching on an L4 (INV-04)",
         "Repeated long prefixes and many turns per session", R1G + " " + tag("R4"), "A harness that rewrites context drops the hit rate", "Simulate cache-aware routing over several replicas"),
    ]
    th = "".join(f'<th scope="col">{h}</th>' for h in ("Proposal", "What is optimised", "Why", "Best-fit workload", "Evidence rung", "Biggest risk", "Next test"))
    tr = "".join(f'<tr><th scope="row">{r[0]}</th>' + "".join(f"<td>{x}</td>" for x in r[1:]) + "</tr>" for r in rows)
    return (f'<div class="tw" tabindex="0" role="region" aria-label="Comparison of the four proposals, scrolls sideways"><table class="screen propcmp"><thead><tr>{th}</tr></thead><tbody>{tr}</tbody></table></div>')


def nothing_fixes():
    gap = flow.hero_source("interactive", "author")["person_s"]
    return ('<p class="callout" id="none-fix"><b>What none of these fix.</b> '
            'The tail of tool latency: no memory or routing choice shortens a slow tool. '
            f'The person\'s think time: the median gap before a person replies is {calc(f"{gap:.0f}", "median human gap in seconds, INV-03 and INV-23 through flow.hero_source")} s in the author\'s interactive sessions. '
            'A harness that rewrites context: a changed prefix is a miss for every proposal that stores KV.</p>')


def body():
    _USED.clear()
    cards = [card1(), card2(), card3(), card4()]
    lead = (f'Agent traffic is long cached input, short output, mostly decode, with idle gaps while tools run, and a person waits on only some turns. '
            f'Each of four proposals below names what it optimises and why, shows its evidence with the rung it rests on, and says what is not yet known.')
    hero = ('<section class="hero lhero" id="top"><div class="wrap"><p class="kicker"><a href="/approaches">Approaches in the field</a> · proposals</p>'
            '<h1>Systems a new entrant could build for agentic inference</h1>'
            f'<p class="lead">{lead}</p>'
            '<nav class="lnav" aria-label="On this page"><a href="#terms">Terms used on this page</a><a href="#proposals">The four proposals</a><a href="#compare">Comparison →</a><a href="/questions">Questions a new entrant asks →</a></nav></div></section>')
    sec_terms = (f'<section id="terms" data-name="terms used on this page"><div class="wrap"><h2>Terms used on this page</h2>'
                 f'<p>Fourteen terms, each with a small picture. Each is also defined on <a href="/method">the method page</a>.</p>{terms_panel()}</div></section>')
    sec_cards = ('<section id="proposals" data-name="the four proposals"><div class="wrap"><h2>Four proposals, each with its evidence</h2>'
                 '<p>These are proposals: candidate designs written from what this lab has measured and simulated. A judgement tag marks a statement that is not a result.</p>'
                 f'<ul class="lgrid pgrid">{"".join(card_html(c) for c in cards)}</ul>'
                 '<p class="src">Every number is read from a result file of the lab or quoted from it word for word; the literature tag marks published work, numbered as on <a href="/references">the references page</a>. '
                 f'Board, cooling and packaging statements are first estimates from INV-27 and INV-27b ({blob(MD27)}, {blob(MD27B)}), pending the owner\'s board review.</p></div></section>')
    sec_cmp = (f'<section id="compare" data-name="comparison"><div class="wrap"><h2>The four side by side</h2><p>Each row repeats what the proposal optimises and why, then its best-fit workload, rung, biggest risk and next test.</p>'
               f'{table(cards)}{nothing_fixes()}</div></section>')
    html = hero + sec_terms + sec_cards + sec_cmp
    return html


def entry():
    return ("Systems a new entrant could build for agentic inference: Inference Architecture Lab",
            "Four candidate systems for agentic inference, each with what it optimises, why, a diagram, its evidence and the rung it rests on, and what is not yet known, with the terms defined and the four compared.",
            body(), False)
