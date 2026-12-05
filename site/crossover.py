"""Speed-first or capacity-first (INV-15, corrected by INV-20): the home page's section and the page /levers/speed-vs-capacity.

Reads results/investigation/inv20_corrected_crossover.json only for the map, the text and every figure (written by
scripts/inv20_corrected_crossover.py from the simulator's examples/corrected_map.json: both designs scored with INV-19's bracketing
capacity probe). The older inv15_speed_vs_capacity.json is read for the figures the correction note quotes as what the earlier
version said. Every figure is drawn here from those files, every number in the prose is computed from them (registered through
arch.calc) or is in them, and `check_map()` re-reads the SVG it drew and asserts that the winner and the ratio of every cell, and
the position of every measured workload, equal the JSON. The build fails if the headline no longer holds (the sentences are written
for the result recorded in the JSON: the assertions say what they assume).

  section()   the home page's block
  page()      the body of /levers/speed-vs-capacity
"""
import math
import re
from html import escape

import arch
import corner
import entrant
from arch import J, M15, blob, calc, tag
from mdlite import table_html

INV = "results/investigation"
M20 = f"{INV}/inv20_corrected_crossover.json"
MD20 = f"{INV}/inv20_corrected_crossover.md"
MD15 = f"{INV}/inv15_speed_vs_capacity.md"
PRETTY = {"agent": "assumed trace", "agent-measured": "measured trace", "agent-public": "public trace"}
CORRECTED = "5 Dec 2026"


def D(size="70b"):
    return J(M20)["sizes"][size]


def n(v, nd=0, why=None):
    return calc(f"{v:,.{nd}f}", why or "from " + M20)


def times(v, nd=None):
    nd = (1 if v < 10 else 0) if nd is None else nd
    return calc(f"{v:,.{nd}f}x", "ratio of two costs or latencies in " + M20)


def pct(v, nd=0):
    return calc(f"{v * 100:.{nd}f}%", "from " + M20)


def usd(v, nd=3):
    return calc(f"${v:,.{nd}f}", "cost per successful task, " + M20)


def dol(v):
    return calc(f"${v:,.2f}" if v < 10 else f"${v:,.0f}", "break-even value of time in dollars an hour, " + M20)


def cell_map(size):
    return {(c["t"], c["share"]): c for c in D(size)["grid"]["cells"]}


def axes(size):
    g = D(size)["grid"]
    ts, ss = g["t_grid"], g["s_grid"]
    cm = cell_map(size)
    ratios = [next(c["ratio"] for c in g["cells"] if c["t"] == t) for t in ts]
    return ts, ratios, ss


def headline_facts():
    """The recorded result, with assertions that the prose below still describes it."""
    d = D("70b")
    s = d["summary"]
    assert s["cells"] == 36 and s["cost_speed_wins"] == 0 and s["cost_capacity_wins"] == 36 and s["cell_seeds_speed_cheaper"] == 0, "INV-20: a 70B cell now favours the speed-first design on cost; the text needs rewording and the crossover line drawing"
    assert all(c["crossing_share"] is None and c["crossing_share_low"] is None and c["crossing_share_high"] is None for c in d["grid"]["columns"]), "INV-20: a column has a cost crossing; the text needs rewording"
    assert s["latency_speed_wins"] == 36, "INV-20: the speed-first design no longer wins latency in every 70B cell"
    assert D("8b")["summary"]["cost_speed_wins"] == 0, "INV-20: an 8B cell now favours the speed-first design"
    return d, s


# ----------------------------------------------------------------------------------------------------------------------
# The crossover map
# ----------------------------------------------------------------------------------------------------------------------
W, H, L, R, T, B = 540, 440, 58, 12, 26, 78


def interp_index(vals, v, log=False):
    """Fractional index of v between the sorted-or-reversed grid values (piecewise linear, optionally in log space)."""
    xs = [math.log(x) if log else x for x in vals]
    x = math.log(v) if log else v
    for i in range(len(xs) - 1):
        a, b = xs[i], xs[i + 1]
        if min(a, b) <= x <= max(a, b):
            return i + (x - a) / (b - a)
    return 0.0 if abs(x - xs[0]) < abs(x - xs[-1]) else float(len(xs) - 1)


def shade(metric, ratio):
    """Three shades by how far ahead the winner is: cost ratios <1.5x, <10x, more; latency ratios <1.1x, <1.3x, more."""
    lo, hi = (1.5, 10.0) if metric == "cost" else (1.1, 1.3)
    return "m1" if ratio < lo else "m2" if ratio < hi else "m3"


def verdict(c, metric):
    """(winner, ratio >= 1, label text) of a cell for the metric."""
    if metric == "cost":
        r = c["cost_ratio"]
        w = c["winner"]
    else:
        r = c["latency_ratio"]
        w = c["latency_winner"]
    big = r if r >= 1 else 1 / r
    return w, big, r


def PRETTY_W(w):
    return {"capacity": "capacity-first", "speed": "speed-first"}.get(w, "neither")


def map_svg(size, metric, compact=False, show_points=True):
    ts, ratios, ss = axes(size)
    cm = cell_map(size)
    nc, nr = len(ts), len(ss)
    cw, ch = (W - L - R) / nc, (H - T - B) / nr
    cx = lambda i: L + cw * (i + 0.5)                                  # noqa: E731
    cy = lambda j: T + ch * (nr - 1 - j + 0.5)                         # noqa: E731
    title = {"cost": "Cost per successful task", "latency": "Task latency p50 at light load"}[metric]
    dots = []
    if show_points and size == "70b":
        for p_ in D(size)["presets"].values():
            dots.append((L + cw * (interp_index(ratios, p_["ratio"], log=True) + 0.5), T + ch * (nr - 1 - interp_index(ss, p_["tool_share_capacity"]) + 0.5)))
    s = [f'<svg class="chart xmap" viewBox="0 0 {W} {H}" role="img" aria-label="{escape(title)}: which design wins at each input-to-output ratio and tool share">']
    for i in range(nc):
        for j, sh in enumerate(ss):
            c = cm.get((ts[i], sh))
            if c:
                w, ratio, raw = verdict(c, metric)
            else:
                w, ratio, raw = None, None, None
            cls = {"capacity": "cap", "speed": "spd"}.get(w, "none")
            sh_cls = shade(metric, ratio) if ratio else "m0"
            x0, y0 = L + cw * i, T + ch * (nr - 1 - j)
            label = ""
            if ratio:
                if metric == "cost":
                    label = ("" if c["bracketed"] else "≤") + times(ratio)
                else:
                    label = calc(f"{(1 - c['latency_ratio']) * 100:.0f}%", "from " + M20)
            tip = (f'{PRETTY_W(w)} wins at {ratios[i]:.0f}:1, tool share {sh * 100:.0f}%' if w else "no result")
            s.append(f'<rect class="cell {cls} {sh_cls}" x="{x0:.1f}" y="{y0:.1f}" width="{cw:.1f}" height="{ch:.1f}" data-size="{size}" data-metric="{metric}" data-t="{ts[i]}" data-share="{sh}" data-winner="{w or ""}" data-ratio="{ratio if ratio else ""}"><title>{escape(tip)}</title></rect>')
            if label and not compact:
                lx, ly = x0 + cw / 2, y0 + ch / 2 + 4
                hit = lambda yy: any(abs(dx - lx) < 24 + 8.5 and abs(dy - (yy - 4)) < 12 + 8.5 for dx, dy in dots)   # noqa: E731
                if hit(ly):                                              # a measured-workload dot sits on the label: move it clear
                    for yy in (y0 + 14, y0 + ch - 5, y0 + ch / 2 + 4):
                        if not hit(yy):
                            ly = yy
                            break
                s.append(f'<text class="cellv" x="{lx:.1f}" y="{ly:.1f}" text-anchor="middle">{label}</text>')
    for i in range(nc):
        s.append(f'<text class="lab" x="{cx(i):.1f}" y="{T + ch * nr + 15:.1f}" text-anchor="middle">{calc(f"{ratios[i]:.0f}", "input-to-output ratio of the generated trace, " + M20)}:{calc("1", "ratio denominator")}</text>')
    for j, sh in enumerate(ss):
        s.append(f'<text class="lab" x="{L - 6}" y="{cy(j) + 4:.1f}" text-anchor="end">{calc(f"{sh * 100:.0f}", "tool share of task time, " + M20)}%</text>')
    s.append(f'<text class="lab ax" x="{L + (W - L - R) / 2:.1f}" y="{T + ch * nr + 34:.1f}" text-anchor="middle">input tokens per output token, whole task (columns not to scale)</text>')
    s.append(f'<text class="lab ax" x="{L + (W - L - R) / 2:.1f}" y="{T + ch * nr + 50:.1f}" text-anchor="middle">coding-agent shape ← → reasoning-heavy shape</text>')
    s.append(f'<text class="lab ax" transform="translate(12 {T + ch * nr / 2:.1f}) rotate(-90)" text-anchor="middle">tool share of task time</text>')
    s.append(f'<text class="ptitle" x="{L}" y="14">{escape(title)}</text>')
    # the crossover line and its band (drawn only where a column has a crossing of the cost ratio through 1; none in the recorded result)
    if metric == "cost":
        pts = []
        for i, col in enumerate(D(size)["grid"]["columns"]):
            sx = col.get("crossing_share")
            if sx is not None:
                pts.append((cx(i), T + ch * (nr - 1 - interp_index(ss, sx) + 0.5)))
        if len(pts) >= 2:
            s.append('<polyline class="xline" points="' + " ".join(f"{a:.1f},{b:.1f}" for a, b in pts) + '"/>')
    # the three measured workloads, placed at their own ratio and tool share
    if show_points and size == "70b":
        for k, p in D(size)["presets"].items():
            sh = p["tool_share_capacity"]
            xi = interp_index(ratios, p["ratio"], log=True)
            yj = interp_index(ss, sh)
            px, py = L + cw * (xi + 0.5), T + ch * (nr - 1 - yj + 0.5)
            num = {"agent": 1, "agent-measured": 2, "agent-public": 3}[k]
            s.append(f'<circle class="wl" cx="{px:.1f}" cy="{py:.1f}" r="8.5" data-name="{k}" data-ratio="{p["ratio"]:.4f}" data-share="{sh:.4f}"><title>{escape(PRETTY[k])}: {p["ratio"]:.0f} to 1, tool share {sh * 100:.0f}%</title></circle>')
            s.append(f'<text class="wlt" x="{px:.1f}" y="{py + 4:.1f}" text-anchor="middle">{num}</text>')
    s.append("</svg>")
    return "".join(s)


def map_figure(size, metric, caption, src, compact=False):
    lab = f"{caption}, scrolls sideways on a narrow screen"
    legend = ('<p class="legend xleg"><span><span class="sw xs cap m3"></span> capacity-first ahead</span><span><span class="sw xs spd m3"></span> speed-first ahead</span>'
              f'<span>darker = further ahead ({"under 1.5x, under 10x, over" if metric != "latency" else "under 1.1x, under 1.3x, over"})</span>{"<span>≤ = the speed-first bracket did not close: an upper bound</span>" if metric == "cost" and any(not c["bracketed"] for c in D(size)["grid"]["cells"]) else ""}'
              f'{"<span><span class=\"sw wlsw\"></span> measured workloads: 1 assumed trace, 2 measured trace, 3 public trace</span>" if size == "70b" else ""}</p>')
    return (f'<figure class="fig"><figcaption><b>{escape(caption)}</b></figcaption><div class="tw chartwrap" tabindex="0" role="region" aria-label="{escape(lab)}">{map_svg(size, metric, compact=compact)}</div>{legend}'
            f'<p class="src">{src}</p></figure>')


def check_map(html, size="70b"):
    """Assert that what the SVGs drew equals the JSON: every cell's winner and ratio, every measured workload's position."""
    cm = cell_map(size)
    seen = 0
    for m in re.finditer(r'<rect class="cell (cap|spd|none) m\d" [^>]*data-size="%s" data-metric="(cost|latency)" data-t="([^"]+)" data-share="([^"]+)" data-winner="([^"]*)" data-ratio="([^"]*)"' % size, html):
        cls, metric, t, sh, w, ratio = m.groups()
        c = cm[(float(t), float(sh))]
        want_w, want_big, _ = verdict(c, metric)
        assert w == want_w, f"map cell {t}/{sh} ({metric}): winner {w} is not the JSON's {want_w}"
        assert {"cap": "capacity", "spd": "speed", "none": ""}[cls] == w
        assert abs(float(ratio) - want_big) < 1e-6 * max(1, want_big), f"map cell {t}/{sh} ({metric}): ratio {ratio} is not the JSON's"
        seen += 1
    assert seen > 0, "no map cell found"
    pts = {m.group(1): (float(m.group(2)), float(m.group(3))) for m in re.finditer(r'<circle class="wl" [^>]*data-name="([^"]+)" data-ratio="([^"]+)" data-share="([^"]+)"', html)}
    for k, p in D(size)["presets"].items():
        if k in pts:
            assert abs(pts[k][0] - p["ratio"]) < 1e-3 and abs(pts[k][1] - p["tool_share_capacity"]) < 1e-3, f"measured point {k} differs from the JSON"
    return seen


# ----------------------------------------------------------------------------------------------------------------------
# Where the time goes; what limits each design
# ----------------------------------------------------------------------------------------------------------------------
SEGS = [("prefill", "prefill", "pf"), ("decode", "decode", "dec"), ("tool", "tool", "tool"), ("queue", "queueing", "que")]


def time_bars():
    cm = cell_map("70b")
    rows = [("capacity", cm[(0.0, 0.5)], "coding shape"), ("speed", cm[(0.0, 0.5)], "coding shape"),
            ("capacity", cm[(1.0, 0.5)], "reasoning shape"), ("speed", cm[(1.0, 0.5)], "reasoning shape")]
    lab = {"capacity": "capacity-first", "speed": "speed-first"}
    Wd, Ld, Rd, bh, gap, Td = 600, 190, 70, 28, 14, 8
    split = lambda d, c: c["time_split_capacity_s" if d == "capacity" else "time_split_speed_s"]       # noqa: E731
    scale = max(sum(split(d, c).values()) for d, c, _ in rows)
    iw = Wd - Ld - Rd
    Hh = Td + len(rows) * (bh + gap) + 6
    s = [f'<svg class="chart sbar" viewBox="0 0 {Wd} {Hh}" role="img" aria-label="Where task time goes, coding shape and reasoning shape, both designs">']
    for i, (d, c, nm) in enumerate(rows):
        y = Td + i * (bh + gap)
        x = Ld
        sp = split(d, c)
        s.append(f'<text x="{Ld - 8}" y="{y + bh / 2 + 4}" text-anchor="end">{nm}, {lab[d]}</text>')
        for key, name, cls in SEGS:
            v = sp[key]
            w = iw * v / scale
            s.append(f'<rect class="seg {cls}" x="{x:.1f}" y="{y}" width="{w:.1f}" height="{bh}"><title>{name}: {n(v, 1)} s</title></rect>')
            if w >= 34:
                s.append(f'<text class="segv {cls}" x="{x + w / 2:.1f}" y="{y + bh / 2 + 4}" text-anchor="middle">{n(v)}</text>')
            x += w
        tot = sum(sp.values())
        s.append(f'<text class="val" x="{x + 6:.1f}" y="{y + bh / 2 + 4}">{n(tot)} s</text>')
    s.append("</svg>")
    legend = "".join(f'<span><span class="sw seg {c}"></span> {nm}</span>' for _, nm, c in SEGS)
    return (f'<div class="tw chartwrap" tabindex="0" role="region" aria-label="Where task time goes, scrolls sideways on a narrow screen">{"".join(s)}</div><p class="legend sblegend">{legend}</p>')


def limits_svg():
    cm = cell_map("70b")
    c = cm[(0.0, 0.5)]
    rows = [("tokens per second for one user", c["tok_s_user_capacity"], c["tok_s_user_speed"], 1),
            ("sessions in progress at the latency target (per cluster)", c["in_progress_capacity"], c["in_progress_speed"], 0),
            ("chips per model instance", c["chips_per_instance_capacity"], c["chips_per_instance_speed"], 0)]
    Wd, Hh, Ld, bw = 600, 250, 12, 250
    s = [f'<svg class="chart limits" viewBox="0 0 {Wd} {Hh}" role="img" aria-label="What limits each design: tokens per second per user, sessions in progress and chips per model instance, Llama-3-70B at a 50% tool share">']
    s.append(f'<text class="ptitle" x="{Ld}" y="16">Capacity-first (four HBM stacks per chip)</text><text class="ptitle" x="{Ld + 296}" y="16">Speed-first (1 GiB SRAM per chip)</text>')
    for i, (name, a, b, nd) in enumerate(rows):
        y = 30 + i * 70
        mx = max(a, b)
        s.append(f'<text class="lab" x="{Ld}" y="{y + 10}">{name}</text>')
        for k, (v, x0, cls) in enumerate(((a, Ld, "capb"), (b, Ld + 296, "spdb"))):
            w = max(2.0, 250 * v / mx * 0.78)
            s.append(f'<rect class="lbar {cls}" x="{x0}" y="{y + 18}" width="{w:.1f}" height="22"/><text class="val" x="{x0 + w + 6:.1f}" y="{y + 34}">{n(v, nd)}</text>')
    s.append(f'<text class="lab" x="{Ld}" y="{Hh - 24}">Limit: bandwidth per stream.</text><text class="lab" x="{Ld}" y="{Hh - 9}">{n(c["tp_capacity"])} chips share every token.</text>')
    s.append(f'<text class="lab" x="{Ld + 296}" y="{Hh - 24}">Limit: SRAM per chip. Weights and KV</text><text class="lab" x="{Ld + 296}" y="{Hh - 9}">must fit ({n(c["tp_speed"])} x {n(c["pp_speed"])} chips per instance).</text>')
    s.append("</svg>")
    return "".join(s), c


# ----------------------------------------------------------------------------------------------------------------------
# Text
# ----------------------------------------------------------------------------------------------------------------------
def code(t):
    return escape(t).replace("`agent-measured`", "<code>agent-measured</code>").replace("`agent-public`", "<code>agent-public</code>").replace("`agent`", "<code>agent</code>")


def head_html(i, extra="", pre=""):
    h = J(M20)["headlines"][i]
    hd = (pre + h["headline"][0].lower() + h["headline"][1:]) if pre else h["headline"]
    return (f'<div class="finding"><h3>{code(hd)}</h3><p>{code(h["detail"])}</p>{extra}'
            f'<p class="src"><b>Method.</b> {tag("R4")} {code(h["method"])}</p><p class="caveat"><b>Caveat.</b> {code(h["caveat"])}</p></div>')


def old_figures():
    i15 = J(M15)["sizes"]
    s70, s8 = i15["70b"]["summary"], i15["8b"]["summary"]
    return s70, s8


def correction_note():
    """The visible dated correction: what the earlier version said, and why it changed."""
    s70, s8 = old_figures()
    d = D("70b")["summary"]
    cells_old = s70["cells"] + s8["cells"]
    return (f'<p class="callout" id="corrected"><b>Corrected {CORRECTED}.</b> An earlier version of this section said the capacity-first design was cheaper in {calc(f"{cells_old}", "36 cells at 70B plus 36 at 8B, " + M15)} of {calc(f"{cells_old}", "36 cells at 70B plus 36 at 8B, " + M15)} cells and that the speed-first design was '
            f'{times(s70["cost_ratio_min"])} to {times(s70["cost_ratio_max"])} dearer at 70B. The capacity probe behind those figures understated the capacity-first chip (its steps went from 40 sessions to 16, 8 and 4) and could not measure the speed-first design (a fixed arrival rate caps the sessions in progress at about {calc("300", "Little's law: sessions in progress = arrival rate x task time, INV-19")}, while that design holds {n(d["in_progress_speed_min"])} to {n(d["in_progress_speed_max"])}). '
            f'With the capacity measured, the capacity-first design is still cheaper everywhere, by {times(d["cost_ratio_min"])} to {times(d["cost_ratio_max"])} at 70B, and the break-even value of time falls from {dol(J(M20)["earlier"]["inv17"]["v_star_range_70b"][0])} to {dol(J(M20)["earlier"]["inv17"]["v_star_range_70b"][1])} an hour to {dol(d["v_star_min"])} to {dol(d["v_star_max"])}. '
            f'Full account: {blob(MD20)}.</p>')


def key_text():
    d, s = headline_facts()
    h = {"cost": head_html(0, pre="On the map of workloads (INV-20), "), "exc": '<a id="exception"></a>' + entrant.exception_html(), "cross": head_html(1), "value": head_html(2)}
    cm = cell_map("70b")
    h["lat"] = (f'<div class="finding"><h3>The speed-first design finishes a task sooner everywhere, by {pct(1 - s["latency_ratio_max"])} to {pct(1 - s["latency_ratio_min"])}, and the lead shrinks as tool time takes over.</h3>'
                f'<p>At light load the speed-first design gives {n(cm[(0.0, 0.5)]["tok_s_user_speed"])} tokens per second per user against {n(cm[(0.0, 0.5)]["tok_s_user_capacity"])}. On the coding shape at a 2% tool share that makes a task {pct(1 - cm[(0.0, 0.02)]["latency_ratio"])} shorter; at a 90% tool share only {pct(1 - cm[(0.0, 0.9)]["latency_ratio"])}, because the tool wait is the same on both. '
                f'The reasoning-heavy corner does not widen the lead: per-stream speed helps decode, and both shapes are decode-bound at a low tool share.</p>'
                f'<p class="src"><b>Method.</b> {tag("R4")} task latency p50 from a light-load run (0.1 sessions per second, 12 sessions) of each design on the same trace, mean over two seeds. Unchanged from INV-15: the capacity probe does not enter it.</p></div>')
    h["act"] = (f'<div class="finding"><h3>What to measure about the target workload before choosing.</h3><ol>'
                f'<li><b>Tool share of task time</b> on the serving system, not tool calls per task: it sets how much of a faster stream a user ever sees (here {pct(1 - cm[(1.0, 0.02)]["latency_ratio"])} shorter tasks at a 2% share, {pct(1 - cm[(1.0, 0.9)]["latency_ratio"])} at 90%).</li>'
                f'<li><b>The value of the waiting time.</b> The break-even is {dol(s["v_star_min"])} to {dol(s["v_star_max"])} an hour at 70B: above it, for work someone waits on, the faster design has the lower total.</li>'
                f'<li><b>Sessions in flight per cluster.</b> The speed-first cost holds only if its cluster is kept at {n(s["in_progress_speed_min"])} to {n(s["in_progress_speed_max"])} sessions in progress; a lightly loaded cluster costs several times more per task.</li>'
                f'<li><b>Model size.</b> The 8B check on the same map is on the speed-first or capacity-first page: a model that needs {n(D("8b")["grid"]["cells"][0]["chips_per_instance_speed"])} chips per instance, not {n(cm[(0.0, 0.5)]["chips_per_instance_speed"])}, behaves differently.</li></ol></div>')
    return h


def section():
    d, s = headline_facts()
    cm = cell_map("70b")
    pre = D("70b")["presets"]
    h = key_text()
    figs = (map_figure("70b", "cost", "Cost per successful task: which design is cheaper (Llama-3-70B)", f'{tag("R4")} INV-20, rebuilt from {blob(M20)}. Cell text: how many times dearer the other design is (mean of two seeds). Dots: where the three measured workloads sit on the map.')
            + map_figure("70b", "latency", "Task latency: which design finishes sooner (Llama-3-70B)", f'{tag("R4")} INV-15 latencies, same grid. Cell text: how much shorter the speed-first design\'s p50 task latency is.'))
    html = (f'<p class="lead">Two design options for agent inference, both simulated: a speed-first design that puts weights and KV in on-chip SRAM for very fast streams, and a capacity-first design that uses HBM, holds many sessions per chip and is slower per user. The map tests whether the winner changes with the agent, across two axes of the workload: output tokens per input token, and the share of task time spent in tools ({tag("R4")}; nothing measured on a chip).</p>'
            f'{correction_note()}{h["cost"]}{figs}{h["exc"]}{h["cross"]}{h["value"]}{h["lat"]}{h["act"]}'
            f'<p class="src"><b>Where real agents sit.</b> The three measured workloads have {n(pre["agent"]["ratio"])}, {n(pre["agent-measured"]["ratio"])} and {n(pre["agent-public"]["ratio"])} input tokens per output token and a tool share of {pct(pre["agent"]["tool_share_capacity"])}, {pct(pre["agent-measured"]["tool_share_capacity"])} and {pct(pre["agent-public"]["tool_share_capacity"])} on the capacity-first design: the left side of the map. The right side (a reasoning-heavy agent) is an assumed shape, not a measured one.</p>'
            f'<p>The time split, what limits each design, the seed spread, the 8B check, the measured workloads and every assumption are on <a href="/levers/speed-vs-capacity">the speed-first or capacity-first page</a>.</p>')
    check_map(html)
    arch.PARTS.append(("speed-vs-capacity section", html))
    return html


def spread_table():
    d = D("70b")
    rows = []
    for t in d["grid"]["t_grid"]:
        cs = [c for c in d["grid"]["cells"] if c["t"] == t]
        rows.append([f'{n(cs[0]["ratio"])} to 1', f'{times(min(c["cost_ratio"] for c in cs))} to {times(max(c["cost_ratio"] for c in cs))}',
                     f'{times(min(c["cost_ratio_min"] for c in cs))} to {times(max(c["cost_ratio_max"] for c in cs))}',
                     f'{pct(min(c["cost_ratio_cv"] for c in cs))} to {pct(max(c["cost_ratio_cv"] for c in cs))}',
                     f'{dol(min(c["v_star"] for c in cs))} to {dol(max(c["v_star"] for c in cs))}'])
    return table_html(["Input tokens per output token", "Speed-first cost over capacity-first, mean of two seeds, range over the tool-share axis", "Same, lowest and highest single seed", "Spread over the two seeds (coefficient of variation)", "Break-even value of time ($ an hour)"], rows,
                      "Cost ratio and break-even by shape column, 70B")


def preset_table():
    rows = []
    for k, p in D("70b")["presets"].items():
        rows.append([k, f'{n(p["ratio"])} to 1', pct(p["tool_share_capacity"]), usd(p["usd_capacity"]), usd(p["usd_speed"]),
                     f'{times(p["cost_ratio"])} ({times(p["cost_ratio_min"])} to {times(p["cost_ratio_max"])})', dol(p["v_star"]), n(p["in_progress_speed"])])
    return table_html(["Workload", "Input to output", "Tool share (capacity-first)", "Cost, capacity-first", "Cost, speed-first", "Ratio (range over two seeds)", "Break-even value of time ($ an hour)", "Sessions in progress, speed-first"], rows,
                      "The three measured workloads, 70B")


def check_table():
    d8, d70 = D("8b"), D("70b")
    c8, c70 = d8["grid"]["cells"][0], d70["grid"]["cells"][0]
    rows = [[f'Llama-3-{"70B" if k == "70b" else "8B"}', n(D(k)["grid"]["cells"][0]["chips_per_instance_speed"]), n(D(k)["grid"]["cells"][0]["chips_per_instance_capacity"]),
             f'{times(D(k)["summary"]["cost_ratio_min"])} to {times(D(k)["summary"]["cost_ratio_max"])}',
             f'{n(D(k)["summary"]["cost_speed_wins"])} of {n(D(k)["summary"]["cells"])}', f'{n(D(k)["summary"]["latency_speed_wins"])} of {n(D(k)["summary"]["cells"])}'] for k in ("70b", "8b")]
    return table_html(["Model", "Chips per instance, speed-first", "Chips per instance, capacity-first", "Speed-first cost over capacity-first", "Cells where speed-first is cheaper", "Cells where speed-first is faster"], rows, "70B and 8B compared")


def stage_table():
    rows = []
    cmx = cell_map("70b")
    for st in J(M20)["stages"]:
        t = 0.0 if "coding" in st["cell"] else 1.0
        c = cmx[(t, 0.1)]
        r1 = next(r for r in c["seeds"] if r["seed"] == 1)
        rows.append([st["cell"], f'{n(st["lo"])} to {n(st["hi"])}' if st["hi"] else f'{n(st["lo"])} or more', usd(st["usd_per_task"]), usd(r1["cost_speed"]), usd(r1["cost_capacity"]),
                     n(st["sessions_in_progress"]), pct(st["stage_busy_frac_bottleneck"])])
    return table_html(["Cell", "Bracket (sessions)", "Cost, speed-first, per-stage model", "Cost, speed-first, map's model", "Cost, capacity-first", "Sessions in progress", "Busiest stage busy"], rows,
                      "Per-stage cross-check, one seed")


def ladder_table():
    lad = J(M20)["ladder"]
    old = {r["kv_scale"]: r["ratio"] for r in lad["old_rows"]}
    rows = [[f'{r["kv_scale"]:g}', usd(r["cost_capacity"]), ("" if r["bracketed"] else "up to ") + usd(r["cost_speed"]), ("" if r["bracketed"] else "at most ") + times(r["ratio"]), times(old[r["kv_scale"]])] for r in lad["rows"]]
    return table_html(["KV per token, fraction of dense", "Cost, capacity-first", "Cost, speed-first", "Ratio now", "Ratio in the earlier version"], rows, "KV ladder, one cell")


def assumptions():
    j = J(M20)["meta"]
    rows = "".join(f'<tr><th scope="row">{escape(a["name"])}</th><td>{escape(a["value"])}</td><td>{escape(a["label"])}</td></tr>' for a in j["assumptions_inherited"])
    pub = "".join(f'<tr><td>{n(a["figure"])}</td><td>{escape(a["what"])}</td><td>{escape(a["source"])}</td></tr>' for a in j["published_output_lengths"])
    pubt = ('<h3>Published figures the reasoning-heavy range is checked against</h3><div class="tw" tabindex="0" role="region" aria-label="Published output lengths, scrolls sideways"><table><thead><tr><th scope="col">Tokens</th><th scope="col">What</th><th scope="col">Source</th></tr></thead><tbody>'
            + pub + "</tbody></table></div>")
    return pubt + ('<h3>Inputs</h3><div class="tw" tabindex="0" role="region" aria-label="Assumptions, scrolls sideways"><table><thead><tr><th scope="col">Input</th><th scope="col">Value</th><th scope="col">Label</th></tr></thead><tbody>'
                   + rows + "</tbody></table></div>")


def page():
    d, s = headline_facts()
    cm = cell_map("70b")
    coding, reason = cm[(0.0, 0.5)], cm[(1.0, 0.5)]
    pre = D("70b")["presets"]
    h = key_text()
    svg, c = limits_svg()
    fig_cost = map_figure("70b", "cost", "Cost per successful task: which design is cheaper (Llama-3-70B)", f'{tag("R4")} INV-20, rebuilt from {blob(M20)}. Cell text: how many times dearer the other design is (mean of two seeds); dots: the three measured workloads. No crossover line is drawn because no cell of this map changes winner; the exception below lies off its axes. The tool share on the axis is the capacity-first design\'s; the speed-first design realises a larger share for the same wait.')
    fig_lat = map_figure("70b", "latency", "Task latency: which design finishes sooner (Llama-3-70B)", f'{tag("R4")} task latency p50 at light load. Cell text: how much shorter the speed-first design\'s task is.')
    fig_8b = map_figure("8b", "cost", "Check: the same cost map for Llama-3-8B (3 x 3 cells, one seed)", f'{tag("R4")} INV-20, 8B on a 3 x 3 sub-grid of the same axes; the speed-first design is INV-10\'s SRAM-plus-HBM placement. The measured workloads are not placed on this map.', compact=False)
    sp, cp = coding["tool_share_speed"], coding["tool_share_capacity"]
    html = (f'{correction_note()}'
            f'<section id="what"><div class="wrap"><h2>1. What the question is</h2><p>An agent produces many output tokens for each task, or few. The speed-first option (simulated here as a speed-first SRAM design: weights and KV on chip, a very fast stream per user) pays for speed with many chips per model; a capacity-first design (a capacity-first HBM design: a few chips with high-bandwidth memory) holds many sessions per chip and is slower per user. '
            f'The map asks where each wins, on cost per successful task and on task latency, over two workload axes: the whole-task input-to-output token ratio (a coding agent reads far more than it writes; a reasoning-heavy agent may write about as much as it reads) and the share of task time spent waiting for tools. It covers design decisions 1, 3, 4 and 12. Nothing was measured on a chip; every figure is {tag("R4")}.</p>'
            f'<p>How cost per task is found: each design is run at a rising number of simultaneous sessions until it stops meeting the 30 ms per-token target for 90% of calls; the cost is charged at the most sessions that met it, found by bisection with a measured run on each side. An earlier version of this page used a probe that tried 40 sessions and then 16, 8 and 4, and scaled by a utilisation law; that probe is the source of the correction above.</p></div></section>'
            f'<section id="findings"><div class="wrap"><h2>2. The crossover map</h2><p class="lead">{entrant.exception_lead()}</p>{h["cost"]}{fig_cost}{h["exc"]}{h["cross"]}<p>The map has {n(s["cells"])} points: six shapes between a coding-agent shape and a reasoning-heavy one, by six tool shares, each run on two seeds. The three measured workloads are run through the same pipeline and placed at their own ratio and tool share. '
            f'The reasoning-heavy shapes are an assumption: output tokens a step run from {n(160)} to {n(4500)}, within the {n(3268)} to {n(6984)} thinking tokens an open reasoning-trained 32B model averaged on MATH500, GPQA and AIME24 in a published ablation (see the assumptions); no measurement of a reasoning agent\'s tool share exists in this repository.</p>'
            f'<p><b>Where real agents sit.</b> The measured traces have {n(pre["agent"]["ratio"])}, {n(pre["agent-measured"]["ratio"])} and {n(pre["agent-public"]["ratio"])} input tokens per output token and tool shares of {pct(pre["agent"]["tool_share_capacity"])}, {pct(pre["agent-measured"]["tool_share_capacity"])} and {pct(pre["agent-public"]["tool_share_capacity"])}: the capacity-first design is cheaper at all three, by {times(pre["agent"]["cost_ratio"])}, {times(pre["agent-measured"]["cost_ratio"])} and {times(pre["agent-public"]["cost_ratio"])}.</p>{preset_table()}</div></section>'
            f'{corner.section(3)}'
            f'<section id="latency" class="keysec"><div class="wrap"><h2>4. Task latency</h2>{h["lat"]}{fig_lat}</div></section>'
            f'<section id="value"><div class="wrap"><h2>5. What a faster task is worth</h2>{h["value"]}</div></section>'
            f'<section id="measure" class="keysec"><div class="wrap"><h2>6. What to measure before choosing</h2>{h["act"]}</div></section>'
            f'<section id="time"><div class="wrap"><h2>7. Where does the time go?</h2><p>Task time split into prefill, decode, tool wait and queueing, for a coding shape and a reasoning-heavy shape at a 50% tool share, light load. Per-stream speed shortens the decode segment only: the speed-first design\'s decode is {pct(1 - coding["time_split_speed_s"]["decode"] / coding["time_split_capacity_s"]["decode"])} shorter on the coding shape and {pct(1 - reason["time_split_speed_s"]["decode"] / reason["time_split_capacity_s"]["decode"])} shorter on the reasoning shape, and the tool wait, which sets the rest, is the same.</p>'
            f'<figure class="fig"><figcaption><b>Task time by phase, seconds (Llama-3-70B, light load)</b></figcaption>{time_bars()}<p class="src">{tag("R4")} the time split is summed along the task\'s critical path from the light-load runs of {blob(M20)}; the tool wait is the generated trace\'s, scaled so that the tool share is 50% on the capacity-first design.</p></figure></div></section>'
            f'<section id="limits" class="keysec"><div class="wrap"><h2>8. What limits each design?</h2><p>The speed-first design is limited by how much fits on chip: weights and KV must sit in SRAM, so a 70B model spreads over {n(coding["chips_per_instance_speed"])} chips per instance, and a cluster of two instances needs {n(coding["in_progress_speed"])} sessions in progress at the latency target to be charged the cost above. '
            f'The capacity-first design is limited by bandwidth per stream: {n(coding["chips_per_instance_capacity"])} chips with four HBM stacks each give {n(coding["tok_s_user_capacity"])} tokens per second per user, and it holds {n(coding["in_progress_capacity"])} sessions in progress.</p>'
            f'<figure class="fig"><figcaption><b>The two limits, in numbers (Llama-3-70B, coding shape, 50% tool share)</b></figcaption><div class="tw chartwrap" tabindex="0" role="region" aria-label="The two limits, scrolls sideways on a narrow screen">{svg}</div><p class="src">{tag("R4")} the light-load run and the bracketed capacity probe of each design at that point in {blob(M20)}; sessions in progress is the mean over two seeds of the average over the probe window.</p></figure></div></section>'
            f'<section id="sens"><div class="wrap"><h2>9. How far the result moves</h2><p>Two seeds change the generated tasks and the arrival times. The cost ratio varies between seeds by {pct(s["cost_ratio_cv_min"])} to {pct(s["cost_ratio_cv_max"])} (coefficient of variation) by cell, against {pct(J(M20)["earlier"]["inv19"]["old_probe_ratio_cv_min"])} to {pct(J(M20)["earlier"]["inv19"]["old_probe_ratio_cv_max"])} with the earlier probe on INV-19\'s six cells (five seeds); no seed of any cell favours the speed-first design.</p>'
            f'{spread_table()}<p>To be level on cost, the speed-first chip would have to cost {pct(s["parity_price_fraction_max"])} of what the price rule gives it per hour in the nearest cell and {pct(s["parity_price_fraction_min"])} in the farthest. The sensitivity cases of INV-15 (SRAM cost per megabyte, static power, the per-token target) and its bubble-filling upper estimate were not re-run; the bracketed capacity already measures the pipeline full of sessions, so the bubble-filling estimate no longer applies.</p></div></section>'
            f'<section id="check" class="keysec"><div class="wrap"><h2>10. The same map for Llama-3-8B, and two cross-checks</h2>{check_table()}{fig_8b}'
            f'<h3>INV-18\'s per-stage model against the map\'s model</h3><p>The map charges every pipeline stage for the whole step. INV-18 simulates each stage as a server. Bracketed the same way at the coding and reasoning anchors (one seed), the per-stage model gives these costs for the speed-first design; the capacity-first cost is the map\'s.</p>{stage_table()}'
            f'<h3>INV-16\'s KV ladder</h3><p>INV-16 shrank the KV per token down to 1/16 of dense at one cell and found no crossover. Re-run at that cell with the bracketed capacity (\u201cup to\u201d and \u201cat most\u201d mark speed-first brackets that did not close). INV-21 re-ran the speed-first brackets with a ceiling of 10,240 sessions and closed them, so the speed-first cost falls with the KV; the coding-corner section above gives the closed ladder:</p>{ladder_table()}</div></section>'
            f'<section id="assume"><div class="wrap"><h2>11. Assumptions and what is not done</h2><p>Every input below is an assumption or a published figure, as its label says. The reasoning-heavy shapes and the tool-share axis are the weakest: they are constructed, not measured.</p>{assumptions()}'
            f'<p>Not done: more than two seeds at 70B and more than one at 8B; the INV-16 shape maps (latent attention, hybrid, Mixtral) and the sensitivity cases with the bracketed probe; a speed-first design other than INV-08\'s SRAM-plus-HBM placement; the 8B workload points; token-level reasoning traces. Per-token speed is not priced separately from task latency.</p></div></section>'
            f'<section id="decision"><div class="wrap"><h2>12. The decisions this answers</h2><div class="dlist">{arch.decision_rows_for({1, 3, 4, 12})}</div><p class="src">Evidence files: {blob(M20)}, {blob(MD20)}; the earlier version: {blob(M15)}, {blob(MD15)}.</p></div></section>')
    check_map(html)
    check_map(html, "8b")
    arch.PARTS.append(("speed-vs-capacity page", html))
    return html
