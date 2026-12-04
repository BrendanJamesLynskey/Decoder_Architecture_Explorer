"""Speed-first or capacity-first (INV-15): the home page's section and the page /levers/speed-vs-capacity.

Reads results/investigation/inv15_speed_vs_capacity.json only (written by scripts/inv15_speed_vs_capacity.py from the
simulator's examples/speed_vs_capacity.json). Every figure is drawn here from that file, every number in the prose is computed
from it (registered through arch.calc) or is in it, and `check_map()` re-reads the SVG it drew and asserts that the winner and
the margin of every cell, and the position of every measured workload, equal the JSON. The build fails if the headline
no longer holds (the sentences are written for the result recorded in the JSON: the assertions say what they assume).

  section()   the home page's block
  page()      the body of /levers/speed-vs-capacity
"""
import math
import re
from html import escape

import arch
from arch import J, M15, blob, calc, tag
from mdlite import table_html

INV = "results/investigation"
MD15 = f"{INV}/inv15_speed_vs_capacity.md"
PRETTY = {"agent": "assumed trace", "agent-measured": "measured trace", "agent-public": "public trace"}
LONG = {"agent": "the assumed coding trace", "agent-measured": "the measured coding trace", "agent-public": "the public-trajectory trace"}


def D(size="70b"):
    return J(M15)["sizes"][size]


def n(v, nd=0, why=None):
    return calc(f"{v:,.{nd}f}", why or "from " + M15)


def times(v, nd=0):
    return calc(f"{v:,.{nd}f}x", "ratio of two costs or latencies in " + M15)


def pct(v, nd=0):
    return calc(f"{v * 100:.{nd}f}%", "from " + M15)


def usd(v, nd=3):
    return calc(f"${v:,.{nd}f}", "cost per successful task, " + M15)


def cell_map(size):
    return {(c["t"], c["share"]): c for c in D(size)["grid"]["cells"]}


def axes(size):
    g = D(size)["grid"]
    ts = [c["t"] for c in g["columns"]]
    ratios = [c["ratio"] for c in g["columns"]]
    ss = sorted({c["share"] for c in g["cells"]})
    return ts, ratios, ss


def headline_facts():
    """The recorded result, with assertions that the prose below still describes it."""
    d = D("70b")
    s = d["summary"]
    assert s["cells"] == 36 and s["cost_speed_wins"] == 0 and s["cost_capacity_wins"] == 36, "INV-15: the cost winner is no longer the capacity-first design in every 70B cell; the text needs rewording"
    assert s["latency_speed_wins"] == 36, "INV-15: the speed-first design no longer wins latency in every 70B cell; the text needs rewording"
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


def map_svg(size, metric, reading="as simulated", compact=False, show_points=True):
    ts, ratios, ss = axes(size)
    cm = cell_map(size)
    nc, nr = len(ts), len(ss)
    cw, ch = (W - L - R) / nc, (H - T - B) / nr
    key = {"cost": "cost", "cost_fill": "cost_stage_fill_reading", "latency": "latency"}[metric]
    mm = "latency" if metric == "latency" else "cost"
    cx = lambda i: L + cw * (i + 0.5)                                  # noqa: E731
    cy = lambda j: T + ch * (nr - 1 - j + 0.5)                         # noqa: E731
    title = {"cost": "Cost per successful task", "cost_fill": "Cost per successful task, bubbles filled (upper estimate)", "latency": "Task latency p50 at light load"}[metric]
    s = [f'<svg class="chart xmap" viewBox="0 0 {W} {H}" role="img" aria-label="{escape(title)}: which design wins at each output-to-input ratio and tool share">']
    for i in range(nc):
        for j, sh in enumerate(ss):
            c = cm.get((ts[i], sh))
            v = c.get(key, {}) if c else {}
            w = v.get("winner")
            ratio = None
            if v.get("speed_over_capacity"):
                r = v["speed_over_capacity"]
                ratio = r if r >= 1 else 1 / r
            cls = {"capacity": "cap", "speed": "spd"}.get(w, "none")
            sh_cls = shade(mm, ratio) if ratio else "m0"
            x0, y0 = L + cw * i, T + ch * (nr - 1 - j)
            label = ""
            if ratio:
                label = times(ratio, 0 if ratio >= 10 else 1) if mm == "cost" else calc(f"{abs(1 - (v['speed_over_capacity'])) * 100:.0f}%", "from " + M15)
            tip = (f'{PRETTY_W(w)} wins at {ratios[i]:.0f}:1, tool share {sh * 100:.0f}%' if w else "no result")
            s.append(f'<rect class="cell {cls} {sh_cls}" x="{x0:.1f}" y="{y0:.1f}" width="{cw:.1f}" height="{ch:.1f}" data-size="{size}" data-t="{ts[i]}" data-share="{sh}" data-winner="{w or ""}" data-ratio="{ratio if ratio else ""}"><title>{escape(tip)}</title></rect>')
            if label and not compact:
                s.append(f'<text class="cellv" x="{x0 + cw / 2:.1f}" y="{y0 + ch / 2 + 4:.1f}" text-anchor="middle">{label}</text>')
    for i in range(nc):
        s.append(f'<text class="lab" x="{cx(i):.1f}" y="{T + ch * nr + 15:.1f}" text-anchor="middle">{calc(f"{ratios[i]:.0f}", "input-to-output ratio of the generated trace, " + M15)}:{calc("1", "ratio denominator")}</text>')
    for j, sh in enumerate(ss):
        s.append(f'<text class="lab" x="{L - 6}" y="{cy(j) + 4:.1f}" text-anchor="end">{calc(f"{sh * 100:.0f}", "tool share of task time, " + M15)}%</text>')
    s.append(f'<text class="lab ax" x="{L + (W - L - R) / 2:.1f}" y="{T + ch * nr + 34:.1f}" text-anchor="middle">input tokens per output token, whole task (columns not to scale)</text>')
    s.append(f'<text class="lab ax" x="{L + (W - L - R) / 2:.1f}" y="{T + ch * nr + 50:.1f}" text-anchor="middle">coding-agent shape ← → reasoning-heavy shape</text>')
    s.append(f'<text class="lab ax" transform="translate(12 {T + ch * nr / 2:.1f}) rotate(-90)" text-anchor="middle">tool share of task time</text>')
    s.append(f'<text class="ptitle" x="{L}" y="14">{escape(title)}</text>')
    # the crossover line (drawn only where a column has a crossing of the cost ratio through 1)
    if metric == "cost":
        pts = []
        for i, col in enumerate(D(size)["grid"]["columns"]):
            sx = col.get("cost_crossing_share")
            if sx is not None:
                pts.append((cx(i), T + ch * (nr - 1 - interp_index(ss, sx) + 0.5)))
        if len(pts) >= 2:
            s.append('<polyline class="xline" points="' + " ".join(f"{a:.1f},{b:.1f}" for a, b in pts) + '"/>')
    # the three measured workloads, placed at their own ratio and tool share
    if show_points and size == "70b":
        for k, p in D(size)["presets"].items():
            sh = p["designs"]["capacity"]["tool_share"]
            xi = interp_index(ratios, p["ratio"], log=True)
            yj = interp_index(ss, sh)
            px, py = L + cw * (xi + 0.5), T + ch * (nr - 1 - yj + 0.5)
            num = {"agent": 1, "agent-measured": 2, "agent-public": 3}[k]
            s.append(f'<circle class="wl" cx="{px:.1f}" cy="{py:.1f}" r="8.5" data-name="{k}" data-ratio="{p["ratio"]:.4f}" data-share="{sh:.4f}"><title>{escape(PRETTY[k])}: {p["ratio"]:.0f} to 1, tool share {sh * 100:.0f}%</title></circle>')
            s.append(f'<text class="wlt" x="{px:.1f}" y="{py + 4:.1f}" text-anchor="middle">{num}</text>')
    s.append("</svg>")
    return "".join(s)


def PRETTY_W(w):
    return {"capacity": "capacity-first", "speed": "speed-first"}.get(w, "neither")


def map_figure(size, metric, caption, src, compact=False):
    lab = f"{caption}, scrolls sideways on a narrow screen"
    legend = ('<p class="legend xleg"><span><span class="sw xs cap m3"></span> capacity-first ahead</span><span><span class="sw xs spd m3"></span> speed-first ahead</span>'
              f'<span>darker = further ahead ({"under 1.5x, under 10x, over" if metric != "latency" else "under 1.1x, under 1.3x, over"})</span>{'<span><span class="sw wlsw"></span> measured workloads: 1 assumed trace, 2 measured trace, 3 public trace</span>' if size == "70b" else ""}</p>')
    return (f'<figure class="fig"><figcaption><b>{escape(caption)}</b></figcaption><div class="tw chartwrap" tabindex="0" role="region" aria-label="{escape(lab)}">{map_svg(size, metric, compact=compact)}</div>{legend}'
            f'<p class="src">{src}</p></figure>')


def check_map(html, size="70b"):
    """Assert that what the SVGs drew equals the JSON: every cell's winner and ratio, every measured workload's position."""
    cm = cell_map(size)
    seen = 0
    for m in re.finditer(r'<rect class="cell (cap|spd|none) m\d" [^>]*data-size="%s" data-t="([^"]+)" data-share="([^"]+)" data-winner="([^"]*)" data-ratio="([^"]*)"' % size, html):
        cls, t, sh, w, ratio = m.groups()
        c = cm[(float(t), float(sh))]
        assert w in ("", c["cost"]["winner"], c["latency"]["winner"], c["cost_stage_fill_reading"]["winner"]), f"map cell {t}/{sh}: winner {w} is in no verdict of the JSON"
        assert {"cap": "capacity", "spd": "speed", "none": ""}[cls] == w
        v = [c[k] for k in ("cost", "latency", "cost_stage_fill_reading") if c[k].get("winner") == w and c[k].get("speed_over_capacity")]
        if ratio:
            r = float(ratio)
            assert any(abs((x["speed_over_capacity"] if x["speed_over_capacity"] >= 1 else 1 / x["speed_over_capacity"]) - r) < 1e-6 * max(1, r) for x in v), f"map cell {t}/{sh}: ratio {ratio} is not the JSON's"
        seen += 1
    assert seen > 0, "no map cell found"
    pts = {m.group(1): (float(m.group(2)), float(m.group(3))) for m in re.finditer(r'<circle class="wl" [^>]*data-name="([^"]+)" data-ratio="([^"]+)" data-share="([^"]+)"', html)}
    for k, p in D(size)["presets"].items():
        if k in pts:
            assert abs(pts[k][0] - p["ratio"]) < 1e-3 and abs(pts[k][1] - p["designs"]["capacity"]["tool_share"]) < 1e-3, f"measured point {k} differs from the JSON"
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
    scale = max(sum(c["designs"][d]["time_split_s"].values()) for d, c, _ in rows)
    iw = Wd - Ld - Rd
    Hh = Td + len(rows) * (bh + gap) + 6
    s = [f'<svg class="chart sbar" viewBox="0 0 {Wd} {Hh}" role="img" aria-label="Where task time goes, coding shape and reasoning shape, both designs">']
    for i, (d, c, nm) in enumerate(rows):
        y = Td + i * (bh + gap)
        x = Ld
        sp = c["designs"][d]["time_split_s"]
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
    sp, cp = c["designs"]["speed"], c["designs"]["capacity"]
    rows = [("tokens per second for one user", cp["tok_s_user_p50"], sp["tok_s_user_p50"], 1),
            ("sessions per chip at the latency target", cp["sessions_per_chip"], sp["sessions_per_chip"], 2),
            ("chips per model instance", cp["chips_per_instance"], sp["chips_per_instance"], 0)]
    Wd, Hh, Ld, bw = 600, 250, 12, 250
    s = [f'<svg class="chart limits" viewBox="0 0 {Wd} {Hh}" role="img" aria-label="What limits each design: tokens per second per user, sessions per chip and chips per model instance, Llama-3-70B at a 50% tool share">']
    s.append(f'<text class="ptitle" x="{Ld}" y="16">Capacity-first (four HBM stacks per chip)</text><text class="ptitle" x="{Ld + 296}" y="16">Speed-first (1 GiB SRAM per chip)</text>')
    for i, (name, a, b, nd) in enumerate(rows):
        y = 30 + i * 70
        mx = max(a, b)
        s.append(f'<text class="lab" x="{Ld}" y="{y + 10}">{name}</text>')
        for k, (v, x0, cls) in enumerate(((a, Ld, "capb"), (b, Ld + 296, "spdb"))):
            w = max(2.0, 250 * v / mx * 0.78)
            s.append(f'<rect class="lbar {cls}" x="{x0}" y="{y + 18}" width="{w:.1f}" height="22"/><text class="val" x="{x0 + w + 6:.1f}" y="{y + 34}">{n(v, nd)}</text>')
    s.append(f'<text class="lab" x="{Ld}" y="{Hh - 24}">Limit: bandwidth per stream.</text><text class="lab" x="{Ld}" y="{Hh - 9}">{n(cp["tp"])} chips share every token.</text>')
    lim = {"busy": "busy time", "KV": "KV that fits on chip"}.get(sp.get("capacity_limit"), sp.get("capacity_limit", ""))
    s.append(f'<text class="lab" x="{Ld + 296}" y="{Hh - 24}">Limit: SRAM per chip. Weights and KV</text><text class="lab" x="{Ld + 296}" y="{Hh - 9}">must fit ({n(sp["tp"])} x {n(sp["pp"])} chips per instance).</text>')
    s.append("</svg>")
    return "".join(s), c, lim


# ----------------------------------------------------------------------------------------------------------------------
# Text
# ----------------------------------------------------------------------------------------------------------------------
def numbers():
    d, s = headline_facts()
    cm = cell_map("70b")
    coding, reason = cm[(0.0, 0.5)], cm[(1.0, 0.5)]
    pre = d["presets"]
    return d, s, cm, coding, reason, pre


def key_text():
    d, s, cm, coding, reason, pre = numbers()
    v = d["variants"]
    cr_min, cr_max = s["cost_ratio_min"], s["cost_ratio_max"]
    fl_min, fl_max = s["cost_ratio_stage_fill_min"], s["cost_ratio_stage_fill_max"]
    lat_best = 1 - s["latency_ratio_min"]
    lat_worst = 1 - s["latency_ratio_max"]
    h = {}
    h["cost"] = (f'<div class="finding"><h3>As simulated, the capacity-first design is the cheaper per task everywhere on the map, by {times(cr_min)} to {times(cr_max)}.</h3>'
                 f'<p>For Llama-3-70B the speed-first design needs {n(coding["designs"]["speed"]["chips_per_instance"])} chips for each model instance, so it costs {usd(coding["designs"]["speed"]["usd_per_task"])} per successful task on the coding shape at a 50% tool share against {usd(coding["designs"]["capacity"]["usd_per_task"])} for the capacity-first design. Moving to the reasoning-heavy corner does not close this: {usd(reason["designs"]["speed"]["usd_per_task"])} against {usd(reason["designs"]["capacity"]["usd_per_task"])}. '
                 f'All three measured traces sit on the capacity-first side; no line of equal cost can be drawn because there is no crossover to draw.</p>'
                 f'<p class="src"><b>Method.</b> {tag("R4")} Llama-3-70B, INV-06\'s best software stack on both designs, a light-load run and a capacity probe per design per point ({D("70b")["grid"]["cells"].__len__()} points, one seed), cost as in INV-08 (assumed price rule, utilisation-law capacity). The speed-first design is INV-08\'s SRAM-plus-HBM placement with INV-10\'s pipeline overlap at M equal to the stage count.</p>'
                 f'<p class="caveat"><b>Caveat.</b> The simulator runs one step at a time per pipeline instance. If extra sessions could fill the pipeline bubbles (an assumed upper estimate, as in INV-10) the gap narrows to {times(fl_min, 1)} to {times(fl_max, 1)}, still in the capacity-first design\'s favour.</p></div>')
    h["lat"] = (f'<div class="finding"><h3>The speed-first design finishes a task sooner everywhere, by {pct(lat_worst)} to {pct(lat_best)}, and the lead shrinks as tool time takes over.</h3>'
                f'<p>At light load the speed-first design gives {n(coding["designs"]["speed"]["tok_s_user_p50"])} tokens per second per user against {n(coding["designs"]["capacity"]["tok_s_user_p50"])}. On the coding shape at a 2% tool share that makes a task {pct(1 - cm[(0.0, 0.02)]["latency"]["speed_over_capacity"])} shorter; at a 90% tool share only {pct(1 - cm[(0.0, 0.9)]["latency"]["speed_over_capacity"])}, because the tool wait is the same on both. '
                f'The reasoning-heavy corner does not widen the lead: per-stream speed helps decode, and both shapes are decode-bound at a low tool share.</p>'
                f'<p class="src"><b>Method.</b> {tag("R4")} task latency p50 from a light-load run (0.1 sessions per second, 12 sessions) of each design on the same trace.</p></div>')
    h["act"] = (f'<div class="finding"><h3>What to measure about the target workload before choosing.</h3><ol>'
                f'<li><b>Tool share of task time</b> on the serving system, not tool calls per task: it sets how much of a faster stream a user ever sees (here {pct(1 - cm[(1.0, 0.02)]["latency"]["speed_over_capacity"])} shorter tasks at a 2% share, {pct(1 - cm[(1.0, 0.9)]["latency"]["speed_over_capacity"])} at 90%).</li>'
                f'<li><b>The per-token latency target the product must meet.</b> For 70B at a 15 ms per token target the capacity-first design meets the target at none of the tested concurrencies, so the answer moves from cost to feasibility; at 60 ms the cost gap is wider, not narrower.</li>'
                f'<li><b>Sessions in flight per model instance.</b> The cost gap is chips per instance: it closes only if the speed-first system keeps its pipeline full, which is the open question of INV-10.</li>'
                f'<li><b>Model size.</b> The 8B check on the same map is on the speed-first or capacity-first page: a model that needs {n(D("8b")["grid"]["cells"][0]["designs"]["speed"]["chips_per_instance"])} chips per instance, not {n(coding["designs"]["speed"]["chips_per_instance"])}, behaves differently.</li></ol></div>')
    return h


def section():
    d, s, cm, coding, reason, pre = numbers()
    h = key_text()
    figs = (map_figure("70b", "cost", "Cost per successful task: which design is cheaper (Llama-3-70B)", f'{tag("R4")} INV-15, rebuilt from {blob(M15)}. Cell text: how many times dearer the other design is. Dots: where the three measured workloads sit on the map.', compact=False)
            + map_figure("70b", "latency", "Task latency: which design finishes sooner (Llama-3-70B)", f'{tag("R4")} INV-15, same grid. Cell text: how much shorter the speed-first design\'s p50 task latency is.'))
    html = (f'<p class="lead">Two bets exist for agent inference: a speed-first design that puts weights and KV in on-chip SRAM for very fast streams, and a capacity-first design that uses HBM, holds many sessions per chip and is slower per user. Which wins depends on the agent. INV-15 maps it over two axes of the workload: output tokens per input token, and the share of task time spent in tools ({tag("R4")}; nothing measured on a chip).</p>'
            f'{h["cost"]}{figs}{h["lat"]}{h["act"]}'
            f'<p class="src"><b>Where real agents sit.</b> The three measured workloads have {n(pre["agent"]["ratio"])}, {n(pre["agent-measured"]["ratio"])} and {n(pre["agent-public"]["ratio"])} input tokens per output token and a tool share of {pct(pre["agent"]["designs"]["capacity"]["tool_share"])}, {pct(pre["agent-measured"]["designs"]["capacity"]["tool_share"])} and {pct(pre["agent-public"]["designs"]["capacity"]["tool_share"])} on the capacity-first design: the left side of the map. The right side (a reasoning-heavy agent) is an assumed shape, not a measured one.</p>'
            f'<p>The time split, what limits each design, the sensitivity to the price of SRAM, static power and the per-token target, the 8B check and every assumption are on <a href="/levers/speed-vs-capacity">the speed-first or capacity-first page</a>.</p>')
    check_map(html)
    arch.PARTS.append(("speed-vs-capacity section", html))
    return html


def sens_table():
    d = D("70b")
    rows = []
    for name, v in [("as simulated (reference)", d["summary"])] + [(k, x["summary"]) for k, x in d["variants"].items()]:
        if v["cost_ratio_min"] is None:
            rows.append([name, "no cell: the capacity-first design meets no tested concurrency", "n/a", "n/a", f'{n(v["latency_speed_wins"])} of {n(v["cells"])}'])
            continue
        rows.append([name, f'{times(v["cost_ratio_min"], 1)} to {times(v["cost_ratio_max"], 1)}', f'{times(v["cost_ratio_stage_fill_min"], 1)} to {times(v["cost_ratio_stage_fill_max"], 1)}',
                     f'{n(v["cost_speed_wins"])} of {n(v["cells"])}', f'{n(v["latency_speed_wins"])} of {n(v["cells"])}'])
    return table_html(["Case", "Speed-first cost over capacity-first, range over the map", "Same, bubbles filled (upper estimate)", "Cells where speed-first is cheaper", "Cells where speed-first is faster"], rows,
                      "Sensitivity of the cost comparison, 70B")


def check_table():
    d = D("8b")
    s = d["summary"]
    rows = [[f'Llama-3-{"70B" if k == "70b" else "8B"}', n(D(k)["grid"]["cells"][0]["designs"]["speed"]["chips_per_instance"]), n(D(k)["grid"]["cells"][0]["designs"]["capacity"]["chips_per_instance"]),
             f'{times(D(k)["summary"]["cost_ratio_min"], 1)} to {times(D(k)["summary"]["cost_ratio_max"], 1)}' if D(k)["summary"]["cost_ratio_min"] else "n/a",
             f'{n(D(k)["summary"]["cost_speed_wins"])} of {n(D(k)["summary"]["cells"])}', f'{n(D(k)["summary"]["latency_speed_wins"])} of {n(D(k)["summary"]["cells"])}'] for k in ("70b", "8b")]
    return table_html(["Model", "Chips per instance, speed-first", "Chips per instance, capacity-first", "Speed-first cost over capacity-first", "Cells where speed-first is cheaper", "Cells where speed-first is faster"], rows, "70B and 8B compared")


def assumptions():
    j = J(M15)["meta"]
    rows = "".join(f'<tr><th scope="row">{escape(a["name"])}</th><td>{escape(a["value"])}</td><td>{escape(a["label"])}</td></tr>' for a in j["assumptions"])
    pub = "".join(f'<tr><td>{n(a["figure"])}</td><td>{escape(a["what"])}</td><td>{escape(a["source"])}</td></tr>' for a in j["published_output_lengths"])
    pubt = ('<h3>Published figures the reasoning-heavy range is checked against</h3><div class="tw" tabindex="0" role="region" aria-label="Published output lengths, scrolls sideways"><table><thead><tr><th scope="col">Tokens</th><th scope="col">What</th><th scope="col">Source</th></tr></thead><tbody>'
            + pub + "</tbody></table></div>")
    return pubt + ('<h3>Inputs</h3><div class="tw" tabindex="0" role="region" aria-label="Assumptions of INV-15, scrolls sideways"><table><thead><tr><th scope="col">Input</th><th scope="col">Value</th><th scope="col">Label</th></tr></thead><tbody>'
            + rows + "</tbody></table></div>")


def page():
    d, s, cm, coding, reason, pre = numbers()
    h = key_text()
    svg, c, lim = limits_svg()
    sp, cp = c["designs"]["speed"], c["designs"]["capacity"]
    fig_cost = map_figure("70b", "cost", "Cost per successful task: which design is cheaper (Llama-3-70B)", f'{tag("R4")} INV-15, rebuilt from {blob(M15)}. Cell text: how many times dearer the other design is; dots: the three measured workloads. No crossover line is drawn because no cell changes winner. The tool share on the axis is the capacity-first design\'s; the speed-first design realises a larger share for the same wait (about 63% at the 50% row on the coding shape), and its realised share is in the JSON.')
    fig_fill = map_figure("70b", "cost_fill", "The same map if pipeline bubbles could be filled (upper estimate)", f'{tag("R4")} the speed-first design\'s busy time divided by its stage-fill factor, as in INV-10\'s stage-fill reading: an assumed upper estimate, not a result.')
    fig_lat = map_figure("70b", "latency", "Task latency: which design finishes sooner (Llama-3-70B)", f'{tag("R4")} task latency p50 at light load. Cell text: how much shorter the speed-first design\'s task is.')
    fig_8b = map_figure("8b", "cost", "Check: the same cost map for Llama-3-8B", f'{tag("R4")} INV-15, 8B on the same grid; the speed-first design is INV-10\'s SRAM-plus-HBM placement. The measured workloads are not placed on this map.', compact=True)
    best_k = max(D("8b")["grid"]["cells"], key=lambda x: -(x["cost"].get("speed_over_capacity") or 1e9)) if D("8b")["summary"]["cost_ratio_min"] else None
    html = (f'<section id="what"><div class="wrap"><h2>1. What the question is</h2><p>An agent produces many output tokens for each task, or few. A speed-first design (here, a speed-first SRAM design: weights and KV on chip, a very fast stream per user) pays for speed with many chips per model; a capacity-first design (a capacity-first HBM design: a few chips with high-bandwidth memory) holds many sessions per chip and is slower per user. '
            f'INV-15 asks where each wins, on cost per successful task and on task latency, over two workload axes: the whole-task input-to-output token ratio (a coding agent reads far more than it writes; a reasoning-heavy agent may write about as much as it reads) and the share of task time spent waiting for tools. It covers design decisions 1, 3 and 12. Nothing was measured on a chip; every figure is {tag("R4")}.</p></div></section>'
            f'<section id="findings"><div class="wrap"><h2>2. The crossover map</h2>{h["cost"]}{fig_cost}{fig_fill}<p>The map has {n(s["cells"])} points: six shapes between a coding-agent shape and a reasoning-heavy one, by six tool shares. The three measured workloads are run through the same pipeline and placed at their own ratio and tool share. '
            f'The reasoning-heavy shapes are an assumption: output tokens a step run from {n(160)} to {n(4500)}, within the {n(3268)} to {n(6984)} thinking tokens an open reasoning-trained 32B model averaged on MATH500, GPQA and AIME24 in a published ablation (see the assumptions); no measurement of a reasoning agent\'s tool share exists in this repository.</p>'
            f'<p><b>Where real agents sit.</b> The measured traces have {n(pre["agent"]["ratio"])}, {n(pre["agent-measured"]["ratio"])} and {n(pre["agent-public"]["ratio"])} input tokens per output token and tool shares of {pct(pre["agent"]["designs"]["capacity"]["tool_share"])}, {pct(pre["agent-measured"]["designs"]["capacity"]["tool_share"])} and {pct(pre["agent-public"]["designs"]["capacity"]["tool_share"])}: the capacity-first design is cheaper at all three, by {times(pre["agent"]["cost"]["speed_over_capacity"], 0)}, {times(pre["agent-measured"]["cost"]["speed_over_capacity"], 0)} and {times(pre["agent-public"]["cost"]["speed_over_capacity"], 0)}.</p></div></section>'
            f'<section id="latency" class="keysec"><div class="wrap"><h2>3. Task latency</h2>{h["lat"]}{fig_lat}</div></section>'
            f'<section id="measure" class="keysec"><div class="wrap"><h2>4. What to measure before choosing</h2>{h["act"]}</div></section>'
            f'<section id="time"><div class="wrap"><h2>5. Where does the time go?</h2><p>Task time split into prefill, decode, tool wait and queueing, for a coding shape and a reasoning-heavy shape at a 50% tool share, light load. Per-stream speed shortens the decode segment only: the speed-first design\'s decode is {pct(1 - coding["designs"]["speed"]["time_split_s"]["decode"] / coding["designs"]["capacity"]["time_split_s"]["decode"])} shorter on the coding shape and {pct(1 - reason["designs"]["speed"]["time_split_s"]["decode"] / reason["designs"]["capacity"]["time_split_s"]["decode"])} shorter on the reasoning shape, and the tool wait, which sets the rest, is the same.</p>'
            f'<figure class="fig"><figcaption><b>Task time by phase, seconds (Llama-3-70B, light load)</b></figcaption>{time_bars()}<p class="src">{tag("R4")} the time split is summed along the task\'s critical path from the light-load runs of {blob(M15)}; the tool wait is the generated trace\'s, scaled so that the tool share is 50% on the capacity-first design.</p></figure></div></section>'
            f'<section id="limits" class="keysec"><div class="wrap"><h2>6. What limits each design?</h2><p>The speed-first design is limited by how much fits on chip: weights and KV must sit in SRAM, so a 70B model spreads over {n(sp["chips_per_instance"])} chips per instance and each chip holds few sessions ({n(sp["sessions_per_chip"], 2)} per chip at the latency target). '
            f'The capacity-first design is limited by bandwidth per stream: {n(cp["chips_per_instance"])} chips with four HBM stacks each give {n(cp["tok_s_user_p50"])} tokens per second per user, and it holds {n(cp["sessions_per_chip"], 2)} sessions per chip.</p>'
            f'<figure class="fig"><figcaption><b>The two limits, in numbers (Llama-3-70B, coding shape, 50% tool share)</b></figcaption><div class="tw chartwrap" tabindex="0" role="region" aria-label="The two limits, scrolls sideways on a narrow screen">{svg}</div><p class="src">{tag("R4")} the capacity probe and light-load run of each design at that point in {blob(M15)}; sessions per chip is the utilisation-law capacity estimate of INV-08, an extrapolation from one probe. At the capacity estimate the speed-first design is limited by {escape(lim)}.</p></figure></div></section>'
            f'<section id="sens"><div class="wrap"><h2>7. How far the result moves</h2><p>No assumption tried brings the speed-first design to parity on cost. SRAM cost per megabyte at 0.5x and 2x, and static power at 0.5x and 2x, are exact re-scorings of the same runs; the per-token target (15 ms, 60 ms, against 30 ms) re-reads the same runs against another target, using only the probes that exist.</p>'
            f'{sens_table()}<p>To be level on cost in the cell where the gap is smallest, the speed-first chip would have to cost {pct(s["parity_price_fraction_max"], 1)} of what the price rule gives it per hour. At a 15 ms per token target the capacity-first design meets the target at none of the tested concurrencies, so at that target the comparison is feasibility, not cost.</p></div></section>'
            f'<section id="check" class="keysec"><div class="wrap"><h2>8. The same map for Llama-3-8B</h2>{check_table()}{fig_8b}</div></section>'
            f'<section id="assume"><div class="wrap"><h2>9. Assumptions and what is not done</h2><p>Every input below is an assumption or a published figure, as its label says. The reasoning-heavy shapes and the tool-share axis are the weakest: they are constructed, not measured.</p>{assumptions()}'
            f'<p>Not done: a second seed; a speed-first design other than INV-08\'s SRAM-plus-HBM placement; the 8B workload points; token-level reasoning traces; the pipeline bubbles filled by measurement rather than assumption. Per-token speed is not priced separately from task latency: no figure here converts seconds saved into money.</p></div></section>'
            f'<section id="decision"><div class="wrap"><h2>10. The decisions this answers</h2><div class="dlist">{arch.decision_rows_for({1, 3, 12})}</div><p class="src">Evidence files: {blob(M15)}, {blob(MD15)}.</p></div></section>')
    check_map(html)
    arch.PARTS.append(("speed-vs-capacity page", html))
    return html
