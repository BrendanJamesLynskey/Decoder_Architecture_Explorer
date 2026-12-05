"""Approaches in the field (site-10): six classes of design bet for agentic inference, placed on this lab's own results.

The page names classes, never companies. Every figure is read from the lab's result files by this module (nothing is typed in):

  results/investigation/inv20_corrected_crossover.json   speed-first and capacity-first designs, Llama-3-70B, measured capacity
  results/investigation/inv08_memory_hierarchy.json      the four-stack chip, SRAM placements, H100 and B200 (older capacity probe)
  results/investigation/inv02_agentic.json               one task's time and energy on H100, B200 and the illustrative SRAM chip
  results/investigation/inv06_screening.md               idle gating and disaggregation by system (parsed from its table)
  inv08/inv02/inv03/inv04/inv19 write-ups               a few sentences quoted word for word, each checked to be in its file

  entry()   the page as build.py's `bodies` expects it: (title, description, body, script flag)
  check_map(html)  re-reads the map and the task chart it drew and asserts every marker and bar equals the JSON

`quote()` fails the build if the sentence it prints is not in the file it names; `calc()` (from arch.py) registers every
number computed here so that the site's number trace covers the page. Python standard library only.
"""
import re
from html import escape

import arch
import crossover
import entrant
from arch import J, blob, calc, tag
import refs
from mdlite import read

INV = "results/investigation"
M20 = f"{INV}/inv20_corrected_crossover.json"
M8 = f"{INV}/inv08_memory_hierarchy.json"
I2 = f"{INV}/inv02_agentic.json"
S6 = f"{INV}/inv06_screening.md"
MD2 = f"{INV}/inv02_system_levers.md"
MD8 = f"{INV}/inv08_memory_hierarchy.md"
MD4 = f"{INV}/inv04_gpu_energy_l4.md"
MD3 = f"{INV}/inv03_real_traces.md"
MD19 = f"{INV}/inv19_probe_audit.md"
PRESET = "agent-measured"
MODEL = "llama3-70b"


# ----------------------------------------------------------------------------------------------------------------------
# Reading the results
# ----------------------------------------------------------------------------------------------------------------------
def quote(path, text):
    """A sentence printed word for word: the build fails if it is not in the file."""
    if text not in read(path):
        raise SystemExit(f"approaches.py: {text!r} is not in {path}")
    return calc(text, path) if re.search(r"\d", text) else text


def n(v, nd=0, why=None):
    return calc(f"{v:,.{nd}f}", why or "from " + M20)


def usd(v, nd=3, why=None):
    return calc(f"${v:,.{nd}f}", why or "cost per successful task, " + M20)


def pct(v, nd=0, why=None):
    return calc(f"{v * 100:.{nd}f}%", why or "from " + M20)


def times(v, nd=None, why=None):
    nd = (1 if v < 10 else 0) if nd is None else nd
    return calc(f"{v:,.{nd}f}x", why or "ratio of two figures in " + M20)


def row08(placement, preset=PRESET, model=MODEL):
    rows = [r for r in J(M8)["best_per_placement"] if r["model"] == model and r["preset"] == preset and r["placement"] == placement]
    if len(rows) != 1:
        raise SystemExit(f"approaches.py: {len(rows)} rows for {model}/{preset}/{placement} in {M8}")
    return rows[0]


def row02(system, lever="all", model="llama3-8b", preset="agent"):
    rows = [r for r in J(I2)["lever_table"] if r["model"] == model and r["system"] == system and r["lever"] == lever and r["preset"] == preset]
    if len(rows) != 1:
        raise SystemExit(f"approaches.py: {len(rows)} rows for {model}/{system}/{lever}/{preset} in {I2}")
    return rows[0]


def gain_by_system(lever):
    """The INV-06 'Energy-per-task gain by system' row of a lever: {system: fraction} parsed from the report's table."""
    md = read(S6)
    sec = md.split("## Energy-per-task gain by system", 1)[1].split("\n## ", 1)[0]
    m = re.search(r"^\| `" + re.escape(lever) + r"` \| ([+-]\d+)% \| ([+-]\d+)% \| ([+-]\d+)% \|$", sec, re.M)
    if not m:
        raise SystemExit(f"approaches.py: no row for {lever} in the energy-per-task table of {S6}")
    return dict(zip(("h100", "b200", "sram-asic"), (int(x) / 100 for x in m.groups())))


def latency_row(lever):
    """The INV-06 ranking row of a lever: (task latency, energy, cost) cells as printed."""
    m = re.search(r"^\| \d+ \| `" + re.escape(lever) + r"` \| ([^|]+) \| ([^|]+) \| ([^|]+) \|", read(S6), re.M)
    if not m:
        raise SystemExit(f"approaches.py: no ranking row for {lever} in {S6}")
    return [x.strip() for x in m.groups()]


def D(size="70b"):
    return crossover.D(size)


# ----------------------------------------------------------------------------------------------------------------------
# The map: cost per successful task against task latency
# ----------------------------------------------------------------------------------------------------------------------
W, H, L, R, T, B = 600, 420, 62, 16, 16, 52
XMIN, XMAX = 100.0, 500.0
YMIN, YMAX = 0.05, 2.0
CLS_CLASS = {1: "c1", 2: "c2", 3: "c3", 4: "c4", 5: "c5", 6: "c6"}


def px(lat):
    return L + (lat - XMIN) / (XMAX - XMIN) * (W - L - R)


def py(cost):
    import math
    return T + (1 - (math.log(cost) - math.log(YMIN)) / (math.log(YMAX) - math.log(YMIN))) * (H - T - B)


def points():
    """Every marker of the map, from the two result files. cls is the design-bet class the design stands for."""
    p20 = D("70b")["presets"][PRESET]
    pts = [
        dict(id="spd20", cls=3, src="INV-20", solid=True, name=f"speed-first design (SRAM weights over {calc(str(p20['chips_per_instance_speed']), 'chips per instance, ' + M20)} chips, KV in HBM)", cost=p20["usd_speed"], lat=p20["lat_speed_s"]),
        dict(id="cap20", cls=4, src="INV-20", solid=True, name="capacity-first design (four HBM stacks per chip)", cost=p20["usd_capacity"], lat=p20["lat_capacity_s"]),
    ]
    for pid, cls, placement, name in (("sramonly08", 1, "sram-only", "all weights and KV in SRAM over many chips"), ("sramhbm08", 3, "sram+hbm-kv", "SRAM weights, KV in HBM (INV-20's speed-first design, older probe)"),
                                      ("sramlp08", 5, "sram+lpddr-kv", "SRAM weights, KV in an LPDDR5X pool"), ("hbm408", 4, "hbm-4", "four-stack chip (INV-20's capacity-first design, older probe)"),
                                      ("b20008", 4, "b200", "B200"), ("h10008", 4, "h100", "H100")):
        r = row08(placement)
        pts.append(dict(id=pid, cls=cls, src="INV-08", solid=False, name=name, cost=r["usd_per_task"], lat=r["latency_p50_s"], devices=r["devices"]))
    return pts


def map_svg():
    import math
    pts = points()
    s = [f'<svg class="chart apmap" id="ap-map" viewBox="0 0 {W} {H}" role="img" aria-label="Cost per successful task against task latency, Llama-3-70B, measured trace: each class of design bet where the lab places it">']
    s.append('<defs><marker id="ap-arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0 0 L10 5 L0 10 z" class="arrowhead"/></marker></defs>')
    # grid and axes
    for y in (0.05, 0.1, 0.2, 0.5, 1.0, 2.0):
        s.append(f'<line class="grid" x1="{L}" x2="{W - R}" y1="{py(y):.1f}" y2="{py(y):.1f}"/><text class="lab" x="{L - 6}" y="{py(y) + 4:.1f}" text-anchor="end">${calc(f"{y:g}", "axis tick of the cost axis")}</text>')
    for x in (100, 200, 300, 400, 500):
        s.append(f'<line class="grid" x1="{px(x):.1f}" x2="{px(x):.1f}" y1="{T}" y2="{H - B}"/><text class="lab" x="{px(x):.1f}" y="{H - B + 16}" text-anchor="middle">{calc(str(x), "axis tick of the latency axis")}</text>')
    s.append(f'<text class="lab ax" x="{(L + W - R) / 2:.1f}" y="{H - 10}" text-anchor="middle">task latency, seconds (faster to the left)</text>')
    s.append(f'<text class="lab ax" transform="translate(14 {(T + H - B) / 2:.1f}) rotate(-90)" text-anchor="middle">cost per successful task, dollars (cheaper below)</text>')
    # the two classes the lab has no point for
    s.append(f'<g class="note" data-class="2"><rect class="nbox" x="{px(225):.1f}" y="{py(1.9):.1f}" width="{px(425) - px(225):.1f}" height="44" rx="6"/>'
             f'<text class="nt" x="{px(225) + 8:.1f}" y="{py(1.9) + 17:.1f}"><tspan class="cn c2">2</tspan> hard-wired to one model:</text><text class="nt" x="{px(225) + 8:.1f}" y="{py(1.9) + 34:.1f}">not modelled, no point</text></g>')
    s.append(f'<g class="note" data-class="6"><rect class="nbox" x="{px(225):.1f}" y="{py(1.9) + 54:.1f}" width="{px(425) - px(225):.1f}" height="44" rx="6"/>'
             f'<text class="nt" x="{px(225) + 8:.1f}" y="{py(1.9) + 71:.1f}"><tspan class="cn c6">6</tspan> tiered KV outside the chip:</text><text class="nt" x="{px(225) + 8:.1f}" y="{py(1.9) + 88:.1f}">moves any point, not a point</text></g>')
    by = {p["id"]: p for p in pts}
    # arrows from an INV-08 point to the INV-20 point of the same design
    for a, b, cls in (("sramhbm08", "spd20", 3), ("hbm408", "cap20", 4)):
        pa, pb = by[a], by[b]
        s.append(f'<line class="corr" data-class="{cls}" data-from="{a}" data-to="{b}" x1="{px(pa["lat"]):.1f}" y1="{py(pa["cost"]):.1f}" x2="{px(pb["lat"]):.1f}" y2="{py(pb["cost"]):.1f}" marker-end="url(#ap-arr)"/>')
    for p in pts:
        x, y = px(p["lat"]), py(p["cost"])
        s.append(f'<g class="mk {"solid" if p["solid"] else "hollow"} {CLS_CLASS[p["cls"]]}" data-class="{p["cls"]}" data-id="{p["id"]}" data-src="{p["src"]}" data-cost="{p["cost"]:.6f}" data-lat="{p["lat"]:.4f}" transform="translate({x:.1f} {y:.1f})">'
                 f'<title>{escape(p["name"])}: {p["src"]}, ${calc(f"{p['cost']:.3f}", "cost per successful task, " + (M20 if p["src"] == "INV-20" else M8))} per successful task, task latency {calc(f"{p['lat']:.0f}", "task latency p50, " + (M20 if p["src"] == "INV-20" else M8))} s</title><circle r="11"/><text y="4.5" text-anchor="middle">{p["cls"]}</text></g>')
        short = {"b20008": "B200", "h10008": "H100"}.get(p["id"])
        if short:
            s.append(f'<text class="mlab" data-class="{p["cls"]}" x="{x:.1f}" y="{y + 25:.1f}" text-anchor="middle">{short}</text>')
    s.append("</svg>")
    return "".join(s)


def map_legend():
    pts = {p["id"]: p for p in points()}
    p20 = D("70b")["presets"][PRESET]
    lines = {
        1: f'SRAM-first: {escape(pts["sramonly08"]["name"])}; {n(pts["sramonly08"]["devices"], 0, M8)} devices, {usd(pts["sramonly08"]["cost"], 2)} a task (INV-08).',
        2: 'Hard-wired to one model: no model in the lab, so no point.',
        3: f'Hybrid: SRAM weights with HBM for the KV. {usd(pts["spd20"]["cost"])} a task and {n(pts["spd20"]["lat"], 0, M20)} s with a measured capacity (INV-20); {usd(pts["sramhbm08"]["cost"], 2)} under the older probe (INV-08).',
        4: f'HBM capacity-first: {usd(pts["cap20"]["cost"])} a task and {n(pts["cap20"]["lat"], 0, M20)} s (INV-20); H100 {usd(pts["h10008"]["cost"], 2)} and B200 {usd(pts["b20008"]["cost"], 2)} (INV-08).',
        5: f'Large DRAM: only as KV memory beside SRAM weights, {usd(pts["sramlp08"]["cost"], 2)} a task (INV-08). No card with weights in DRAM.',
        6: 'Tiered KV: shifts a design along the cost axis, by 3.0% at the median for host memory (INV-08).',
    }
    host = J(M8)["kv_placement_effect"]["park-host"]["median"] - 1
    lines[6] = f'Tiered KV outside the chip: a shift of any design, by {pct(host, 1, M8)} in cost at the median for host memory (INV-08), not a point.'
    assert abs(p20["usd_speed"] / p20["usd_capacity"] - p20["cost_ratio"]) < 0.2, "INV-20 preset cost ratio no longer matches its two costs"
    return "".join(f'<li data-cap="{k}"><span class="cn {CLS_CLASS[k]}">{k}</span> {v}</li>' for k, v in lines.items())


# ----------------------------------------------------------------------------------------------------------------------
# One task, class by class
# ----------------------------------------------------------------------------------------------------------------------
TL_MAX = 300.0
TW, TL_L, TL_R, TBH, TGAP = 620, 200, 90, 24, 12


def tl_rows():
    """Rows of the task chart: (group, class, label, parts{model, queue, tool}, extra text or None, modelled)."""
    rows = []
    for system, label in (("sram-asic", "SRAM-first: {} SRAM chips"), ("h100", "HBM: {} H100"), ("b200", "HBM: {} B200")):
        r = row02(system)
        label = label.format(calc(str(r["devices"]), "devices of the system in " + I2))
        t = r["trace"]
        es = t["energy_split_j"]
        static = es["static_mean"] / (es["static_mean"] + es["dynamic_mean"])
        rows.append(dict(group="8b", cls=1 if system == "sram-asic" else 4, label=label, system=system, model=t["model_s"]["p50"], queue=t["queue_s"]["p50"], tool=t["tool_s"]["p50"],
                         kj=t["energy_j"]["p50"] / 1000, static=static, devices=r["devices"], idle_w=J(I2)["systems"][system]["idle_w"]))
    p = D("70b")["presets"][PRESET]
    for key, cls, label in (("speed", 3, "Hybrid: SRAM + HBM KV"), ("capacity", 4, "HBM: four stacks per chip")):
        sp = p["time_split_" + key + "_s"]
        rows.append(dict(group="70b", cls=cls, label=label, system=key, model=sp["prefill"] + sp["decode"], queue=sp["queue"], tool=sp["tool"], kj=None, static=None))
    return rows


def tl_svg():
    rows = tl_rows()
    groups = {"8b": "Llama-3-8B, assumed trace, every lever on, median task (INV-02)", "70b": "Llama-3-70B, measured trace, light load (INV-20)"}
    nm = [("none2", 2, "Hard-wired to one model: not modelled"), ("none5", 5, "Large DRAM: partly modelled, as the KV tier only"), ("none6", 6, "Tiered KV: the wait is unchanged, the KV leaves the chip")]
    x0, x1 = TL_L, TW - TL_R
    sc = (x1 - x0) / TL_MAX
    y = 8
    s = [f'<svg class="chart sbar aptl" id="ap-tl" data-x0="{x0}" data-x1="{x1}" data-max="{TL_MAX:g}" viewBox="0 0 {TW} {{HH}}" role="img" aria-label="One agent task, drawn for each class: model work, queueing and tool wait on a common seconds scale">']
    s.append(f'<defs><clipPath id="ap-tl-clip"><rect id="ap-tl-clip-r" x="0" y="0" width="{TW}" height="{{HH}}"/></clipPath>'
             '<pattern id="ap-hatch" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><rect width="6" height="6" class="hbg"/><line x1="0" y1="0" x2="0" y2="6" class="hln"/></pattern></defs>')
    for t in range(0, int(TL_MAX) + 1, 50):
        s.append(f'<line class="grid" x1="{x0 + t * sc:.1f}" x2="{x0 + t * sc:.1f}" y1="0" y2="{{AXY}}"/>')
    bars = []
    last_group = None
    for r in rows:
        if r["group"] != last_group:
            last_group = r["group"]
            s.append(f'<text class="gt" x="4" y="{y + 12}">{groups[r["group"]]}</text>')
            y += 22
        total = r["model"] + r["queue"] + r["tool"]
        label = f'<tspan class="cn {CLS_CLASS[r["cls"]]}">{r["cls"]}</tspan> {r["label"]}'
        s.append(f'<text class="rl" x="{x0 - 8}" y="{y + TBH / 2 + 4}" text-anchor="end">{label}</text>')
        xx = x0
        g = [f'<g class="tlrow" data-class="{r["cls"]}" data-system="{r["system"]}" data-model="{r["model"]:.4f}" data-queue="{r["queue"]:.4f}" data-tool="{r["tool"]:.4f}">']
        for key, cls, nm_ in (("model", "dec", "model work"), ("queue", "que", "queueing"), ("tool", "tool", "tool wait")):
            w = r[key] * sc
            g.append(f'<rect class="seg {cls}" x="{xx:.1f}" y="{y}" width="{max(w, 0.6):.1f}" height="{TBH}"><title>{nm_}: {calc(f"{r[key]:.1f}", "seconds of one part of a task, " + (I2 if r["group"] == "8b" else M20))} s</title></rect>')
            if r["static"] is not None and key == "tool":
                g.append(f'<rect class="seg stat" x="{xx:.1f}" y="{y + TBH - 7}" width="{w:.1f}" height="7"><title>static power drawn through the wait: {calc(f"{r['static'] * 100:.0f}", "static share of task energy, " + I2)}% of the task\'s energy</title></rect>')
            xx += w
        g.append("</g>")
        bars.append("".join(g))
        extra = f'{n(total, 0, "sum of the three parts")} s'
        s.append(f'<text class="val" x="{xx + 6:.1f}" y="{y + TBH / 2 + 4}">{extra}</text>')
        if r["kj"] is not None:
            s.append(f'<text class="sub" x="{x0}" y="{y + TBH + 11}">{calc(f"{r["kj"]:.1f}", "energy per task, " + I2)} kJ a task, {calc(f"{r["static"] * 100:.0f}", "static share of the task energy, " + I2)}% of it static power</text>')
            y += TBH + 22
        else:
            y += TBH + TGAP
    y += 6
    s.append(f'<text class="gt" x="4" y="{y + 12}">No model of the whole class in the lab</text>')
    y += 22
    for pid, cls, text in nm:
        s.append(f'<text class="rl" x="{x0 - 8}" y="{y + TBH / 2 + 4}" text-anchor="end"><tspan class="cn {CLS_CLASS[cls]}">{cls}</tspan> {text.split(":")[0]}</text>')
        s.append(f'<g class="tlrow none" data-class="{cls}"><rect class="nobar" x="{x0}" y="{y}" width="{x1 - x0}" height="{TBH}" rx="4"/><text class="nt" x="{x0 + 8}" y="{y + TBH / 2 + 4}">{text.split(": ", 1)[1]}</text></g>')
        y += TBH + TGAP
    axy = y
    for t in range(0, int(TL_MAX) + 1, 50):
        s.append(f'<text class="lab" x="{x0 + t * sc:.1f}" y="{axy + 14}" text-anchor="middle">{calc(str(t), "time axis tick")}</text>')
    s.append(f'<text class="lab ax" x="{(x0 + x1) / 2:.1f}" y="{axy + 32}" text-anchor="middle">seconds into the task</text>')
    s.append('<g clip-path="url(#ap-tl-clip)" id="ap-tl-bars">' + "".join(bars) + "</g>")
    s.append(f'<line id="ap-tl-now" class="cursor" x1="{x1}" x2="{x1}" y1="0" y2="{axy}"/>')
    hh = axy + 40
    s.append("</svg>")
    return "".join(s).replace("{HH}", str(hh)).replace("{AXY}", str(axy)), rows


def tl_figure():
    svg, rows = tl_svg()
    legend = ('<p class="legend sblegend"><span><span class="sw seg dec"></span> model work (prefill and decode)</span><span><span class="sw seg que"></span> queueing</span>'
              '<span><span class="sw seg tool"></span> tool wait</span><span><span class="sw seg stat"></span> static power drawn through the wait</span></p>')
    ctl = ('<div class="controls apctl" role="group" aria-label="Task chart controls"><button type="button" class="play" id="ap-tl-play" aria-pressed="false">Play</button>'
           '<button type="button" id="ap-tl-reset">Show all</button>'
           '<label class="sr" for="ap-tl-t">Seconds into the task</label><input type="range" id="ap-tl-t" min="0" max="1000" value="1000" aria-describedby="ap-tl-out"><output class="fcount" id="ap-tl-out" for="ap-tl-t"></output></div>')
    r2 = {r["system"]: r for r in rows if r["group"] == "8b"}
    src = (f'<p class="src">{tag("R4")} {blob(I2)}: median of each part of a task, Llama-3-8B, assumed trace, all levers on; INV-20 ({blob(M20)}): time split along the critical path, Llama-3-70B, measured trace, light load. '
           f'The tool wait is the same on every design in a group; the bar is the sum of the three medians.</p>')
    return (f'<figure class="fig"><figcaption><b>One agent task, one bar per class: model work, queueing and tool wait</b></figcaption>{ctl}'
            f'<div class="tw chartwrap" tabindex="0" role="region" aria-label="One agent task for each class, scrolls sideways on a narrow screen">{svg}</div>{legend}{src}</figure>'), rows


# ----------------------------------------------------------------------------------------------------------------------
# The six classes
# ----------------------------------------------------------------------------------------------------------------------
JT = '<span class="jt">judgement</span>'


def classes():
    p = D("70b")["presets"][PRESET]
    s20 = D("70b")["summary"]
    s20_8 = D("8b")["summary"]
    f08 = J(M8)
    host, lp = f08["kv_placement_effect"]["park-host"], f08["kv_placement_effect"]["park-lpddr"]
    sram_only = row08("sram-only")
    hbm4 = row08("hbm-4")
    sram_h = row08("sram+hbm-kv")
    sram_l = row08("sram+lpddr-kv")
    r_sram, r_h100 = row02("sram-asic"), row02("h100")
    g_idle = gain_by_system("idle-gate")
    g_dis = gain_by_system("disagg")
    dis = latency_row("disagg")
    dis_lat = int(re.match(r"([+-]\d+)%", dis[0]).group(1))
    assert dis_lat < 0, "INV-06: disaggregation no longer loses task latency; the text needs rewording"
    cl = []

    # 1
    cl.append(dict(
        n=1, name="SRAM-first or wafer-scale", status="R4", head="modelled as many small SRAM chips; a wafer is not",
        opt="Speed for one user: every weight (and the KV) sits in on-chip SRAM, so a decoded token never waits for DRAM.",
        place=(f'On the new entrant\'s illustrative SRAM chip design (simulated) (Llama-3-8B, assumed trace, every lever on) a user decodes at {n(r_sram["tok_s_user_p50"], 0, I2)} tokens a second against {n(r_h100["tok_s_user_p50"], 0, I2)} on an H100 '
               f'({times(r_sram["tok_s_user_p50"] / r_h100["tok_s_user_p50"], 1, I2)}), yet a task costs {usd(r_sram["trace"]["usd_per_successful_task"], 3, I2)} against {usd(r_h100["trace"]["usd_per_successful_task"], 3, I2)} because '
               f'{n(r_sram["trace"]["tool_s"]["p50"], 0, I2)} s of its {n(r_sram["trace"]["latency_s"]["p50"], 0, I2)} s are tool waiting ({tag("R4")}, INV-02, {blob(I2)}). '
               f'At 70B with all weights and KV in SRAM over {n(sram_only["devices"], 0, M8)} chips the task cost {usd(sram_only["usd_per_task"], 2, M8)} against {usd(hbm4["usd_per_task"], 2, M8)} for the four-stack chip, {n(sram_only["latency_p50_s"], 0, M8)} s against {n(hbm4["latency_p50_s"], 0, M8)} s ({tag("R4")}, INV-08, older capacity probe; the write-up calls the SRAM result a floor, because the simulator does not overlap pipeline stages).'),
        need=(f'In the lab\'s map the faster design is dearer in every cell, and for short interactive turns of a 70B model, where a person waits for the first token, it is cheaper ({entrant.fx(entrant.facts24()["f10"]["cost_ratio"])} the cost, INV-24, an assumed 10 s for a first call); so it wins where someone is waiting: the break-even value of time is {crossover.dol(s20["v_star_min"])} to {crossover.dol(s20["v_star_max"])} an hour at 70B (INV-20). '
              f'It needs its cluster kept full ({n(s20["in_progress_speed_min"], 0)} to {n(s20["in_progress_speed_max"], 0)} sessions in progress, against {n(s20["in_progress_capacity_min"], 0)} to {n(s20["in_progress_capacity_max"], 0)} for the capacity-first chip) and low static power through waits: idle gating saves '
              f'{pct(g_idle["sram-asic"])} of a task\'s energy on the SRAM chip and {pct(g_idle["h100"])} on an H100 (INV-06); the one GPU measured, an L4, idled at {quote(MD4, "28.8 to 32.9 W")} with the model loaded (INV-04b). {JT}'),
        no=("A wafer-scale part: the lab's family is many 1 GiB chips on a chip-to-chip link, so the on-wafer fabric, defect handling and power delivery are not modelled. Pipeline overlap is only partly tested (INV-10, INV-18). "
            "A wafer holding several models, or weights streamed in from outside, is not modelled."),
    ))
    # 2
    cl.append(dict(
        n=2, name="Model-specific or hard-wired", status=None, head="no device model in the lab",
        opt="The lowest energy and latency for one model family, by fixing it in silicon.",
        place=("The lab has no model of a device fixed to one model: its cost model takes the model's weights and KV as inputs, and no result here prices a fixed model's lifetime. "
               f'The nearest evidence is on model change: INV-16 shrank the KV per token down to 1/16 of dense and the corrected result at one cell is that the speed-first design stays dearer ({blob(M20)}, correction table), '
               f'which says how much a change of model family could move the answer, not what a fixed device costs. {JT}'),
        need=("It would need the model to stay in use for the life of the part, and an answer to how often agent workloads change the model family; no result here measures either. " + JT),
        no="Everything about the class: a fixed-function device model, its tool-wait power, its life against model releases, and its cost per task.",
    ))
    # 3
    cl.append(dict(
        n=3, name="Hybrid split", status="R4", head="modelled in part: SRAM and HBM together, not different parts for prefill and decode",
        opt="Speed in decode from SRAM, with HBM kept for the context and KV, and prefill on a part built for it.",
        place=(f'The lab\'s speed-first design (SRAM weights over {n(p["chips_per_instance_speed"], 0)} chips per instance, KV in HBM) costs {usd(p["usd_speed"])} a task against {usd(p["usd_capacity"])} for capacity-first on the measured trace, '
               f'{times(p["cost_ratio"], 1)} dearer, and finishes the task {pct(1 - p["latency_ratio"])} sooner at light load ({tag("R4")}, INV-20). Over all {n(s20["cells"])} cells of the 70B map the gap is {times(s20["cost_ratio_min"], 1)} to {times(s20["cost_ratio_max"], 0)} dearer and the tasks are always faster. '
               f'Splitting prefill from decode on identical devices made the median agent task {calc(f"{-dis_lat}%", "INV-06 ranking row of disagg, " + S6)} slower ({tag("R4")}, INV-06, rank 23; the screen marks it not robust, because the sign changes in some scenarios).'),
        need=(f'To win on cost it must run its decode part nearly full of sessions and put prefill where the prefix cache is: the split lost on identical devices because agent calls reuse a long cached prefix. '
              f'A cost win also needs a price per hour far under the lab\'s rule: parity at {pct(s20["parity_price_fraction_min"])} to {pct(s20["parity_price_fraction_max"])} of it. {JT}'),
        no="Prefill on a different kind of device from decode (the lab splits identical devices only); a link between the two parts other than the lab's one preset; the HBM part's own cost and supply.",
    ))
    # 4
    cl.append(dict(
        n=4, name="HBM capacity-first", status="R4", head="modelled; the reference",
        opt="Cost per task: weights and KV in HBM, many sessions per chip, the GPU as the baseline.",
        place=(f'In the lab\'s map the four-stack capacity-first design is the cheaper one in all {n(s20["cost_capacity_wins"])} of {n(s20["cells"])} 70B cells and all {n(s20_8["cost_capacity_wins"])} 8B cells re-run, by {times(s20["cost_ratio_min"], 1)} to {times(s20["cost_ratio_max"], 0)} (INV-20, {tag("R4")}). '
               f'On the measured trace it costs {usd(p["usd_capacity"])} a task with {n(p["in_progress_capacity"], 0)} sessions in progress. Against an H100 and a B200 it was {usd(row08("hbm-4")["usd_per_task"], 3, M8)} against {usd(row08("h100")["usd_per_task"], 3, M8)} and {usd(row08("b200")["usd_per_task"], 3, M8)} '
               f'under INV-08\'s older probe; on the dense `agent` preset the corrected probe gives the four-stack chip {quote(MD19, "$0.0554")} and the B200 {quote(MD19, "$0.0613")} a task, within seed noise (INV-19). The lead does not hold for short interactive turns of a 70B model, where capacity-first cannot meet a 2 s first token and speed-first costs {entrant.fx(entrant.facts24()["f10"]["cost_ratio"])} (INV-24, {tag("R4")}).'),
        need=(f'The cost lead rests on an assumed price rule and reverses when DRAM cost doubles ({quote(MD8, "it reverses when DRAM cost doubles")}, INV-08); to hold it, a design needs the most sessions per chip that meet the latency target, '
              f'which is set by HBM capacity for KV. {JT}'),
        no="Real HBM prices and supply; a GPU baseline measured at agent scale (the lab has one small GPU, an L4, for mechanisms only, INV-04b); the price per hour is a rule, not a quote.",
    ))
    # 5
    cl.append(dict(
        n=5, name="Large-DRAM capacity-first", status="R4", head="partly: LPDDR as a KV tier, not as the weight store",
        opt="Memory per card: LPDDR or stacked DRAM in the hundreds of gigabytes, KV pools shared over CXL or similar.",
        place=(f'The lab\'s device family has an LPDDR5X pool of {quote(MD8, "64 GB, 0.6 TB/s")} against {quote(MD8, "96 GB, 4.8 TB/s")} for four HBM stacks (INV-08), used for KV beside SRAM weights: {usd(sram_l["usd_per_task"], 2, M8)} a task against {usd(sram_h["usd_per_task"], 2, M8)} with HBM for the KV on the measured trace ({tag("R4")}). '
               f'As a local parking tier it changed cost by a median {pct(lp["median"] - 1, 1, M8)} over {n(lp["pairs"], 0, M8)} matched pairs.'),
        need=(f'Its bandwidth per chip is one eighth of four HBM stacks ({calc("0.6", MD8)} against {calc("4.8", MD8)} TB/s), so it must win by holding many sessions per card and by the KV tier, not by speed. {JT}'),
        no="A card with the weights in LPDDR; stacked DRAM; a CXL pool and its latency; the pool's price (the lab's price rule has one LPDDR term and no source)."))
    # 6
    cl.append(dict(
        n=6, name="Tiered KV outside the accelerator", status="R4", head="modelled to host memory and LPDDR; DPU-attached and storage tiers are not",
        opt="Parked context leaves the chip during a tool wait, so a chip serves more sessions than its memory holds.",
        place=(f'Parking the KV to host memory over PCIe Gen5 changed cost per task by a median {pct(host["median"] - 1, 1, M8)} ({n(host["pairs"], 0, M8)} matched pairs, range {pct(host["min"] - 1, 0, M8)} to {pct(host["max"] - 1, 0, M8)}; {tag("R4")}, INV-08). '
               f'On the measured trace, pinning the KV across waits gave {quote(MD2, "pinning gives only -20% while swapping gives -51%")} in task latency (INV-02), and the swap lever is not robust across INV-06\'s cells.'),
        need=(f'The resume must be cheaper than recomputing the prefix: {quote(MD2, "171 of 289 kept contexts were dropped to make room")} on 70B with four H100s, so most resumes recomputed. A faster tier helps only if the wait is long and the context is large. {JT}'),
        no="A DPU-attached tier or storage; link contention (the lab gives each chip its own link and unlimited host memory); the tier's cost and power; park-and-resume measured on a board (REQ-INV not yet run)."))
    return cl


# ----------------------------------------------------------------------------------------------------------------------
# What to ask a vendor
# ----------------------------------------------------------------------------------------------------------------------
def questions():
    s20 = D("70b")["summary"]
    shapes = D("70b")["shape"]
    coding, reason = shapes[0], shapes[-1]
    h100, sram = row02("h100"), row02("sram-asic")
    ten = lambda r: r["devices"] * J(I2)["systems"][r["system"]]["idle_w"] * 10 / 1000       # noqa: E731  kJ over a 10 s wait
    host = J(M8)["kv_placement_effect"]["park-host"]["median"] - 1
    eff = J(I2)["effects"]["llama3-8b|h100|agent"]["prefix"]["trace.usd_per_success"]
    g = gain_by_system("idle-gate")
    return [
        ("Sessions in flight behind the cost per task?",
         f'Speed-first cost holds at {n(s20["in_progress_speed_min"], 0)} to {n(s20["in_progress_speed_max"], 0)}; capacity-first held {n(s20["in_progress_capacity_min"], 0)} to {n(s20["in_progress_capacity_max"], 0)} (R4, INV-20).'),
        ("Which workload shape does the claim assume?",
         f'The gap is {times(coding["cost_ratio_min"], 1)} to {times(coding["cost_ratio_max"], 1)} in the coding corner, {times(reason["cost_ratio_min"], 0)} to {times(reason["cost_ratio_max"], 0)} in the reasoning corner (R4, INV-20).'),
        ("Power during a 10 s tool wait?",
         f'{n(ten(sram), 1, I2)} kJ on {sram["devices"]} SRAM chips, {n(ten(h100), 1, I2)} kJ on {h100["devices"]} H100 (assumed idle watts); gating saves {pct(g["sram-asic"])} and {pct(g["h100"])} of task energy (R4: INV-02, INV-06).'),
        ("Where does parked KV live, and what does resume cost?",
         f'Host memory added a median {pct(host, 1, M8)} to cost; on 70B most resumes recomputed (R4: INV-08, INV-02).'),
        ("Is prefix reuse supported across tool waits?",
         f'{quote(MD3, "98.5%")} of interactive input is cached prefix (trace: INV-03); caching cut cost per task by {pct(-eff)} (R4: INV-02).'),
        ("Draft head or lookup drafter?",
         f'An n-gram lookup accepted {quote(MD4, "62%")}, cutting energy {quote(MD4, "25% to 33%")}; the draft-head prediction had the wrong sign (R1-GPU: INV-04b).'),
    ]


# ----------------------------------------------------------------------------------------------------------------------
# The page
# ----------------------------------------------------------------------------------------------------------------------
def class_drawer(c):
    st = tag(c["status"]) if c["status"] else '<span class="mtag rn">not modelled</span>'
    return (f'<details class="drawer classd" id="class-{c["n"]}"><summary><span class="cn {CLS_CLASS[c["n"]]}">{c["n"]}</span> <b>{escape(c["name"])}</b> {st} <span class="chead">{escape(c["head"])}</span></summary>'
            f'<dl class="rec"><dt>What it optimises</dt><dd>{c["opt"]}</dd><dt>Where the lab puts it</dt><dd>{c["place"]}</dd>'
            f'<dt>What it needs to win on agent work</dt><dd>{c["need"]}</dd><dt>What the lab has not tested</dt><dd>{c["no"]}</dd></dl></details>')


def question_cards():
    items = "".join(f'<li class="lcard qcard"><b>{escape(q)}</b><span class="lshort">{a}</span></li>' for q, a in questions())
    return f'<ul class="lgrid qgrid">{items}</ul>'


def method_drawer():
    f08 = J(M8)
    return (f'<details class="drawer" id="method-approaches"><summary>How the classes were placed, and what the page does not claim</summary>'
            f'<p><b>Classes, not companies.</b> A class is a design bet (where the weights and the KV live, and what the chip is built to be fast at). The lab models a device family, not any real part: its numbers describe the bet under the lab\'s assumptions, and no real product is placed.</p>'
            f'<p><b>Two sets of markers.</b> Solid markers come from INV-20 ({blob(M20)}): both designs scored with INV-19\'s bracketing capacity probe, two seeds, task latency at light load. '
            f'Hollow markers come from INV-08 ({blob(M8)}): one seed, the older probe, which INV-19 found overstated the cost of some designs, and task latency at the probe\'s load. '
            f'Compare markers within one set; the arrows join the two readings of the same design. {tag("R4")}</p>'
            f'<p><b>Judgement.</b> A line marked judgement is the page\'s reading of the lab\'s numbers, not a result. The lab\'s cost rests on an assumed price per hour for every device ({quote(MD8, "an assumption, no source")}), '
            f'the workload is one author\'s coding agent plus assumed traces, and nothing here was measured on a chip or at agent scale on a GPU ({tag("R4")}).</p>'
            f'<p><b>Sources.</b> {blob(M20)}, {blob(M8)}, {blob(I2)}, {blob(S6)}, {blob(MD2)}, {blob(MD4)}, {blob(MD3)}, {blob(MD19)}.</p></details>')


def body():
    p = D("70b")["presets"][PRESET]
    cls = classes()
    fig_map = (f'<figure class="fig"><figcaption><b>Where each class of bet lands (Llama-3-70B, measured trace)</b></figcaption>'
               f'<div class="controls apctl" role="group" aria-label="Map reveal controls"><button type="button" class="play" id="ap-play" aria-pressed="false">Play</button><button type="button" id="ap-step">Step</button><button type="button" id="ap-all">Show all</button>'
               f'<span class="fcount" id="ap-count">6 of 6 classes shown</span></div>'
               f'<div class="tw chartwrap" tabindex="0" role="region" aria-label="Map of the field, scrolls sideways on a narrow screen">{map_svg()}</div>'
               f'<ol class="apleg" id="ap-leg">{map_legend()}</ol>'
               f'<p class="legend xleg"><span><span class="sw mks"></span> solid: INV-20, measured capacity, light-load latency</span><span><span class="sw mkh"></span> hollow: INV-08, older capacity probe, latency at the probe load</span><span><span class="sw arr"></span> the same design, re-measured</span></p>'
               f'<p class="src">{tag("R4")} cost per successful task and task latency p50 from {blob(M20)} and {blob(M8)}; the measured trace, Llama-3-70B. Nothing was measured on a chip.</p></figure>')
    fig_tl, rows = tl_figure()
    hero = ('<section class="hero lhero" id="top"><div class="wrap"><p class="kicker"><a href="/#architect">Design decisions</a> 3, 4, 6, 8, 12</p>'
            '<h1>Approaches in the field</h1>'
            '<p class="lead">Six classes of design bet for agentic inference, placed on this lab\'s own simulated results. Classes, not companies; where the lab has no model, the page says so.</p>'
            '<nav class="lnav" aria-label="Other pages"><a href="/levers/speed-vs-capacity">Speed-first or capacity-first →</a><a href="/proposals">Systems to build →</a></nav></div></section>')
    sec_map = (f'<section id="map"><div class="wrap"><h2>1. The field on one map</h2>'
               f'<p>Each class sits where the lab\'s simulations put it. {n(sum(1 for c in cls if c["status"] and "partly" not in c["head"] and "in part" not in c["head"]), 0, "count of classes with a model, from the class list")} have a model, '
               f'{n(sum(1 for c in cls if c["status"] and ("partly" in c["head"] or "in part" in c["head"])), 0, "count of classes with a partial model, from the class list")} have part of one, and one has none.</p>{fig_map}</div></section>')
    shares8 = [r["tool"] / (r["model"] + r["queue"] + r["tool"]) for r in rows if r["group"] == "8b"]
    shares70 = [r["tool"] / (r["model"] + r["queue"] + r["tool"]) for r in rows if r["group"] == "70b"]
    sec_tl = (f'<section id="task"><div class="wrap"><h2>2. One task, six bets</h2>'
              f'<p>Waiting is {pct(min(shares8))} to {pct(max(shares8))} of the 8B task and {pct(min(shares70))} to {pct(max(shares70))} of the 70B measured-trace task. Faster model work shortens only the rest, while idle power runs through every wait.</p>{fig_tl}</div></section>')
    sec_cl = (f'<section id="classes"><div class="wrap"><h2>3. The six classes</h2><p>Each class: what it optimises, where the lab places it, what it needs, what is untested.</p>'
              + "".join(class_drawer(c) for c in cls) + refs.panel_drawer("approaches") + '</div></section>')
    sec_q = (f'<section id="ask"><div class="wrap"><h2>4. What to ask a vendor</h2><p>Each question comes with the lab result that makes it matter.</p>{question_cards()}{method_drawer()}</div></section>')
    html = hero + sec_map + sec_tl + sec_cl + sec_q
    check_map(html)
    arch.PARTS.append(("approaches page", html))
    return html


def check_map(html):
    """Assert that the SVGs drew what the JSON says: every marker's cost and latency, every bar's three parts."""
    seen = 0
    pts = {p["id"]: p for p in points()}
    for m in re.finditer(r'<g class="mk [^"]*" data-class="(\d)" data-id="([^"]+)" data-src="([^"]+)" data-cost="([^"]+)" data-lat="([^"]+)"', html):
        cls, pid, src, cost, lat = m.groups()
        p = pts[pid]
        assert int(cls) == p["cls"] and src == p["src"] and abs(float(cost) - p["cost"]) < 1e-5 and abs(float(lat) - p["lat"]) < 1e-3, f"approaches map: marker {pid} differs from its JSON"
        seen += 1
    assert seen == len(pts), f"approaches map: {seen} markers drawn, {len(pts)} expected"
    rows = {(r["group"], r["system"]): r for r in tl_rows()}
    got = 0
    for m in re.finditer(r'<g class="tlrow" data-class="(\d)" data-system="([^"]+)" data-model="([^"]+)" data-queue="([^"]+)" data-tool="([^"]+)"', html):
        cls, system, a, b, c = m.groups()
        r = next(r for r in tl_rows() if r["system"] == system and r["cls"] == int(cls))
        assert abs(float(a) - r["model"]) < 1e-3 and abs(float(b) - r["queue"]) < 1e-3 and abs(float(c) - r["tool"]) < 1e-3, f"approaches task chart: row {system} differs from its JSON"
        got += 1
    assert got == len(tl_rows()), f"approaches task chart: {got} rows drawn, {len(tl_rows())} expected"


def entry():
    return ("Approaches in the field: Inference Architecture Lab",
            "Six classes of design bet for agentic inference, compared without naming companies and placed on the lab's own simulated results: a map, one task drawn for each class, and six questions to ask a vendor.",
            body(), False)
