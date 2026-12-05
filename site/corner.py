"""The coding-corner section of /levers/speed-vs-capacity (INV-21): the coding column under two pipeline models, other model shapes, the KV ladder.

Reads results/investigation/inv21_coding_corner.json only (written by scripts/inv21_coding_corner.py from the simulator's
examples/coding_corner.json). Every number is formatted through arch.calc so the build's number trace covers it. The sentences are written
for the result recorded in the JSON: `facts()` asserts what they assume (no cost crossover), and the build fails otherwise.
"""
import math
from html import escape

import arch
from arch import J, blob, calc, tag
from mdlite import table_html

INV = "results/investigation"
M21 = f"{INV}/inv21_coding_corner.json"
MD21 = f"{INV}/inv21_coding_corner.md"
WHY = "from " + M21
T_LABEL = {0.0: "coding shape, 309 to 1", 0.2: "next shape, 99 to 1"}


def n(v, nd=0):
    return calc(f"{v:,.{nd}f}", WHY)


def times(v, nd=None):
    nd = (1 if v < 10 else 0) if nd is None else nd
    return calc(f"{v:,.{nd}f}x", "ratio of two costs in " + M21)


def pct(v, nd=0):
    return calc(f"{v * 100:.{nd}f}%", WHY)


def usd(v):
    return calc(f"${v:.4f}" if v < 0.1 else f"${v:.3f}" if v < 10 else f"${v:,.1f}", "cost per successful task, " + M21)


def facts():
    o = J(M21)
    assert not o["any_cost_crossover"], "INV-21: a bracket now favours the speed-first design on cost; the section is written for 'no crossover' and needs rewording"
    return o


def finding(o):
    c0, c1 = o["columns"]["0.0"], o["columns"]["0.2"]
    head = (f'Under the per-stage pipeline model the speed-first design costs {times(c0["stage_min"])} to {times(c0["stage_max"])} the capacity-first design per task in the coding column '
            f'({times(c1["stage_min"])} to {times(c1["stage_max"])} at 99 to 1), not the {times(c0["instance_min"])} to {times(c0["instance_max"])} of the map\'s model: the coding corner is not near parity.')
    detail = (f'Per cell, the geometric mean over two seeds. The per-stage reading is used for the coding corner because it simulates each pipeline stage as a server, so the sessions in progress at the target are '
              f'simulated rather than assumed to fill the pipeline.</p><p>The per-stage model holds {n(c0["in_progress_stage_over_instance_min"], 2)} to {n(c0["in_progress_stage_over_instance_max"], 2)} '
              f'of the sessions the map\'s model holds at the same target, with the busiest stage {pct(c0["stage_busy_min"])} to {pct(c0["stage_busy_max"])} busy: no stage is saturated and no KV is blocked, '
              f'the 90% latency target binds first. No cell and no seed of either column favours the speed-first design in either model.')
    method = (f'Speed-first run with the per-stage pipeline of INV-18 and bracketed with INV-19\'s probe (a measured run on each side of the largest session count that meets the 90% target; '
              f'ceiling {n(o["meta"]["stage_n_max"])} sessions); capacity-first is INV-20\'s bracket of the same cell and seed. {n(o["n_stage_brackets"])} brackets for Llama-3-70B; seeds 1 and 2.')
    caveat = (f'{n(o["n_stage_open"])} of the {n(o["n_stage_brackets"])} per-stage brackets met the target at the ceiling, so their ratios are upper bounds. The map\'s other four shape columns were not re-run with the per-stage model, '
              f'so the map itself still draws the instance model.')
    return (f'<div class="finding"><h3>{escape(head)}</h3><p>{detail}</p>'
            f'<p class="src"><b>Method.</b> {tag("R4")} {method}</p><p class="caveat"><b>Caveat.</b> {caveat}</p></div>')


def chart(o):
    shares = sorted({c["share"] for c in o["stage_cells"] if c["t"] == 0.0})
    cells = {(c["t"], c["share"]): c for c in o["stage_cells"]}
    W, H, L, T, B = 640, 280, 54, 28, 44
    lo, hi = 1.0, 12.0
    y = lambda v: T + (H - T - B) * (1 - math.log(v / lo) / math.log(hi / lo))  # noqa: E731
    gw = (W - L - 12) / len(shares)
    s = [f'<svg class="chart" viewBox="0 0 {W} {H}" role="img" aria-label="Coding shape, speed-first cost over capacity-first cost by tool share, under the per-stage model and the map\'s instance model, log scale">']
    for v in (1, 2, 4, 8):
        s.append(f'<line x1="{L}" x2="{W - 8}" y1="{y(v):.1f}" y2="{y(v):.1f}" stroke="var(--line)" stroke-width="{2 if v == 1 else 1}"/>'
                 f'<text class="lab" x="{L - 6}" y="{y(v) + 4:.1f}" text-anchor="end">{v}x</text>')
    s.append(f'<text class="ptitle" x="{L}" y="16">Speed-first cost over capacity-first cost, coding shape (309 to 1); 1x is parity</text>')
    for i, sh in enumerate(shares):
        c = cells[(0.0, sh)]
        cx = L + gw * (i + 0.5)
        for dx, key, col, lab in ((-14, "ratio_stage", "var(--c-warn)", "per-stage"), (14, "ratio_instance", "var(--c-c)", "map")):
            v = c[key]
            top = y(v)
            s.append(f'<rect x="{cx + dx - 11:.1f}" y="{top:.1f}" width="22" height="{y(1) - top:.1f}" fill="{col}"><title>{lab} model, {int(round(sh * 100))}% tool share: {v:.1f}x</title></rect>'
                     f'<text class="val" x="{cx + dx:.1f}" y="{top - 4:.1f}" text-anchor="middle">{calc(f"{v:.1f}", WHY)}</text>')
        s.append(f'<text class="lab" x="{cx:.1f}" y="{H - 26}" text-anchor="middle">{int(round(sh * 100))}%</text>')
    s.append(f'<text class="lab" x="{L + (W - L) / 2:.1f}" y="{H - 8}" text-anchor="middle">tool share of task time</text></svg>')
    legend = '<span><span class="sw" style="background:var(--c-warn)"></span> per-stage model</span> <span><span class="sw" style="background:var(--c-c)"></span> map\'s instance model</span>'
    return (f'<figure class="fig"><figcaption><b>The coding column in two pipeline models (Llama-3-70B, mean of two seeds)</b></figcaption>'
            f'<div class="tw chartwrap" tabindex="0" role="region" aria-label="Coding column in two pipeline models, scrolls sideways on a narrow screen">{"".join(s)}</div><p class="legend">{legend}</p>'
            f'<p class="src">{tag("R4")} {blob(M21)}; the bar at 90% is an upper bound (the speed-first bracket did not close).</p></figure>')


def stage_table(o):
    rows = []
    for c in o["stage_cells"]:
        up = lambda f: "at most " if f else ""  # noqa: E731
        rows.append([T_LABEL[c["t"]], pct(c["share"]), up(c["open_stage"]) + times(c["ratio_stage"]), up(c["open_instance"]) + times(c["ratio_instance"]),
                     f'{n(c["in_progress_stage"])} / {n(c["in_progress_instance"])} / {n(c["in_progress_capacity"])}', pct(c["stage_busy"]), n(c["mb_in_flight"])])
    return table_html(["Shape", "Tool share", "Cost ratio, per-stage model", "Cost ratio, map's model", "Sessions in progress: per-stage / map's / capacity-first", "Busiest stage busy", "Micro-batches in flight (of 40)"], rows,
                      "Coding column in both pipeline models")


def shape_table(o):
    rows = []
    for r in o["shapes"]:
        note = ("does not fit: needs over 640 chips" if r["status_speed"] == "not_fitted" else "")
        if r["status_capacity"] == "no-pass":
            note = (note + "; " if note else "") + "capacity-first misses the target at 4 sessions"
        up = "at most " if r["status_speed"] == "unbracketed" else ""
        rows.append([r["label"], T_LABEL[r["t"]], pct(r["share"]), usd(r["cost_capacity"]) if r["cost_capacity"] else "none", usd(r["cost_speed"]) if r["cost_speed"] else "none",
                     (up + times(r["ratio"])) if r["ratio"] else "n/a", note])
    return table_html(["Model shape", "Input to output", "Tool share", "Cost, capacity-first", "Cost, speed-first", "Ratio", "Note"], rows, "Other model shapes at the coding column")


def ladder_table(o):
    rows = [[f'{r["kv_scale"]:g}', usd(r["cost_capacity"]), ("" if r["closed"] else "up to ") + usd(r["cost_speed"]), ("" if r["closed"] else "at most ") + times(r["ratio"]),
             ("" if r["closed_inv20"] else "at most ") + times(r["ratio_inv20"]), n(r["ceiling"])] for r in o["ladder"]]
    return table_html(["KV per token, fraction of dense", "Cost, capacity-first", "Cost, speed-first", "Ratio now", "Ratio in INV-20", "Ceiling (sessions)"], rows, "KV ladder, one cell, higher ceiling")


def shape_text(o):
    sh = [r for r in o["shapes"] if r["shape"] == "moe-gqa" and r["ratio"]]
    mla = [r for r in o["shapes"] if r["shape"] == "moe-mla"]
    fit = [r for r in mla if r["status_speed"] == "not_fitted"]
    lad = o["ladder"]
    lo, hi = min(r["ratio"] for r in lad), max(r["ratio"] for r in lad)
    return (f'<p>Mixtral-8x22B shape (39B active): the speed-first design costs {times(min(r["ratio"] for r in sh))} to {times(max(r["ratio"] for r in sh))} the capacity-first cost at the two shapes and three tool shares '
            f'(seed 1), above the dense model\'s {times(o["columns"]["0.0"]["instance_min"])} at the same cells in the map\'s model. DeepSeek-V3 shape (latent attention): the speed-first design does not fit in {n(len(fit))} of {n(len(mla))} cells '
            f'(it needs over 640 chips), so no ratio exists; the capacity-first design costs {usd(min(r["cost_capacity"] for r in mla if r["cost_capacity"]))} to {usd(max(r["cost_capacity"] for r in mla if r["cost_capacity"]))} a task where it meets the target at all.</p>'
            f'<p>KV ladder (shape t = 0, 90% tool share, seed 1): with a higher ceiling the ratio is {times(lo)} to {times(hi)} from full KV to 1/16 of dense; '
            f'{n(sum(1 for r in lad if not r["closed"]))} of {n(len(lad))} speed-first brackets remain open.</p>')


def section(num):
    o = facts()
    c0 = o["columns"]["0.0"]
    title = f'The coding corner is not near parity: the per-stage model puts the speed-first design at {times(c0["stage_min"])} to {times(c0["stage_max"])} the cost'
    return (f'<section id="corner" class="keysec"><div class="wrap"><h2>{num}. {title}</h2>{finding(o)}{chart(o)}'
            f'<h3>Cell by cell, both pipeline models</h3><p>The map\'s instance model charges every pipeline stage for the whole step; the per-stage model simulates each stage.</p>{stage_table(o)}'
            f'<h3>Other model shapes and the KV ladder</h3>{shape_text(o)}{shape_table(o)}<h3>The KV ladder</h3>{ladder_table(o)}'
            f'<p class="src">Write-up: {blob(MD21)}.</p></div></section>')
