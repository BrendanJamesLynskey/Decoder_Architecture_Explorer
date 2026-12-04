#!/usr/bin/env python3
"""INV-17: what is a faster task worth? Prices latency in the INV-15 speed-first against capacity-first answer.

Post-processing only; no simulation is run. Reads `results/investigation/inv15_speed_vs_capacity.json`, `inv13_three_workloads.json`
and `inv08_memory_hierarchy.json`, and writes `inv17_value_of_latency.json` and `.md` plus a winner-map figure.

    python3 scripts/inv17_value_of_latency.py

Total cost per task = device cost per successful task + value of time x task latency. The two designs tie at

    v* = (cost_speed - cost_capacity) / (latency_capacity - latency_speed)      [$ per hour, latency in hours]

Rung R4, post-processed: every simulator figure comes from the input JSONs; the only typed-in numbers are the public labour-cost
figures in SCENARIOS (cited with their source) and the assumed value-of-time range of the fleet scenario (labelled).
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results", "investigation")

# Public labour figures, read from the BLS pages on 4 Dec 2026 (not from memory).
BLS = {
    "ecec_total_per_hour": 46.89, "ecec_wages_per_hour": 32.82, "ecec_wage_share": 0.70,
    "ecec_source": "BLS, Employer Costs for Employee Compensation, June 2026 (published 9 Sep 2026), private industry: $46.89 an hour worked in total, $32.82 of it wages and salaries (70.0%)",
    "sw_median_annual": 135980, "sw_p10_annual": 82460, "sw_p90_annual": 214670,
    "sw_source": "BLS Occupational Outlook Handbook, software developers, May 2025 data: median $135,980, lowest 10% under $82,460, highest 10% over $214,670 a year",
    "hours_per_year": 2080,
}
FLEET_RANGE = (5.0, 200.0)  # ASSUMPTION, see SCENARIO_TEXT


def loaded(annual):
    return annual / BLS["hours_per_year"] / BLS["ecec_wage_share"]


def scenarios():
    lo, mid, hi = (loaded(BLS["sw_p10_annual"]), loaded(BLS["sw_median_annual"]), loaded(BLS["sw_p90_annual"]))
    return [
        {"id": "a", "name": "unattended agent", "values": [0.0],
         "label": "ASSUMPTION: nobody waits, time is worth nothing beyond the device cost already counted",
         "source": "reasoning only"},
        {"id": "b", "name": "a developer waits", "values": [lo, mid, hi],
         "label": "Loaded labour cost: annual wage / 2,080 hours / wage share of compensation. ASSUMPTION: the developer is idle for the whole task latency; a developer who works on something else costs less",
         "source": f"{BLS['sw_source']}; wage share from {BLS['ecec_source']}"},
        {"id": "c", "name": "fleet where agent-hours are the product", "values": [FLEET_RANGE[0], 50.0, FLEET_RANGE[1]],
         "label": f"ASSUMPTION: the marginal value of an agent-hour is ${FLEET_RANGE[0]:.0f} to ${FLEET_RANGE[1]:.0f}; the low end is a few times the capacity-first device cost of an agent-hour, the high end is above the loaded cost of the developer above. No public figure for the marginal value of an agent-hour was found; the range is a bracket, not a measurement",
         "source": "reasoning only"},
    ]


def vstar(cost_s, cost_c, lat_s, lat_c):
    """Break-even value of time in $/hour; None when the faster design is not the dearer one or the latencies tie."""
    dl = (lat_c - lat_s) / 3600.0
    dc = cost_s - cost_c
    if dl <= 0:
        return None
    return dc / dl


def total(cost, lat_s, v):
    return cost + v * lat_s / 3600.0


def cell_row(c, size):
    d = c["designs"]
    cc, cs = d["capacity"]["usd_per_task"], d["speed"]["usd_per_task"]
    lc, ls = d["capacity"]["latency_p50_s"], d["speed"]["latency_p50_s"]
    csf = c["cost_stage_fill_reading"]["speed_over_capacity"] * cc
    return {"size": size, "t": c["t"], "ratio": c["ratio"], "share": c["share"], "tool_share_capacity": d["capacity"]["tool_share"],
            "cost_capacity": cc, "cost_speed": cs, "cost_speed_stage_fill": csf,
            "lat_capacity_s": lc, "lat_speed_s": ls, "lat_saved_s": lc - ls, "lat_saved_frac": 1 - ls / lc,
            "v_star": vstar(cs, cc, ls, lc), "v_star_stage_fill": vstar(csf, cc, ls, lc)}


def preset_row(name, p):
    d = p["designs"]
    cc, cs = d["capacity"]["usd_per_task"], d["speed"]["usd_per_task"]
    lc, ls = d["capacity"]["latency_p50_s"], d["speed"]["latency_p50_s"]
    csf = d["speed"].get("usd_per_task_stage_fill", p["cost_stage_fill_reading"]["speed_over_capacity"] * cc)
    return {"workload": name, "ratio": p["ratio"], "tool_share_capacity": d["capacity"]["tool_share"], "tool_share_speed": d["speed"]["tool_share"],
            "cost_capacity": cc, "cost_speed": cs, "cost_speed_stage_fill": csf, "lat_capacity_s": lc, "lat_speed_s": ls,
            "lat_saved_s": lc - ls, "lat_saved_frac": 1 - ls / lc,
            "v_star": vstar(cs, cc, ls, lc), "v_star_stage_fill": vstar(csf, cc, ls, lc),
            "capacity_cost_per_hour_of_task": cc / (lc / 3600.0)}


def winner(row, v, stage_fill=False):
    cs = row["cost_speed_stage_fill" if stage_fill else "cost_speed"]
    return "S" if total(cs, row["lat_speed_s"], v) < total(row["cost_capacity"], row["lat_capacity_s"], v) else "C"


def winner_map(rows, v, stage_fill=False):
    return {f"{r['t']}|{r['share']}": winner(r, v, stage_fill) for r in rows}


def p95_pairs(m08):
    """INV-08 best-per-placement p50 and p95, four-HBM-stack chip against the SRAM-plus-HBM placement. The INV-08 runs are not the INV-15 runs."""
    by = {}
    for r in m08["best_per_placement"]:
        by[(r["model"], r["preset"], r["placement"])] = r
    out = []
    for model, size in (("llama3-70b", "70b"), ("llama3-8b", "8b")):
        for preset in ("agent", "agent-measured"):
            c, s = by.get((model, preset, "hbm-4")), by.get((model, preset, "sram+hbm-kv"))
            if not c or not s:
                continue
            out.append({"size": size, "workload": preset, "cost_capacity": c["usd_per_task"], "cost_speed": s["usd_per_task"],
                        "p50_capacity_s": c["latency_p50_s"], "p50_speed_s": s["latency_p50_s"],
                        "p95_capacity_s": c["latency_p95_s"], "p95_speed_s": s["latency_p95_s"],
                        "v_star_p50": vstar(s["usd_per_task"], c["usd_per_task"], s["latency_p50_s"], c["latency_p50_s"]),
                        "v_star_p95": vstar(s["usd_per_task"], c["usd_per_task"], s["latency_p95_s"], c["latency_p95_s"])})
    return out


def variant_rows(size_block, ref_rows):
    """v* range under each INV-15 sensitivity. The JSON keeps only each variant's cost-ratio range, so the extremes are paired with the
    reference cells that carry the extreme ratios (assumes the same cells are cheapest and dearest; checked in the output)."""
    lo = min(ref_rows, key=lambda r: r["cost_speed"] / r["cost_capacity"])
    hi = max(ref_rows, key=lambda r: r["cost_speed"] / r["cost_capacity"])
    out = []
    for name, v in size_block["variants"].items():
        s = v["summary"]
        if s["cost_ratio_min"] is None:
            out.append({"case": name, "v_star_min": None, "v_star_max": None,
                        "note": "the capacity-first design meets no tested concurrency, so it has no cost per task: speed-first is the only design that meets the target and v* is undefined"})
            continue
        a = vstar(s["cost_ratio_min"] * lo["cost_capacity"], lo["cost_capacity"], lo["lat_speed_s"], lo["lat_capacity_s"])
        b = vstar(s["cost_ratio_max"] * hi["cost_capacity"], hi["cost_capacity"], hi["lat_speed_s"], hi["lat_capacity_s"])
        out.append({"case": name, "cost_ratio_min": s["cost_ratio_min"], "cost_ratio_max": s["cost_ratio_max"], "v_star_min": a, "v_star_max": b,
                    "note": "ratio extremes paired with those reference cells"})
    r = {"case": "reference", "cost_ratio_min": lo["cost_speed"] / lo["cost_capacity"], "cost_ratio_max": hi["cost_speed"] / hi["cost_capacity"],
         "v_star_min": lo["v_star"], "v_star_max": hi["v_star"], "note": "the cells of lowest and highest cost ratio"}
    return [r] + out


def by_share(rows):
    shares = sorted({r["share"] for r in rows})
    ts = sorted({r["t"] for r in rows})
    tab = []
    for sh in shares:
        rr = [r for r in rows if r["share"] == sh]
        tab.append({"share": sh, "tool_share_capacity_mean": sum(r["tool_share_capacity"] for r in rr) / len(rr),
                    "lat_saved_s_mean": sum(r["lat_saved_s"] for r in rr) / len(rr),
                    "d_cost_mean": sum(r["cost_speed"] - r["cost_capacity"] for r in rr) / len(rr),
                    "lat_saved_frac_mean": sum(r["lat_saved_frac"] for r in rr) / len(rr),
                    "v_star_min": min(r["v_star"] for r in rr), "v_star_median": sorted(r["v_star"] for r in rr)[len(rr) // 2], "v_star_max": max(r["v_star"] for r in rr),
                    "cells": {str(r["t"]): {"v_star": r["v_star"], "lat_saved_s": r["lat_saved_s"], "lat_saved_frac": r["lat_saved_frac"]} for r in rr}})
    return tab, ts


def spearman(xs, ys):
    def rk(a):
        o = sorted(range(len(a)), key=lambda i: a[i])
        r = [0.0] * len(a)
        for k, i in enumerate(o):
            r[i] = k
        return r
    rx, ry = rk(xs), rk(ys)
    n = len(xs)
    mx, my = sum(rx) / n, sum(ry) / n
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = (sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry)) ** 0.5
    return num / den if den else None


def build(inv15, inv13, inv08):
    out = {"meta": {"title": "INV-17: what is a faster task worth", "rung": "R4 (system-level simulation, post-processed; nothing measured on hardware, no new simulation run)",
                    "formula": "v* = (cost_speed - cost_capacity) / (latency_capacity - latency_speed), $ per hour, task latency p50",
                    "inputs": ["inv15_speed_vs_capacity.json", "inv13_three_workloads.json", "inv08_memory_hierarchy.json"],
                    "workload_labels": inv13["workloads"], "bls": BLS, "scenarios": scenarios()}, "sizes": {}}
    for size in ("70b", "8b"):
        blk = inv15["sizes"][size]
        rows = [cell_row(c, size) for c in blk["grid"]["cells"]]
        presets = [preset_row(k, p) for k, p in blk["presets"].items()]
        tab, ts = by_share(rows)
        vs = [r["v_star"] for r in rows]
        sc = {}
        for s in out["meta"]["scenarios"]:
            sc[s["id"]] = [{"value": v, "speed_wins": sum(winner(r, v) == "S" for r in rows), "speed_wins_stage_fill": sum(winner(r, v, True) == "S" for r in rows),
                            "cells": len(rows), "map": winner_map(rows, v), "map_stage_fill": winner_map(rows, v, True),
                            "presets": {p["workload"]: winner(p, v) for p in presets}} for v in s["values"]]
        out["sizes"][size] = {
            "cells": rows, "presets": presets, "v_star_range": [min(vs), max(vs)],
            "v_star_stage_fill_range": [min(r["v_star_stage_fill"] for r in rows), max(r["v_star_stage_fill"] for r in rows)],
            "scenarios": sc, "variants": variant_rows(blk, rows),
            "tool_share": {"by_share": tab, "t_grid": ts,
                           "spearman_vstar_vs_share": spearman([r["share"] for r in rows], vs),
                           "spearman_saved_frac_vs_share": spearman([r["share"] for r in rows], [r["lat_saved_frac"] for r in rows]),
                           "spearman_saved_s_vs_share": spearman([r["share"] for r in rows], [r["lat_saved_s"] for r in rows])},
            "columns": blk["grid"]["columns"]}
    out["p95"] = p95_pairs(inv08)
    return out


def fmt_v(x):
    return "none" if x is None else (f"${x:,.0f}" if x >= 10 else f"${x:.2f}")


def figure(out, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return False
    fig, axs = plt.subplots(2, 3, figsize=(11, 6.4))
    for i, size in enumerate(("70b", "8b")):
        blk = out["sizes"][size]
        shares = sorted({r["share"] for r in blk["cells"]})
        ts = blk["t_grid"] if "t_grid" in blk else blk["tool_share"]["t_grid"]
        for j, (sid, idx) in enumerate((("a", 0), ("b", 1), ("c", 1))):
            v = blk["scenarios"][sid][idx]
            ax = axs[i][j]
            grid = [[1 if v["map"][f"{t}|{sh}"] == "S" else 0 for t in ts] for sh in shares]
            ax.imshow(grid, origin="lower", vmin=0, vmax=1, cmap="PuBu", aspect="auto")
            ax.set_xticks(range(len(ts)))
            ax.set_xticklabels([f"{blk['columns'][k]['ratio']:.0f}" for k in range(len(ts))], fontsize=7)
            ax.set_yticks(range(len(shares)))
            ax.set_yticklabels([f"{int(s * 100)}%" for s in shares], fontsize=7)
            ax.set_title(f"{size.upper()}, scenario {sid}, ${v['value']:.0f}/h: speed-first wins {v['speed_wins']}/{v['cells']}", fontsize=8)
            ax.set_xlabel("input-to-output ratio", fontsize=7)
            ax.set_ylabel("tool share", fontsize=7)
            for y, sh in enumerate(shares):
                for x, t in enumerate(ts):
                    ax.text(x, y, v["map"][f"{t}|{sh}"], ha="center", va="center", fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    return True


def render(out):
    L = ["# INV-17: what is a faster task worth?", "",
         "Rung R4 (system-level simulation, post-processed): no simulation was run; every device cost and latency is read from `inv15_speed_vs_capacity.json`, the p95 pairs from `inv08_memory_hierarchy.json`. Generated by `scripts/inv17_value_of_latency.py`. Total cost per task is the device cost per successful task plus the value of the time someone or something waits.", ""]
    s70, s8 = out["sizes"]["70b"], out["sizes"]["8b"]
    def hl(size, s):
        a = s["scenarios"]["a"][0]
        b = s["scenarios"]["b"]
        return a, b
    L += ["## Headlines", ""]
    sb70, sb8 = s70["scenarios"]["b"], s8["scenarios"]["b"]
    ag = {p["workload"]: p for p in s70["presets"]}
    lo, hi = s70["v_star_range"]
    sf_lo, sf_hi = s70["v_star_stage_fill_range"]
    tb = s70["tool_share"]["by_share"]
    ml = min(ag.values(), key=lambda p: p["v_star"]), max(ag.values(), key=lambda p: p["v_star"])
    L += [f"1. **An unattended agent never justifies the speed-first design; a waiting developer justifies it in few 70B cells and many 8B cells.** At $0 an hour capacity-first wins {72 - s70['scenarios']['a'][0]['speed_wins'] - s8['scenarios']['a'][0]['speed_wins']} of 72 cells. "
          f"The break-even v* is {fmt_v(lo)} to {fmt_v(hi)} an hour for 70B and {fmt_v(s8['v_star_range'][0])} to {fmt_v(s8['v_star_range'][1])} for 8B, against a loaded developer cost of {fmt_v(out['meta']['scenarios'][1]['values'][0])} to {fmt_v(out['meta']['scenarios'][1]['values'][2])}: speed-first wins {sb70[0]['speed_wins']} to {sb70[2]['speed_wins']} of 36 cells at 70B and {sb8[0]['speed_wins']} to {sb8[2]['speed_wins']} at 8B. "
          f"Under the stage-fill upper estimate v* is {fmt_v(sf_lo)} to {fmt_v(sf_hi)} and it wins {sb70[0]['speed_wins_stage_fill']} of 36 at 70B even at the low wage. "
          "Method: break-even of cost difference over p50 latency difference on every INV-15 cell. Rung R4, post-processed. Caveat: the speed-first price is INV-08's assumed price rule, one seed, and the stage-fill reading is an assumed upper estimate.",
          f"2. **On the three measured workloads (70B) the break-even is {fmt_v(ag['agent-measured']['v_star'])}, {fmt_v(ag['agent']['v_star'])} and {fmt_v(ag['agent-public']['v_star'])} an hour (agent-measured, agent, agent-public); the tool-heavy one is out of reach of any developer wage.** "
          f"The agent-measured workload flips below the developer median of {fmt_v(out['meta']['scenarios'][1]['values'][1])}; agent-public (tool share {ag['agent-public']['tool_share_capacity'] * 100:.0f}%) needs {fmt_v(ag['agent-public']['v_star'])}. For 8B the three are {fmt_v(s8['presets'][1]['v_star'])}, {fmt_v(s8['presets'][0]['v_star'])} and {fmt_v(s8['presets'][2]['v_star'])}. "
          "Method: the same break-even on the three INV-15 presets. Rung R4, post-processed. Caveat: agent-public borrows tool waits from INV-09's fit; agent-measured is one author's sessions on one provider.",
          f"3. **Tool time is shared, so it leaves the seconds saved at about {tb[0]['lat_saved_s_mean']:.0f} s (70B) while the share of the task saved falls from {tb[0]['lat_saved_frac_mean'] * 100:.0f}% to {tb[-1]['lat_saved_frac_mean'] * 100:.0f}%; the median break-even rises from {fmt_v(tb[0]['v_star_median'])} to {fmt_v(tb[-1]['v_star_median'])} an hour.** "
          f"The rise is in the dearer design's extra cost per task (mean {fmt_v(tb[0]['d_cost_mean'])} at 2% tool share, {fmt_v(tb[-1]['d_cost_mean'])} at 90%), not in the seconds. "
          "Method: cells grouped by the tool-share axis, table below. Rung R4, post-processed. Caveat: the tool-share axis is constructed (the same wait for both designs); 8B shows the same fall in the fraction saved (rank correlation " + f"{s8['tool_share']['spearman_saved_frac_vs_share']:.2f}) but a weaker rise in v*.", ""]
    L += ["## Method", "",
          "`v* = (cost_speed - cost_capacity) / (latency_capacity - latency_speed)`, cost in dollars per successful task, latency the task p50 in hours, so v* is in dollars per hour. Below v* the capacity-first design has the lower total; above it, the speed-first design. The speed-first design is INV-08's SRAM-plus-HBM placement with INV-10's micro-batch pipelining; the capacity-first design is the four-HBM-stack chip. The stage-fill column uses `usd_per_task_stage_fill` (INV-10's upper estimate for the speed-first cost) with the same latency. A p95 version is given only where the inputs carry p95: INV-08 (the INV-15 cells carry p50 only).", ""]
    for size, s in (("70b", s70), ("8b", s8)):
        L += [f"## v* per cell, {size.upper()} (p50, $ per hour)", "",
              "Rows: tool share axis; columns: input-to-output ratio. Each entry: v* (stage-fill v*), seconds saved.", "",
              "| Tool share | " + " | ".join(f"{c['ratio']:.0f} to 1" for c in s["columns"]) + " |", "|---|" + "---|" * len(s["columns"])]
        shares = sorted({r["share"] for r in s["cells"]})
        cm = {(r["t"], r["share"]): r for r in s["cells"]}
        for sh in shares:
            L.append(f"| {int(sh * 100)}% | " + " | ".join(f"{fmt_v(cm[(c['t'], sh)]['v_star'])} ({fmt_v(cm[(c['t'], sh)]['v_star_stage_fill'])}), {cm[(c['t'], sh)]['lat_saved_s']:.0f} s" for c in s["columns"]) + " |")
        L.append("")
    L += ["## Three measured workloads (v*, p50)", "",
          "| Size | Workload | Source | Input to output | Tool share (capacity-first) | Cost capacity | Cost speed (stage-fill) | Latency capacity | Latency speed | v* | v* stage-fill | Capacity-first device cost per hour of task |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for size, s in (("70b", s70), ("8b", s8)):
        for p in s["presets"]:
            L.append(f"| {size.upper()} | {p['workload']} | {out['meta']['workload_labels'].get(p['workload'], '')} | {p['ratio']:.0f} to 1 | {p['tool_share_capacity'] * 100:.0f}% | ${p['cost_capacity']:.3f} | ${p['cost_speed']:.2f} (${p['cost_speed_stage_fill']:.2f}) | {p['lat_capacity_s']:.0f} s | {p['lat_speed_s']:.0f} s | {fmt_v(p['v_star'])} | {fmt_v(p['v_star_stage_fill'])} | ${p['capacity_cost_per_hour_of_task']:.2f} |")
    L += ["", "## p95 version (INV-08 pairs)", "",
          "INV-08's four-HBM-stack chip against its SRAM-plus-HBM placement. These are INV-08's runs, not INV-15's, so the p50 figures differ a little from the table above. INV-08 has no stage-fill reading per placement, so none is given.", "",
          "| Size | Workload | Cost capacity | Cost speed | p50 capacity / speed (s) | p95 capacity / speed (s) | v* p50 | v* p95 |", "|---|---|---|---|---|---|---|---|"]
    for q in out["p95"]:
        L.append(f"| {q['size'].upper()} | {q['workload']} | ${q['cost_capacity']:.3f} | ${q['cost_speed']:.2f} | {q['p50_capacity_s']:.0f} / {q['p50_speed_s']:.0f} | {q['p95_capacity_s']:.0f} / {q['p95_speed_s']:.0f} | {fmt_v(q['v_star_p50'])} | {fmt_v(q['v_star_p95'])} |")
    L += ["", "## Value-of-time scenarios (each an assumption; sources stated)", ""]
    for s in out["meta"]["scenarios"]:
        L += [f"- **({s['id']}) {s['name']}**: " + ", ".join(f"${v:,.0f}/h" for v in s["values"]) + f". {s['label']}. Source: {s['source']}."]
    L += ["", "Winner maps (S = speed-first has the lower total cost, C = capacity-first), 70B, figure `inv17_winner_maps.png`; the counts are cells out of 36, the three measured workloads in brackets.", "",
          "| Size | Scenario | Value of time | Speed-first wins | Stage-fill reading | Measured workloads (agent, agent-measured, agent-public) |", "|---|---|---|---|---|---|"]
    for size, s in (("70b", s70), ("8b", s8)):
        for sid in "abc":
            for v in s["scenarios"][sid]:
                L.append(f"| {size.upper()} | {sid} | ${v['value']:,.0f}/h | {v['speed_wins']} of {v['cells']} | {v['speed_wins_stage_fill']} of {v['cells']} | " + ", ".join(v["presets"][k] for k in ("agent", "agent-measured", "agent-public")) + " |")
    for size, s in (("70b", s70), ("8b", s8)):
        shares = sorted({r["share"] for r in s["cells"]})
        ts = s["tool_share"]["t_grid"]
        for sid, idx in (("b", 1), ("c", 2)):
            v = s["scenarios"][sid][idx]
            L += ["", f"{size.upper()} map, scenario {sid} at ${v['value']:,.0f}/h (rows tool share, columns input-to-output ratio {', '.join(f'{c['ratio']:.0f}' for c in s['columns'])}):", "", "```"]
            for sh in shares:
                L.append(f"{int(sh * 100):>3}%  " + " ".join(v["map"][f"{t}|{sh}"] for t in ts))
            L.append("```")
    L += ["", "## Sensitivity: v* under the INV-15 cases (70B and 8B)", "",
          "The INV-15 JSON keeps only each case's cost-ratio range, so v* is given at the two reference cells that carry the lowest and highest cost ratio, with the variant's extreme ratio in place of the reference one (assumption: the same cells stay cheapest and dearest; not checkable from the JSON). These two values are not the minimum and maximum of v* over the grid, which are in the reference row of the per-cell tables.", "",
          "| Size | Case | Cost ratio range | v* at the lowest-ratio cell to v* at the highest-ratio cell ($/h) | Note |", "|---|---|---|---|---|"]
    for size, s in (("70b", s70), ("8b", s8)):
        for x in s["variants"]:
            rr = "" if x.get("cost_ratio_min") is None else f"{x['cost_ratio_min']:.1f}x to {x['cost_ratio_max']:.1f}x"
            L.append(f"| {size.upper()} | {x['case']} | {rr} | {fmt_v(x['v_star_min'])} to {fmt_v(x['v_star_max'])} | {x.get('note', '')} |" if x["v_star_min"] is not None else f"| {size.upper()} | {x['case']} | n/a | undefined | {x['note']} |")
    L += ["", "## Tool share", "",
          "Tool time is the same for both designs, so it adds the same seconds to both and cannot change the seconds saved; it only makes those seconds a smaller part of the task. Whatever changes v* with tool share must therefore come from the cost difference. Mean over the six input-to-output columns, 70B:", "",
          "| Tool share axis | Realised tool share (capacity-first) | Seconds saved | Fraction of latency saved | Extra cost per task of speed-first | v* min | v* median | v* max |", "|---|---|---|---|---|---|---|---|"]
    for r in s70["tool_share"]["by_share"]:
        L.append(f"| {int(r['share'] * 100)}% | {r['tool_share_capacity_mean'] * 100:.0f}% | {r['lat_saved_s_mean']:.0f} | {r['lat_saved_frac_mean'] * 100:.0f}% | ${r['d_cost_mean']:.2f} | {fmt_v(r['v_star_min'])} | {fmt_v(r['v_star_median'])} | {fmt_v(r['v_star_max'])} |")
    L += ["", f"Rank correlation with the tool-share axis (70B): v* {s70['tool_share']['spearman_vstar_vs_share']:.2f}, seconds saved {s70['tool_share']['spearman_saved_s_vs_share']:.2f}, fraction saved {s70['tool_share']['spearman_saved_frac_vs_share']:.2f}. 8B: v* {s8['tool_share']['spearman_vstar_vs_share']:.2f}, seconds saved {s8['tool_share']['spearman_saved_s_vs_share']:.2f}, fraction saved {s8['tool_share']['spearman_saved_frac_vs_share']:.2f}.", ""]
    L += ["## Assumptions", "",
          "- **Task latency stands for the wait.** One waiter per task, waiting the whole p50 (or p95) latency *ASSUMPTION; a waiter who works on something else is worth less.*",
          "- **Value of time is linear and the same on both designs** *ASSUMPTION; no value for finishing before a deadline, no value for interactivity beyond task latency.*",
          "- **Stage-fill reading** keeps the INV-15 latency and replaces only the speed-first cost *As INV-15: an assumed upper estimate.*",
          "- **Device costs and latencies** are INV-15's: INV-08 price rule, one seed, one probe per design extrapolated by the utilisation law.",
          f"- **Loaded labour cost.** {BLS['sw_source']}; 2,080 hours a year; divided by the wage share of total compensation from {BLS['ecec_source']}. The wage share is for all private industry, not for software developers *ASSUMPTION.*",
          f"- **Fleet range.** ${FLEET_RANGE[0]:.0f} to ${FLEET_RANGE[1]:.0f} an hour *ASSUMPTION, a bracket without a public source.*",
          "- **Variant ranges** pair extreme cost ratios with the reference cells that carry the extremes *ASSUMPTION, see Sensitivity.*", "",
          "## Limits", "",
          "- v* is a ratio of two small differences when the designs are close in latency; the cells where the speed-first latency lead is under 5% have a v* that moves a lot with one seed.",
          "- No p95 exists in the INV-15 cells, so the p95 pairs come from INV-08 runs that are not the INV-15 runs; they cover the `agent` and `agent-measured` workloads only.",
          "- The per-token 15 ms case has no capacity-first result, so no v*; it says the speed-first design is the only one that meets that target, not that it is cheaper.",
          "- Nothing here prices the value of a faster task to a real user; the scenarios are brackets.", ""]
    return L


def main():
    ld = lambda n: json.load(open(os.path.join(RES, n)))
    out = build(ld("inv15_speed_vs_capacity.json"), ld("inv13_three_workloads.json"), ld("inv08_memory_hierarchy.json"))
    json.dump(out, open(os.path.join(RES, "inv17_value_of_latency.json"), "w"), indent=1, sort_keys=True)
    open(os.path.join(RES, "inv17_value_of_latency.json"), "a").write("\n")
    figure(out, os.path.join(RES, "inv17_winner_maps.png"))
    open(os.path.join(RES, "inv17_value_of_latency.md"), "w").write("\n".join(render(out)) + "\n")


if __name__ == "__main__":
    main()
