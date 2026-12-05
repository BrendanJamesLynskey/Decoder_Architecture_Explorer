#!/usr/bin/env python3
"""INV-20: the speed-first against capacity-first map, re-run with the bracketing capacity probe, and the correction of INV-15, INV-16
and INV-17. Post-processing only; no simulation is run here.

Reads `results/investigation/inv20_map_raw.json` (a copy of the simulator's `examples/corrected_map.json`, written by
`examples/corrected_map.py --report`), and the older results it corrects (`inv15_speed_vs_capacity.json`, `inv16_model_churn.json`,
`inv17_value_of_latency.json`, `inv19_probe_audit.json`). Writes `inv20_corrected_crossover.json` and `.md`.

    python3 scripts/inv20_corrected_crossover.py

Every number in the write-up is computed here from those files; the only typed-in numbers are INV-17's public labour-cost figures, which
this script imports from `inv17_value_of_latency.py`. Rung R4 (system-level simulation; nothing measured on hardware).
"""
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
RES = os.path.join(HERE, "..", "results", "investigation")
import inv17_value_of_latency as v17  # noqa: E402

CORRECTED = "5 Dec 2026"


def ld(name):
    return json.load(open(os.path.join(RES, name)))


# ----------------------------------------------------------------------------------------------------------------------
# numbers
# ----------------------------------------------------------------------------------------------------------------------
def gmean(xs):
    xs = [x for x in xs if x]
    return math.exp(sum(math.log(x) for x in xs) / len(xs)) if xs else None


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def cv(xs):
    xs = [x for x in xs if x is not None]
    if len(xs) < 2:
        return None
    m = sum(xs) / len(xs)
    return (sum((x - m) ** 2 for x in xs) / (len(xs) - 1)) ** 0.5 / m if m else None


def crossing(pts):
    """First tool share at which ln(speed/capacity) crosses zero going up the axis (linear in the share); None if it does not."""
    for (s0, v0), (s1, v1) in zip(pts, pts[1:]):
        if v0 is None or v1 is None:
            continue
        if (v0 > 0) != (v1 > 0) and v1 != v0:
            return s0 + (0 - v0) / (v1 - v0) * (s1 - s0)
    return None


def seed_rows(c):
    """Per seed: both designs' cost, latency, in-progress sessions, the ratio, v* and the parity price fraction."""
    out = []
    for seed, s in sorted(c["seeds"].items()):
        cap, spd = s["capacity"], s["speed"]
        cc, cs = cap.get("usd_per_task"), spd.get("usd_per_task")
        lc, ls = cap["light"].get("latency_p50"), spd["light"].get("latency_p50")
        if not (cc and cs and lc and ls):
            continue
        out.append({"seed": int(seed), "cost_capacity": cc, "cost_speed": cs, "ratio": cs / cc, "lat_capacity_s": lc, "lat_speed_s": ls,
                    "lat_ratio": ls / lc, "v_star": v17.vstar(cs, cc, ls, lc), "dominates": cs <= cc and ls < lc,
                    "parity_price_fraction": s.get("speed_price_fraction_for_cost_parity"),
                    "in_progress_capacity": cap.get("sessions_in_progress"), "in_progress_speed": spd.get("sessions_in_progress"),
                    "sessions_per_chip_capacity": cap.get("sessions_per_chip"), "sessions_per_chip_speed": spd.get("sessions_per_chip"),
                    "bracket_capacity": [cap["lo"], cap["hi"]], "bracket_speed": [spd["lo"], spd["hi"]],
                    "status": [cap["status"], spd["status"]], "devices_speed": spd.get("devices"), "devices_capacity": cap.get("devices"),
                    "light_capacity": cap["light"], "light_speed": spd["light"]})
    return out


def cell_record(c):
    rows = seed_rows(c)
    if not rows:
        return None
    rs = [r["ratio"] for r in rows]
    g = gmean(rs)
    first = rows[0]
    return {"cell": c["cell"], "t": c["t"], "share": c["share"], "preset": c.get("preset"), "ratio": c.get("input_to_output"),
            "n_seeds": len(rows), "seeds": rows,
            "cost_ratio": g, "cost_ratio_min": min(rs), "cost_ratio_max": max(rs), "cost_ratio_cv": cv(rs),
            "winner": "speed" if g < 1 else "capacity", "speed_cheaper_seeds": sum(1 for r in rs if r < 1),
            "latency_ratio": gmean([r["lat_ratio"] for r in rows]),
            "latency_winner": "speed" if gmean([r["lat_ratio"] for r in rows]) < 1 else "capacity",
            "usd_capacity": gmean([r["cost_capacity"] for r in rows]), "usd_speed": gmean([r["cost_speed"] for r in rows]),
            "lat_capacity_s": mean([r["lat_capacity_s"] for r in rows]), "lat_speed_s": mean([r["lat_speed_s"] for r in rows]),
            "v_star": mean([r["v_star"] for r in rows]), "v_star_min": min(r["v_star"] for r in rows), "v_star_max": max(r["v_star"] for r in rows),
            "dominates_seeds": sum(1 for r in rows if r["dominates"]),
            "parity_price_fraction": mean([r["parity_price_fraction"] for r in rows]),
            "in_progress_capacity": mean([r["in_progress_capacity"] for r in rows]), "in_progress_speed": mean([r["in_progress_speed"] for r in rows]),
            "tool_share_capacity": first["light_capacity"].get("tool_wait_frac"), "tool_share_speed": first["light_speed"].get("tool_wait_frac"),
            "time_split_capacity_s": first["light_capacity"].get("time_split_s"), "time_split_speed_s": first["light_speed"].get("time_split_s"),
            "tok_s_user_capacity": first["light_capacity"].get("tok_s_user_p50"), "tok_s_user_speed": first["light_speed"].get("tok_s_user_p50"),
            "chips_per_instance_capacity": first["light_capacity"].get("chips_per_instance"), "chips_per_instance_speed": first["light_speed"].get("chips_per_instance"),
            "sessions_per_chip_capacity": mean([r["sessions_per_chip_capacity"] for r in rows]), "sessions_per_chip_speed": mean([r["sessions_per_chip_speed"] for r in rows]),
            "tp_capacity": first["light_capacity"].get("tp"), "tp_speed": first["light_speed"].get("tp"), "pp_speed": first["light_speed"].get("pp"),
            "bracketed": all(s == "bracketed" for r in rows for s in r["status"])}


def columns(cells, ts, ss, key):
    """Per shape column: the tool share at which the cost ratio crosses 1 (by the key's series), None if it never does."""
    cm = {(c["t"], c["share"]): c for c in cells}
    cols = []
    for t in ts:
        pts = [(s, math.log(cm[(t, s)][key]) if (t, s) in cm else None) for s in ss]
        cols.append({"t": t, "crossing_share": crossing(pts)})
    return cols


def grid_block(cells, ts, ss):
    gc = [c for c in cells if c["preset"] is None]
    return {"cells": gc, "columns": [dict(col, ratio=next((c["ratio"] for c in gc if c["t"] == col["t"]), None),
                                         crossing_share_low=a["crossing_share"], crossing_share_high=b["crossing_share"])
                                    for col, a, b in zip(columns(gc, ts, ss, "cost_ratio"), columns(gc, ts, ss, "cost_ratio_min"), columns(gc, ts, ss, "cost_ratio_max"))],
            "t_grid": ts, "s_grid": ss}


def summary(cells):
    rs = [c["cost_ratio"] for c in cells]
    lows = [c["cost_ratio_min"] for c in cells]
    highs = [c["cost_ratio_max"] for c in cells]
    return {"cells": len(cells), "cost_speed_wins": sum(1 for c in cells if c["winner"] == "speed"),
            "cost_capacity_wins": sum(1 for c in cells if c["winner"] == "capacity"),
            "cell_seeds": sum(c["n_seeds"] for c in cells), "cell_seeds_speed_cheaper": sum(c["speed_cheaper_seeds"] for c in cells),
            "cells_split_by_seed": sum(1 for c in cells if 0 < c["speed_cheaper_seeds"] < c["n_seeds"]),
            "latency_speed_wins": sum(1 for c in cells if c["latency_winner"] == "speed"),
            "cost_ratio_min": min(rs), "cost_ratio_max": max(rs), "cost_ratio_seed_min": min(lows), "cost_ratio_seed_max": max(highs),
            "cost_ratio_cv_min": min([c["cost_ratio_cv"] for c in cells if c["cost_ratio_cv"] is not None], default=None),
            "cost_ratio_cv_max": max([c["cost_ratio_cv"] for c in cells if c["cost_ratio_cv"] is not None], default=None),
            "latency_ratio_min": min(c["latency_ratio"] for c in cells), "latency_ratio_max": max(c["latency_ratio"] for c in cells),
            "parity_price_fraction_max": max(c["parity_price_fraction"] for c in cells if c["parity_price_fraction"] is not None),
            "parity_price_fraction_min": min(c["parity_price_fraction"] for c in cells if c["parity_price_fraction"] is not None),
            "v_star_min": min(c["v_star"] for c in cells), "v_star_max": max(c["v_star"] for c in cells),
            "in_progress_speed_min": min(c["in_progress_speed"] for c in cells), "in_progress_speed_max": max(c["in_progress_speed"] for c in cells),
            "in_progress_capacity_min": min(c["in_progress_capacity"] for c in cells), "in_progress_capacity_max": max(c["in_progress_capacity"] for c in cells),
            "cells_with_open_bracket": sum(1 for c in cells if not c["bracketed"])}


def winner_at(c, v):
    """Total cost (device + value of time x latency) at the cell's per-seed values: S if speed-first is cheaper on the mean of the seeds."""
    s = mean([r["cost_speed"] + v * r["lat_speed_s"] / 3600.0 for r in c["seeds"]])
    k = mean([r["cost_capacity"] + v * r["lat_capacity_s"] / 3600.0 for r in c["seeds"]])
    return "S" if s < k else "C"


def scenario_block(cells):
    out = {}
    for sc in v17.scenarios():
        out[sc["id"]] = [{"value": v, "speed_wins": sum(1 for c in cells if winner_at(c, v) == "S"), "cells": len(cells),
                          "map": {f"{c['t']}|{c['share']}": winner_at(c, v) for c in cells if c["preset"] is None},
                          "presets": {c["preset"]: winner_at(c, v) for c in cells if c["preset"]}} for v in sc["values"]]
    return out


def tool_share_table(cells):
    gc = [c for c in cells if c["preset"] is None]
    rows = []
    for sh in sorted({c["share"] for c in gc}):
        rr = [c for c in gc if c["share"] == sh]
        rows.append({"share": sh, "cells": len(rr), "ratio_min": min(c["cost_ratio"] for c in rr), "ratio_max": max(c["cost_ratio"] for c in rr),
                     "v_star_min": min(c["v_star"] for c in rr), "v_star_max": max(c["v_star"] for c in rr),
                     "lat_saved_frac_mean": mean([1 - c["latency_ratio"] for c in rr])})
    return rows


def shape_table(cells):
    gc = [c for c in cells if c["preset"] is None]
    rows = []
    for t in sorted({c["t"] for c in gc}):
        rr = [c for c in gc if c["t"] == t]
        rows.append({"t": t, "ratio": rr[0]["ratio"], "cells": len(rr), "cost_ratio_min": min(c["cost_ratio"] for c in rr), "cost_ratio_max": max(c["cost_ratio"] for c in rr),
                     "v_star_min": min(c["v_star"] for c in rr), "v_star_max": max(c["v_star"] for c in rr)})
    return rows


def ladder_block(raw, inv16, cells=None):
    """INV-16's KV ladder with a measured capacity. The full-KV step is the map's own cell (same jobs; its speed-first bracket was closed with a higher ceiling); the other steps keep the ladder's own brackets, which are upper bounds when the speed-first bracket did not close."""
    by = {}
    for r in raw.get("ladder", []):
        by.setdefault(r["scale"], {})[r["design"]] = r
    rows = []
    for sc in sorted(by, reverse=True):
        c, s = by[sc].get("capacity"), by[sc].get("speed")
        if not (c and s and c.get("usd_per_task") and s.get("usd_per_task")):
            continue
        closed = c["status"] == "bracketed" and s["status"] == "bracketed"
        ccost, scost = c["usd_per_task"], s["usd_per_task"]
        cell = cells and next((x for x in cells if x["t"] == 0.0 and x["share"] == 0.9), None)
        if sc == 1.0 and cell:
            r1 = next(r for r in cell["seeds"] if r["seed"] == 1)
            if r1["status"] == ["bracketed", "bracketed"]:
                ccost, scost, closed = r1["cost_capacity"], r1["cost_speed"], True
        rows.append({"kv_scale": sc, "bracketed": closed, "cost_capacity": ccost, "cost_speed": scost, "ratio": scost / ccost,
                     "sessions_per_chip_capacity": c.get("sessions_per_chip"), "sessions_per_chip_speed": s.get("sessions_per_chip"),
                     "limit_capacity": c.get("limit"), "limit_speed": s.get("limit"),
                     "in_progress_capacity": c.get("sessions_in_progress"), "in_progress_speed": s.get("sessions_in_progress")})
    old = [{"kv_scale": r["kv_scale"], "ratio": r["cost"]["speed_over_capacity"]} for r in inv16["scale_ladder"]["rows"]]
    return {"cell": inv16["scale_ladder"]["cell"], "rows": rows, "old_rows": old}


def stage_block(raw, cells):
    out = []
    for s in raw.get("stages", []):
        name = s["cell"].replace("10% tool share", "10% tool share")
        out.append({"cell": s["cell"], "status": s["status"], "lo": s["lo"], "hi": s["hi"], "usd_per_task": s.get("usd_per_task"),
                    "sessions_in_progress": s.get("sessions_in_progress"), "sessions_per_chip": s.get("sessions_per_chip"),
                    "stage_busy_frac_bottleneck": s.get("stage_busy_frac_bottleneck"), "stage_busy_frac_mean": s.get("stage_busy_frac_mean"),
                    "light_latency_p50_s": s.get("light_latency_p50_s"), "runs": s.get("runs")})
    return out


def build():
    raw = ld("inv20_map_raw.json")
    i15, i16, i17, i19 = ld("inv15_speed_vs_capacity.json"), ld("inv16_model_churn.json"), ld("inv17_value_of_latency.json"), ld("inv19_probe_audit.json")
    meta = raw["meta"]
    out = {"meta": {"title": "INV-20: the speed-first against capacity-first map with a measured capacity", "corrected": CORRECTED,
                    "rung": "R4 (system-level simulation; nothing measured on hardware)",
                    "probe": "INV-19's bracketing probe (capacity_bisect.bisect_capacity, score(extrapolate=False)): the largest session count that meets the 90% latency target, bisected to within 10%, a measured run on each side",
                    "seeds": meta["seeds"], "stack": meta["stack"], "designs": meta["designs"], "n_brackets": meta["n_brackets"],
                    "n_brackets_not_closed": meta["n_not_bracketed"], "n_extended": meta["n_extended"], "ext_drop": meta["ext_drop"], "runs_in_cache": meta["runs_in_cache"],
                    "inputs": ["inv20_map_raw.json", "inv15_speed_vs_capacity.json", "inv16_model_churn.json", "inv17_value_of_latency.json", "inv19_probe_audit.json"],
                    "bls": v17.BLS, "scenarios": v17.scenarios()}, "sizes": {}}
    for size, blk in raw["sizes"].items():
        recs = [r for r in (cell_record(c) for c in blk["cells"]) if r]
        ts, ss = (meta["t_grid_8b"], meta["s_grid_8b"]) if size == "8b" else (meta["t_grid"], meta["s_grid"])
        gc = [c for c in recs if c["preset"] is None]
        ents = {"grid": grid_block(recs, ts, ss), "summary": summary(gc) if gc else None, "presets": {c["preset"]: c for c in recs if c["preset"]},
                "scenarios": scenario_block(recs), "tool_share": tool_share_table(recs), "shape": shape_table(recs)}
        if ents["presets"]:
            ents["presets_summary"] = {"cost_ratio_min": min(c["cost_ratio"] for c in ents["presets"].values()), "cost_ratio_max": max(c["cost_ratio"] for c in ents["presets"].values())}
        out["sizes"][size] = ents
    out["ladder"] = ladder_block(raw, i16, out["sizes"]["70b"]["grid"]["cells"])
    out["stages"] = stage_block(raw, None)
    cvo = [c["old"]["speed_over_capacity"]["cv_of_ratio_approx"] for c in i19["cells"]]
    cvn = [c["new"]["speed_over_capacity"]["cv_of_ratio_approx"] for c in i19["cells"]]
    out["earlier"] = {
        "inv19": {"old_probe_ratio_cv_min": min(cvo), "old_probe_ratio_cv_max": max(cvo), "new_probe_ratio_cv_min": min(cvn), "new_probe_ratio_cv_max": max(cvn)},
        "inv15": {"summary_70b": i15["sizes"]["70b"]["summary"], "summary_8b": i15["sizes"]["8b"]["summary"],
                  "presets_70b": {k: p["cost"]["speed_over_capacity"] for k, p in i15["sizes"]["70b"]["presets"].items()}},
        "inv16": {"ladder_lowest_ratio": i16["scale_ladder"]["lowest_ratio"],
                  "ladder_ratios": [r["cost"]["speed_over_capacity"] for r in i16["scale_ladder"]["rows"]]},
        "inv17": {"v_star_range_70b": i17["sizes"]["70b"]["v_star_range"], "v_star_range_8b": i17["sizes"]["8b"]["v_star_range"],
                  "developer_wins_70b": [x["speed_wins"] for x in i17["sizes"]["70b"]["scenarios"]["b"]], "developer_wins_8b": [x["speed_wins"] for x in i17["sizes"]["8b"]["scenarios"]["b"]],
                  "presets_70b": {p["workload"]: p["v_star"] for p in i17["sizes"]["70b"]["presets"]}},
    }
    return out


# ----------------------------------------------------------------------------------------------------------------------
# text
# ----------------------------------------------------------------------------------------------------------------------
def x(v, d=1):
    return "n/a" if v is None else f"{v:,.{d}f}x"


def xr(v):
    return x(v, 1 if v < 10 else 0)


def pct(v, d=0):
    return "n/a" if v is None else f"{v * 100:.{d}f}%"


def usd(v):
    return "n/a" if v is None else (f"${v:.4f}" if v < 0.1 else f"${v:.3f}" if v < 10 else f"${v:,.1f}")


def dol(v):
    return f"${v:.2f}" if v < 10 else f"${v:,.0f}"


def corner(blk, t):
    cs = [c for c in blk["grid"]["cells"] if c["t"] == t]
    return min(c["cost_ratio_min"] for c in cs), max(c["cost_ratio_max"] for c in cs), min(c["cost_ratio"] for c in cs), max(c["cost_ratio"] for c in cs)


def facts(o):
    b70, b8 = o["sizes"]["70b"], o["sizes"]["8b"]
    s70, s8 = b70["summary"], b8["summary"]
    assert s70["cost_speed_wins"] == 0 and s8["cost_speed_wins"] == 0 and s70["cell_seeds_speed_cheaper"] == 0, \
        "INV-20: a cell now favours the speed-first design on cost; the headlines are written for 'no crossover' and need rewording"
    assert all(c["crossing_share"] is None and c["crossing_share_low"] is None for c in b70["grid"]["columns"]), "a crossing exists in a column; reword"
    near = min(b70["grid"]["cells"], key=lambda c: c["cost_ratio"])
    dev = o["meta"]["scenarios"][1]["values"]
    sc = b70["scenarios"]
    f = {"b70": b70, "b8": b8, "s70": s70, "s8": s8, "near": near, "dev": dev,
         "coding": corner(b70, 0.0), "reason": corner(b70, 1.0), "pre": b70["presets"], "n_pre": len(b70["presets"]),
         "nc": s70["cells"], "n8": s8["cells"], "nseeds": s70["cell_seeds"],
         "wins_dev": [sc["b"][i]["speed_wins"] for i in range(3)], "cells_sc": sc["b"][0]["cells"], "wins_fleet": [sc["c"][i]["speed_wins"] for i in range(3)],
         "wins_0": sc["a"][0]["speed_wins"],
         "lat_lo": 1 - s70["latency_ratio_max"], "lat_hi": 1 - s70["latency_ratio_min"],
         "closed_all": o["meta"]["n_brackets_not_closed"], "open_cells": s70["cells_with_open_bracket"] + s8["cells_with_open_bracket"],
         "open_min_ratio": min(r["ratio"] for blk in o["sizes"].values() for c in list(blk["grid"]["cells"]) + list(blk["presets"].values()) for r in c["seeds"] if r["status"] != ["bracketed", "bracketed"]),
         "ext_drop_min": o["meta"]["ext_drop"][0], "ext_drop_max": o["meta"]["ext_drop"][1]}
    return f


def stage_ratios(o):
    """Per-stage model: (name, speed-first cost over capacity-first cost in the per-stage model, the same ratio in the map's instance model, seed 1)."""
    out = []
    for st in o["stages"]:
        t = 0.0 if "coding" in st["cell"] else 1.0
        c = next(c for c in o["sizes"]["70b"]["grid"]["cells"] if c["t"] == t and c["share"] == 0.10)
        r1 = next(r for r in c["seeds"] if r["seed"] == 1)
        if st.get("usd_per_task"):
            out.append((st["cell"].split(",")[0], st["usd_per_task"] / r1["cost_capacity"], r1["ratio"], st))
    return out


def where(c):
    t = {0.0: "coding shape", 1.0: "reasoning shape"}.get(c["t"], f"shape {c['t']:g}")
    return f"{t} ({c['ratio']:.0f} input tokens per output token) at a {int(round(c['share'] * 100))}% tool share"


def headlines(o, f):
    s70, s8, near = f["s70"], f["s8"], f["near"]
    cl, cu = f["coding"], f["reason"]
    d0, d1, d2 = f["dev"]
    ts = f["b70"]["tool_share"]
    h1 = (f"With a measured capacity the capacity-first design is cheaper per successful task in all {f['nc']} of {f['nc']} cells of the 70B map and in every one of the {f['nseeds']} cell-seeds, by {xr(s70['cost_ratio_min'])} to {xr(s70['cost_ratio_max'])}; "
          f"the gap is {xr(cl[2])} to {xr(cl[3])} in the coding corner and {xr(cu[2])} to {xr(cu[3])} in the reasoning corner.",
          f"Per cell, the geometric mean over two seeds of the speed-first cost over the capacity-first cost; the range over single seeds is {xr(s70['cost_ratio_seed_min'])} to {xr(s70['cost_ratio_seed_max'])}. "
          f"The three measured workloads give {xr(f['pre']['agent']['cost_ratio'])} (`agent`), {xr(f['pre']['agent-measured']['cost_ratio'])} (`agent-measured`) and {xr(f['pre']['agent-public']['cost_ratio'])} (`agent-public`). "
          f"At 8B (3 x 3 cells, one seed) the gap is {xr(s8['cost_ratio_min'])} to {xr(s8['cost_ratio_max'])}.",
          f"Both designs scored with INV-19's bracketing probe: a measured run on each side of the largest session count that meets the 90% latency target, bisected to within 10%, no utilisation-law factor; {o['meta']['n_brackets']} brackets. Rung R4 (simulation).",
          f"The speed-first cost holds only if its cluster is kept at {s70['in_progress_speed_min']:,.0f} to {s70['in_progress_speed_max']:,.0f} sessions in progress (the capacity-first chip holds {s70['in_progress_capacity_min']:,.0f} to {s70['in_progress_capacity_max']:,.0f}). "
          f"The price rule is an assumption. {f['closed_all']} of {o['meta']['n_brackets']} brackets did not close, so those ratios are upper bounds.")
    h2 = (f"There is no cost crossover on this map: the closest cell is the {where(near)} at {xr(near['cost_ratio'])} ({xr(near['cost_ratio_min'])} to {xr(near['cost_ratio_max'])} over two seeds), and no seed of any cell favours the speed-first design.",
          f"The band from the seed spread never reaches 1: the lowest single-seed ratio is {xr(s70['cost_ratio_seed_min'])}. In the coding column the ratio is {xr(cl[2])} to {xr(cl[3])} across the tool-share axis, so the coding corner is near parity but on the capacity-first side. "
          f"To be level on cost, the speed-first chip's price per hour would have to be {pct(s70['parity_price_fraction_max'])} of what the price rule gives it at the nearest cell and {pct(s70['parity_price_fraction_min'])} at the farthest.",
          "Crossing of the log cost ratio through zero along the tool-share axis in each shape column, for the mean ratio and for the lowest and highest seed; none found. Rung R4 (simulation).",
          "Two seeds. The speed-first chip's price is INV-08's assumed rule (an H100 at $3.00 an hour). A crossover could appear with a lower price or with workloads outside the map. "
          + ("INV-18's per-stage model, bracketed the same way at one seed, puts the speed-first design at " + " and ".join(f"{xr(a)} the capacity-first cost at the {n.replace('70B ', '')} against {xr(b)} in the map's model" for n, a, b, _ in stage_ratios(o))
             + ": the map's model is the kinder reading for the speed-first design, so the near-parity of the coding corner is not robust to the model of the pipeline." if stage_ratios(o) else "")) 
    h3 = (f"The break-even value of time is {dol(s70['v_star_min'])} to {dol(s70['v_star_max'])} an hour at 70B and {dol(s8['v_star_min'])} to {dol(s8['v_star_max'])} at 8B: the faster design has the lower total cost for someone waiting at a developer's wage, and not for an unattended agent.",
          f"At $0 an hour capacity-first has the lower total in all {f['cells_sc']} 70B points (the map and the three measured workloads). At a loaded developer cost of {dol(d0)}, {dol(d1)} and {dol(d2)} an hour speed-first has the lower total in {f['wins_dev'][0]}, {f['wins_dev'][1]} and {f['wins_dev'][2]} of {f['cells_sc']} points. "
          f"INV-17 had {dol(o['earlier']['inv17']['v_star_range_70b'][0])} to {dol(o['earlier']['inv17']['v_star_range_70b'][1])} an hour.",
          "v* = (cost of speed-first - cost of capacity-first) over (task latency p50 of capacity-first - that of speed-first), latencies from light-load runs of the same seeds, INV-17's definition and wage figures, mean over seeds. Rung R4 (simulation).",
          f"The wage is for someone idle for the whole task. The speed-first cost needs its cluster kept full. Tool time is the same on both designs, so v* rises with tool share, from {dol(ts[0]['v_star_min'])} to {dol(ts[0]['v_star_max'])} at 2% to {dol(ts[-1]['v_star_min'])} to {dol(ts[-1]['v_star_max'])} at 90%.")
    return [h1, h2, h3]


def correction(o, f):
    e = o["earlier"]
    i15, i17 = e["inv15"], e["inv17"]
    s70, s8 = f["s70"], f["s8"]
    pre = i15["presets_70b"]
    rows = [
        ("INV-15", "capacity-first cheaper in 72 of 72 cells; the speed-first design 19.9x to 55.9x dearer (70B) and 8.3x to 47.5x (8B); closest approach to parity 4.7% of the price rule; measured workloads 15.3x, 10.4x and 48.4x",
         f"capacity-first is cheaper in all {f['nc'] + f['n8']} cells re-run ({f['nc']} at 70B, {f['n8']} at 8B), by {xr(s70['cost_ratio_min'])} to {xr(s70['cost_ratio_max'])} (70B) and {xr(s8['cost_ratio_min'])} to {xr(s8['cost_ratio_max'])} (8B); parity needs {pct(s70['parity_price_fraction_min'])} to {pct(s70['parity_price_fraction_max'])} of the price rule; measured workloads {xr(f['pre']['agent']['cost_ratio'])}, {xr(f['pre']['agent-measured']['cost_ratio'])} and {xr(f['pre']['agent-public']['cost_ratio'])}"),
        ("INV-16", f"no crossover down to 1/16 of dense KV per token; the speed-first design 25.6x to 52.6x dearer (dense), 43.6x to 78.9x (latent), 43.6x to 81.6x (hybrid), 24.5x to 79.5x (Mixtral-8x22B)",
         ladder_sentence(o)),
        ("INV-17", f"break-even value of time {dol(i17['v_star_range_70b'][0])} to {dol(i17['v_star_range_70b'][1])} an hour (70B) and {dol(i17['v_star_range_8b'][0])} to {dol(i17['v_star_range_8b'][1])} (8B); measured workloads {dol(i17['presets_70b']['agent-measured'])}, {dol(i17['presets_70b']['agent'])} and {dol(i17['presets_70b']['agent-public'])}; a waiting developer justifies speed-first in {i17['developer_wins_70b'][0]} to {i17['developer_wins_70b'][2]} of 36 cells at 70B",
         f"break-even {dol(s70['v_star_min'])} to {dol(s70['v_star_max'])} an hour (70B) and {dol(s8['v_star_min'])} to {dol(s8['v_star_max'])} (8B); measured workloads {dol(f['pre']['agent-measured']['v_star'])}, {dol(f['pre']['agent']['v_star'])} and {dol(f['pre']['agent-public']['v_star'])}; a waiting developer justifies speed-first in {f['wins_dev'][0]} to {f['wins_dev'][2]} of {f['cells_sc']} points at 70B"),
    ]
    why = ("INV-19 found two faults in the capacity probe that INV-08, INV-15, INV-16 and INV-17 used. (1) Its step ladder is coarse: 40 sessions, then 16, 8 and 4. A near-miss of the 90% latency target at 40 sessions drops the capacity to 16, "
           "which understated the capacity-first chip by up to 2.5x (about 8x on some reasoning cells), and a one-point change of the threshold moved one cell's cost per task 2.75x. "
           "(2) Its fixed arrival rate of 3 sessions a second caps the sessions in progress at about 300 (Little's law), so it could never measure the speed-first design, which holds more than 500 and, in the map re-run here, "
           f"{s70['in_progress_speed_min']:,.0f} to {s70['in_progress_speed_max']:,.0f} sessions in progress at the target. Its cost per task was overstated by a factor that INV-19 measured as 14x to 40x in six cells. "
           "The probe is unchanged as the default; INV-19's bracketing probe (a measured run on each side of the capacity, no utilisation-law factor) is used throughout this map.")
    keep = ("What holds: capacity-first is the cheaper design on cost per successful task, and speed-first finishes tasks sooner everywhere (task latency comes from light-load runs, which the probe does not touch). "
            f"What does not: the size of the cost gap (the 70B range of {xr(i15['summary_70b']['cost_ratio_min'])} to {xr(i15['summary_70b']['cost_ratio_max'])} became {xr(s70['cost_ratio_min'])} to {xr(s70['cost_ratio_max'])}), the margin behind 'no crossover' (a wide margin became a narrow one in the coding corner), and every break-even value of time.")
    return rows, why, keep


def ladder_sentence(o):
    lad = o["ladder"]
    if not lad["rows"]:
        return "the KV ladder was not re-run"
    rs = [r["ratio"] for r in lad["rows"]]
    full = next((r for r in lad["rows"] if r["kv_scale"] == 1.0), None)
    up = [r for r in lad["rows"] if not r["bracketed"]]
    return (f"at INV-16's ladder cell (shape 0, 90% tool share) the speed-first design is {xr(full['ratio']) if full else ''} dearer at full KV and at most {xr(max(rs))} at any step down to 1/16 of dense KV per token "
            f"(INV-16: {xr(min(o['earlier']['inv16']['ladder_ratios']))} to {xr(max(o['earlier']['inv16']['ladder_ratios']))}); {len(up)} of the {len(rs)} speed-first brackets did not close, so those ratios are upper bounds, and the speed-first cost does not fall with KV (INV-16: busy-limited, KV 4% full); "
            + "no crossover is found down to 1/16 of dense KV at this cell (the capacity-first cost falls with KV; the speed-first cost is taken to stay near its full-KV value, which INV-16 found and the open brackets do not re-measure)")


def md_table(head, rows):
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]


def render(o, f):
    H = headlines(o, f)
    rows, why, keep = correction(o, f)
    L = [f"# INV-20: the speed-first against capacity-first map, re-run with a measured capacity", "",
         f"Rung R4 (system-level simulation; nothing measured on hardware). Generated by `scripts/inv20_corrected_crossover.py` from `inv20_map_raw.json` (the simulator's `examples/corrected_map.json`) and the earlier results it corrects. "
         f"Seeds {', '.join(str(s) for s in o['meta']['seeds'])} at 70B on the full 6 x 6 grid, seed 1 at 8B on a 3 x 3 grid, and the three measured workloads. Both designs are scored with INV-19's bracketing probe. Corrected {CORRECTED}.", "",
         "## Headlines", ""]
    for n, (h, body, meth, cav) in enumerate(H, 1):
        L += [f"{n}. **{h}** {body} Method: {meth} Caveat: {cav}", ""]
    L += ["## Correction, " + CORRECTED, "", f"Corrected {CORRECTED}. Earlier versions of this investigation's results said the following; the figures changed because the capacity probe understated the capacity-first chip and could not measure the speed-first design.", ""]
    L += md_table(["Report", "Said", "Now"], [(a, b, c) for a, b, c in rows]) + ["", why, "", keep, "",
          "The earlier JSON and write-up files (`inv15_*`, `inv16_*`, `inv17_*`) are kept as they were; each is superseded where it conflicts with this file.", ""]
    for size in ("70b", "8b"):
        b = o["sizes"][size]
        cells = b["grid"]["cells"]
        ts, ss = b["grid"]["t_grid"], b["grid"]["s_grid"]
        cm = {(c["t"], c["share"]): c for c in cells}
        L += [f"## Cost ratio, speed-first over capacity-first, {size.upper()} (mean over seeds; range over seeds in brackets)", "",
              "Rows: tool share. Columns: input tokens per output token. A mark `*` means the speed-first bracket did not close, so the ratio is an upper bound.", ""]
        head = ["Tool share"] + [f"{next(c['ratio'] for c in cells if c['t'] == t):.0f} to 1" for t in ts]
        tr = []
        for sh in ss:
            row = [f"{int(sh * 100)}%"]
            for t in ts:
                c = cm.get((t, sh))
                row.append("" if not c else f"{xr(c['cost_ratio'])}{'' if c['bracketed'] else '*'} ({xr(c['cost_ratio_min'])} to {xr(c['cost_ratio_max'])})" if c["n_seeds"] > 1 else f"{xr(c['cost_ratio'])}{'' if c['bracketed'] else '*'}")
            tr.append(row)
        L += md_table(head, tr) + [""]
        L += [f"## Break-even value of time v*, {size.upper()} ($ per hour; mean over seeds)", ""]
        tr = []
        for sh in ss:
            row = [f"{int(sh * 100)}%"]
            for t in ts:
                c = cm.get((t, sh))
                row.append("" if not c else dol(c["v_star"]))
            tr.append(row)
        L += md_table(head, tr) + [""]
    pr = f["b70"]["presets"]
    L += ["## Measured workloads (70B)", ""] + md_table(
        ["Workload", "Input to output", "Tool share (capacity-first)", "Cost capacity-first", "Cost speed-first", "Ratio (range over seeds)", "v* ($ per hour)", "Latency capacity / speed (s)", "Sessions in progress (speed-first)"],
        [(k, f"{p['ratio']:.0f} to 1", pct(p["tool_share_capacity"]), usd(p["usd_capacity"]), usd(p["usd_speed"]), f"{xr(p['cost_ratio'])} ({xr(p['cost_ratio_min'])} to {xr(p['cost_ratio_max'])})",
          dol(p["v_star"]), f"{p['lat_capacity_s']:.0f} / {p['lat_speed_s']:.0f}", f"{p['in_progress_speed']:,.0f}") for k, p in pr.items()]) + [""]
    L += ["## Value-of-time scenarios (INV-17's, unchanged)", ""] + md_table(
        ["Scenario", "Value ($ per hour)", "70B points where speed-first has the lower total", "8B points (of 9)"],
        [(f"({sc['id']}) {sc['name']}", dol(v), f"{f['b70']['scenarios'][sc['id']][i]['speed_wins']} of {f['cells_sc']}", f"{f['b8']['scenarios'][sc['id']][i]['speed_wins']} of {f['b8']['scenarios'][sc['id']][i]['cells']}")
         for sc in o["meta"]["scenarios"] for i, v in enumerate(sc["values"])]) + [""]
    L += ["## Per-stage cross-check (INV-18's model, one seed)", ""]
    if o["stages"]:
        L += md_table(["Cell", "Bracket", "Cost per task, per-stage speed-first", "Cost per task, instance-model speed-first (map)", "Cost per task, capacity-first (map)", "Sessions in progress", "Busiest stage busy"],
                      [(s["cell"], f"{s['lo']} to {s['hi']}" if s["hi"] else f"{s['lo']}+", usd(s["usd_per_task"]), usd(stage_ref(o, s, "usd_speed")), usd(stage_ref(o, s, "usd_capacity")),
                        f"{s['sessions_in_progress']:,.0f}", pct(s["stage_busy_frac_bottleneck"])) for s in o["stages"]])
        L += ["", "Method: INV-18's per-stage pipeline (`--pipeline stages`, every stage a server, per-stage KV, running-row limit lifted), bracketed as the map is, with a ceiling of 1,280 sessions. The cost uses the utilisation limit capped at the run's own (as INV-18). The map's instance model charges every stage for the whole step; the per-stage model simulates the stage fill.", ""]
    L += ["## INV-16's KV ladder, re-run (one cell)", ""]
    if o["ladder"]["rows"]:
        L += md_table(["KV per token, fraction of dense", "Capacity-first cost", "Speed-first cost", "Ratio", "INV-16's ratio", "Capacity-first sessions per chip", "Capacity-first limit"],
                      [(f"{r['kv_scale']:g}", usd(r["cost_capacity"]), ("" if r["bracketed"] else "up to ") + usd(r["cost_speed"]), ("" if r["bracketed"] else "at most ") + xr(r["ratio"]), xr(next(q["ratio"] for q in o["ladder"]["old_rows"] if q["kv_scale"] == r["kv_scale"])),
                        f"{r['sessions_per_chip_capacity']:.1f}", r["limit_capacity"]) for r in o["ladder"]["rows"]]) + [""]
    L += ["## Assumptions", "",
          "- **Probe.** INV-19's bracketing probe: start at 40 sessions, double while the 90% target is met (up to the ceiling) or halve while it is missed, bisect the session count to within 10%; capacity is the sessions in progress of the largest count that met the target (a measured point). Above 40 sessions the arrival rate is 3n/40 per second.",
          "- **Ceiling.** 2,560 sessions in the first pass; brackets that met the target there were re-run with a ceiling of 10,240 (the earlier records are kept in the simulator's `corrected_map_brackets.jsonl`; the later line replaces the earlier one in the report).",
          "- **Designs, price rule, stack.** As INV-15 (four HBM3e stacks per chip; 1 GiB SRAM per chip with HBM for KV and pipeline overlap at M = pp; an H100 at $3.00 an hour; $0.08 per kWh; PUE 1.3; INV-06's best software stack).",
          "- **Workloads.** INV-15's constructed shapes between a coding-agent anchor and a reasoning-heavy anchor, tool share defined on the capacity-first design at light load; the three measured presets. Seed 2 recalibrates the tool wait per seed (INV-16's rule).",
          "- **Value of time.** INV-17's definition and public labour figures (BLS), imported from `inv17_value_of_latency.py`.", "",
          "## Limits", "",
          f"- Two seeds at 70B and one at 8B: single-seed ratios move by up to {pct(f['s70']['cost_ratio_cv_max'])} (coefficient of variation) at 70B.",
          f"- {f['closed_all']} of {o['meta']['n_brackets']} brackets are not closed (met the target at the highest ceiling tried; {f['open_cells']} map cells have at least one); for these the speed-first cost is an upper bound and the ratio is too. All of them are speed-first brackets at a tool share of 70% or 90%, where tasks last long and a cluster holds more sessions. A first pass with a ceiling of 2,560 sessions left {f['closed_all'] + o['meta']['n_extended']} brackets open; the {o['meta']['n_extended']} nearest to parity (the coding shape at 70% and 90% tool share, and the next lowest) were re-run with a ceiling of 10,240 sessions and closed; the others were not re-run, and their upper-bound ratios are {xr(f['open_min_ratio'])} or more, so a crossover is not in reach there (the extension lowered the speed-first cost by {pct(f['ext_drop_min'])} to {pct(f['ext_drop_max'])}). The KV ladder's speed-first brackets below full KV are open for the same reason." if f["closed_all"] else "- Every bracket closed below its ceiling.",
          "- The target-met test is noisy near the threshold (a 0.8-point change flips it): a bracket is a bracket of the noise.",
          "- The speed-first cost holds only if the cluster is kept at the sessions in progress listed; the probe is a burst, not a steady load.",
          "- The 8B map is 3 x 3 on one seed; the INV-16 shape maps (latent attention, hybrid, Mixtral) and the sensitivity cases (SRAM price, static power, per-token target) were not re-run.",
          "- Latency results are INV-15's light-load runs, unchanged.", ""]
    return L


def stage_ref(o, s, key):
    cm = {c["cell"]: c for c in o["sizes"]["70b"]["grid"]["cells"]}
    t, sh = (0.0, 0.10) if "coding" in s["cell"] else (1.0, 0.10)
    c = next((c for c in o["sizes"]["70b"]["grid"]["cells"] if c["t"] == t and c["share"] == sh), None)
    if not c:
        return None
    r1 = next(r for r in c["seeds"] if r["seed"] == 1)
    return r1["cost_speed" if key == "usd_speed" else "cost_capacity"]


def main():
    o = build()
    f = facts(o)
    o["headlines"] = [{"headline": h, "detail": d, "method": m, "caveat": c} for h, d, m, c in headlines(o, f)]
    rows, why, keep = correction(o, f)
    o["correction"] = {"date": CORRECTED, "rows": [{"report": a, "said": b, "now": c} for a, b, c in rows], "why": why, "kept": keep}
    o["meta"]["assumptions_inherited"] = ld("inv15_speed_vs_capacity.json")["meta"]["assumptions"]
    o["meta"]["published_output_lengths"] = ld("inv15_speed_vs_capacity.json")["meta"]["published_output_lengths"]
    path = os.path.join(RES, "inv20_corrected_crossover")
    with open(path + ".json", "w") as fh:
        json.dump(o, fh, indent=1, sort_keys=True)
        fh.write("\n")
    open(path + ".md", "w").write("\n".join(render(o, f)) + "\n")
    print("wrote", path + ".json and .md")


if __name__ == "__main__":
    main()
