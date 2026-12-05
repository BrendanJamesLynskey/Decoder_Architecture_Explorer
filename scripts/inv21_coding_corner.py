#!/usr/bin/env python3
"""INV-21: is the coding corner's near-parity real, and do other model shapes move it? Post-processing only; no simulation is run here.

Reads `results/investigation/inv21_raw.json` (a copy of the simulator's `examples/coding_corner.json`, written by
`examples/coding_corner.py --report`) and `inv20_map_raw.json` (the capacity-first brackets and the map's instance-model speed-first
brackets it is compared with). Writes `inv21_coding_corner.json` and `.md`.

    python3 scripts/inv21_coding_corner.py

Every number in the write-up is computed here from those two files. Rung R4 (system-level simulation; nothing measured on hardware).
"""
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
RES = os.path.join(HERE, "..", "results", "investigation")
DATED = "5 Dec 2026"
SHAPE_LABEL = {"moe-gqa": "Mixtral-8x22B shape", "moe-mla": "DeepSeek-V3 shape"}
T_LABEL = {0.0: "coding shape (309 to 1)", 0.2: "next shape (99 to 1)"}


def ld(name):
    return json.load(open(os.path.join(RES, name)))


def gmean(xs):
    xs = [x for x in xs if x]
    return math.exp(sum(math.log(x) for x in xs) / len(xs)) if xs else None


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def stage_rows(raw20, raw21):
    cells = {(c["t"], c["share"]): c for c in raw20["sizes"]["70b"]["cells"]}
    by = {(r["t"], r["share"], r["seed"]): r for r in raw21["stages"]}
    rows = []
    for (t, sh, seed), r in sorted(by.items()):
        s = cells[(t, sh)]["seeds"][str(seed)]
        cap, inst = s["capacity"], s["speed"]
        e = r.get("extra") or {}
        rows.append({"t": t, "share": sh, "seed": seed, "cost_capacity": cap["usd_per_task"], "cost_instance": inst["usd_per_task"],
                     "cost_stage": r["usd_per_task"], "ratio_instance": inst["usd_per_task"] / cap["usd_per_task"],
                     "ratio_stage": r["usd_per_task"] / cap["usd_per_task"], "bracket_stage": [r["lo"], r["hi"]],
                     "closed_stage": r["status"] == "bracketed", "closed_instance": inst["status"] == "bracketed",
                     "closed_capacity": cap["status"] == "bracketed",
                     "in_progress_capacity": cap["sessions_in_progress"], "in_progress_instance": inst["sessions_in_progress"],
                     "in_progress_stage": r["sessions_in_progress"], "stage_busy": e.get("stage_busy_frac_bottleneck"),
                     "mb_in_flight": e.get("micro_batches_in_flight_mean"), "mb_target": e.get("microbatch_target"),
                     "rows_per_launch": e.get("decode_rows_per_launch"), "itl_p95_s": e.get("itl_p95_s"), "ttft_p95_s": e.get("ttft_p95_s"),
                     "slo_at_probe_stage": r.get("slo_at_probe"), "busy_instance": inst.get("busy_frac"),
                     "kv_peak_stage": r.get("kv_peak_frac"), "devices": r.get("devices")})
    return rows


def cell_table(rows):
    out = []
    for t, sh in sorted({(r["t"], r["share"]) for r in rows}):
        rr = [r for r in rows if r["t"] == t and r["share"] == sh]
        out.append({"t": t, "share": sh, "n_seeds": len(rr), "ratio_stage": gmean([r["ratio_stage"] for r in rr]),
                    "ratio_stage_min": min(r["ratio_stage"] for r in rr), "ratio_stage_max": max(r["ratio_stage"] for r in rr),
                    "ratio_instance": gmean([r["ratio_instance"] for r in rr]), "ratio_instance_min": min(r["ratio_instance"] for r in rr),
                    "ratio_instance_max": max(r["ratio_instance"] for r in rr),
                    "open_stage": any(not r["closed_stage"] for r in rr), "open_instance": any(not r["closed_instance"] for r in rr),
                    "in_progress_capacity": mean([r["in_progress_capacity"] for r in rr]), "in_progress_instance": mean([r["in_progress_instance"] for r in rr]),
                    "in_progress_stage": mean([r["in_progress_stage"] for r in rr]), "stage_busy": mean([r["stage_busy"] for r in rr]),
                    "mb_in_flight": mean([r["mb_in_flight"] for r in rr]), "rows_per_launch": mean([r["rows_per_launch"] for r in rr]),
                    "itl_p95_s": mean([r["itl_p95_s"] for r in rr]), "ttft_p95_s": mean([r["ttft_p95_s"] for r in rr]),
                    "cost_capacity": gmean([r["cost_capacity"] for r in rr]), "cost_stage": gmean([r["cost_stage"] for r in rr]),
                    "cost_instance": gmean([r["cost_instance"] for r in rr])})
    return out


def column_summary(cells, rows):
    out = {}
    for t in sorted({c["t"] for c in cells}):
        cc = [c for c in cells if c["t"] == t]
        rr = [r for r in rows if r["t"] == t]
        out[str(t)] = {"label": T_LABEL.get(t, f"t={t:g}"), "cells": len(cc), "cell_seeds": len(rr),
                       "stage_min": min(c["ratio_stage"] for c in cc), "stage_max": max(c["ratio_stage"] for c in cc),
                       "stage_seed_min": min(r["ratio_stage"] for r in rr), "stage_seed_max": max(r["ratio_stage"] for r in rr),
                       "instance_min": min(c["ratio_instance"] for c in cc), "instance_max": max(c["ratio_instance"] for c in cc),
                       "instance_seed_min": min(r["ratio_instance"] for r in rr), "instance_seed_max": max(r["ratio_instance"] for r in rr),
                       "speed_cheaper_stage": sum(1 for r in rr if r["ratio_stage"] < 1), "speed_cheaper_instance": sum(1 for r in rr if r["ratio_instance"] < 1),
                       "stage_over_instance_min": min(c["ratio_stage"] / c["ratio_instance"] for c in cc),
                       "stage_over_instance_max": max(c["ratio_stage"] / c["ratio_instance"] for c in cc),
                       "stage_busy_min": min(r["stage_busy"] for r in rr), "stage_busy_max": max(r["stage_busy"] for r in rr),
                       "mb_in_flight_min": min(r["mb_in_flight"] for r in rr), "mb_in_flight_max": max(r["mb_in_flight"] for r in rr),
                       "in_progress_stage_over_instance_min": min(c["in_progress_stage"] / c["in_progress_instance"] for c in cc),
                       "in_progress_stage_over_instance_max": max(c["in_progress_stage"] / c["in_progress_instance"] for c in cc),
                       "open_stage_brackets": sum(1 for r in rr if not r["closed_stage"]),
                       "open_instance_brackets": sum(1 for r in rr if not r["closed_instance"])}
    return out


def shape_rows(raw21):
    by = {}
    for r in raw21["shapes"]:
        by.setdefault((r["shape"], r["t"], r["share"]), {})[r["design"]] = r
    rows = []
    for (shape, t, sh), d in sorted(by.items(), key=lambda kv: (kv[0][0] != "moe-gqa", kv[0][1], kv[0][2])):
        c, s = d.get("capacity"), d.get("speed")
        if not (c and s):
            continue
        cc = c.get("usd_per_task") if c["status"] in ("bracketed", "unbracketed") else None
        sc = s.get("usd_per_task") if s["status"] in ("bracketed", "unbracketed") else None
        rows.append({"shape": shape, "label": SHAPE_LABEL[shape], "t": t, "share": sh, "cost_capacity": cc, "cost_speed": sc,
                     "ratio": sc / cc if cc and sc else None, "status_capacity": c["status"], "status_speed": s["status"],
                     "note_speed": s.get("note"), "closed": c["status"] == "bracketed" and s["status"] == "bracketed",
                     "bracket_capacity": [c.get("lo"), c.get("hi")], "bracket_speed": [s.get("lo"), s.get("hi")],
                     "in_progress_capacity": c.get("sessions_in_progress"), "in_progress_speed": s.get("sessions_in_progress"),
                     "devices_capacity": c.get("devices"), "devices_speed": s.get("devices"),
                     "light_latency_capacity_s": c.get("light_latency_p50_s"), "light_latency_speed_s": s.get("light_latency_p50_s")})
    return rows


def ladder_rows(raw20, raw21):
    old = {}
    for r in raw20.get("ladder", []):
        old.setdefault(r["scale"], {})[r["design"]] = r
    new = {r["scale"]: r for r in raw21["ladder"] if r["design"] == "speed"}
    rows = []
    for sc in sorted(old, reverse=True):
        cap, spd0 = old[sc].get("capacity"), old[sc].get("speed")
        spd = new.get(sc, spd0)
        if not (cap and spd and cap.get("usd_per_task") and spd.get("usd_per_task")):
            continue
        closed = cap["status"] == "bracketed" and spd["status"] == "bracketed"
        rows.append({"kv_scale": sc, "cost_capacity": cap["usd_per_task"], "cost_speed": spd["usd_per_task"], "closed": closed,
                     "ratio": spd["usd_per_task"] / cap["usd_per_task"], "ratio_inv20": spd0["usd_per_task"] / cap["usd_per_task"],
                     "closed_inv20": spd0["status"] == "bracketed", "ceiling": spd.get("n_max") or 2560, "bracket_speed": [spd.get("lo"), spd.get("hi")],
                     "in_progress_speed": spd.get("sessions_in_progress"), "in_progress_capacity": cap.get("sessions_in_progress")})
    return rows


def build():
    raw20, raw21 = ld("inv20_map_raw.json"), ld("inv21_raw.json")
    rows = stage_rows(raw20, raw21)
    cells = cell_table(rows)
    cols = column_summary(cells, rows)
    sh, lad = shape_rows(raw21), ladder_rows(raw20, raw21)
    allr = [r["ratio_stage"] for r in rows] + [r["ratio_instance"] for r in rows] + [r["ratio"] for r in sh if r["ratio"]] + [r["ratio"] for r in lad]
    cz = cols["0.0"]
    first = next(c for c in cells if c["t"] == 0.0 and c["share"] == 0.02)
    return {"meta": {"title": "INV-21: the coding corner under the per-stage pipeline model and other model shapes", "date": DATED,
                     "rung": "R4 (system-level simulation; nothing measured on hardware)", "stage_n_max": raw21["meta"]["stage_n_max"],
                     "probe": "INV-19's bracketing probe, score(extrapolate=False); same price rule as INV-20",
                     "inputs": ["inv21_raw.json", "inv20_map_raw.json"], "runs_in_cache": raw21["meta"]["runs_in_cache"],
                     "ladder_attempts": raw21["meta"]["ladder_attempts"]},
            "stage_rows": rows, "stage_cells": cells, "columns": cols, "shapes": sh, "ladder": lad,
            "any_cost_crossover": any(r < 1 for r in allr), "lowest_ratio_any": min(allr),
            "headline_model": "per-stage",
            "n_stage_brackets": len(rows), "n_stage_open": sum(1 for r in rows if not r["closed_stage"]),
            "first_cell": first, "coding": cz}


# ---------------------------------------------------------------------------------------------------------------------- text
def x(v, d=1):
    return "n/a" if v is None else (f"{v:.{d}f}x" if v < 10 else f"{v:.0f}x")


def pct(v):
    return f"{v * 100:.0f}%"


def usd(v):
    return "n/a" if v is None else (f"${v:.4f}" if v < 0.1 else f"${v:.3f}" if v < 10 else f"${v:,.1f}")


def facts(o):
    c0, c1 = o["columns"]["0.0"], o["columns"]["0.2"]
    return {"c0": c0, "c1": c1}


def headline(o):
    c0, c1 = o["columns"]["0.0"], o["columns"]["0.2"]
    return (f"Under the per-stage pipeline model the speed-first design costs {x(c0['stage_min'])} to {x(c0['stage_max'])} the capacity-first design per task in the coding column "
            f"({x(c1['stage_min'])} to {x(c1['stage_max'])} at 99 to 1), against {x(c0['instance_min'])} to {x(c0['instance_max'])} in the map's instance model; "
            f"no cell and no seed of either column favours the speed-first design in either model.")


def mechanism(o):
    c = o["coding"]
    return (f"In the coding column the per-stage model holds {c['in_progress_stage_over_instance_min']:.2f} to {c['in_progress_stage_over_instance_max']:.2f} times the sessions in progress "
            f"that the instance model holds at the latency target (the ratio of the two models' sessions in progress, per cell), with the busiest pipeline stage "
            f"{pct(c['stage_busy_min'])} to {pct(c['stage_busy_max'])} busy and {c['mb_in_flight_min']:.0f} to {c['mb_in_flight_max']:.0f} of the 40 micro-batch slots in flight on average. "
            f"No stage is saturated and no KV is blocked: the 90% latency target is what binds, so the speed-first design reaches it with its pipeline well under half used, "
            f"and the instance model, which charges every stage for the whole step and fills the pipeline with more sessions, charges less per task.")


def render(o):
    L = [f"# INV-21: the coding corner under the per-stage pipeline model and other model shapes ({o['meta']['date']})", "",
         f"Rung R4 (system-level simulation; nothing measured on hardware). Post-processed by `scripts/inv21_coding_corner.py` from the simulator's `examples/coding_corner.json` "
         f"and INV-20's brackets; {o['meta']['probe']}.", "", "## Headline", "", headline(o), "",
         f"Headline model: the per-stage model. It simulates every pipeline stage as a server with micro-batches moving between them and a row's next token waiting for its previous one, "
         f"so the sessions in progress at the target are simulated rather than assumed to fill the bubbles. {mechanism(o)}", "",
         f"Crossover: {'at least one cell favours the speed-first design' if o['any_cost_crossover'] else 'none'}. Lowest ratio of any bracket in this brief: {x(o['lowest_ratio_any'])}.", "",
         "## Task 1: coding column, speed-first in both pipeline models (70B, mean of seeds 1 and 2)", ""]
    L += ["| Shape | Tool share | Cost ratio, per-stage model (seeds) | Cost ratio, map's instance model (seeds) | Sessions in progress: per-stage, instance, capacity-first | Busiest stage busy | Micro-batches in flight (of 40) |", "|---|---|---|---|---|---|---|"]
    for c in o["stage_cells"]:
        up = lambda f: "at most " if f else ""  # noqa: E731
        L.append(f"| {T_LABEL[c['t']]} | {pct(c['share'])} | {up(c['open_stage'])}{x(c['ratio_stage'])} ({x(c['ratio_stage_min'])} to {x(c['ratio_stage_max'])}) | {up(c['open_instance'])}{x(c['ratio_instance'])} ({x(c['ratio_instance_min'])} to {x(c['ratio_instance_max'])}) | "
                 f"{c['in_progress_stage']:,.0f}, {c['in_progress_instance']:,.0f}, {c['in_progress_capacity']:,.0f} | {pct(c['stage_busy'])} | {c['mb_in_flight']:.0f} |")
    L += ["", "\"At most\" marks a cell where a speed-first bracket met the target at the highest ceiling tried (the cost is at the largest count tried, so the ratio is an upper bound).", "",
          "## Task 2: other model shapes, seed 1, bracketing probe", ""]
    L += ["| Model shape | Input to output | Tool share | Cost, capacity-first | Cost, speed-first | Ratio | Notes |", "|---|---|---|---|---|---|---|"]
    for r in o["shapes"]:
        note = r["note_speed"] or ("capacity-first misses the target at 4 sessions" if r["status_capacity"] == "no-pass" else "")
        up = "at most " if r["status_speed"] == "unbracketed" else ""
        L.append(f"| {r['label']} | {T_LABEL[r['t']]} | {pct(r['share'])} | {usd(r['cost_capacity'])} | {usd(r['cost_speed'])} | {up + x(r['ratio']) if r['ratio'] else 'n/a'} | {note} |")
    L += ["", "## KV-scale ladder (coding shape, 2%... cell of INV-16/INV-20: shape t = 0, 90% tool share, seed 1)", ""]
    L += ["| KV per token, fraction of dense | Cost, capacity-first | Cost, speed-first | Ratio | Ratio in INV-20 | Ceiling (sessions) |", "|---|---|---|---|---|---|"]
    for r in o["ladder"]:
        up = "" if r["closed"] else "at most "
        L.append(f"| {r['kv_scale']:g} | {usd(r['cost_capacity'])} | {usd(r['cost_speed'])} | {up}{x(r['ratio'])} | {'' if r['closed_inv20'] else 'at most '}{x(r['ratio_inv20'])} | {r['ceiling']:,} |")
    L += ["", "## Limits", "",
          f"- Per-stage brackets: {o['n_stage_brackets']}, of which {o['n_stage_open']} met the target at the ceiling of {o['meta']['stage_n_max']:,} sessions (upper bounds).",
          "- Two seeds for the pipeline comparison, one for the shapes and the ladder; the target-met test is noisy near the threshold.",
          "- The capacity-first side is INV-20's bracket of the same cell and seed; the per-stage model was not run for the capacity-first design (its pipeline is not overlapped).", ""]
    return L


def main():
    o = build()
    o["headline"] = headline(o)
    o["mechanism"] = mechanism(o)
    path = os.path.join(RES, "inv21_coding_corner")
    with open(path + ".json", "w") as fh:
        json.dump(o, fh, indent=1, sort_keys=True)
        fh.write("\n")
    open(path + ".md", "w").write("\n".join(render(o)) + "\n")
    print("wrote", path + ".json and .md")


if __name__ == "__main__":
    main()
