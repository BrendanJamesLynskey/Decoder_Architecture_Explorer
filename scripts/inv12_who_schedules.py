#!/usr/bin/env python3
"""INV-12: who schedules. Reads the simulator's sweep (`results/investigation/inv12_sched_placement_raw.json`, from
`Disaggregated_Inference_Sim/examples/sched_placement.py`, rung R4) and writes `results/investigation/inv12_who_schedules.json`
and the generated tables of `inv12_who_schedules.md` (between the markers `<!-- inv12-tables:start -->` and `<!-- inv12-tables:end -->`).

    python3 scripts/inv12_who_schedules.py
"""
import json
import os
import re
import statistics as st
from collections import defaultdict

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
RAW = os.path.join(ROOT, "results", "investigation", "inv12_sched_placement_raw.json")
OUT = os.path.join(ROOT, "results", "investigation", "inv12_who_schedules.json")
MD = os.path.join(ROOT, "results", "investigation", "inv12_who_schedules.md")
START, END = "<!-- inv12-tables:start -->", "<!-- inv12-tables:end -->"
PER_SEQ, PER_SESSION = 1e-6, 0.2e-6          # as in the sweep (ASSUMPTIONS)
RTTS, BASES = [2e-6, 10e-6, 50e-6], [20e-6, 200e-6, 2e-3]
FRAC = 0.05


def us(x):
    return f"{x * 1e6:g} us" if x < 1e-3 else f"{x * 1e3:g} ms"


def pct(x):
    return "n/a" if x is None else f"{x * 100:+.1f}%"


def med(xs):
    xs = [x for x in xs if x is not None]
    return st.median(xs) if xs else None


def rel(x, b):
    return None if x is None or not b else (x - b) / b


def main():
    raw = json.load(open(RAW))
    recs = [r for r in raw["results"] if "error" not in r]
    errors = [r for r in raw["results"] if "error" in r]
    by = {}
    for r in recs:
        j = r["job"]
        by[(j["chip"], j["model"], j["preset"], j["rate"], j["sched"], j.get("rtt"), j.get("base"))] = r
    cells = sorted({k[:4] for k in by})
    chips = sorted({k[:2] for k in by})

    def delta(cell, mode, rtt, base, metric):
        x, b = by.get((*cell, mode, rtt, base)), by.get((*cell, "none", None, None))
        return rel(x[metric], b[metric]) if x and b else None

    out = {"meta": {**raw["meta"], "analysis": "scripts/inv12_who_schedules.py", "cells": len(cells), "errors": len(errors),
                    "noise": "one seed per cell; closed-loop sessions reorder under small shifts, so latency, energy and cost changes "
                             "below about 2% have no reliable sign; single cells move by up to about 10% either way at 0.1% to 0.4% exposed time; the exposed-time share is exact"},
           "step_time": {}, "exposed_share": {}, "task_deltas": {}, "break_even": {}, "onchip": {}}
    lines = []
    # step times
    lines += ["### Table 1. Mean engine step time and batch, with no scheduling cost (R4, 1 seed per cell, mean of the cells)", "",
              "| Chip | Model | Mean step (ms) | Mean batch per step |", "|---|---|---|---|"]
    for chip, model in chips:
        rs = [by[(*c, "none", None, None)] for c in cells if c[:2] == (chip, model) and (*c, "none", None, None) in by]
        if not rs:
            continue
        ms, mb = st.mean(r["mean_step_s"] for r in rs), st.mean(r["mean_batch"] for r in rs)
        out["step_time"][f"{chip}|{model}"] = {"mean_step_s": ms, "mean_batch": mb}
        lines.append(f"| {chip} | {model} | {ms * 1e3:.3f} | {mb:.2f} |")
    # exposed share
    for mode in ("host", "overlapped"):
        lines += ["", f"### Table {2 if mode == 'host' else 3}. Share of device busy time added as waiting for the decision, `{mode}` "
                      "(R4; mean over the workloads and loads of the cell group; rows: round trip and host scheduler base)", "",
                  "| Chip | Model | " + " | ".join(f"rtt {us(r)} / base {us(b)}" for r in RTTS for b in BASES) + " |",
                  "|---|---|" + "---|" * (len(RTTS) * len(BASES))]
        for chip, model in chips:
            row = []
            for rtt in RTTS:
                for base in BASES:
                    v = [by[(*c, mode, rtt, base)]["sched"]["exposed_frac_of_busy"] for c in cells
                         if c[:2] == (chip, model) and (*c, mode, rtt, base) in by]
                    m = st.mean(v) if v else None
                    out["exposed_share"].setdefault(mode, {})[f"{chip}|{model}|{rtt}|{base}"] = m
                    row.append("n/a" if m is None else f"{m * 100:.2f}%")
            lines.append(f"| {chip} | {model} | " + " | ".join(row) + " |")
    # task deltas
    lines += ["", "### Table 4. Median change against no scheduling cost over the cells (R4): latency p50, energy per successful task, "
                  "cost per successful task (held device-seconds), tokens/s/user p50", "",
              "| Mode | Round trip | Host base | Latency p50 | Energy / task | Cost / task | Tokens/s/user |", "|---|---|---|---|---|---|---|"]
    variants = [("onchip", None, None)] + [(m, r, b) for m in ("host", "overlapped") for r in RTTS for b in BASES]
    for mode, rtt, base in variants:
        d = {k: med([delta(c, mode, rtt, base, m) for c in cells])
             for k, m in (("latency", "latency_p50"), ("energy", "j_per_success"), ("cost", "usd_held"), ("tok_s_user", "tok_s_user_p50"))}
        out["task_deltas"][f"{mode}|{rtt}|{base}"] = d
        lines.append(f"| {mode} | {us(rtt) if rtt else '-'} | {us(base) if base else '-'} | {pct(d['latency'])} | {pct(d['energy'])} | "
                     f"{pct(d['cost'])} | {pct(d['tok_s_user'])} |")
    # break-even
    lines += ["", "### Table 5. Break-even step time (analytic from the stated decision-time form; R4 inputs, no simulation)", "",
              "Host scheduling costs more than 5% of decode time when decision time d exceeds 5% of the step: step < 20 d. "
              "`overlapped` exposes cost only when d exceeds the step: step < d.", "",
              "| Round trip | Host base | d at batch 1 (us) | d at batch 8, 50 sessions (us) | `host` break-even step, batch 1 / batch 8 | `overlapped` exposed below step |",
              "|---|---|---|---|---|---|"]
    for rtt in RTTS:
        for base in BASES:
            d1 = rtt + base + PER_SEQ + PER_SESSION
            d8 = rtt + base + 8 * PER_SEQ + 50 * PER_SESSION
            out["break_even"][f"{rtt}|{base}"] = {"d_batch1_s": d1, "d_batch8_s50sess_s": d8, "host_step_below_s": [20 * d1, 20 * d8],
                                                  "overlapped_step_below_s": [d1, d8]}
            lines.append(f"| {us(rtt)} | {us(base)} | {d1 * 1e6:.1f} | {d8 * 1e6:.1f} | {us(20 * d1)} / {us(20 * d8)} | {us(d1)} / {us(d8)} |")
    # decision as a share of a pure decode step
    ds = raw["meta"]["decode_steps_ctx8192"]
    lines += ["", "### Table 6. Decision time as a share of a pure decode step (R4 cost model, batch 8, 8,192-token context per sequence, "
                  "50 sessions held; the host decision is `host` mode, every step, no events)", "",
              "| Chip | Model | Decode step (ms) | " + " | ".join(f"rtt {us(r)} / base {us(b)}" for r in RTTS for b in BASES) + " |",
              "|---|---|---|" + "---|" * (len(RTTS) * len(BASES))]
    out["decode_share"] = {}
    for key, v in ds.items():
        step = v["decode_step_us"]["8"] * 1e-6
        row = []
        for rtt in RTTS:
            for base in BASES:
                d8 = rtt + base + 8 * PER_SEQ + 50 * PER_SESSION
                out["decode_share"].setdefault(key, {})[f"{rtt}|{base}"] = d8 / step
                row.append(f"{d8 / step * 100:.2f}%")
        lines.append(f"| {key.split('|')[0]} | {key.split('|')[1]} | {step * 1e3:.2f} | " + " | ".join(row) + " |")
    out["decode_steps_us"] = {k: v["decode_step_us"] for k, v in ds.items()}
    # measured check: is the 5% line crossed in the runs
    lines += ["", "### Table 7. Measured check of the 5% line: share of runs (of the cells) in which `host` adds more than 5% of busy time, "
                  "and the mean step of those cells", "",
              "| Round trip | Host base | Runs over 5% | Of | Mean step of the runs over 5% (ms) |", "|---|---|---|---|---|"]
    for rtt in RTTS:
        for base in BASES:
            rs = [by[(*c, "host", rtt, base)] for c in cells if (*c, "host", rtt, base) in by]
            over = [r for r in rs if r["sched"]["exposed_frac_of_busy"] > FRAC]
            out["break_even"][f"{rtt}|{base}"]["runs_over_5pct"] = [len(over), len(rs)]
            lines.append(f"| {us(rtt)} | {us(base)} | {len(over)} | {len(rs)} | "
                         f"{st.mean(r['mean_step_s'] for r in over) * 1e3:.3f} |" if over else f"| {us(rtt)} | {us(base)} | 0 | {len(rs)} | - |")
    # on-chip
    oc = [by[(*c, "onchip", None, None)]["sched"] for c in cells if (*c, "onchip", None, None) in by]
    out["onchip"] = {"exposed_frac_of_busy_max": max(s["exposed_frac_of_busy"] for s in oc), "mean_events_per_run": st.mean(s["events"] for s in oc)}
    tr = [by[(*c, "host", 10e-6, 200e-6)]["sched"] for c in cells if (*c, "host", 10e-6, 200e-6) in by]
    out["traffic"] = {"host_link_bytes_per_run_median": med([s["host_link_bytes"] for s in tr]),
                      "decisions_per_run_median": med([s["decisions"] for s in tr]), "events_per_run_median": med([s["events"] for s in tr])}
    json.dump(out, open(OUT, "w"), indent=1)
    open(OUT, "a").write("\n")
    block = START + "\n" + "\n".join(lines) + "\n" + END
    if os.path.exists(MD):
        t = open(MD).read()
        if START in t:
            open(MD, "w").write(re.sub(re.escape(START) + ".*?" + re.escape(END), lambda m: block, t, flags=re.S))
            return
    print(block)


if __name__ == "__main__":
    main()
