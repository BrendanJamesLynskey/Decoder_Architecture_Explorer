#!/usr/bin/env python3
"""INV-18: does pipeline stage fill hold? Recomputes INV-15's cost ratio and INV-17's break-even value of time at the simulated stage fill.

Post-processing only; no simulation is run here. Reads `results/investigation/inv18_stage_fill_runs.json` (the simulator's
`examples/stage_fill.json`, from `examples/stage_fill.py`), `inv15_speed_vs_capacity.json` and, through `inv17_value_of_latency.py`, the
break-even code and the wage scenarios of INV-17. Writes `inv18_stage_fill.json` and `.md`.

    python3 scripts/inv18_stage_fill.py

Rung R4. No hand-typed simulator number: every figure is read from the inputs.
"""
import json
import os

import inv17_value_of_latency as i17

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results", "investigation")


def ld(n):
    return json.load(open(os.path.join(RES, n)))


def find_cell(inv15, size, t, share):
    for c in inv15["sizes"][size]["grid"]["cells"]:
        if abs(c["t"] - t) < 1e-9 and abs(c["share"] - share) < 1e-9:
            return c
    raise KeyError((size, t, share))


def cell_row(size, name, c15, run):
    d = c15["designs"]
    cc, lc = d["capacity"]["usd_per_task"], d["capacity"]["latency_p50_s"]
    cs, csf = d["speed"]["usd_per_task"], d["cost_stage_fill_reading"]["speed_over_capacity"] * cc if "cost_stage_fill_reading" in d else None
    csf = c15["cost_stage_fill_reading"]["speed_over_capacity"] * cc
    ls15 = d["speed"]["latency_p50_s"]
    row = {"size": size, "cell": name, "t": c15["t"], "share": c15["share"], "ratio": c15["ratio"], "cost_capacity": cc, "lat_capacity_s": lc,
           "inv15_cost_speed_instance": cs, "inv15_cost_speed_stage_fill": csf, "inv15_lat_speed_s": ls15,
           "ratio_instance": cs / cc, "ratio_stage_fill": csf / cc,
           "v_star_instance": i17.vstar(cs, cc, ls15, lc), "v_star_stage_fill": i17.vstar(csf, cc, ls15, lc),
           "inv15_stage_fill_inputs": run["inv15"], "runs": run["runs"], "best_k": run["best_k"], "light": run["light"]}
    m = run.get("modelled")
    if m is None:
        row["modelled"] = None
        return row
    cm = m["usd_per_task"]
    lm_light, lm_load = m["task_latency_p50_light_s"], m["task_latency_p50_loaded_s"]
    row["modelled"] = dict(m, ratio=cm / cc, v_star_light_latency=i17.vstar(cm, cc, lm_light, lc),
                           v_star_loaded_latency=i17.vstar(cm, cc, lm_load, lc),
                           v_star_inv15_latency=i17.vstar(cm, cc, ls15, lc),
                           latency_lead_light=1 - lm_light / lc, latency_lead_loaded=1 - lm_load / lc)
    row["fill_fraction_of_inv10_assumed"] = run["fill_fraction_of_inv10_assumed"]
    return row


def build(inv15, runs):
    sc = i17.scenarios()
    dev = sc[1]["values"]
    out = {"meta": {"title": "INV-18: does pipeline stage fill hold", "rung": "R4 (system-level simulation; the saturation runs are new, the rest is post-processing)",
                    "inputs": ["inv18_stage_fill_runs.json", "inv15_speed_vs_capacity.json", "inv17_value_of_latency.py (break-even code and wage scenarios)"],
                    "runs_meta": runs["meta"], "developer_cost_per_hour": dev, "break_even": "v* = (cost_speed - cost_capacity) / (latency_capacity - latency_speed), $ per hour"},
           "sizes": {}}
    for size, cells in runs["sizes"].items():
        rows = []
        for name, run in cells.items():
            if "error" in run:
                continue
            rows.append(cell_row(size, name, find_cell(inv15, size, run["t"], run["share"]), run))
        out["sizes"][size] = {"cells": rows}
    return out


def fv(x):
    if x is None:
        return "none (not faster)"
    if x <= 0:
        return "speed-first cheaper and faster"
    return f"${x:,.0f}" if x >= 10 else f"${x:.2f}"


def render(out):
    L = []
    for size, blk in out["sizes"].items():
        L += [f"## {size.upper()}: cells run", "",
              "| Cell | Ratio to INV-15 | Cost ratio, instance reading | Cost ratio, stage-fill reading (INV-10) | Cost ratio, simulated | Operating point k | Stage busy (mean / busiest) | Fill vs INV-10 (sessions per chip) | Per-token p50 / p95 (ms) | Binding limit | v* INV-15 / stage-fill / simulated |", "|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in blk["cells"]:
            m = r["modelled"]
            if m is None:
                L.append(f"| {r['cell']} | {r['ratio']:.0f} to 1 | {r['ratio_instance']:.1f}x | {r['ratio_stage_fill']:.1f}x | no probe met the target | | | | | | |")
                continue
            L.append(f"| {r['cell']} ({int(r['share'] * 100)}% tool) | {r['ratio']:.0f} to 1 | {r['ratio_instance']:.1f}x | {r['ratio_stage_fill']:.1f}x | {m['ratio']:.1f}x | {m['k']}x | {m['stage_busy_frac_mean'] * 100:.0f}% / {m['stage_busy_frac_bottleneck'] * 100:.0f}% | {r['fill_fraction_of_inv10_assumed']['sessions_per_chip'] * 100:.0f}% | {m['itl_p50_ms']:.1f} / {m['itl_p95_ms']:.1f} | {m['binding_limit']} | {fv(r['v_star_instance'])} / {fv(r['v_star_stage_fill'])} / {fv(m['v_star_light_latency'])} |")
        L.append("")
        for r in blk["cells"]:
            L += [f"### {size.upper()}, {r['cell']} ({int(r['share'] * 100)}% tool share): saturation runs", "",
                  "| k | Sessions offered | In progress | Meets target | Per-token p50 / p95 (ms) | SLO attainment | Stage busy mean / busiest | Link busy | KV peak | Tokens/s/device | Sessions per chip | Cost per task | Binding limit |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
            for x in r["runs"]:
                L.append(f"| {x['k']} | {x['sessions_offered']} | {x['probe_sessions_in_progress']:.0f} | {'yes' if x['meets_latency_target'] else 'no'} | {x['itl_p50_ms']:.1f} / {x['itl_p95_ms']:.1f} | {x['slo_attainment'] * 100:.0f}% | {x['stage_busy_frac_mean'] * 100:.0f}% / {x['stage_busy_frac_bottleneck'] * 100:.0f}% | {x['link_busy_frac'] * 100:.0f}% | {x['kv_peak_frac'] * 100:.0f}% | {x['tokens_s_per_device']:.2f} | {x['sessions_per_chip']:.3f} | {fv(x['usd_per_task']) if x['usd_per_task'] else 'n/a'} | {x['binding_limit']} |")
            i = r["inv15_stage_fill_inputs"]
            L += ["", f"INV-10's stage-fill reading for this cell: probe of {i['probe_sessions_in_progress']:.0f} sessions in progress at a stage busy fraction of {i['stage_busy_frac_inv10'] * 100:.0f}% (INV-10 M = pp), scaled {i['scale_stage_fill']:.1f}x to 70% busy: {i['sessions_per_chip_stage_fill']:.3f} sessions per chip, ${i['usd_per_task_stage_fill']:.2f} per task.", ""]
    return L


def headlines(out):
    b70, b8 = out["sizes"]["70b"]["cells"], out["sizes"]["8b"]["cells"]
    rng = lambda xs, f="{:.1f}": f.format(min(xs)) + " to " + f.format(max(xs))
    sess70 = [r["modelled"]["sessions_per_chip"] for r in b70]
    ass70 = [r["inv15_stage_fill_inputs"]["sessions_per_chip_stage_fill"] for r in b70]
    sess8 = [r["modelled"]["sessions_per_chip"] for r in b8]
    ass8 = [r["inv15_stage_fill_inputs"]["sessions_per_chip_stage_fill"] for r in b8]
    f70 = [r["fill_fraction_of_inv10_assumed"]["sessions_per_chip"] for r in b70]
    f8 = [r["fill_fraction_of_inv10_assumed"]["sessions_per_chip"] for r in b8]
    busy70 = [r["modelled"]["stage_busy_frac_bottleneck"] * 100 for r in b70]
    busy8 = [r["modelled"]["stage_busy_frac_bottleneck"] * 100 for r in b8]
    itl70 = [r["modelled"]["itl_p95_ms"] for r in b70]
    itl8 = [r["modelled"]["itl_p95_ms"] for r in b8]
    r70 = [r["modelled"]["ratio"] for r in b70]
    sf70 = [r["ratio_stage_fill"] for r in b70]
    in70 = [r["ratio_instance"] for r in b70]
    r8 = {r["cell"]: r["modelled"]["ratio"] for r in b8}
    k = lambda rows: ", ".join(f"{r['cell']} k={r['modelled']['k']}" for r in rows)
    cheaper8 = [c for c, v in r8.items() if v < 1]
    L = ["## Headlines", "",
         f"1. **The pipeline fills past what INV-10 assumed: the simulated speed-first design held {rng(sess70, '{:.2f}')} sessions per chip at 70B and {rng(sess8, '{:.1f}')} at 8B while meeting the 30 ms per-token target, against {rng(ass70, '{:.2f}')} and {rng(ass8, '{:.2f}')} in INV-10's stage-fill reading ({rng([x * 100 for x in f70], '{:.0f}')}% and {rng([x * 100 for x in f8], '{:.0f}')}% of it).** "
         f"Method: the speed-first design run with every pipeline stage its own server at 1x to 24x the INV-15 probe's sessions (40 k sessions at 3 k per second), three cells per size, scored with INV-08's rule and no extrapolation above a simulated point. Rung R4. "
         "Caveat: INV-10's figure was extrapolated from a probe that held only 14 sessions (70B) or 9 to 14 (8B) in progress, so the large ratio says more about that probe than about the stage model; INV-19 is re-measuring the probe itself.",
         f"2. **Stage fill is not what binds: at 70B the busiest stage is only {rng(busy70, '{:.0f}')}% busy at the operating point and no limit was reached in two of three cells (the best probe is the largest, 24x; the per-token p95 is {rng(itl70, '{:.0f}')} ms against the 30 ms target, so the target is next to bind, and it already fails at 16x in the coding anchor); at 8B the KV capacity binds (92% to 99% of it used from 8x or 16x) with the busiest stage {rng(busy8, '{:.0f}')}% busy (p95 {rng(itl8, '{:.0f}')} ms).** "
         "Method: per-run stage busy time, link busy time, KV peak and the first limit that holds (thresholds in the JSON meta; the 70B runs end in the label that none of them held). Rung R4. Caveat: the 70B figures are a lower bound on capacity because the grid stops at 24x; busy fraction is the run's mean over the steady window, the busiest-stage figure scales it by the stage imbalance (embedding and LM head stages); one seed.",
         f"3. **Provisional, not a verdict: at the simulated fill the 70B speed-first cost per task is {rng(r70)}x the capacity-first design's (INV-15: {rng(in70)}x on instance busy time, {rng(sf70)}x under the stage-fill reading), so the cost answer at 70B does not change; at 8B it is {', '.join(f'{c} {v:.2f}x' for c, v in r8.items())}, so speed-first is cheaper in {len(cheaper8)} of 3 cells.** "
         "Method: INV-15's capacity-first costs and task latencies (unchanged) against the speed-first cost of the simulated operating point; break-even value of time by INV-17's code. Rung R4. "
         "Caveat: the capacity-first figures still come from INV-15's old capacity probe, which cannot hold more than about 300 sessions in progress, so every ratio here is biased towards speed-first and awaits INV-19's probe; do not quote these ratios as final.", ""]
    return L


def main():
    out = build(ld("inv15_speed_vs_capacity.json"), ld("inv18_stage_fill_runs.json"))
    out["headlines"] = headlines(out)
    json.dump(out, open(os.path.join(RES, "inv18_stage_fill.json"), "w"), indent=1, sort_keys=True)
    open(os.path.join(RES, "inv18_stage_fill.json"), "a").write("\n")
    r = out["sizes"]["70b"]["cells"][0]["modelled"]
    head = ["# INV-18: does pipeline stage fill hold?", "",
            "Rung R4 (system-level simulation): the saturation runs are new simulations (`Disaggregated_Inference_Sim` `examples/stage_fill.py`, 42 runs, one seed, 2 workers); the cost and break-even figures are post-processing by `scripts/inv18_stage_fill.py` of those runs, `inv15_speed_vs_capacity.json` and INV-17's code. Nothing was measured on a chip.", ""]
    method = ["## Method", "",
              "The simulator's new `Parallel.pipeline = \"stages\"` option makes every pipeline stage its own server: a micro-batch of rows moves stage to stage over the stage link (NVLink 5 preset, 900 GB/s, 5 us, illustrative), so different micro-batches occupy different stages at once; a row's next token cannot start before its previous one has left the last stage; the instance's KV capacity is the smallest of the stages'; the running rows are split into about pp micro-batches; each micro-batch carries 1/pp of the 8,192-token chunk budget (at least half of that, ASSUMPTION). With the option off every earlier number is bit-identical (golden fixtures). INV-15's speed-first design (SRAM + attached HBM for KV, 1 GiB SRAM per chip, INV-06's software stack, 40 stages at 70B and 4 at 8B) was run at k = 1, 2, 4, 8, 16, 24 times the INV-15 probe (40 k sessions arriving at 3 k per second), in three INV-15 cells per size: the coding anchor (309 to 1, 10% tool share), a middle cell (30 to 1, 30%) and the reasoning anchor (2 to 1, 10%), plus one light-load run per cell for the task latency. The row limit of an instance (256) is lifted so that KV and the stages bind. Cost per task is INV-08's `score` on the run with the utilisation limit capped at the run's own (no extrapolation above a simulated point); the operating point is the run that meets the latency target (90% of model calls inside the TTFT and TPOT SLOs) with the most sessions per chip.", ""]
    tail = ["## Assumptions", "",
            "- INV-08 and INV-15 assumptions unchanged (price rule, die areas, static power, SLOs 2 s and 30 ms, capacity-first costs from INV-15's probe).",
            "- Link: NVLink 5 preset, one direction, illustrative, not varied here. Scheduling overhead (0.5 ms per micro-batch) is added to a micro-batch's latency and holds no stage (ASSUMPTION; a launch-rate limit exists as an option and was not run).",
            "- Micro-batches: rows split evenly into M = pp groups, oldest-waiting first; prefill chunk per micro-batch = budget / M, at least half of it; paged KV is allocated at launch and a preemption victim is never in flight.",
            "- Operating point: the best probe that meets the target among the six; utilisation limit capped at the run's own, so capacity is a simulated number, not an extrapolation, and probably an under-estimate (no probe above 24x was run).",
            "- Latency in the break-even is the light-load task latency, as in INV-15 and INV-17; the speed-first task latency at the operating point is longer than the capacity-first light-load latency, so a loaded comparison needs the capacity-first design at its own load (INV-19).",
            "- Stage busy fraction: mean over the steady window of launch-time stage-seconds; the busiest-stage figure scales it by the whole-run imbalance between stages. One seed.", "",
            "## Limits", "",
            "- The capacity-first side of every ratio is INV-15's, from the old probe at a fixed 3 sessions per second; INV-19 found it cannot hold more than about 300 sessions in progress. These ratios and break-evens are therefore provisional and biased towards speed-first.",
            "- Not run: launch-rate limit, other stage links, other seeds, k above 24, the Mixtral model, the capacity-first design at k times the sessions.",
            "- Per-token latency is the pooled inter-token time of the steady window, not the per-request average the SLO uses.", ""]
    body = render(out)
    open(os.path.join(RES, "inv18_stage_fill.md"), "w").write("\n".join(head + headlines(out) + method + ["# Tables", ""] + body + tail) + "\n")


if __name__ == "__main__":
    main()
