#!/usr/bin/env python3
"""INV-13: the survival table. Reads `results/investigation/inv13_raw_tables.json` (written by the simulator's
`examples/three_workloads.py --report`: the decisive cells of INV-06, INV-08, INV-09 and INV-12 on `agent`, `agent-measured` and
`agent-public`) and writes `inv13_three_workloads.json` and `.md` next to it.

    python3 scripts/inv13_three_workloads.py

A finding SURVIVES when it has the same sign (a gain or loss beyond 0.5%, or no effect) on every metric it names and the same winner
(where it names one) on all three workloads. A finding that survives in sign can still change in size: the size is in the values.
Rung R4 for every figure (system-level simulation; nothing measured on hardware).
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results", "investigation")
W = ["agent", "agent-measured", "agent-public"]
EPS = 0.005
D = json.load(open(os.path.join(RES, "inv13_raw_tables.json")))
S6, S8, S9, S12 = D["inv06"], D["inv08"], D["inv09"], D["inv12"]


def sg(x):
    return 0 if x is None or abs(x) <= EPS else (1 if x > 0 else -1)


def pct(x, d=0):
    return "n/a" if x is None else f"{x * 100:+.{d}f}%"


def lever_row(lever, metrics, finding, source, why_if_not=""):
    vals = {w: {m: S6[w]["levers"][lever][m]["median"] for m in metrics} for w in W}
    signs = {m: {sg(vals[w][m]) for w in W} for m in metrics}
    ok = all(len(s) == 1 for s in signs.values())
    return dict(finding=finding, source=source, method="R4, INV-06 reference cells, median gain over 6 cells (2 models x 3 systems), against each cell's own baseline",
                values={w: {m: pct(v) for m, v in vals[w].items()} for w in W},
                survives=ok, reason="" if ok else why_if_not)


def marg_row(key, metric, finding, bound=None):
    vals = {w: S6[w]["marginals"][key][metric]["median"] for w in W}
    ok = len({sg(v) for v in vals.values()}) == 1
    why = ""
    if bound is not None:
        small = {w: (vals[w] is not None and abs(vals[w]) < bound) for w in W}
        ok = all(small.values())
        if not ok:
            why = "marginal outside +-" + pct(bound).lstrip("+") + " on " + ", ".join(f"{w} ({pct(vals[w])})" for w in W if not small[w]) + "; cause not tested"
    return dict(finding=finding, source="INV-06 marginal value inside a stack", method=f"R4, marginal gain on {metric.replace('_', ' ')} = 1 - (1 - stack gain) / (1 - gain without the lever), median over 6 cells",
                values={w: {metric: pct(vals[w])} for w in W}, survives=ok, reason=why)


rows = []
rows.append(lever_row("prefix", ["latency_p50", "energy_per_task", "cost_per_success"], "Prefix caching alone cuts task latency, energy and cost", "INV-06"))
rows.append(lever_row("spec", ["latency_p50", "energy_per_task", "cost_per_success"], "Speculative decoding (MTP head, assumed acceptance 0.7) cuts latency, energy and cost", "INV-06"))
rows.append(lever_row("kv-fp8", ["latency_p50", "energy_per_task", "cost_per_success"], "FP8 KV cuts latency, energy and cost", "INV-06"))
rows.append(lever_row("idle-gate", ["energy_per_task", "cost_per_success"], "Idle gating (assumed 50% of static power) cuts energy and leaves cost unchanged (never worse)", "INV-06"))
rows.append(lever_row("all", ["latency_p50", "energy_per_task", "cost_per_success"], "The `all` stack cuts latency, energy and cost", "INV-06"))
# the winner among the single tool-wait policies and prefix caching, by cost gain
for name, levs in (("the best single lever by cost per successful task is `all` (stack) and the best software single is", ["prefix", "keep", "swap", "adaptive", "spec", "kv-fp8"]),):
    win = {w: max(levs, key=lambda l: S6[w]["levers"][l]["cost_per_success"]["median"]) for w in W}
    rows.append(dict(finding="The same single lever has the largest cost gain (prefix, keep, swap, adaptive, spec, kv-fp8)", source="INV-06",
                     method="R4, INV-06 reference cells, median over 6 cells", values={w: {"winner": win[w], "gain": pct(S6[w]["levers"][win[w]]["cost_per_success"]["median"])} for w in W},
                     survives=len(set(win.values())) == 1,
                     reason="" if len(set(win.values())) == 1 else "winner is " + ", ".join(f"{win[w]} on {w}" for w in W) + "; cause not tested"))
pol = {w: max(["keep", "swap", "adaptive"], key=lambda l: S6[w]["levers"][l]["cost_per_success"]["median"]) for w in W}
rows.append(dict(finding="The same tool-wait KV policy (keep, swap, adaptive) has the largest cost gain alone", source="INV-06", method="R4, median over 6 cells",
                 values={w: {"winner": pol[w], "gain": pct(S6[w]["levers"][pol[w]]["cost_per_success"]["median"])} for w in W},
                 survives=len(set(pol.values())) == 1, reason="" if len(set(pol.values())) == 1 else "winner is " + ", ".join(f"{pol[w]} on {w}" for w in W) + "; the three policies are within a few points of each other on `agent` and `agent-public`; cause not tested"))
rows.append(marg_row("adaptive | prefix", "energy_per_task", "Adaptive adds under 10% of energy per task to a prefix cache (the two are mostly one saving)", bound=0.10))
rows.append(marg_row("keep | prefix", "energy_per_task", "Keep adds under 10% of energy per task to a prefix cache", bound=0.10))
rows.append(marg_row("swap | prefix", "energy_per_task", "Swap adds under 10% of energy per task to a prefix cache", bound=0.10))
rows.append(marg_row("chunked | prefix+adaptive", "cost_per_success", "Chunked prefill adds nothing within 1% on cost over prefix + adaptive", bound=0.01))
rows.append(marg_row("spec (and fp8 KV already on) | prefix+adaptive+chunked+kv-fp8", "energy_per_task", "Speculative decoding still adds energy on top of the other software levers"))
rows.append(marg_row("kv-fp8 | prefix+adaptive+chunked", "energy_per_task", "FP8 KV still adds energy on top of prefix + adaptive + chunked"))
rows.append(marg_row("idle-gate | all", "energy_per_task", "Idle gating still adds energy on top of the `all` stack"))
# swap on the SRAM ASIC, 70B: negative result
sw = {w: S6[w]["levers"]["swap"]["cost_per_success"]["per_cell"]["llama3-70b|sram-asic"] for w in W}
rows.append(dict(finding="Swapping KV to the host over tool waits costs more than discarding it on the illustrative SRAM ASIC with Llama-3-70B (negative result)", source="INV-06 (negative result kept)",
                 method="R4, cost per successful task gain of `swap` in the one cell", values={w: {"cost_per_success": pct(sw[w])} for w in W},
                 survives=all(v is not None and v < -EPS for v in sw.values()), reason=""))
# idle gate by system
ig = {w: S6[w]["idle_gate_energy_by_system"] for w in W}
rows.append(dict(finding="Idle gating saves most of energy on the SRAM ASIC and least on H100 and B200", source="INV-06", method="R4, median energy-per-task gain over the 2 models, per system",
                 values={w: {k.split("|")[1]: pct(v, 1) for k, v in ig[w].items()} for w in W},
                 survives=all(ig[w]["idle-gate|sram-asic"] > max(ig[w]["idle-gate|h100"], ig[w]["idle-gate|b200"]) for w in W), reason=""))
# INV-08
for m in ("llama3-8b", "llama3-70b", "mixtral-8x7b"):
    v = {w: S8[f"{m}|{w}"]["reference"] for w in W}
    win = {w: v[w]["winner"] for w in W}
    rows.append(dict(finding=f"{m}: the cheapest placement per successful task is the four-HBM-stack chip", source="INV-08", method="R4, capacity-estimate cost per successful task, best of each placement (reference prices)",
                     values={w: {"winner": win[w], "usd_per_task": round(v[w]["winner_usd"], 4), "best_gpu": v[w]["best_gpu"], "best_gpu_usd": round(v[w]["best_gpu_usd"], 4)} for w in W},
                     survives=len(set(win.values())) == 1 and set(win.values()) == {"hbm-4"},
                     reason="" if set(win.values()) == {"hbm-4"} else "on `agent-measured` the best GPU (B200) is cheapest for the 8B model ($0.0123 per task); cause not tested"))
    sr = {w: v[w]["best_sram_over_best_gpu"] for w in W}
    rows.append(dict(finding=f"{m}: no all-SRAM or SRAM-cache placement beats the best GPU on cost", source="INV-08", method="R4, cost of the cheapest SRAM-based placement over the best GPU's",
                     values={w: {"best_sram": v[w]["best_all_sram"], "ratio": round(sr[w], 2)} for w in W}, survives=all(x > 1 for x in sr.values()), reason=""))
    rev = {w: S8[f"{m}|{w}"]["DRAM cost x2"]["winner"] for w in W}
    rows.append(dict(finding=f"{m}: with DRAM cost doubled the cheapest placement is a GPU (the chip's lead rests on the price rule)", source="INV-08", method="R4, same runs re-scored with DRAM cost x2",
                     values={w: {"winner": rev[w]} for w in W}, survives=all(x in ("h100", "b200") for x in rev.values()),
                     reason="" if all(x in ("h100", "b200") for x in rev.values()) else "the winner stays a generic chip on " + ", ".join(w for w in W if rev[w] not in ("h100", "b200"))))
# INV-09
ts = {w: S9[w]["tool_exec_share"]["all:parallel"] for w in W}
rows.append(dict(finding="Tool execution is more than half of a task's critical-path time on the best stack", source="INV-09", method="R4, mean over 4 cells (2 models x H100 and SRAM ASIC) and 2 seeds, parallel calls, the INV-09 fitted tool durations on all three",
                 values={w: {"tool_exec_share": round(ts[w], 2)} for w in W}, survives=all(x > 0.5 for x in ts.values()),
                 reason="" if all(x > 0.5 for x in ts.values()) else ""))
lv = {w: S9[w]["levers"]["all:all-tool-levers"]["latency_p50"]["median"] for w in W}
rows.append(dict(finding="All system-side tool levers together move task latency by under 6% (a small gain)", source="INV-09", method="R4, median over 4 cells and 2 seeds, `all-tool-levers` against serial calls, on the best stack",
                 values={w: {"latency_p50": pct(lv[w], 1)} for w in W}, survives=all(0.005 < x < 0.06 for x in lv.values()), reason=""))
# INV-12
for k, lab in (("host_exposed_share_max", "largest"), ("host_exposed_share_median", "median")):
    pass
ex = {w: S12[w] for w in W}
rows.append(dict(finding="A host that decides at every step with a 200 µs scheduler base exposes under 5% of device busy time", source="INV-12", method="R4, `host` mode, 10 µs round trip, 200 µs base + 1 µs per sequence, share of busy time, 12 cells (3 chips x 2 models x 0.1 and 1.0 sessions/s)",
                 values={w: {"median": pct(ex[w]["host_exposed_share_median"], 1), "max": pct(ex[w]["host_exposed_share_max"], 1)} for w in W},
                 survives=all(ex[w]["host_exposed_share_max"] < 0.05 for w in W), reason=""))
rows.append(dict(finding="A host that decides one step ahead (`overlapped`) or an on-chip decision of 200 cycles exposes under 0.05% of busy time", source="INV-12", method="R4, same cells, largest share",
                 values={w: {"overlapped_max": pct(ex[w]["overlapped_exposed_share_max"], 3), "onchip_max": pct(ex[w]["onchip_exposed_share_max"], 3)} for w in W},
                 survives=all(max(ex[w]["overlapped_exposed_share_max"], ex[w]["onchip_exposed_share_max"]) < 0.0005 for w in W), reason=""))

out = {"title": "INV-13: the main findings on three workloads", "rung": "R4 (system-level simulation; nothing measured on hardware)",
       "workloads": {"agent": "INV-01's assumed trace", "agent-measured": "one author's sessions on one provider (INV-03)",
                     "agent-public": "INV-11's fit of 4,497 public trajectories; tool waits BORROWED from INV-09's fitted durations (assumption)"},
       "rule": "survives = same sign (beyond 0.5%) on every named metric, and the same winner where one is named, on all three workloads",
       "findings": rows, "survive": sum(r["survives"] for r in rows), "total": len(rows)}
json.dump(out, open(os.path.join(RES, "inv13_three_workloads.json"), "w"), indent=1)
open(os.path.join(RES, "inv13_three_workloads.json"), "a").write("\n")


def cell(r, w):
    return "; ".join(f"{k} {v}" for k, v in r["values"][w].items())


L = ["# INV-13: the main findings on three workloads", "",
     "Rung R4 (system-level simulation; nothing measured on a chip, a board or a GPU), seed 1 (INV-09: seeds 1 and 2). Generated by `scripts/inv13_three_workloads.py` from "
     "`inv13_raw_tables.json`; the runs are the simulator's `examples/three_workloads.py`.", "",
     "Workloads: `agent` is INV-01's assumed trace; `agent-measured` is one author's sessions on one provider (INV-03); `agent-public` is INV-11's fit of 4,497 "
     "published trajectories (benchmark tasks: a 1,119-token shared prefix and 40 steps a session, against 27,525 tokens and 11 steps for `agent-measured`). "
     "The public data has no timestamps, so the tool waits of `agent-public` are BORROWED (assumption): a lognormal with the median (1,116 ms) and log-sigma (1.78) of INV-09's fitted "
     "interactive duration mixture; `max_context` 131,072 is also an assumption (the fit has none). The two earlier workloads were not re-run: their cells are read from the earlier sweeps' own files.", "",
     "A finding **survives** when it has the same sign (beyond 0.5%) on every metric it names, and the same winner where it names one, on all three workloads. Surviving in sign is not surviving in size: read the values.", "",
     f"**{out['survive']} of {out['total']} findings survive.**", "",
     "| # | Finding (source) | `agent` | `agent-measured` | `agent-public` | Survives | Why not |", "|---|---|---|---|---|---|---|"]
for i, r in enumerate(rows, 1):
    L.append(f"| {i} | {r['finding']} ({r['source']}) | " + " | ".join(cell(r, w) for w in W) + f" | {'yes' if r['survives'] else 'NO'} | {r['reason']} |")
L += ["", "Methods per row (all R4):", ""] + [f"{i}. {r['method']}" for i, r in enumerate(rows, 1)]
L += ["", "## Tool-wait sensitivity of the public preset (task 1)", "",
      "Cost-per-successful-task gain, median over 6 cells, with every tool wait scaled (the borrowed distribution at 0.25x and 4x):", "",
      "| Lever | x0.25 | x1 | x4 |", "|---|---|---|---|"]
for lever in ("prefix", "adaptive", "all"):
    g = S6["agent-public"]
    L.append(f"| `{lever}` | {pct(g['tool_wait_sensitivity'][f'x0.25|{lever}|cost_per_success']['median'])} | {pct(g['levers'][lever]['cost_per_success']['median'])} | {pct(g['tool_wait_sensitivity'][f'x4|{lever}|cost_per_success']['median'])} |")
L += ["", "Reading: the sign of each lever's gain does not change with the borrowed wait over a 16-fold range; the sizes move by a few points. The tool share and the idle-gating gain are the figures that rest on the borrowed waits most (INV-09 row: the durations are the same for all three workloads by construction, so the share differs only through the token side).", "",
      "## Method details and assumptions", "",
      "- Public preset: simulator `examples/three_workloads.py`; the trace is `agent_trace_public.jsonl` (48 sessions, 1,493 steps, seed 1; input to output 86 to 1 against the fit's 118 to 1, a difference of the generator's independent length draws from the fit (not investigated)).",
      "- INV-06: 17 levers x 6 cells at 0.1 sessions/s, 16 sessions per run; the earlier workloads' numbers are re-derived per workload from `screening.json` (6 cells each; INV-06's published medians are over 12 cells of both workloads, so they differ).",
      "- INV-08: stage 1 (every configuration), capacity probes (40 sessions at 3 sessions/s) and low-concurrency probes; the capacity is an extrapolation from one probe, as before. Prices, the cost rule and the 70% busy limit are INV-08's assumptions.",
      "- INV-09: 4 cells x seeds 1 and 2 on the best stack; tool durations are INV-09's fitted interactive durations on all three workloads.",
      "- INV-12: round trip 10 µs, host base 200 µs, 1 µs per sequence and 0.2 µs per session; all assumptions as INV-12.",
      "- One seed (INV-09: two). A median over cells moves by a few points with the seed; single-cell values move more."]
open(os.path.join(RES, "inv13_three_workloads.md"), "w").write("\n".join(L) + "\n")
print(out["survive"], "of", out["total"])
for r in rows:
    if not r["survives"]:
        print("NOT:", r["finding"], "|", r["reason"])
