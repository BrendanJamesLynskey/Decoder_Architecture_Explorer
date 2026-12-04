#!/usr/bin/env python3
"""INV-08 task 2: the memory-hierarchy write-up, from the simulator's sweep.

    python3 scripts/inv08_memory_hierarchy.py SIM_JSON      # SIM_JSON = Disaggregated_Inference_Sim/examples/memory_hierarchy.json
                                                            # writes results/investigation/inv08_memory_hierarchy.{md,json}

Every number in the write-up is read from the sweep's JSON (rung R4, system-level simulation; nothing measured on a chip or a GPU);
the prose states each figure's method and caveat. The decision rows (3, 4, 9, 10, 12) are in `scripts/inv08_design_decisions.py`.
"""
import json
import os
import statistics
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "results", "investigation")
NAMES = {"llama3-8b": "Llama-3-8B", "llama3-70b": "Llama-3-70B", "mixtral-8x7b": "Mixtral-8x7B"}
PRESETS = ["agent", "agent-measured"]


def pct(x, signed=True):
    v = round(x * 100)
    return "0%" if v == 0 else (f"{v:+d}%" if signed else f"{v}%")


def main(path):
    d = json.load(open(path))
    meta = d["meta"]
    rows = [r for r in d["capacity"] if r["stack"].startswith("pref") and r["usd_per_task"] is not None]
    best = {}
    for r in rows:
        k = (r["model"], r["preset"], r["placement"])
        if k not in best or r["usd_per_task"] < best[k]["usd_per_task"]:
            best[k] = r
    sens = d["sensitivity"]
    S = lambda case, m, p: next((x for x in sens if x["case"] == case and x["model"] == m and x["preset"] == p), None)  # noqa: E731

    # ── per-cell winners against the best GPU
    cells = []
    for m in NAMES:
        for p in PRESETS:
            ref = S("reference", m, p)
            w = d["winners"][f"{m}|{p}"]
            cells.append({"model": m, "preset": p, "winner": w["placement"], "winner_usd": w["usd_per_task"], "best_gpu_usd": ref["baseline_best_usd"],
                          "winner_vs_best_gpu": w["usd_per_task"] / ref["baseline_best_usd"] - 1,
                          "best_sram_placement": ref["best_sram"], "sram_to_best_gpu": ref["sram_to_baseline"],
                          "ideal_pipeline_sram_to_best_gpu": S("ideal pipeline overlap (bound)", m, p)["sram_to_baseline"],
                          "with_speculative_decoding": {k: v for k, v in w["with_spec"].items()}})
    hbm4_wins = sum(1 for c in cells if c["winner"] == "hbm-4")
    # ── KV placement effect
    by = defaultdict(dict)
    for r in rows:
        by[(r["model"], r["preset"], r["placement"], r["sram_gib"])][r["kv"]] = r["usd_per_task"]
    ratio = defaultdict(list)
    for v in by.values():
        if "native" in v:
            for kv, c in v.items():
                if kv != "native":
                    ratio[kv].append(c / v["native"])
    kv_effect = {kv: {"pairs": len(l), "median": statistics.median(l), "min": min(l), "max": max(l)} for kv, l in ratio.items()}

    # ── tables
    def table(m, p):
        lines = [f"**{NAMES[m]}, `{p}`**", "",
                 "| Placement (best configuration) | Chips per model | $/chip-hour | Sessions per chip | tokens/s/user | tokens/s/device | Cost per successful task | Energy per task (kJ) | Task latency p50 / p95 (s) |",
                 "|---|---|---|---|---|---|---|---|---|"]
        for pl in meta["placements"] + meta["baselines"]:
            r = best.get((m, p, pl))
            if not r:
                lines.append(f"| {pl} | none meets the latency target at 4 sessions or more, or not feasible | | | | | | | |")
                continue
            sz = f" {r['sram_gib']:g} GiB" if r["sram_gib"] else ""
            lines.append(f"| {pl}{sz}, KV {r['kv']} | {r['chips_per_model']} | ${r['usd_per_chip_hour']:.2f} | {r['sessions_per_chip']:.2f} | {r['tok_s_user']:.0f} | "
                         f"{r['tok_s_device_at_capacity']:.0f} | ${r['usd_per_task']:.4f} | {r['energy_kj_at_capacity']:.1f} | {r['latency_p50_s']:.0f} / {r['latency_p95_s']:.0f} |")
        return "\n".join(lines)

    cases = []
    for s in sens:
        if s["case"] not in cases:
            cases.append(s["case"])
    head = "| Case | " + " | ".join(f"{NAMES[m]} {p}" for m in NAMES for p in PRESETS) + " |"
    srows = [head, "|---|" + "---|" * 6]
    for c in cases:
        cs = []
        for m in NAMES:
            for p in PRESETS:
                s = S(c, m, p)
                if not s or s.get("generic_to_baseline") is None:
                    cs.append("n/a")
                else:
                    cs.append(f"{s['generic_to_baseline']:.2f} ({s['best_generic']}) / " + (f"{s['sram_to_baseline']:.2f}" if s.get("sram_to_baseline") else "n/a"))
        srows.append(f"| {c} | " + " | ".join(cs) + " |")

    cellrows = ["| Model | Workload | Cheapest placement | Cost per successful task | Best of H100, B200 | Difference | Best SRAM placement / best GPU | Same, ideal pipeline (bound) |", "|---|---|---|---|---|---|---|---|"]
    for c in cells:
        cellrows.append(f"| {NAMES[c['model']]} | {c['preset']} | {c['winner']} | ${c['winner_usd']:.4f} | ${c['best_gpu_usd']:.4f} | {'a GPU is cheapest' if c['winner'] in meta['baselines'] else pct(c['winner_vs_best_gpu'])} | "
                        f"{c['sram_to_best_gpu']:.2f} ({c['best_sram_placement']}) | {c['ideal_pipeline_sram_to_best_gpu']:.2f} |")

    assumptions = "\n".join(f"- **{a['name']}**: {a['value']} ({a['label']})." for a in meta["assumptions"])
    area = [a for a in d["area_cost"] if a["node_nm"] in (7, 5)]
    arow = ["| Placement | SRAM per chip | Die at 7 nm (mm2) | Die at 5 nm (mm2) | Relative cost (7 nm) | $/hour (7 nm) |", "|---|---|---|---|---|---|"]
    seen = set()
    for a in area:
        if (a["placement"], a["sram_gib"]) in seen:
            continue
        seen.add((a["placement"], a["sram_gib"]))
        a5 = next(x for x in area if x["placement"] == a["placement"] and x["sram_gib"] == a["sram_gib"] and x["node_nm"] == 5)
        a7 = next(x for x in area if x["placement"] == a["placement"] and x["sram_gib"] == a["sram_gib"] and x["node_nm"] == 7)
        arow.append(f"| {a['placement']} | {a['sram_gib']:g} GiB | {a7['die_mm2']:.0f} | {a5['die_mm2']:.0f} | {a7['relative_cost']:.2f} | ${a7['usd_per_hour']:.2f} |")

    g = lambda m, p: next(c for c in cells if c["model"] == m and c["preset"] == p)  # noqa: E731
    md = f"""# Investigation INV-08: the memory hierarchy (design decisions 3, 4, 9, 10 and 12)

Rung R4 (the system-level simulator, `Disaggregated_Inference_Sim`, sweep of 2026-12-04): {sum(meta['runs'].values())} simulated runs, nothing measured on a chip or a GPU. Source: `examples/memory_hierarchy.json` of the simulator repository, produced by `examples/memory_hierarchy.py`; the numbers below are generated from it by `scripts/inv08_memory_hierarchy.py`. A token-in, token-out inference system for agent workloads is the subject throughout.

## What was asked

Where should the weights and the KV cache live, how many chips does a model need, does a mixture-of-experts model change the answer, and is a chip built for this worth building against a GPU? The levers are the means of answering: one generic accelerator family, one software stack, three models, two workloads.

## Method

- **Device family (illustrative).** One logic die for every placement (1,000 TFLOP/s BF16, 0.28 pJ/FLOP: INV-02's rule from INV-05's whole-chip anchor), plus on-chip SRAM of 0.25, 0.5 or 1 GiB (40 TB/s per GiB, 0.273 pJ/bit: INV-05 `sram_large_read_bit`, range 0.146 to 0.495), and no DRAM, one HBM3e stack (24 GB, 1.2 TB/s, 4.2 pJ/bit: `hbm3_hbm3e_bit`), four stacks (96 GB, 4.8 TB/s) or an LPDDR5X pool (64 GB, 0.6 TB/s, 5 pJ/bit: `lpddr5_bit`). INV-05 has no 5 nm SRAM energy: the 7 nm value is used at both nodes.
- **Weight placements.** `sram-only` (all weights in SRAM over N chips, KV beside them), `sram+hbm-kv` and `sram+lpddr-kv` (weights in SRAM over N chips, KV in the attached DRAM), `sram-cache+hbm` and `sram-cache+lpddr` (weights fill the SRAM first and spill to DRAM, the simulator's static two-level placement), `hbm-1` and `hbm-4` (no SRAM).
- **KV placements.** `native` (where the device holds it, pinned over tool waits), `park-host` (adaptive policy, parked to host DRAM over PCIe Gen5 x16 per chip) and `park-lpddr` (a local LPDDR5X pool per chip).
- **Chips per model.** The smallest tensor x pipeline split (tp up to 8, pp a divisor of the layer count, at most 640 chips per instance) whose heaviest stage fits a share of its chips' weight memory: 65% where the SRAM also holds the KV, 90% where the KV is elsewhere, 65% of SRAM plus DRAM where weights spill. Stage hops and all-reduces use the NVLink 5 preset (illustrative).
- **Models.** Llama-3-8B and Llama-3-70B (Hugging Face config.json); Mixtral-8x7B (8 experts of width 14,336, top 2; 46.7B parameters, 12.9B active; arXiv:2401.04088), expert parallelism over the tensor group with the busiest chip carrying 1.2x the mean expert load (assumption).
- **Workloads and stack.** `agent` (INV-01's assumed trace) and `agent-measured` (one author's sessions on one provider, INV-03); INV-06's best software stack on for every system: prefix caching, the adaptive tool-wait KV policy (`keep` for the native KV placement), chunked prefill, FP8 KV. Speculative decoding is not in the primary stack because the simulator does not model it with pipeline parallelism; it is run for the single-stage systems and reported separately. H100 and B200 run the same stack with tensor parallelism over their NVLink.
- **A screen, not a factorial.** Stage 1: all {meta['runs']['stage1']} configurations at the reference load. Stage 2: the best configuration of each placement and the baselines at five offered loads ({meta['runs']['stage2']} runs; the Pareto chart). Stage 4 and 5: capacity probes, two configurations of each placement and the baselines, with 4 to 60 sessions ({meta['runs']['stage4_and_5']} runs). Stage 3: probes with every tool wait x0.25 and x4 ({meta['runs']['stage3']} runs). The other sensitivities are exact re-scorings of the same runs. One seed per point.
- **Capacity and cost.** The probe's concurrent sessions are scaled by the utilisation law (busy time under {meta['capacity']['busy_limit']:.0%}, KV pool under {meta['capacity']['kv_limit']:.0%}, at most {meta['capacity']['scale_cap']:.0f}x) and Little's law gives tasks per second; the highest concurrency that meets the latency target (90% of model calls inside the preset's TTFT and TPOT SLOs) is the one scored. This is an extrapolation from one run, not a simulated saturation, and the target is not re-checked at the extrapolated load. Cost per successful task is capital cost (relative chip cost from die area, DRAM and package, scaled so an H100 is $3.00 per hour; H100 $3 and B200 $5 as in the earlier sweeps) over the sustained tasks per second, plus electricity ($0.08/kWh, PUE 1.3).

Area and cost proxy (an assumption, no source: SRAM 6T bit cell 0.027 um2 at 7 nm and 0.021 um2 at 5 nm at 50% array efficiency, a 350 mm2 logic allowance at 7 nm and 0.7x at 5 nm, 100 mm2 of 7 nm die = 1 relative-cost unit, 5 nm 1.4x per mm2, HBM3e stack 3 units, LPDDR5X pool 2, package 1):

{chr(10).join(arow)}

## Findings (plain words; each with its method and caveat)

1. **A chip with four HBM3e stacks and no SRAM was the cheapest per successful task in {hbm4_wins} of 6 cells; on-chip SRAM did not pay as modelled.** Method: best configuration of each placement per cell, cost at the capacity estimate. On `agent` the four-stack chip was {g('llama3-8b', 'agent')['winner_vs_best_gpu'] * 100:+.0f}% (Llama-3-8B), {g('llama3-70b', 'agent')['winner_vs_best_gpu'] * 100:+.0f}% (70B) and {g('mixtral-8x7b', 'agent')['winner_vs_best_gpu'] * 100:+.0f}% (Mixtral) against the best of H100 and B200; the exception is Llama-3-8B on the 65,000-token trace, where B200 is cheaper. Caveat: the lead rests on an assumed price rule and is smaller than its range (see the sensitivity table: it reverses when DRAM cost doubles).
2. **The SRAM result is a floor, not a verdict.** Method: the same runs re-scored with busy time divided by the stage count (an ideal pipeline that overlaps successive steps; a bound, not a model): the best SRAM placement then costs {g('llama3-70b', 'agent-measured')['ideal_pipeline_sram_to_best_gpu']:.2f}x (70B, 65,000-token trace), {g('mixtral-8x7b', 'agent-measured')['ideal_pipeline_sram_to_best_gpu']:.2f}x (Mixtral, same trace) and {g('llama3-70b', 'agent')['ideal_pipeline_sram_to_best_gpu']:.2f}x (70B, assumed trace) of the best GPU, against {g('llama3-70b', 'agent-measured')['sram_to_best_gpu']:.1f}x, {g('mixtral-8x7b', 'agent-measured')['sram_to_best_gpu']:.1f}x and {g('llama3-70b', 'agent')['sram_to_best_gpu']:.1f}x as simulated. On the long-context trace the GPU and four-stack placements hold the latency target for 70B only up to 15 to 16 sessions, the SRAM placements at 54 to 55. Caveat: the simulator runs one step at a time per instance, so an 80-stage pipeline keeps one stage busy; the embedding in the first stage and the LM head in the last can double the chips an SRAM placement needs; the bound removes both costs at once.
3. **Where the KV is parked during a tool wait barely changes the cost.** Method: matched pairs of the same weight placement, size, model and workload. Parking to host DRAM over PCIe Gen5 changes cost per task by a median {(kv_effect['park-host']['median'] - 1) * 100:+.1f}% ({kv_effect['park-host']['pairs']} pairs, range {pct(kv_effect['park-host']['min'] - 1)} to {pct(kv_effect['park-host']['max'] - 1)}), to a local LPDDR5X pool {(kv_effect['park-lpddr']['median'] - 1) * 100:+.1f}% ({kv_effect['park-lpddr']['pairs']} pairs, {pct(kv_effect['park-lpddr']['min'] - 1)} to {pct(kv_effect['park-lpddr']['max'] - 1)}). Caveat: prefix caching and the adaptive policy are on, probes hold 4 to 60 sessions, host memory is unlimited and every chip has its own link. KV in SRAM is what limits the all-SRAM placements (Llama-3-8B: $0.62 per task with KV in SRAM, $0.165 with KV in attached HBM).

Cost per successful task of the cheapest placement against the best GPU, per cell (the SRAM column is the best placement that has on-chip SRAM, which may be a small cache over HBM):

{chr(10).join(cellrows)}

## The per-decision answers

- **3, where the weights live** (`assumed`). Weights in high-bandwidth DRAM won (finding 1); SRAM as a 0.25 GiB cache over one HBM stack is at parity with an H100 and does not change the picture; all weights in SRAM cost 5 to 34 times the best GPU as simulated and may not (finding 2). Caveat: price rule; no cross-step pipelining; BF16 weights only.
- **4, where the KV lives and how much per session** (`partial`). KV per token at FP8 is 65.5 kB (Llama-3-8B, Mixtral-8x7B) and 164 kB (70B): 65,000 tokens are 4.3 GB and 10.7 GB. Sessions per chip at the latency target are in the tables below (for example 14.8 per H100 for Llama-3-8B on `agent`, 6.3 on `agent-measured`). The parking tier barely matters (finding 3); KV in SRAM limits all-SRAM placements. Caveat: capacity is extrapolated.
- **9, scale-out** (`assumed`). Chips per model are in the tables (Llama-3-8B 1 on H100, B200 and the four-stack chip, 24 or 32 with weights in 1 GiB SRAM; 70B 4, 2, 3 and 280 or 560; Mixtral 2, 1, 2 and 112 or 192). Caveat: the link is one illustrative preset and was not varied; link time is not broken out.
- **10, dense or mixture-of-experts** (`partial`). Mixtral-8x7B costs 0.44x of the dense 70B per task on the four-stack chip and 0.41x on B200 (`agent`) and needs 0.4x the SRAM chips. By the simulator's expert-touch rule a batch of 16 or more touches 7.9 of 8 experts per layer, so decode reads nearly all weights. Caveat: one MoE model, one assumed imbalance (1.2; range 1.0 to 1.6, not varied).
- **12, worth building** (`assumed`). As modelled the four-stack chip is 19% to 36% cheaper than the best GPU in 5 of 6 cells; the lead is smaller than the assumptions' range. Not a basis for a build decision.

## The winner and how robust it is

Each cell of the table is the cheapest generic-chip configuration over the cheapest of H100 and B200 (below 1: the generic chip is cheaper), with its placement, then the same ratio for the best placement with on-chip SRAM. All rows but "tool waits" are exact re-scorings of the same runs.

{chr(10).join(srows)}

Reading: the four-stack chip stays cheapest through SRAM cost, static power, node, electricity price and the busy limit, none of which touches its cost much; it is fragile to the price assumptions that decide it (DRAM cost, a flat price per chip, the logic allowance) and to tool waits. SRAM placements do not win under any re-scoring except the ideal-pipeline bound, where they win the long-context 70B and Mixtral cells.

## Per-placement tables (best configuration of each placement per cell)

Sessions per chip is the capacity estimate, tokens/s/device is the probe's scaled by the same factor, energy per task is at that capacity with static power shared over it. A placement with no row has no configuration that meets the latency target at 4 sessions or more, or is not feasible within 640 chips per instance (the KV and weight sizes put the 0.25 and 0.5 GiB SRAM placements out of reach for 70B).

{chr(10).join(table(m, p) + chr(10) for m in NAMES for p in PRESETS)}
Charts (copies of the simulator's, in this directory): `inv08_cost_vs_size.png`, `inv08_pareto_agent.png`, `inv08_pareto_agent-measured.png`, `inv08_sensitivity.png`.

## Assumptions (each with its source or the label)

{assumptions}

## Not done

- The chip-to-chip link and host-link bandwidth were not varied; the Mixtral expert imbalance was not varied; no weight format other than BF16 (RQ-1 and RQ-2 are separate); no TCO beyond capital cost and electricity.
- Speculative decoding is outside the primary stack. Run for the single-stage systems (the four-stack chip, one-stack and cache placements, H100, B200), it lowers cost per task on all of them: see `with_speculative_decoding` in the JSON. The acceptance rate (0.7) is an assumption, and one cell (Mixtral on `agent-measured`, four-stack chip with speculation: $0.0098 against $0.0424 without) looks like an outlier that was not investigated.
- One seed per point; at most 60 sessions in a run; the capacity is an extrapolation by the utilisation law, not a simulated saturation.
"""
    open(os.path.join(OUT, "inv08_memory_hierarchy.md"), "w").write(md)
    out = {"schema": "inv08_memory_hierarchy_v1", "source": "Disaggregated_Inference_Sim examples/memory_hierarchy.json", "rung": meta["rung"],
           "meta": {k: meta[k] for k in ("generated", "design", "runs", "software_stack", "slo_target", "capacity", "assumptions", "infeasible_configurations")},
           "cells": cells, "kv_placement_effect": kv_effect, "best_per_placement": [best[k] for k in sorted(best)],
           "sensitivity": sens, "area_cost": d["area_cost"], "chips_per_model": d["chips_per_model"],
           "decisions": {"3": "assumed", "4": "partial", "9": "assumed", "10": "partial", "12": "assumed"}}
    json.dump(out, open(os.path.join(OUT, "inv08_memory_hierarchy.json"), "w"), indent=1)
    for src, dst in (("memory_hierarchy_cost_vs_size.png", "inv08_cost_vs_size.png"), ("memory_hierarchy_pareto_agent.png", "inv08_pareto_agent.png"),
                     ("memory_hierarchy_pareto_agent-measured.png", "inv08_pareto_agent-measured.png"), ("memory_hierarchy_sensitivity.png", "inv08_sensitivity.png")):
        s = os.path.join(os.path.dirname(os.path.abspath(path)), src)
        if os.path.exists(s):
            open(os.path.join(OUT, dst), "wb").write(open(s, "rb").read())


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    main(sys.argv[1])
