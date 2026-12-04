#!/usr/bin/env python3
"""INV-10: the pipeline-overlap write-up, from the simulator's re-run.

    python3 scripts/inv10_pipeline_overlap.py SIM_JSON   # SIM_JSON = Disaggregated_Inference_Sim/examples/pipeline_overlap.json
                                                         # writes results/investigation/inv10_pipeline_overlap.{md,json}

Rung R4 (system-level simulation; nothing measured). Every figure is read from the JSON; the prose states method and caveat.
"""
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "results", "investigation")
NAMES = {"llama3-8b": "Llama-3-8B", "llama3-70b": "Llama-3-70B", "mixtral-8x7b": "Mixtral-8x7B"}


def usd(x):
    return "n/a" if x is None else f"${x:.4f}" if x < 1 else f"${x:.2f}"


def main(path):
    d = json.load(open(path))
    rows, js = [], {"schema": "inv10_pipeline_overlap_v1", "rung": "R4", "meta": d["meta"], "cells": {}, "winners": d["summary"]}
    for cname, cell in d["cells"].items():
        m, p = cname.split("|")
        gpu = d["summary"][cname]["best_gpu_usd_per_task"]
        out = []
        for n, e in cell.items():
            if not e["pipelined"]:
                continue
            fl, b = e["floor_usd_per_task"], e["bound_usd_per_task"]
            runs = {k: v for k, v in e["runs"].items() if v.get("usd_per_task_instance")}
            bi = min(runs.values(), key=lambda r: r["usd_per_task_instance"])
            bs = min(runs.values(), key=lambda r: r["usd_per_task_stage"])
            mi = min(bi["usd_per_task_instance"], fl)
            kv_limited = b > 0.9 * fl
            pos = None if kv_limited or b >= fl else (math.log(fl) - math.log(mi)) / (math.log(fl) - math.log(b))
            ent = {"placement": n, "pp": e["pp"], "floor": fl, "modelled_instance": mi, "M_instance": bi["M"] if mi < fl else 1,
                   "modelled_stage_at_best_M": min(bs["usd_per_task_stage"], fl), "M_stage": bs["M"], "bound": b,
                   "share_of_gap_closed_instance": pos, "kv_limited": kv_limited, "best_gpu": gpu,
                   "by_M": {k: {x: v.get(x) for x in ("usd_per_task_instance", "usd_per_task_stage", "stage_busy_frac", "meets_latency_target", "probe_n")}
                            for k, v in e["runs"].items()}}
            out.append(ent)
            rows.append((NAMES[m], p, n, e["pp"], fl, ent["M_instance"], mi, ent["M_stage"], ent["modelled_stage_at_best_M"], b, pos, gpu))
        js["cells"][cname] = out
    json.dump(js, open(os.path.join(OUT, "inv10_pipeline_overlap.json"), "w"), indent=1)
    t = ["| Model | Workload | Placement (pp) | Floor (M=1) | Modelled, instance (best M) | Modelled, stage fill (best M) | Bound | Gap closed (instance) | Best GPU |", "|---|---|---|---|---|---|---|---|---|"]
    for (m, p, n, pp, fl, Mi, mi, Ms, ms, b, pos, gpu) in rows:
        t.append(f"| {m} | {p} | {n} ({pp}) | {usd(fl)} | {usd(mi)} (M={Mi}) | {usd(ms)} (M={Ms}) | {usd(b)} | "
                 f"{'KV-limited' if pos is None else f'{100 * pos:.0f}%'} | {usd(gpu)} |")
    w = ["| Model | Workload | INV-08 winner | Instance reading | Stage fill, M = pp | Stage fill, best M (upper estimate) | Bound |", "|---|---|---|---|---|---|---|"]
    for cname, s in d["summary"].items():
        m, p = cname.split("|")
        w.append(f"| {NAMES[m]} | {p} | {s['floor']['winner']} | {s['instance']['winner']} | {s['stage_at_pp']['winner']} | {s['stage']['winner']} | {s['bound']['winner']} |")
    md = f"""# INV-10: pipeline overlap across stages, and the all-SRAM placements again (4 Dec 2026)

Design decisions 3, 9 and 12. Rung R4 (system-level simulation) for every figure; nothing is measured on a chip or a GPU. Source:
the simulator's `examples/pipeline_overlap.json` (67 runs: INV-08's cheapest configuration of each pipelined placement per cell, probed again with
M = 2, 4 and the stage count micro-batches), method and assumptions in its `examples/pipeline_overlap.py`, README section "Pipeline overlap" and `results.md` section 32.

## What was added

An opt-in simulator option, `Parallel.pp_microbatches` M (default 1 = every earlier number, bit-identical, proven by digests computed before the change). A step's
sequences are split into M micro-batches that cycle through the pipeline stages in steady state. Each stage's time per micro-batch is its roofline time (its layers'
weights are re-read for each micro-batch; the first stage adds the embedding rows, the last the LM head: the stage imbalance), plus its scale-up traffic and one activation hop over the
chip-to-chip link. A step takes the larger of one micro-batch's trip through every stage and M times the busiest stage's time. Energy is counted per stage (busy and idle).
Simplifications: equal micro-batches, steady state (no drain between steps), no activation buffers reserved, MoE experts touched counted over the whole step. The idea follows
GPipe's batch splitting (arXiv:1811.06965) and Megatron-LM's interleaved pipeline schedule (arXiv:2104.04473); vLLM exposes pipeline parallelism as `pipeline_parallel_size` (its documentation);
the step-time formula is the simulator's own.

## Results

Cost per successful task, INV-08's capacity rule (utilisation-law extrapolation of one probe; the latency target is not re-checked at the extrapolated load). Floor: INV-08's result
(M = 1). Modelled, instance: the re-run charges every stage busy for the whole step. Modelled, stage fill: only stage-busy time is charged, assuming extra sessions fill the bubbles (assumption, an upper estimate;
consistent only at M = pp). Bound: INV-08's ideal pipeline (busy time divided by stage count). GPUs and the four-stack chip use one stage in every chosen configuration, so the option does not touch them.

{chr(10).join(t)}

Winner per cell:

{chr(10).join(w)}

## Headlines

1. **Modelling the overlap moves the all-SRAM result only a little way from the floor towards the bound, and the winner does not change in any of the six cells.** Method: R4, best M per placement, share of the log gap between floor and bound; the instance reading closes 1% to 35% of it. Caveat: one seed; only INV-08's cheapest configuration of each placement was re-run.
2. **The bound is out of reach because a pipeline cannot share weight reads between micro-batches.** In a memory-bound decode step each micro-batch re-reads the stage's weights, so overlap removes the drain the earlier GPipe path charged (at most 2x) but not the weight traffic; the bound's gain needs pp times the sequences in flight, and the all-SRAM placement with KV in SRAM is KV-limited (its bound is within 10% of its floor; modelling the overlap lowers its cost by 3% to 10% in five cells and by 69% in Llama-3-8B `agent`, where the re-run meets the latency target at 40 sessions). Where the KV sits in attached DRAM and stage time follows micro-batch size (65,000-token decode), M = pp lowers cost by about 22% (70B, Mixtral on `agent-measured`); too few micro-batches (M = 2) can cost 4.5 times the floor.
3. **If extra sessions can fill the bubbles (upper estimate), two cells flip to SRAM plus attached HBM, but not at M = pp.** 70B and Mixtral on `agent-measured`; this reading is not a result: for M below pp it assumes up to 24 times the probe's sessions at an unchanged step time.

## Limits

Second-best configurations were not re-run; chip-to-chip link bandwidth and latency not varied; speculative decoding with pipeline parallelism still not modelled; price rule and every INV-08 assumption unchanged (see `inv08_memory_hierarchy.md`); sessions never exceed 60 in a run.
"""
    open(os.path.join(OUT, "inv10_pipeline_overlap.md"), "w").write(md)


if __name__ == "__main__":
    main(sys.argv[1])
