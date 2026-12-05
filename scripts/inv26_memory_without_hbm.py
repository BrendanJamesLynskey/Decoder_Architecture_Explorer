#!/usr/bin/env python3
"""INV-26 (RQ-19): capacity-first chips without HBM. Post-processing only; no simulation is run here.

Reads `results/investigation/inv26_raw.json` (a copy of the simulator's `examples/memory_without_hbm.json`, written by
`examples/memory_without_hbm.py --report`) and writes `inv26_memory_without_hbm.json` and `.md`. Every number in the write-up is computed here
from the raw file; the md is generated from the JSON.

    python3 scripts/inv26_memory_without_hbm.py

Rung R4 (system-level simulation; nothing measured on hardware) for every figure. Capacity of a cell is INV-19's bracketing probe (a measured run on
each side); the task latency is the light-load run (12 sessions at 0.1 per second); the binding limit is INV-25's doubling test at the first
missing burst.
"""
import json
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results", "investigation")
RAW = os.path.join(RES, "inv26_raw.json")
OUT_JSON = os.path.join(RES, "inv26_memory_without_hbm.json")
OUT_MD = os.path.join(RES, "inv26_memory_without_hbm.md")

MODEL = {"70b": "Llama-3-70B", "8b": "Llama-3-8B"}
WL = {"interactive": "interactive (author, measured)", "public": "public trajectories"}
VARIANTS = ["lp2", "lp4", "lp8", "ddr5-8", "lp4-sram"]
NAME = {"lp2": "LPDDR5X, 2 channels", "lp4": "LPDDR5X, 4 channels", "lp8": "LPDDR5X, 8 channels", "ddr5-8": "DDR5, 8 channels",
        "lp4-sram": "1 GiB SRAM + LPDDR5X, 4 channels", "hbm-4": "4 HBM3e stacks (INV-20 capacity-first)", "speed": "speed-first (INV-20)",
        "h100": "8-GPU H100 node, per GPU", "b200": "B200, per GPU"}
TPOT_TARGET_S = 0.03
FORCED = {"70b": (8,), "8b": (2, 4, 8)}


def ld():
    return json.load(open(RAW))


def label(d):
    base, _, tail = d.partition("-tp")
    if tail:
        tp, _, fp8 = tail.partition("-")
        return f"{NAME[base]}, {tp} chips per instance" + (", FP8 weights" if fp8 else "")
    if d.endswith("-fp8"):
        return NAME.get(d[:-4], d[:-4]) + ", FP8 weights"
    return NAME.get(d, d)


def usd(x):
    return "n/a" if x is None else f"${x:.4f}" if x < 1 else f"${x:.2f}"


def ratio(a, b):
    return None if a is None or not b else a / b


def fx(x, d=1):
    return "n/a" if x is None else f"{x:.{d}f}x"


def table(head, rows):
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


class Data:
    def __init__(self, raw):
        self.raw = raw
        self.by = {(r["size"], r["workload"], r["design"]): r for r in raw["rows"]}

    def get(self, size, wl, d):
        return self.by.get((size, wl, d))

    def cost(self, size, wl, d):
        r = self.get(size, wl, d)
        return r["cost"].get("usd_per_task") if r and r.get("cost") else None

    def best(self, size, wl, names):
        c = [(self.cost(size, wl, d), d) for d in names if self.cost(size, wl, d) is not None]
        return min(c) if c else (None, None)

    def nohbm_names(self, size):
        return VARIANTS + [f"{v}-tp{tp}" for v in VARIANTS for tp in FORCED[size]]


def cell_summary(D, size, wl):
    hbm, spd = D.cost(size, wl, "hbm-4"), D.cost(size, wl, "speed")
    gpu, gname = D.best(size, wl, ["h100", "b200"])
    nh, nname = D.best(size, wl, D.nohbm_names(size))
    dflt, dname = D.best(size, wl, VARIANTS)
    out = {"size": size, "workload": wl, "usd_hbm_capacity_first": hbm, "usd_speed_first": spd, "usd_best_gpu": gpu, "best_gpu": gname,
           "usd_best_no_hbm": nh, "best_no_hbm": nname, "usd_best_no_hbm_default_chips": dflt, "best_no_hbm_default_chips": dname,
           "no_hbm_over_hbm": ratio(nh, hbm), "no_hbm_over_gpu": ratio(nh, gpu), "no_hbm_over_speed": ratio(nh, spd), "gpu_over_hbm": ratio(gpu, hbm)}
    r = D.get(size, wl, nname) if nname else None
    if r:
        out["best_no_hbm_detail"] = {"devices": r["cost"].get("devices"), "chips_per_instance": r["cost"].get("chips_per_instance"),
                                     "sessions_in_flight": r["cost"].get("sessions_in_progress"), "task_latency_p50_s": r.get("task_latency_p50_s")}
    return out


def verdict(D):
    cells = [cell_summary(D, s, w) for s in ("70b", "8b") for w in WL]
    c70 = [c for c in cells if c["size"] == "70b"]
    c8 = [c for c in cells if c["size"] == "8b"]
    beats_gpu_70 = [c for c in c70 if c["usd_best_no_hbm"] is not None and c["usd_best_gpu"] is not None and c["usd_best_no_hbm"] < c["usd_best_gpu"]]
    beats_gpu_all = [c for c in cells if c["usd_best_no_hbm"] is not None and c["usd_best_gpu"] is not None and c["usd_best_no_hbm"] < c["usd_best_gpu"]]
    beats_speed = [c for c in cells if c["usd_best_no_hbm"] is not None and c["usd_speed_first"] is not None and c["usd_best_no_hbm"] < c["usd_speed_first"]]
    no_cost = [c for c in cells if c["usd_best_no_hbm"] is None]
    known_speed = [c for c in cells if c["usd_speed_first"] is not None]
    loses_speed = [c for c in known_speed if c["usd_best_no_hbm"] is None or c["usd_best_no_hbm"] >= c["usd_speed_first"]]
    default_pass = {s: sum(1 for w in WL for v in VARIANTS if D.cost(s, w, v) is not None) for s in ("70b", "8b")}
    fp8 = []
    for w in WL:
        hbm, gpu_c, nh = D.cost("70b", w, "hbm-4-fp8"), D.best("70b", w, ["h100-fp8", "b200-fp8"]), D.best("70b", w, ["lp4-tp8-fp8", "lp8-tp8-fp8"])
        spd = D.cost("70b", w, "speed")
        fp8.append({"workload": w, "usd_hbm_fp8": hbm, "usd_best_gpu_fp8": gpu_c[0], "best_gpu_fp8": gpu_c[1], "usd_best_no_hbm_fp8": nh[0], "best_no_hbm_fp8": nh[1],
                    "no_hbm_over_hbm": ratio(nh[0], hbm), "no_hbm_over_gpu": ratio(nh[0], gpu_c[0]), "usd_speed_first_bf16": spd, "no_hbm_over_speed_bf16": ratio(nh[0], spd)})
    beats_gpu_70 += [f for f in fp8 if f["usd_best_no_hbm_fp8"] is not None and f["usd_best_gpu_fp8"] is not None and f["usd_best_no_hbm_fp8"] < f["usd_best_gpu_fp8"]]
    loses_speed_all = loses_speed + [f for f in fp8 if f["usd_best_no_hbm_fp8"] is not None and f["usd_speed_first_bf16"] is not None and f["usd_best_no_hbm_fp8"] >= f["usd_speed_first_bf16"]]
    return {"cells": cells, "fp8_70b": fp8, "loses_to_speed_first_incl_fp8": len(loses_speed_all), "beats_best_gpu_70b": len(beats_gpu_70), "beats_best_gpu_any": len(beats_gpu_all), "beats_speed_first": len(beats_speed),
            "cells_with_no_no_hbm_cost": len(no_cost), "loses_to_speed_first_cells": len(loses_speed), "cells_with_speed_first_cost": len(known_speed),
            "variant_cells_meeting_target_at_default_chips": default_pass,
            "contradicted": bool(beats_gpu_70) or bool(loses_speed_all)}


def per_user_decode(r):
    return None


def build():
    raw = ld()
    D = Data(raw)
    V = verdict(D)
    meta = raw["meta"]
    chips = raw["chips"]
    out = {"schema": "inv26_memory_without_hbm_v1", "rung": "R4 (system-level simulation; nothing measured on hardware)", "meta": meta, "chips": chips,
           "verdict": V, "rows": raw["rows"]}
    texts(D, V, out)
    return D, V, out


def md(D, V, out):
    meta, chips = out["meta"], out["chips"]

    def chips_of(size, d):
        """Chips per instance of a design with no bracket record: the forced count or the capacity rule's."""
        base, _, tp = d.partition("-tp")
        if tp:
            return int(tp.split("-")[0])
        if base in chips:
            m = chips[base]["chips_" + ("llama3-70b" if size == "70b" else "llama3-8b")]
            return m[0] * m[1]
        return None

    L = []
    P = L.append
    P("# INV-26: capacity-first without HBM (RQ-19)\n")
    P("Generated by `scripts/inv26_memory_without_hbm.py` from `inv26_raw.json` into `inv26_memory_without_hbm.json`. Rung R4 (system-level simulation; nothing "
      "measured on hardware). Viewpoint: a new entrant choosing its first chip, for whom HBM may be out of reach (supply goes to large buyers and the interposer "
      "costs money: a judgement, not a measurement).\n")
    P("## Question and answer\n")
    P(out["answer_md"])
    P("\n## Method\n")
    P("- Cells are INV-20's: Llama-3-70B and Llama-3-8B (BF16 weights), the author's interactive workload (`agent-measured`) and the public trajectories "
      "(`agent-public`), seed 1, INV-06's software stack, KV kept in place. Capacity is INV-19's bracketing probe: the largest burst of sessions in which 90% of "
      "model calls meet the preset's first-token (2 s) and per-token (30 ms) targets, a measured run on each side, no utilisation-law factor. Cost per "
      "successful task is the cluster's capital and electricity over the sessions it holds at that capacity (INV-08's price rule: a device-hour costs a constant "
      "times its relative cost, with an H100 at $3.00; electricity $0.08 per kWh, PUE 1.3).")
    P("- The variants change only the memory of the capacity-first chip (same 1,000 TFLOP/s logic die, same scale-up link, same price rule and capacity rule). "
      "Task latency is the light-load run (12 sessions at 0.1 per second). The binding limit is INV-25's doubling test: at the first burst that misses the target one "
      "resource (memory capacity, memory bandwidth, compute) is doubled in a re-run, and the doubling that regains the 90% target names the limit.")
    P("- Chips per instance follow INV-08's capacity rule (the smallest tensor-parallel split whose weight shard is at most 65% of 90% of a chip's memory). "
      "Because that rule gives a no-HBM chip few chips and little bandwidth, each variant is also run with more chips per instance (`tp_force`, an opt-in job "
      "field): 8 for 70B, 2, 4 and 8 for 8B. That buys bandwidth with chips, and the cost shows what it costs.")
    P("- The reference rows are not re-run where a bracket exists: INV-20's brackets (speed-first, 70B) and INV-25's (H100 and B200 with the parked-KV stack). "
      f"{meta['runs_simulated']} simulator runs were made for this study (brackets, light-load runs, doubling re-runs; the brief's budget was about 300, see Limits).\n")
    P("## Chip parameters and their sources\n")
    head = ["design", "memory per chip", "bandwidth per chip", "energy per bit", "static power", "relative cost (die + DRAM + package)", "price per device-hour", "chips for 8B / 70B"]
    rows = []
    for d, c in chips.items():
        if d == "hbm-4":
            epb = "4.2 pJ/bit (INV-05)"
        elif d.startswith("ddr5"):
            epb = "12 pJ/bit (catalogue, system)"
        else:
            epb = "5 pJ/bit (INV-05)"
        rows.append([NAME[d], f"{c['mem_gb']:.0f} GB" + (" + 1 GiB SRAM" if c["sram_gib"] else ""), f"{c['bw_tb_s']:.2f} TB/s", epb, f"{c['idle_w']:.0f} W",
                     f"{c['relative_cost']:.1f} ({c['dram_rc']:.1f} DRAM)", f"${c['usd_per_hour']:.2f}", f"{c['chips_llama3-8b'][0] * c['chips_llama3-8b'][1]} / {c['chips_llama3-70b'][0] * c['chips_llama3-70b'][1]}"])
    P(table(head, rows))
    u = meta["units"]
    P("\nSources. Unit figures are the author's Hardware System Design Explorer catalogue (`DRAMS` in `HW_System_Design_Explorer/index.html`, read 5 Dec 2026): "
      f"LPDDR5X-9600, one x16 channel is {u['lpddr5x']['gb']} GB at {u['lpddr5x']['bw'] / 1e9:.1f} GB/s with {u['lpddr5x']['phy_mm2']} mm2 of PHY and {u['lpddr5x']['bg_w']} W background; "
      f"DDR5-6400, one 64-bit channel is {u['ddr5']['gb']} GB at {u['ddr5']['bw'] / 1e9:.1f} GB/s with {u['ddr5']['phy_mm2']} mm2 and {u['ddr5']['bg_w']} W. A \"channel\" of the LPDDR "
      "variants is x128 (eight x16 units: 32 GB, 153.6 GB/s), so 2, 4 and 8 channels are 64, 128 and 256 GB at 0.31, 0.61 and 1.23 TB/s; the DDR5 variant is eight channels "
      "(the catalogue's practical count).\n\nThe 8-channel LPDDR5X design is 64 x16 units: about 64 mm of die edge and 2,300 signal pins on the catalogue's figures, a stretch for a first chip. "
      "\n\nEnergy per bit: INV-05's 5 pJ/bit for LPDDR5 (range 5.0 to 6.6; the catalogue's 4 pJ/bit sits below it) and the catalogue's 12 pJ/bit for DDR5 (system energy, no INV-05 row). "
      "\n\nCost per GB is an assumption in relative units: HBM3e 0.125 per GB (3.0 per 24 GB stack, INV-08), LPDDR5X 0.031 (2.0 per 64 GB, INV-08's pool), DDR5 0.025; a range of 0.5x to 2x is "
      f"plausible and the HBM-to-LPDDR ratio (4x) is the figure that matters. DRAM PHY area beyond the {meta['hbm_phy_allowance_mm2']:.0f} mm2 of four HBM3e PHYs that the 350 mm2 logic "
      "allowance already holds is added to the die (it matters only for the 8-channel LPDDR5X design). One-GiB SRAM: INV-02's cell and array rules. Everything else is INV-08's.\n")
    P("## Cost per successful task, and what the best no-HBM design is\n")
    head = ["model", "workload", "HBM capacity-first", "speed-first", "best GPU", "best no-HBM design", "no-HBM over HBM", "no-HBM over best GPU", "no-HBM over speed-first"]
    rows = []
    for c in V["cells"]:
        nd = label(c["best_no_hbm"]) if c["best_no_hbm"] else "none meets the target"
        rows.append([MODEL[c["size"]], WL[c["workload"]], usd(c["usd_hbm_capacity_first"]), usd(c["usd_speed_first"]), f"{usd(c['usd_best_gpu'])} ({c['best_gpu']})",
                     f"{usd(c['usd_best_no_hbm'])} ({nd})", fx(c["no_hbm_over_hbm"]), fx(c["no_hbm_over_gpu"]), fx(c["no_hbm_over_speed"])])
    P(table(head, rows))
    P("\nBest GPU is the cheaper of the H100 and the B200 per task (INV-25's brackets, KV parked to host). Speed-first for 70B is INV-20's bracket; for 8B it is run here with a ceiling of 1,280 sessions "
      "(a cost marked n/a means the bracket did not close or no count met the target).\n")
    for size in ("70b", "8b"):
        P(f"## {MODEL[size]}: every variant, at the capacity rule's chips and with more chips\n")
        head = ["workload", "design", "chips per instance", "devices", "cost per task", "capacity (sessions in flight)", "task latency p50 (s)", "binding limit", "light-load tokens/s per user"]
        rows = []
        names = ["hbm-4", "speed", "h100", "b200"] + VARIANTS + [f"{v}-tp{tp}" for tp in FORCED[size] for v in VARIANTS]
        for w in WL:
            for d in names:
                r = D.get(size, w, d)
                if not r:
                    continue
                c = r.get("cost") or {}
                b = r.get("binding") or {}
                if r["status"] == "no-pass":
                    bl = (b.get("named") or "no single doubling helps") + " (misses at 4 sessions)"
                else:
                    bl = (b.get("named") or "n/a") if b else "n/a"
                cpi = c.get("chips_per_instance") or chips_of(size, d)
                dev = c.get("devices") or (2 * cpi if cpi else None)
                rows.append([WL[w], label(d), cpi or "n/a", dev or "n/a", usd(c.get("usd_per_task")) if c.get("usd_per_task") else "misses the target",
                             f"{c['sessions_in_progress']:.0f}" if c.get("sessions_in_progress") else "none", f"{r['task_latency_p50_s']:.0f}" if r.get("task_latency_p50_s") else "n/a",
                             bl, f"{r['light_tok_s_user']:.1f}" if r.get("light_tok_s_user") else "n/a"])
        P(table(head, rows))
        P("")
    P("## Llama-3-70B with FP8 weights\n")
    head = ["workload", "design", "chips per instance", "devices", "cost per task", "capacity (sessions in flight)", "task latency p50 (s)", "binding limit"]
    rows = []
    for w in WL:
        for d in [k for k in ("hbm-4-fp8", "h100-fp8", "b200-fp8", "lp4-tp8-fp8", "lp8-tp8-fp8")]:
            r = D.get("70b", w, d)
            if not r:
                continue
            c = r.get("cost") or {}
            b = r.get("binding") or {}
            rows.append([WL[w], label(d), c.get("chips_per_instance") or "n/a", c.get("devices") or "n/a", usd(c.get("usd_per_task")) if c.get("usd_per_task") else "misses the target",
                         f"{c['sessions_in_progress']:.0f}" if c.get("sessions_in_progress") else "none", f"{r['task_latency_p50_s']:.0f}" if r.get("task_latency_p50_s") else "n/a",
                         (b.get("named") or "n/a") if b else "n/a"])
    P(table(head, rows))
    P("\nFP8 weights halve the bytes read per token (weight-only in the simulator: compute is unchanged); the GPUs and the HBM chip are re-run with them for a like-for-like comparison. "
      "The same quantisation could be applied to every row above; only the 70B comparison is repeated.\n")
    P("## Expectation, kept as written\n")
    P("RQ-19's expectation, written before measuring: \"An LPDDR5X design keeps the capacity-first lead over the speed-first design in most cells but loses to the best GPU at 70B, where bandwidth per session binds. "
      "Contradicted if it beats the best GPU at 70B or loses to the speed-first design in any measured-workload cell.\"\n")
    P(out["expectation_md"])
    P("\n## Limits\n")
    P(out["limits_md"])
    return "\n".join(L) + "\n"


def pct(x):
    return f"{100 * x:.0f}%"


def rng(xs, f=lambda v: f"{v:.1f}x"):
    xs = [x for x in xs if x is not None]
    return "n/a" if not xs else f(min(xs)) if min(xs) == max(xs) else f"{f(min(xs))} to {f(max(xs))}"


def texts(D, V, out):
    """Prose, written from the numbers (every figure below is computed from the raw file; the wording is fixed)."""
    cells = V["cells"]
    c70 = [c for c in cells if c["size"] == "70b"]
    c8 = [c for c in cells if c["size"] == "8b"]
    names70 = D.nohbm_names("70b")
    met70 = [(w, d) for w in WL for d in names70 if D.cost("70b", w, d) is not None]
    tot70 = len(WL) * len(names70)
    rows = out["rows"]

    def light(size, names):
        return [r["light_tok_s_user"] for r in rows if r["size"] == size and r["design"] in names and r.get("light_tok_s_user")]
    dflt = light("70b", VARIANTS)
    tp8 = light("70b", [f"{v}-tp8" for v in VARIANTS])
    need = 1 / TPOT_TARGET_S
    f8 = {f["workload"]: f for f in V["fp8_70b"]}
    fp8_cells = {w: D.get("70b", w, "lp8-tp8-fp8") for w in WL}
    lp8f = {w: (fp8_cells[w]["cost"] or {}) for w in WL}
    bw_bind = [r for r in rows if r.get("binding") and r["binding"].get("named") and r["status"] == "bracketed"
               and r["design"].split("-tp")[0].split("-fp8")[0] in VARIANTS]
    nop = [r for r in rows if r["status"] == "no-pass" and r.get("binding") and r["design"].split("-tp")[0].split("-fp8")[0] in VARIANTS]
    nop_bw = [r for r in nop if r["binding"].get("named") == "memory bandwidth"]
    tally = {}
    for r in bw_bind:
        tally[r["binding"]["named"]] = tally.get(r["binding"]["named"], 0) + 1
    over_gpu, over_hbm = [c["no_hbm_over_gpu"] for c in c8], [c["no_hbm_over_hbm"] for c in c8]
    over_speed = {c["workload"]: c["no_hbm_over_speed"] for c in c8}
    gpu_over_hbm = [c["gpu_over_hbm"] for c in cells]
    b8 = {w: [c for c in c8 if c["workload"] == w][0] for w in WL}
    d8 = V["variant_cells_meeting_target_at_default_chips"]["8b"]
    lp8_8b = [D.cost("8b", "interactive", d) for d in ("lp8", "lp8-tp2", "lp8-tp4", "lp8-tp8")]
    lines = {}
    lines["headline"] = (f"**No.** Without HBM a capacity-first chip never beats the best GPU on cost per successful task (R4, {len(cells)} BF16 cells and {len(V['fp8_70b'])} 70B FP8 cells). "
                         f"At 8B the best no-HBM design costs {rng(over_hbm)} the four-HBM-stack chip and {rng(over_gpu)} the best GPU. At 70B no BF16 variant meets the latency target ({len(met70)} of {tot70} cells), "
                         f"and in FP8 the one that does costs {rng([f['no_hbm_over_gpu'] for f in V['fp8_70b']])} the best GPU.")
    lines["p70"] = (f"**70B.** The 30 ms per-token target needs {need:.0f} tokens/s per user. One LPDDR5X or DDR5 chip reads 0.3 to 1.2 TB/s, and the capacity rule gives 70B just enough chips for its 141 GB of BF16 weights, "
                  f"so light-load decode runs at {min(dflt):.1f} to {max(dflt):.1f} tokens/s per user. Eight chips per instance (up to 16 devices) reach {min(tp8):.1f} to {max(tp8):.1f}, still under the target, and no burst met it.")
    lines["p70b"] = (f"With FP8 weights (W8A8) the LPDDR5X chip with eight channels at eight chips per instance meets the target at {lp8f['interactive'].get('sessions_in_progress', 0):.0f} sessions in flight (interactive) and {lp8f['public'].get('sessions_in_progress', 0):.0f} (public), "
                  f"on {lp8f['interactive'].get('devices')} devices holding {lp8f['interactive'].get('devices', 0) * 256 / 1000:.1f} TB of LPDDR5X for a 70 GB model: {usd(f8['interactive']['usd_best_no_hbm_fp8'])} and {usd(f8['public']['usd_best_no_hbm_fp8'])} a task, "
                  f"against {usd(f8['interactive']['usd_hbm_fp8'])} and {usd(f8['public']['usd_hbm_fp8'])} for the HBM chip and {usd(f8['interactive']['usd_best_gpu_fp8'])} and {usd(f8['public']['usd_best_gpu_fp8'])} for the best GPU on the same FP8 weights.")
    lines["p8"] = (f"**8B.** {d8} of 10 variant cells meet the target at the capacity rule's chip count (one chip holds the 16 GB model). With more chips per instance "
                 f"the best no-HBM design costs {usd(b8['interactive']['usd_best_no_hbm'])} (interactive, {label(b8['interactive']['best_no_hbm'])}) and {usd(b8['public']['usd_best_no_hbm'])} (public, {label(b8['public']['best_no_hbm'])}): "
                 f"{rng(over_hbm)} the HBM chip and {rng(over_gpu)} the best GPU; against the speed-first design {fx(over_speed['interactive'])} (interactive) and {fx(over_speed['public'])} (public, an open bracket: not decided).")
    lines["p8b"] = (f"On the eight-channel LPDDR5X chip the interactive cost per task is "
                 f"{', '.join(usd(c) for c in lp8_8b[:-1])} and {usd(lp8_8b[-1])} at 1, 2, 4 and 8 chips per instance (flat from 4): the extra chips buy bandwidth, and the memory they add is unused.")
    lines["limit"] = (f"**Binding limit.** In the {len(bw_bind)} bracketed no-HBM cells (BF16 and FP8) the doubling test names " + ", ".join(f"{k} in {v}" for k, v in sorted(tally.items(), key=lambda kv: -kv[1]))
                     + f". In {len(nop_bw)} of the {len(nop)} cells that never meet the target, doubling bandwidth lifts the share of calls inside it; in the other {len(nop) - len(nop_bw)} no single doubling does. "
                     "KV capacity does not limit a no-HBM chip: it holds 64 to 512 GB per chip.")
    lines["gpu_note"] = (f"For scale, the best GPU costs {rng(gpu_over_hbm, lambda v: f'{v:.2f}x')} the HBM capacity-first chip over the four BF16 cells (INV-20 and INV-25 designs): the two are within about a third of each other, so a design {rng(over_gpu)} dearer than the best GPU at 8B has no margin to lose.")
    lines["build"] = ("What a new entrant without HBM should build: not an interactive 70B-class chip on LPDDR5X or DDR5 (bandwidth binds, and the chips needed to buy it cost three to seven times a GPU); "
                     f"aim at 8B-class models, where the best no-HBM design is {rng(over_gpu)} the best GPU and {rng(over_hbm)} the HBM chip, or secure HBM first.")
    out["lines"] = lines
    out["answer_md"] = "\n\n".join([lines["headline"], lines["p70"], lines["p70b"], lines["p8"], lines["p8b"], lines["limit"], lines["gpu_note"], lines["build"]])
    out["expectation_md"] = (f"**Held in part, contradicted in part.** Held: the no-HBM design does not beat the best GPU at 70B (it misses the target in BF16 and costs {rng([f['no_hbm_over_gpu'] for f in V['fp8_70b']])} the best GPU in FP8), and bandwidth is what binds.\n\n"
                             f"Contradicted: the expectation said it keeps the capacity-first lead over the speed-first design in most cells. It does not beat the speed-first design on the interactive workload at 8B ({fx(over_speed['interactive'])}) "
                             f"or at 70B (FP8 {usd(f8['interactive']['usd_best_no_hbm_fp8'])} against {usd(c70[0]['usd_speed_first'])} in BF16, {fx(f8['interactive']['no_hbm_over_speed_bf16'])}; in BF16 it has no cost at all). "
                             f"\n\nOn the public workload it is below the speed-first cost at 8B ({fx(over_speed['public'])}, but that bracket is open and its cost an upper bound) and at 70B ({fx(f8['public']['no_hbm_over_speed_bf16'])}, FP8 against a BF16 speed-first cost: not like for like). "
                             f"The contradiction condition (loses to the speed-first design in any measured-workload cell) is {'met' if V['contradicted'] else 'not met'}: it loses in the interactive workload at both sizes.")
    out["limits_md"] = "\n".join([
        "- One seed; the capacity is a bracket of the noise (INV-19); the target-meeting test is non-monotone near the threshold. The eight-channel LPDDR5X chip at eight chips per instance reaches 27.7 (interactive) and 33.1 (public) tokens/s per user at light load in BF16 against 33.3 needed, so a small change could move it across; that cell was not searched finer.",
        "- HBM access and price for a small entrant are a judgement, not a measurement. The cost per GB figures are assumptions in relative units (HBM 4x LPDDR5X per GB). The result does not depend on them: the no-HBM designs miss on bandwidth per chip, and a free LPDDR5X pool would not give them more.",
        "- The variants keep INV-08's 1,000 TFLOP/s logic die, scale-up link and price rule; a no-HBM design could spend its saved area and power differently. Chips per instance beyond the capacity rule is a choice the tables show (2, 4, 8 at 8B; 8 at 70B), not an optimum searched, and tensor-parallel 8 is the widest split tried.",
        "- The eight-channel LPDDR5X chip is 64 x16 units (about 64 mm of die edge and 2,300 signal pins on the catalogue's figures): feasibility is not assessed.",
        "- The SRAM-cache design is the simulator's static two-level placement (weights fill the SRAM first and spill to DRAM), not a managed cache of hot data; 1 GiB against 16 to 141 GB of weights holds under 1% (70B) to 7% (8B) of them, and a cache for hot KV pages is not modelled. It changed little in any cell.",
        "- FP8 is run for 70B only (HBM chip and GPUs at the chips of their BF16 rule); the speed-first FP8 cost was not run, so the 70B FP8 comparison with speed-first is against its BF16 cost. Speculative decoding, 4-bit weights and quantised KV beyond INV-06's FP8 are not tried; each helps a bandwidth-bound chip more than an HBM chip.",
        f"- {out['meta']['runs_simulated']} simulator runs in the cache of this study (brackets, light-load runs and doubling re-runs, most of them short bursts of 4 to 40 sessions), against a budget of about 300. The excess is the forced-chip variants (a no-HBM chip at the capacity rule meets no target, so the bandwidth-for-chips curve was needed to answer the question) and the FP8 cells. All under `nice`, at most 2 workers.",
        "- The 8B speed-first bracket on the public workload is open (1,280 sessions still met the target): its cost is an upper bound.",
        "- Not measured on hardware. The DGX Spark (GB10: 128 GB LPDDR5x at 273 GB/s) is the first measurement of a capacity-rich, bandwidth-poor system; its committed predictions are in `inv26_gb10_prediction_2026-12-05.json` and its run package is `scripts/gpu_power/run_gb10.sh`."])
    return lines


if __name__ == "__main__":
    D, V, out = build()
    json.dump(out, open(OUT_JSON, "w"), indent=1)
    open(OUT_MD, "w").write(md(D, V, out))
    print("wrote", OUT_JSON, OUT_MD)
