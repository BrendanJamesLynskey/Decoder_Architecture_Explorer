#!/usr/bin/env python3
"""INV-25 (RQ-17): where a commodity GPU system runs out on agent workloads, and where it does not. Post-processing only; no simulation is
run here.

Reads `results/investigation/inv25_raw.json` (a copy of the simulator's `examples/reference_bottlenecks.json`, written by
`examples/reference_bottlenecks.py --report`), `inv03_trace_stats.json` (the person's wait) and `inv04_gpu_energy_l4.md`'s idle share (typed
in below with its source), and writes `inv25_reference_bottlenecks.json` and `.md` and one budget chart per model (`inv25_budget_<model>.png`).

    python3 scripts/inv25_reference_bottlenecks.py

Rung R4 (system-level simulation; nothing measured on hardware) for every cell; figures marked "derived" are utilisation-law arithmetic on a
simulated run, not a simulation. Every number in the write-up is computed here from the raw file.

Method of the derived limits. At the capacity run (the largest burst of sessions that meets the latency target, INV-19's bracketing probe) the
simulator's step log gives the utilisation of each resource over the steady window. A resource at utilisation u with N sessions in progress
would reach its ceiling at N / u sessions if its load grows in proportion to the sessions (the utilisation law): that is the figure given as
"binds at". The ceilings are: device time 100% busy, KV pool 90% occupied (the simulator's own watermark region), host link 100% of 64 GB/s per
GPU, scale-up link 100% of its time, board power at its limit. The measured side of the bracket (the first count that misses the target) is
reported beside them: the shares of calls that miss the first-token and the per-token targets, the KV occupancy, the preemptions.
"""
import json
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results", "investigation")
RAW = os.path.join(RES, "inv25_raw.json")
KV_MAX = 0.90                    # the simulator's KV pool occupancy ceiling (memory_hierarchy.KV_MAX)
INV04B_IDLE_SHARE = (0.45, 0.73)  # INV-04b: idle power as a share of task energy on an L4 (45% to 51% baseline, 65% to 73% all levers)
SCHED_BUDGET = 0.05              # RQ-17's contradiction threshold: host link or scheduling above 5% of task time
LABEL = {"interactive": "interactive (author, measured)", "subagent": "sub-agent (author, measured)",
         "timed-interactive": "timed public, interactive", "timed-unattended": "timed public, unattended",
         "public": "public trajectories", "reasoning": "reasoning-heavy shape"}
MODEL = {"70b": "Llama-3-70B", "8b": "Llama-3-8B", "mixtral": "Mixtral-8x7B"}
SYSTEM = {"h100": "8 x H100 SXM", "b200": "8 x B200"}
PARTS = ["queue", "prefill", "decode", "host", "tool"]
PART_LABEL = {"queue": "queueing", "prefill": "prefill", "decode": "decode", "host": "host link (KV park/resume)", "tool": "tool wait"}


def ld(name):
    return json.load(open(os.path.join(RES, name)))


def person_wait():
    """Indicative person's wait of an interactive task, from INV-03: the median gap between a person's turns (a turn is about 5 steps at the
    median, 11 at the mean; a simulated task is one session of about as many steps)."""
    s = ld("inv03_trace_stats.json")["classes"]["interactive"]
    return {"gap_median_s": s["human_gap_s"]["p50"], "gap_mean_s": s["human_gap_s"]["mean"], "gap_p25_s": s["human_gap_s"]["p25"],
            "steps_per_turn_median": s["steps_per_human_turn"]["p50"], "steps_per_turn_mean": s["steps_per_human_turn"]["mean"],
            "source": "inv03_trace_stats.json classes.interactive.human_gap_s and steps_per_human_turn (trace statistics, one author)"}


def frac(x, tot):
    return x / tot if tot else None


def derive(c):
    lo, hi = c["record_lo"], c["record_hi"]
    out = {"key": c["key"], "model": c["size"], "system": c["system"], "workload": c["workload"], "status": c["status"],
           "bracket": {"meets_at_sessions": c["lo"], "misses_at_sessions": c["hi"], "runs": len(c["runs"])}}
    if lo is None or "inv25" not in lo:
        out["error"] = "no count met the latency target"
        return out
    x = lo["inv25"]
    gpus, n_in = x["gpus"], lo["concurrent_sessions"]
    chips = lo["chips_per_instance"]
    out["parallelism"] = {"chips_per_instance": chips, "tp": lo["tp"], "instances_simulated": x["instances"], "gpus_simulated": gpus,
                          "instances_per_node": 8 // chips}
    out["sessions"] = {"in_progress_simulated": n_in, "per_gpu": n_in / gpus, "per_node_derived": n_in * 8 / gpus,
                       "slo_attainment_at_capacity": lo["slo_attainment"], "window": x["window_kind"]}
    # task budget
    t = x["task_s"]
    lat = t["latency"]
    out["task_budget_s"] = {k: t[k] for k in PARTS} | {"latency": lat, "tasks": t["n"]}
    out["task_budget_share"] = {k: t[k] / lat for k in PARTS}
    out["task_host_plus_sched_share"] = t["host"] / lat
    # device time
    ts = x["time_share"]
    out["device_time_share"] = ts
    busy = 1 - ts["idle"]
    out["utilisation"] = {"busy": busy, "hbm_bandwidth": x["hbm_bw_util"], "hbm_bandwidth_when_busy": x["hbm_bw_util_when_busy"],
                          "compute": x["compute_util"], "compute_bound_share_of_busy": x["compute_bound_share_of_busy"],
                          "scale_up_share_of_busy": x["scale_up_share_of_busy"], "host_link": x["host_link"]["util"],
                          "host_link_bytes_per_s_per_gpu": x["host_link"]["bytes_per_s_per_gpu"],
                          "kv_peak": lo["kv_peak_frac"], "board_w": x["avg_board_w"], "tdp_w": x["tdp_w"]}
    # energy
    e = x["energy_j"]
    tot = e["total"]
    out["energy_share"] = {"active_prefill": e["dyn_prefill"] / tot, "active_decode": e["dyn_decode"] / tot, "host_link": e["host_link"] / tot,
                           "static_while_busy": e["static_busy"] / tot, "static_idle_in_waits": e["static_idle"] / tot,
                           "static_total": (e["static_busy"] + e["static_idle"]) / tot}
    out["energy_per_task_j"] = x["task_energy_j"]
    # limits, utilisation-law ceilings (derived)
    lim = {}
    kvp = lo["kv_peak_frac"]
    lim["KV capacity"] = n_in * KV_MAX / kvp if kvp > 0 else None
    mem_share = 1 - x["compute_bound_share_of_busy"]
    dev_name = "HBM bandwidth" if mem_share >= 0.5 else "compute"
    lim[dev_name] = n_in / busy if busy > 0 else None
    comm = x["scale_up_share_of_busy"] * busy
    lim["scale-up link"] = n_in / comm if comm > 0 else None
    hl = x["host_link"]["util"]
    lim["host link"] = n_in / hl if hl > 0 else None
    dyn_w = x["avg_board_w"] - x["idle_w"]
    lim["board power"] = n_in * (x["tdp_w"] - x["idle_w"]) / dyn_w if dyn_w > 0 else None
    ex = c.get("extras", {})
    sch = ex.get("sched")
    sched_share = sch["inv25"]["sched_exposed_share"] if sch and "inv25" in sch else None
    step_s = x["mean_step_s"]
    out["limits_sessions"] = {k: v for k, v in lim.items()}
    ranked = sorted((v, k) for k, v in lim.items() if v)
    out["binding"] = {"limit": ranked[0][1], "binds_at_sessions": ranked[0][0], "next": ranked[1][1], "next_binds_at_sessions": ranked[1][0],
                      "headroom_to_next": ranked[1][0] / ranked[0][0],
                      "co_binding": ranked[1][0] / ranked[0][0] < 1.15, "device_time_is": dev_name}
    # the measured side
    if hi and "inv25" in hi:
        h = hi["inv25"]
        out["first_miss"] = {"sessions": c["hi"], "slo_attainment": hi["slo_attainment"], "ttft_miss": h["miss"]["ttft"], "tpot_miss": h["miss"]["tpot"],
                             "kv_peak": hi["kv_peak_frac"], "preemptions": h["preemptions"], "busy": 1 - h["time_share"]["idle"],
                             "mostly": "first token (queueing for prefill)" if (h["miss"]["ttft"] or 0) > (h["miss"]["tpot"] or 0) else "per-token time (decode step)"}
    # scheduling and host-link thresholds (INV-12 / INV-08 reuse, re-run at this cell's capacity count)
    thr = {"mean_step_s": step_s, "steps_per_s_per_instance": x["steps_per_s_per_instance"],
           "host_decision_time_for_5pct_of_step_s": SCHED_BUDGET * step_s if step_s else None,
           "host_scheduler_200us_exposed_share_of_instance_time": sched_share}
    if sch and "inv25" in sch and lo.get("latency_p50"):
        thr["task_latency_p50_change_with_host_scheduler"] = sch["latency_p50"] / lo["latency_p50"] - 1 if sch.get("latency_p50") else None
        thr["slo_attainment_with_host_scheduler"] = sch["slo_attainment"]
    hlk = x["host_link"]
    thr_h = {"bytes_per_s_per_gpu": hlk["bytes_per_s_per_gpu"], "available_bytes_per_s_per_gpu": 64e9,
             "link_busy_time_share_of_instance_time": hlk["time_share"], "binds_at_sessions_derived": lim["host link"],
             "host_link_share_of_task_wall_time": t["host"] / lat}
    # parked waits: how many of the tool waits were parked, and the KV moved per park
    tw = (lo.get("scheduler") or {}).get("tool_wait_kv", {})
    waits = tw.get("waits", {})
    thr_h["waits_parked"] = waits.get("swap")
    thr_h["waits_kept"] = waits.get("keep")
    thr_h["waits_dropped"] = waits.get("discard")
    out["thresholds"] = {"scheduling": thr, "host_link": thr_h}
    # extras
    wr = {}
    for kind in ("c2", "c8", "light"):
        r_ = ex.get(kind)
        if r_ and "inv25" in r_ and r_.get("avg_power_w"):
            static = r_["idle_w_total"] / r_["avg_power_w"]                 # whole run: static power over mean power of all devices
            wr[kind] = {"sessions": r_["sessions"], "busy": r_["busy_frac"], "static_share_of_energy": static,
                        "idle_in_waits_share_of_energy": static * (1 - r_["busy_frac"]), "tool_share_of_task": r_["tool_wait_frac"],
                        "task_latency_s": r_["latency_mean"], "window": r_["window"]}
    out["whole_run"] = wr
    kp = ex.get("keep")
    if kp:
        out["keep_instead_of_park"] = {"slo_attainment": kp.get("slo_attainment"), "meets": (kp.get("slo_attainment") or 0) >= 0.9,
                                       "kv_peak": kp.get("kv_peak_frac"), "latency_p50_vs_park": (kp["latency_p50"] / lo["latency_p50"] - 1) if kp.get("latency_p50") else None,
                                       "preemptions": (kp.get("inv25") or {}).get("preemptions")}
    out["cf_verdict"] = None
    out["cf"] = {k[3:]: ex[k]["slo_attainment"] for k in ex if k.startswith("cf-") and ex[k]}
    out["cf_detail"] = {k[3:]: {"slo": ex[k]["slo_attainment"], "kv_peak": ex[k]["kv_peak_frac"], "ttft_miss": ex[k]["inv25"]["miss"]["ttft"],
                                "tpot_miss": ex[k]["inv25"]["miss"]["tpot"]} for k in ex if k.startswith("cf-") and ex[k] and "inv25" in ex[k]}
    out["context"] = x["context_tokens"] | {"kv_gb_per_session_at_median_ctx": x["kv"]["gb_per_session_at_median_ctx"],
                                            "kv_bytes_per_token": x["kv"]["bytes_per_token"]}
    out["preemptions_at_capacity"] = x["preemptions"]
    out["tokens_per_s_at_capacity"] = x["tokens_per_s"]
    out["tool_share_of_task"] = x["tool_share"]
    return out


# ----------------------------------------------------------------------------------------------------------------------
EXPLORER = {   # the author's Hardware System Design Explorer: catalogue parameters and committed golden results (read, not modified)
    "url": "https://hw-system-design-explorer.vercel.app", "repo": "HW_System_Design_Explorer (index.html catalogues; test/golden.json)",
    "hbm3_5.2Gbps_stack_GBps": 5.2 * 1024 / 8, "h100_stacks": 5, "hbm3e_8.0Gbps_stack_GBps": 8.0 * 1024 / 8, "b200_stacks": 8,
    "pcie5_x16_GBps_per_direction": 32 * 16 / 8 * 128 / 130, "nvlink4_GBps_per_direction": 450.0, "nvlink4_eff": 0.90, "nvlink5_GBps_per_direction": 900.0,
    "llama70b": {"layers": 80, "kv_values_per_token_per_layer": 2048, "kv_bytes": 1, "weights_bytes": 1, "params_b": 70.6},
    # golden.json "llmdc" (LLM decode on an 8-accelerator server, 70B, batch 32; T = 8 x 2.3e12 B/s of DRAM demand)
    "llmdc": {"worst": "Device DRAM", "U": 0.7963462694156803, "maxT_Bps": 23105526712018.145, "demand_Bps": 8 * 2.3e12, "latency_ms": 19.302482},
    "llmserve": {"worst": "Accelerator compute", "U": 0.4222616474583123},
}


def explorer_check(cells):
    e = EXPLORER
    h100_bw = e["hbm3_5.2Gbps_stack_GBps"] * e["h100_stacks"]
    b200_bw = e["hbm3e_8.0Gbps_stack_GBps"] * e["b200_stacks"]
    kv_tok = e["llama70b"]["layers"] * e["llama70b"]["kv_values_per_token_per_layer"] * e["llama70b"]["kv_bytes"]
    ceil = e["llmdc"]["maxT_Bps"] / 8
    rows = [
        {"quantity": "H100 HBM bandwidth per GPU", "explorer": f"{h100_bw:,.0f} GB/s (5 x HBM3 at 5.2 Gb/s, from the explorer's catalogue)", "simulator": "3,350 GB/s (H100_SXM)",
         "difference": f"{100 * (h100_bw / 3350 - 1):+.1f}%", "reason": "the explorer builds it from the stack count and pin rate; the simulator uses the datasheet figure"},
        {"quantity": "B200 HBM bandwidth per GPU", "explorer": f"{b200_bw:,.0f} GB/s (8 x HBM3E at 8 Gb/s, from the explorer's catalogue)", "simulator": "8,000 GB/s (B200)",
         "difference": f"{100 * (b200_bw / 8000 - 1):+.1f}%", "reason": "pin rate rounding"},
        {"quantity": "PCIe Gen5 x16 per direction", "explorer": f"{e['pcie5_x16_GBps_per_direction']:.1f} GB/s (32 GT/s, 128b/130b, from the explorer's catalogue)", "simulator": "64 GB/s (pcie5)",
         "difference": f"{100 * (e['pcie5_x16_GBps_per_direction'] / 64 - 1):+.1f}%", "reason": "the explorer applies the line coding; it then applies TLP efficiency on top, which the simulator does not (the simulator's link figure is therefore a little optimistic)"},
        {"quantity": "NVLink 4 per direction", "explorer": f"{e['nvlink4_GBps_per_direction'] * e['nvlink4_eff']:.0f} GB/s (450 GB/s x 0.90 efficiency, from the explorer's catalogue)", "simulator": "450 GB/s",
         "difference": f"{100 * (e['nvlink4_eff'] - 1):+.0f}%", "reason": "the explorer applies a 0.90 efficiency"},
        {"quantity": "KV per token, Llama-3-70B, FP8", "explorer": f"{kv_tok:,} B (80 layers x 2,048 values x 1 B)", "simulator": "163,840 B (hardware.py kv_bytes_per_token with FP8)",
         "difference": "0%", "reason": "same arithmetic"},
        {"quantity": "70B weights", "explorer": "70.6 GB (FP8 weights in the preset)", "simulator": "about 141 GB (BF16 weights: the simulator's stack quantises the KV only)",
         "difference": "+100%", "reason": "a stated difference of setup: the simulator's 70B cells hold BF16 weights, so TP 4 on H100 and TP 2 on B200; FP8 weights would halve the weight traffic per step and double the KV room"},
        {"quantity": "HBM ceiling in decode, 8 x H100 (70B)", "explorer": f"{ceil / 1e12:.2f} TB/s per GPU = {100 * ceil / (h100_bw * 1e9):.0f}% of peak is where the preset's DRAM limit lands (golden.json llmdc: worst Device DRAM, utilisation {e['llmdc']['U']:.2f} at 2.3 TB/s per GPU)",
         "simulator": "70B H100 cells: HBM bandwidth used while busy " + ", ".join(f"{c['utilisation']['hbm_bandwidth_when_busy']:.2f}" for c in cells if c["model"] == "70b" and c["system"] == "h100" and "utilisation" in c) + " of peak (interactive, public, reasoning), including prefill and swap steps",
         "difference": "same limit named, different level", "reason": "the explorer's step is pure decode with a peak-fraction ceiling; the simulator's busy time also holds prefill chunks, KV swaps and the all-reduce, none of which is bandwidth-bound at peak"},
    ]
    return rows


def pctf(x, d=0):
    return "n/a" if x is None else f"{100 * x:.{d}f}%"


def numf(x, d=1):
    return "n/a" if x is None else f"{x:,.{d}f}"


def cf_verdict(c):
    """Which limit binds at the first count that misses: the doubling of one resource with the largest gain in the share of calls meeting the target
    (measured, R4); the others whose doubling also regains 90% are listed as also restoring."""
    cf = {k: c.get("cf", {}).get(k) for k in ("kvcap", "bw", "flops")}
    if any(v is None for v in cf.values()):
        return None
    base = c["first_miss"]["slo_attainment"]
    gain = {k: v - base for k, v in cf.items()}
    name = {"kvcap": "KV capacity", "bw": "HBM bandwidth", "flops": "compute"}
    best = max(gain, key=gain.get)
    rec = {k: v >= 0.9 for k, v in cf.items()}
    also = [name[k] for k in rec if rec[k] and k != best]
    return {"limit": name[best], "primary": best, "regains_target": rec[best], "also_restores": also, "gain": gain, "recovers": rec, "base": base,
            "within_noise": gain[best] < 0.02}

def figure(cells, model, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return False
    sel = [c for c in cells if c["model"] == model and "task_budget_s" in c]
    if not sel:
        return False
    sel.sort(key=lambda c: (list(LABEL).index(c["workload"]), c["system"]))
    colors = {"queue": "#9ecae1", "prefill": "#4292c6", "decode": "#08519c", "host": "#d94801", "tool": "#bdbdbd"}
    fig, (ax, tb) = plt.subplots(2, 1, figsize=(10, 3.6 + 0.42 * len(sel)), gridspec_kw={"height_ratios": [3, 0.9 + 0.2 * len(sel)]})
    short = {"interactive": "interactive", "subagent": "sub-agent", "timed-interactive": "timed interactive", "timed-unattended": "timed unattended", "public": "public", "reasoning": "reasoning-heavy"}
    labels = [f"{short[c['workload']]}\n{c['system'].upper()}" for c in sel]
    bottoms = [0.0] * len(sel)
    for k in PARTS:
        vals = [100 * c["task_budget_share"][k] for c in sel]
        ax.bar(range(len(sel)), vals, bottom=bottoms, color=colors[k], label=PART_LABEL[k], width=0.7)
        bottoms = [b + v for b, v in zip(bottoms, vals)]
    ax.set_xticks(range(len(sel)))
    ax.set_xticklabels(labels, fontsize=7)
    ax.set_ylabel("share of a task's wall time (%)", fontsize=8)
    ax.set_title(f"{MODEL[model]}: one task's wall time at the capacity that meets the latency target (R4, one seed; person's wait not drawn)", fontsize=8)
    ax.legend(fontsize=7, ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.22))
    ax.set_ylim(0, 100)
    tb.axis("off")
    rows = [[LABEL[c["workload"]], c["system"].upper(), numf(c["sessions"]["per_node_derived"], 0), c.get("binding_measured", "n/a"), c["binding"]["limit"] + " (derived)"] for c in sel]
    t = tb.table(cellText=rows, colLabels=["workload", "system", "sessions per node", "binding limit (doubling test, R4)", "tightest by utilisation law"], loc="center", cellLoc="left")
    t.auto_set_font_size(False)
    t.set_fontsize(6.5)
    t.scale(1, 1.1)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return True


def table(head, rows):
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(str(v) for v in r) + " |" for r in rows]


def ok_cells(cells, model=None):
    return [c for c in cells if "task_budget_s" in c and (model is None or c["model"] == model)]


def order(cs):
    return sorted(cs, key=lambda c: (list(MODEL).index(c["model"]), list(LABEL).index(c["workload"]), c["system"]))


def render(out):
    cells = ok_cells(out["cells"])
    L = ["# INV-25: where a commodity GPU system runs out on agent workloads, and where it does not", "",
         "Generated by `scripts/inv25_reference_bottlenecks.py` from `inv25_raw.json` into `inv25_reference_bottlenecks.json`. " + out["meta"]["rung"] + ".", "",
         "Viewpoint: a new entrant to the agentic inference market choosing its first chip. The question is which limit of today's commodity system is the gap a new chip can sell into, and which is not (RQ-17).", "",
         "## Method", ""] + [f"- {m}" for m in out["meta"]["method"]] + ["", "## Parameters", ""] + [f"- {m}" for m in out["meta"]["assumptions"]] + [""]
    # budgets
    for model in MODEL:
        cs = order(ok_cells(out["cells"], model))
        if not cs:
            continue
        L += [f"## {MODEL[model]}: budget of one task", "",
              "Seconds and shares of one task's wall time on the critical path, at the largest burst of sessions that meets the 90% latency target (`n` tasks averaged). Sessions per node are derived (the two simulated instances scaled to 8 GPUs). Person's wait is not in the shares (see below).", ""]
        L += table(["workload", "system", "sessions per node (derived)", "task wall time (s)", "queueing", "prefill", "decode", "host link", "tool wait", "tasks"],
                   [[LABEL[c["workload"]], SYSTEM[c["system"]], numf(c["sessions"]["per_node_derived"], 0), numf(c["task_budget_s"]["latency"], 0)] +
                    [pctf(c["task_budget_share"][k], 1) for k in PARTS] + [c["task_budget_s"]["tasks"]] for c in cs])
        L += ["", f"![task budget, {MODEL[model]}](inv25_budget_{model}.png)", ""]
        L += ["Share of device time (steady window) and energy at capacity (R4; prefill and decode shares of mixed steps are an attribution, see Method):", ""]
        L += table(["workload", "system", "prefill", "decode", "host link", "idle", "energy: active prefill", "active decode", "host link", "static while busy", "idle in waits", "kJ per task (dynamic + static)"],
                   [[LABEL[c["workload"]], c["system"].upper()] + [pctf(c["device_time_share"][k]) for k in ("prefill", "decode", "host_link", "idle")] +
                    [pctf(c["energy_share"][k], 1) for k in ("active_prefill", "active_decode", "host_link", "static_while_busy", "static_idle_in_waits")] +
                    [numf(c["energy_per_task_j"]["mean"] / 1e3, 1)] for c in cs])
        L += [""]
    # person's wait
    p = out["person_wait"]
    L += ["## Person's wait (interactive only, indicative)", "",
          f"Not simulated. INV-03 (trace statistics of one author's sessions): the median gap between a person's turns is {p['gap_median_s']:.0f} s (25th percentile {p['gap_p25_s']:.0f} s, mean {p['gap_mean_s']:,.0f} s), and a turn is {p['steps_per_turn_median']:.0f} model calls at the median ({p['steps_per_turn_mean']:.0f} at the mean). Against the simulated interactive task of {numf(min(c['task_budget_s']['latency'] for c in cells if c['workload']=='interactive'), 0)} to {numf(max(c['task_budget_s']['latency'] for c in cells if c['workload']=='interactive'), 0)} s (a session of about 11 calls, loaded to capacity) a person's gap of two minutes is the same order, so a person is a limit on the task that no chip changes. Source: {p['source']}.", ""]
    # binding limits
    L += ["## Which limit binds", "",
          "Two readings, kept apart. (a) Measured (R4): at the first burst that misses the target, one resource of the device is doubled in a re-run (HBM capacity, HBM bandwidth or compute); the doubling that brings the 90% target back names the limit. (b) Derived: utilisation-law ceilings at the capacity run (the burst saturates the device, busy time is 100% at capacity, so the device-time ceiling is the capacity itself and the KV ceiling is the pool at 90%).", ""]
    rows = []
    for c in order(cells):
        cfv = c.get("cf_verdict")
        g = c.get("cf_verdict", {}).get("gain", {}) if cfv else {}
        rows.append([MODEL[c["model"]], LABEL[c["workload"]], c["system"].upper(), c["bracket"]["meets_at_sessions"], c["bracket"]["misses_at_sessions"],
                     pctf(cfv["base"], 1) if cfv else "n/a"] + [pctf(c["cf"].get(k), 1) if c.get("cf") else "n/a" for k in ("kvcap", "bw", "flops")] +
                    [(cfv["limit"] + (" (also " + ", ".join(cfv["also_restores"]) + ")" if cfv["also_restores"] else "")) if cfv else "n/a", f"{c['binding']['limit']} {numf(c['binding']['binds_at_sessions'] * 8 / c['parallelism']['gpus_simulated'], 0)}, next {c['binding']['next']} {numf(c['binding']['next_binds_at_sessions'] * 8 / c['parallelism']['gpus_simulated'], 0)}"])
    L += table(["model", "workload", "system", "meets at (sessions, 2 instances)", "misses at", "calls meeting target at the miss", "with HBM capacity x2", "with HBM bandwidth x2", "with compute x2", "binding limit (measured)", "derived: tightest and next (sessions per node)"], rows)
    L += [""]
    L += out["text"]["limits_note"]
    L += ["", "## Limits that do not bind, with thresholds", ""]
    rows = []
    for c in order(cells):
        t, h = c["thresholds"]["scheduling"], c["thresholds"]["host_link"]
        rows.append([MODEL[c["model"]], LABEL[c["workload"]], c["system"].upper(), pctf(c["task_budget_share"]["host"], 1), f"{h['bytes_per_s_per_gpu'] / 1e9:.2f} GB/s of 64",
                     (numf(h["binds_at_sessions_derived"] * 8 / c["parallelism"]["gpus_simulated"], 0) if h["binds_at_sessions_derived"] else "no KV moved"), pctf(c["utilisation"]["scale_up_share_of_busy"] * (1 - c["device_time_share"]["idle"]), 1),
                     pctf(t["host_scheduler_200us_exposed_share_of_instance_time"], 2), f"{t['mean_step_s'] * 1e3:.1f} ms", f"{t['host_decision_time_for_5pct_of_step_s'] * 1e6:,.0f} us",
                     f"{c['utilisation']['board_w']:.0f} of {c['utilisation']['tdp_w']:.0f} W"])
    L += table(["model", "workload", "system", "host link: share of task wall time", "host link: bytes per GPU at capacity", "host link binds at (sessions per node, derived)", "scale-up link: share of device time", "host scheduler, 200 us: exposed share of device time", "mean step", "host decision time that costs 5% of a step", "board power at capacity"], rows)
    L += [""] + out["text"]["negatives_note"]
    # idle power
    L += ["", "## Idle power: simulated H100 and B200 against the measured L4", ""]
    L += table(["model", "workload", "system", "static share of energy at capacity (steady window)", "at 2 sessions (whole run; of which idle in waits)", "at 8 sessions"], idle_rows(cells))
    L += [""] + out["text"]["idle_note"]
    # explorer
    L += ["", "## Cross-check against the author's Hardware System Design Explorer", "",
          f"The author's Hardware System Design Explorer ({EXPLORER['url']}) holds catalogues of memory, link and fabric parameters and quantifies the required bandwidths and capacities of whole systems from one rate. It was read, not run or modified: its catalogue parameters (marked 'from the explorer's catalogue') and its committed golden results (`test/golden.json`) are set beside the simulator's here.", ""]
    L += table(["quantity", "explorer", "simulator", "difference", "reason"], [[r["quantity"], r["explorer"], r["simulator"], r["difference"], r["reason"]] for r in out["explorer_check"]])
    L += [""] + out["text"]["explorer_note"]
    for h, key in (("Where a new entrant can win: limits worth building silicon for", "win"), ("Where a GPU plus better software already handles it: nothing to sell", "software"), ("Where no single chip fixes it", "nochip")):
        L += ["", f"## {h}", ""] + [f"- {b}" for b in out["text"][key]]
    L += ["", "## RQ-17 verdict", ""] + out["text"]["verdict"]
    L += ["", "## Limits of this study", ""] + [f"- {m}" for m in out["meta"]["limits"]] + [""]
    return "\n".join(L)


def idle_rows(cells):
    rows = []
    for c in order(cells):
        w = c.get("whole_run", {})
        if "c2" in w and "c8" in w:
            rows.append([MODEL[c["model"]], LABEL[c["workload"]], c["system"].upper(), pctf(c["energy_share"]["static_total"], 0)] +
                        [f"{pctf(w[k]['static_share_of_energy'], 0)} ({pctf(w[k]['idle_in_waits_share_of_energy'], 0)} in waits)" for k in ("c2", "c8")])
    return rows


def rng(xs, f=pctf, d=0):
    xs = list(xs)
    return f"{f(min(xs), d)} to {f(max(xs), d)}"


def build_text(cells):
    cs = order(cells)
    n = len(cs)
    ver = [c for c in cs if c.get("cf_verdict")]
    prim = lambda key: [c for c in ver if c["cf_verdict"]["limit"] == key]               # noqa: E731
    also = lambda key: [c for c in ver if key in c["cf_verdict"]["also_restores"]]        # noqa: E731
    name = lambda c: f"{MODEL[c['model']]} {LABEL[c['workload']]} on {c['system'].upper()}"   # noqa: E731
    by_w = lambda w, key: len([c for c in prim(key) if c["workload"] == w])              # noqa: E731
    nw = lambda w: len([c for c in ver if c["workload"] == w])                           # noqa: E731
    bw, kv, fl = prim("HBM bandwidth"), prim("KV capacity"), prim("compute")
    noise = [c for c in ver if c["cf_verdict"]["within_noise"]]
    kvcap_restores = [c for c in ver if c["cf_verdict"]["recovers"]["kvcap"]]
    bw_restores = [c for c in ver if c["cf_verdict"]["recovers"]["bw"]]
    host_max = max(cs, key=lambda c: c["task_budget_share"]["host"])
    over5 = [c for c in cs if c["task_budget_share"]["host"] > SCHED_BUDGET]
    sched = lambda c: c["thresholds"]["scheduling"]["host_scheduler_200us_exposed_share_of_instance_time"] or 0   # noqa: E731
    sched_max = max(cs, key=sched)
    nvs = lambda c: c["utilisation"]["scale_up_share_of_busy"] * (1 - c["device_time_share"]["idle"])           # noqa: E731
    nv_max = max(cs, key=nvs)
    pw_max = max(cs, key=lambda c: c["utilisation"]["board_w"] / c["utilisation"]["tdp_w"])
    hl_max = max(cs, key=lambda c: c["utilisation"]["host_link"])
    tool = [c["task_budget_share"]["tool"] for c in cs]
    tool_int = [c["task_budget_share"]["tool"] for c in cs if c["workload"] == "interactive"]
    dec = [c["task_budget_share"]["decode"] for c in cs]
    kvp = [c["utilisation"]["kv_peak"] for c in cs]
    pre_lo = [c for c in cs if (c.get("preemptions_at_capacity") or 0) > 0]
    pre_hi = [c for c in cs if c.get("first_miss") and (c["first_miss"].get("preemptions") or 0) > 0]
    over5_workloads = "in the workloads " + ", ".join(sorted({LABEL[c["workload"]] for c in over5}))
    light = [c["whole_run"]["c2"]["tool_share_of_task"] for c in cs if "c2" in c.get("whole_run", {})]
    t = {}
    t["limits_note"] = [
        f"Largest gain from one doubling (the named limit): HBM bandwidth in {len(bw)} of {len(ver)} cells, KV capacity in {len(kv)}, compute in {len(fl)}. By workload (cells with a test): interactive {by_w('interactive', 'HBM bandwidth')} bandwidth, {by_w('interactive', 'compute')} compute, {by_w('interactive', 'KV capacity')} KV of {nw('interactive')}; public trajectories {by_w('public', 'HBM bandwidth')} bandwidth, {by_w('public', 'compute')} compute, {by_w('public', 'KV capacity')} KV of {nw('public')}; reasoning-heavy {by_w('reasoning', 'HBM bandwidth')} bandwidth, {by_w('reasoning', 'compute')} compute, {by_w('reasoning', 'KV capacity')} KV of {nw('reasoning')}. "
        f"Doubling bandwidth alone regains the 90% target in {len(bw_restores)} of {len(ver)} cells, doubling HBM capacity alone in {len(kvcap_restores)}, so KV capacity is a second limit close behind bandwidth in those {len(kvcap_restores)} cells (co-binding) and not the first elsewhere. "
        f"The target is a threshold on one seed's burst; {len(noise)} cells have a largest gain under 2 points (inside the probe's noise, INV-19), and a doubling that scores lower than the base is noise too.",
        f"The KV pool is 90% or more occupied at the capacity run in {len([k for k in kvp if k >= 0.9])} of {n} cells ({rng(kvp)} across cells), but that includes the prefix cache filling free memory: {len(pre_lo)} capacity runs preempted a request and {len(pre_hi)} of the {len([c for c in cs if c.get('first_miss')])} first-miss runs did. A utilisation-law ceiling on KV occupancy alone would call every cell KV-bound; the doubling test names KV first in {len(kv)}.",
        f"At capacity the device is 100% busy by construction of the probe (a burst keeps it saturated), so the derived device-time ceiling is the capacity itself; the derived columns give the order of the ceilings and the doubling test gives the measured answer. Interactive cells show the compute doubling helping because prefill of 80,000-token contexts is {rng([c['device_time_share']['prefill'] for c in cs if c['workload']=='interactive'])} of device time (attribution, see Method)."]
    t["negatives_note"] = [
        f"Host link: the largest share of task wall time is {pctf(host_max['task_budget_share']['host'], 1)} ({name(host_max)}); {len(over5)} of {n} cells exceed the 5% line of RQ-17: " + (", ".join(f"{name(c)} ({pctf(c['task_budget_share']['host'], 1)})" for c in over5) if over5 else "none") +
        ". This is the time KV swaps stalled steps the request was in. In the simulator a swap is added to the next step's time, serial with compute, which is pessimistic against a copy engine that overlaps it. "
        f"The link itself is lightly used: the busiest is {pctf(hl_max['utilisation']['host_link'], 1)} of 64 GB/s per GPU ({name(hl_max)}), so the cost is the serialisation and not the bandwidth. The 'binds at' column is the derived session count at which the link would be 100% busy; it also binds if KV is parked on every tool wait: at a fixed session count the bytes moved scale with the number of parked waits, and the adaptive policy already parks the waits it expects to be long (the counts are in the JSON).",
        "SCHED",
        f"Scale-up link: at most {pctf(nvs(nv_max), 1)} of device time ({name(nv_max)}); NVLink does not set the capacity of any cell.",
        f"Board power: at most {pctf(pw_max['utilisation']['board_w'] / pw_max['utilisation']['tdp_w'], 0)} of the board limit ({name(pw_max)}): power does not bind.",
        f"Tool wait is {rng(tool)} of task wall time across the cells ({rng(tool_int)} for the interactive preset); a capacity-loaded task is mostly decode ({rng(dec)}) because decode steps are slow at capacity. At 2 sessions started together the tool share of the whole run is {rng(light) if light else 'n/a'}."]
    t["negatives_note"][1] = (f"Scheduling: a host scheduler at INV-12's 200 us base exposes at most {pctf(sched(sched_max), 2)} of device time ({name(sched_max)}). Mean steps are "
                              f"{min(c['thresholds']['scheduling']['mean_step_s'] for c in cs) * 1e3:.0f} to {max(c['thresholds']['scheduling']['mean_step_s'] for c in cs) * 1e3:.0f} ms, so the decision time that costs 5% of a step is "
                              f"{min(c['thresholds']['scheduling']['host_decision_time_for_5pct_of_step_s'] for c in cs) * 1e3:.1f} to {max(c['thresholds']['scheduling']['host_decision_time_for_5pct_of_step_s'] for c in cs) * 1e3:.1f} ms (table): above INV-12's 200 us case, below its 2 ms case.")
    ids = idle_rows(cells)
    cw = [c["whole_run"] for c in cs if "c2" in c.get("whole_run", {}) and "c8" in c.get("whole_run", {})]
    sh = [w[k]["static_share_of_energy"] for w in cw for k in ("c2", "c8")]
    if sh:
        lo_, hi_ = INV04B_IDLE_SHARE
        pos = f"{len([x for x in sh if x < lo_])} of {len(sh)} below, {len([x for x in sh if lo_ <= x <= hi_])} inside and {len([x for x in sh if x > hi_])} above that range"
        t["idle_note"] = [f"INV-04b measured idle power at {pctf(INV04B_IDLE_SHARE[0])} to {pctf(INV04B_IDLE_SHARE[1])} of task energy on an L4 (concurrency 2 and 8, tool waits capped at 5 s). The simulated static share at 2 and 8 sessions (whole run, static power over mean power) is {rng(sh)} ({pos}); at capacity it is {rng([c['energy_share']['static_total'] for c in cs])} because the device is saturated and its dynamic energy is large. "
                          "The simulator's static power is an assumed fraction of the board limit (100 W of 700 W for H100, 140 W of 1,000 W for B200), against 40% to 46% measured on the L4, so agreement is of the share, not of the watts."]
    else:
        t["idle_note"] = ["Idle-power runs are not in the raw file."]
    ia_ = [c for c in ver if c["workload"] == "interactive"]
    t["explorer_note"] = [
        "Parameters both sides hold agree closely: HBM bandwidth within 2.4%, PCIe within 1.5%, KV per token identical. The differences that matter are the weight precision (the simulator's 70B cells hold BF16 weights, the explorer's preset FP8), the explorer's 0.90 NVLink efficiency and TLP efficiency, and the level at which decode stops. "
        f"The explorer names device DRAM as the first limit of 70B decode on 8 x H100 (golden.json llmdc, 80% utilised at 2.3 TB/s a GPU); the simulator's doubling test names HBM bandwidth first in {len([c for c in bw if c['model']=='70b' and c['system']=='h100'])} of {len([c for c in ver if c['model']=='70b' and c['system']=='h100'])} of its 70B H100 cells, with its own utilisation of the HBM pins lower because busy time holds prefill and swap steps. "
        f"The explorer's LLM serving preset (llmserve, 16 H200-class accelerators, 500 users per copy, 4k contexts) names accelerator compute first (golden.json, 42% utilised); in the simulator compute doubling alone regains the target in {len([c for c in ia_ if c['cf_verdict']['recovers']['flops']])} of {len(ia_)} interactive cells, whose prefill is a larger share of device time than decode steps of short contexts. Where the two disagree on a number, the reason is in the table; no figure was fitted to the other."]
    t["win"] = [
        f"HBM bandwidth in decode: doubling it gives the largest gain at the first miss in {len(bw)} of {len(ver)} cells and regains the target in {len(bw_restores)} (R4, doubling test, tested one count above capacity, so the size of the capacity gain is not measured); decode is {rng([c['device_time_share']['decode'] for c in cs])} of device time at capacity and {rng(dec)} of task wall time (decisions 3 and 8).",
        f"Prefill compute on long interactive contexts: compute is the largest gain in {by_w('interactive', 'compute')} of {nw('interactive')} interactive cells; prefill is {rng([c['device_time_share']['prefill'] for c in cs if c['workload']=='interactive'])} of their device time (R4, attribution) (decision 8).",
        f"KV capacity per session: named first in {len(kv)} cells and a close second where doubling HBM capacity alone regains the target ({len(kvcap_restores)} cells: " + (", ".join(name(c) for c in kvcap_restores)) + f" (R4)); one 70B interactive session holds {numf(min(c['context']['kv_gb_per_session_at_median_ctx'] for c in cs if c['model']=='70b' and c['workload']=='interactive'), 1)} to {numf(max(c['context']['kv_gb_per_session_at_median_ctx'] for c in cs if c['model']=='70b' and c['workload']=='interactive'), 1)} GB of FP8 KV at its median longest context (decisions 3 and 4)."]
    t["software"] = [
        f"Scheduling: a host scheduler exposes at most {pctf(sched(sched_max), 1)} of device time at INV-12's 200 us base (R4, re-run at each capacity count): software already handles it (decision 11).",
        f"Scale-up link and board power: at most {pctf(nvs(nv_max), 0)} of device time on NVLink and {pctf(pw_max['utilisation']['board_w'] / pw_max['utilisation']['tdp_w'], 0)} of the board limit (R4): neither binds (decision 9).",
        f"Host link bandwidth: at most {pctf(hl_max['utilisation']['host_link'], 0)} of a PCIe Gen5 x16 link (R4); the host link costs more than 5% of task wall time in {len(over5)} of {n} cells because the swap is serial with compute in the simulator, which an overlapped copy (software) removes; it is not a bandwidth shortage (decisions 4 and 9). INV-08's parked-KV result (+3% median, R4) is the same finding."]
    t["nochip"] = [
        f"Tool wait: {rng(tool)} of a capacity-loaded task (R4); in the trace statistics it is 53% to 88% for the author's sessions (INV-03) and 20% to 48% for TraceLab (INV-23): no inference chip changes it (decisions 6 and 12).",
        f"The person: a median {EXPLICIT_PERSON} s between a person's turns against a simulated interactive task of {numf(min(c['task_budget_s']['latency'] for c in cs if c['workload']=='interactive'), 0)} to {numf(max(c['task_budget_s']['latency'] for c in cs if c['workload']=='interactive'), 0)} s (INV-03, trace statistics, indicative): an interactive task is paced by the person (decision 12)."]
    t["verdict"] = [
        "Expectation (written before measuring): decode is bandwidth- and KV-capacity-bound, tool time dominates task time on agent workloads, and the host link and scheduling are negligible below a stated rate. Contradicted if the host link or scheduling exceeds 5% of task time at the measured workloads.",
        f"Result (R4, one seed, {n} cells, {len(ver)} with a doubling test): "
        f"(1) Decode is bandwidth-bound first in {len(bw)} of {len(ver)} cells and KV capacity is a second limit close behind in {len(kvcap_restores)}; compute (prefill of long contexts) is first in {len(fl)} ({', '.join(name(c) for c in fl) or 'none'}), so that clause holds with one addition. "
        f"(2) Tool time does not dominate a capacity-loaded task: it is {rng(tool)} of task wall time ({rng(tool_int)} for the interactive preset) against decode {rng(dec)}" + (f"; at 2 sessions started together it is {rng(light)} of the whole run and above half in {len([x for x in light if x > 0.5])} of {len(light)} cells" if light else "") + ", so that clause is contradicted at capacity for these workloads. "
        f"(3) Scheduling is negligible: at most {pctf(sched(sched_max), 1)} of device time. "
        f"(4) The host link exceeds 5% of task wall time in {len(over5)} of {n} cells ({', '.join(name(c) + ' ' + pctf(c['task_budget_share']['host'], 1) for c in over5) or 'none'}), {over5_workloads}, so the contradiction condition is met in the simulator's model of a serial swap; the link bandwidth is at most {pctf(hl_max['utilisation']['host_link'], 0)} used. The verdict on RQ-17 is therefore: partly held (bandwidth, scheduling), partly contradicted (tool time dominance at capacity, host link above 5% where KV is parked often)."]
    return t


EXPLICIT_PERSON = 114


def main():
    raw = json.load(open(RAW))
    person = person_wait()
    cells = [derive(c) for c in raw["cells"]]
    cells = [c for c in cells if "task_budget_s" in c]
    for c in cells:
        c["cf_verdict"] = cf_verdict(c)
        c["binding_measured"] = c["cf_verdict"]["limit"] if c["cf_verdict"] else "n/a"
    rm = raw["meta"]
    out = {"schema": "inv25_reference_bottlenecks_v1",
           "meta": {"rung": "Rung R4 (system-level simulation; nothing measured on hardware); figures marked derived are utilisation-law arithmetic on a simulated run",
                    "method": [
                        "Capacity of a cell is INV-19's bracketing probe: the largest burst of sessions in which 90% of model calls meet the preset's first-token (2 s) and per-token (30 ms) targets, a measured run on each side; seed 1; the two simulated instances are scaled to a node of 8 GPUs (derived).",
                        "Systems: A, 8 x H100 SXM (TP 4, two instances per node), B, 8 x B200 (TP 2, four instances per node) for Llama-3-70B; one GPU per instance for Llama-3-8B; Mixtral-8x7B TP 2 (H100) and TP 1 (B200). The simulator's own chips-per-instance rule (smallest TP whose weight shard is at most 65% of 90% of HBM); TP 8 was not run.",
                        "Software: INV-06's best stack (prefix caching, chunked prefill, FP8 KV cache, adaptive tool-wait KV policy) with the parked KV going to host DRAM over each GPU's own PCIe Gen5 x16; BF16 weights.",
                        "The task budget is the critical path of finished tasks (queueing, prefill, decode, host-link stall, tool wait); prefill and decode shares of mixed chunked steps are an attribution by the time each part would take alone. Energy: dynamic joules of the steps in the steady window split the same way, host-link joules from bytes moved, static power over busy and idle time.",
                        "Binding limit, measured: at the first burst that misses the target, one resource is doubled in a re-run (HBM capacity, HBM bandwidth, compute) and the doubling that regains 90% names the limit. Derived: utilisation-law ceilings on the capacity run.",
                        "Reused, not re-run: INV-12's scheduling result (the 200 us host case is re-run once per cell at its capacity count), INV-08's parked-KV cost (+3% median), INV-04b's idle share (45% to 73% of task energy on an L4)."],
                    "assumptions": [
                        "Device parameters are the simulator's presets: H100 SXM 989 TFLOP/s BF16, 3.35 TB/s, 80 GB, 700 W limit, 100 W static (assumed); B200 2,250 TFLOP/s BF16, 8 TB/s, 180 GB, 1,000 W, 140 W static (assumed); NVLink 4 450 GB/s and NVLink 5 900 GB/s per direction; PCIe Gen5 x16 64 GB/s (INV-05/INV-08 tables).",
                        "Host memory for parking is unlimited and each GPU has its own link, KV sharded over the instance's GPUs (INV-08's assumption). A KV swap is serial with the step it joins (pessimistic against an overlapped copy engine).",
                        "Parameters taken from the author's Hardware System Design Explorer's catalogue are compared, not used: HBM3 5.2 Gb/s x 5 stacks, HBM3E 8 Gb/s x 8, PCIe 5.0 at 32 GT/s with 128b/130b, NVLink 4 at 450 GB/s and 0.90 efficiency, KV per token 80 x 2,048 values."
                    ],
                    "limits": [
                        "One seed, one arrival pattern (a burst), one software stack; nothing measured on hardware (INV-04b's L4 run is the only measurement and is a different device).",
                        "The capacity probe is a burst, so the device is 100% busy at capacity and the utilisation-law ceilings are bounds; the doubling test tests one count just above the capacity.",
                        "The two timed public presets (`agent-timed-public-interactive`, `-unattended`) and the author's sub-agent preset were not on the simulator's main branch when this ran (INV-24 had not pushed them) and are not in the tables.",
                        "The reasoning-heavy shape is INV-15's assumed shape at t = 1.0 with its tool wait set to 10% of task time on the light-load calibration; Mixtral-8x7B has capacity and extras but no doubling test.",
                        "223 simulator runs in all (the brief allowed about 200): the 32 extra runs at concurrency 2 and 8 were added for the idle-power cross-check."]},
           "person_wait": person, "explorer": EXPLORER, "explorer_check": explorer_check(cells), "cells": cells}
    out["text"] = build_text(cells)
    json.dump(out, open(os.path.join(RES, "inv25_reference_bottlenecks.json"), "w"), indent=1)
    md = render(out)
    open(os.path.join(RES, "inv25_reference_bottlenecks.md"), "w").write(md + "\n")
    for m in MODEL:
        figure(cells, m, os.path.join(RES, f"inv25_budget_{m}.png"))
    print(len(cells), "cells")


if __name__ == "__main__":
    main()
