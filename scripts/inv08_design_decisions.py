#!/usr/bin/env python3
"""INV-08 task 0: the design decisions table (what an architect of a token-in, token-out inference system for agent workloads needs
to know), written as `results/investigation/design_decisions.json` and spliced into `docs/investigation.md` between the markers
`<!-- design-decisions:start -->` and `<!-- design-decisions:end -->`.

    python3 scripts/inv08_design_decisions.py          # rewrites both from the ROWS below

The table is data: edit ROWS, rerun. Every figure in `current_answer` names its method and rung (R1 board, R2 RTL simulation,
R3 engine cost model, R4 system simulation, GPU = a measurement on a GPU, trace = statistics of recorded agent sessions) and its
source file. `confidence` is one of answered, partial, assumed, not started. Row 14 belongs to INV-09 and is left to it.
"""
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
OUT = os.path.join(ROOT, "results", "investigation", "design_decisions.json")
DOC = os.path.join(ROOT, "docs", "investigation.md")
START, END = "<!-- design-decisions:start -->", "<!-- design-decisions:end -->"

SCHEMA = {
    "schema": "design_decisions_v1",
    "rows[]": "id (1 to 14), decision (the question an architect takes before tape-out), answers_with (what answers it: levers, tools, "
              "experiments), rungs (list: R1 board, R2 RTL simulation, R3 engine cost model, R4 system simulation, GPU, trace, or an "
              "empty list when nothing has run), current_answer (plain text with numbers; each figure's method and rung are in the "
              "text), sources (files of this repository or of the simulator, by brief), confidence (answered | partial | assumed | "
              "not started), next_step, rqs (research-question IDs that sit under this decision)",
    "confidence": {"answered": "the question has a result at the rung that can settle it, with its caveats stated",
                   "partial": "a result exists at a lower rung, on assumed inputs, or for part of the question",
                   "assumed": "the answer rests on an input that no rung has measured",
                   "not started": "nothing has been run for this decision"},
}

def _inv20():
    """Figures of INV-20 (the corrected crossover map) for the rows it changes, formatted from `inv20_corrected_crossover.json` and the
    earlier JSONs it corrects, so the row text cannot drift from the data. Empty strings when the file is not there yet."""
    d = os.path.join(ROOT, "results", "investigation")
    path = os.path.join(d, "inv20_corrected_crossover.json")
    if not os.path.exists(path):
        return {}
    o = json.load(open(path))
    i15 = json.load(open(os.path.join(d, "inv15_speed_vs_capacity.json")))
    i16 = json.load(open(os.path.join(d, "inv16_model_churn.json")))
    x = lambda v: f"{v:.1f}x" if v < 10 else f"{v:.0f}x"                                          # noqa: E731
    p = lambda v: f"{v * 100:.0f}%"                                                               # noqa: E731
    dl = lambda v: f"${v:.2f}" if v < 10 else f"${v:,.0f}"                                       # noqa: E731
    b70, b8 = o["sizes"]["70b"], o["sizes"]["8b"]
    s70, s8 = b70["summary"], b8["summary"]
    o70, o8 = i15["sizes"]["70b"]["summary"], i15["sizes"]["8b"]["summary"]
    pre = b70["presets"]
    dev = o["meta"]["scenarios"][1]["values"]
    wins = [v["speed_wins"] for v in b70["scenarios"]["b"]]
    npts = b70["scenarios"]["b"][0]["cells"]
    cod = [c for c in b70["grid"]["cells"] if c["t"] == 0.0]
    rea = [c for c in b70["grid"]["cells"] if c["t"] == 1.0]
    cx = f"{x(min(c['cost_ratio'] for c in cod))} to {x(max(c['cost_ratio'] for c in cod))}"
    rx = f"{x(min(c['cost_ratio'] for c in rea))} to {x(max(c['cost_ratio'] for c in rea))}"
    p21 = os.path.join(d, "inv21_coding_corner.json")
    c21, l21, m21 = "", [], ""
    if os.path.exists(p21):                                   # INV-21: the coding column under INV-18's per-stage pipeline model (the more faithful reading)
        c0 = json.load(open(p21))["columns"]["0.0"]
        o21 = json.load(open(p21))
        l21 = o21["ladder"]
        gq = [r["ratio"] for r in o21["shapes"] if r["shape"] == "moe-gqa" and r["ratio"]]
        m21 = (f" INV-21 (R4, one seed, bracketing probe) re-ran the shapes at the coding shape and 99 to 1 (tool shares 2%, 30%, 90%): the Mixtral-8x22B shape costs {x(min(gq))} to {x(max(gq))} on the speed-first design against the capacity-first design "
               f"(some upper bounds), and the DeepSeek-V3 shape does not fit the speed-first design (over 640 chips), so no ratio exists there.")
        c21 = f" ({x(c0['stage_min'])} to {x(c0['stage_max'])} under INV-21's per-stage pipeline model, the more faithful reading)"
    dated = o["meta"]["corrected"]
    ip = f"{s70['in_progress_speed_min']:,.0f} to {s70['in_progress_speed_max']:,.0f}"
    why = ("(INV-19 found that the capacity probe of INV-08, INV-15, INV-16 and INV-17 steps from 40 sessions to 16, 8 and 4, which understated the capacity-first chip, "
           "and holds the arrival rate at 3 sessions a second, which caps the sessions in progress at about 300 and so could not measure the speed-first design)")
    nc = i15["sizes"]["70b"]["summary"]["cells"] + i15["sizes"]["8b"]["summary"]["cells"]
    ev = o["earlier"]["inv17"]
    stg = ""
    for st in o["stages"]:
        c = next(c for c in b70["grid"]["cells"] if c["t"] == (0.0 if "coding" in st["cell"] else 1.0) and c["share"] == 0.1)
        r1 = next(r for r in c["seeds"] if r["seed"] == 1)
        stg += f"{st['cell'].split(',')[0]}: {x(st['usd_per_task'] / r1['cost_capacity'])} the capacity-first cost with {st['sessions_in_progress']:,.0f} sessions in progress and the busiest stage {p(st['stage_busy_frac_bottleneck'])} busy; "
    lad = o["ladder"]["rows"]
    K = {}
    K["r1"] = (f"INV-15 (R4, Llama-3-70B and 8B) mapped a generation-heavy agent over the input-to-output ratio (about 309 to 2 to 1 in six shapes; the measured traces are 178, 108 and 86 to 1) and the tool share of task time (2% to 90%); "
               f"INV-20 (corrected {dated}) re-ran the map with a measured capacity (INV-19's bracketing probe; 70B two seeds, 8B one seed): the measured coding traces and every shape sit on the capacity-first side, and the speed-first SRAM design is faster per task "
               f"(70B {p(1 - s70['latency_ratio_max'])} to {p(1 - s70['latency_ratio_min'])} shorter) but not cheaper ({x(s70['cost_ratio_min'])} to {x(s70['cost_ratio_max'])} dearer per successful task at 70B; INV-15 had {x(o70['cost_ratio_min'])} to {x(o70['cost_ratio_max'])} "
               f"with a probe that understated the capacity-first chip and could not measure the speed-first design); the reasoning-heavy shapes are an assumption, and no tool share for a reasoning agent is measured.")
    K["r3"] = (f"INV-15 (R4) put the two designs side by side over a map of workloads, and INV-20 (R4, corrected {dated}) re-ran it with a measured capacity {why}: "
               f"the capacity-first HBM design is cheaper per successful task in {s70['cost_capacity_wins']} of {s70['cells']} cells at 70B (the speed-first SRAM design is {x(s70['cost_ratio_min'])} to {x(s70['cost_ratio_max'])} dearer; {cx} in the coding corner, {rx} in the reasoning corner; two seeds, "
               f"no seed of any cell favours the speed-first design) and in {s8['cost_capacity_wins']} of {s8['cells']} cells at 8B ({x(s8['cost_ratio_min'])} to {x(s8['cost_ratio_max'])}; one seed), while the speed-first design finishes tasks sooner everywhere "
               f"(70B {p(1 - s70['latency_ratio_max'])} to {p(1 - s70['latency_ratio_min'])} shorter, the lead falling as tool share rises). It needs its cluster kept at {ip} sessions in progress to be charged that cost. "
               f"INV-15 had {x(o70['cost_ratio_min'])} to {x(o70['cost_ratio_max'])} (70B) and {x(o8['cost_ratio_min'])} to {x(o8['cost_ratio_max'])} (8B) and a bubble-filling upper estimate of {x(o70['cost_ratio_stage_fill_min'])} to {x(o70['cost_ratio_stage_fill_max'])}; "
               f"those ranges are superseded. Not re-run: INV-15's sensitivity cases (SRAM cost, static power, per-token target) and INV-16's shape maps (latent attention, hybrid, Mixtral-8x22B; speed-first 24.5x to 81.6x dearer with the old probe), so no range is quoted for them. "
               f"INV-18 (R4) replaced INV-10's assumed bubble filling with a simulated pipeline (every stage a server): the pipeline fills well past INV-10's reading, to more than 900 sessions in progress at the 30 ms per-token target at 70B. "
               f"Bracketed as the map is, the per-stage model gives (one seed): {stg.rstrip('; ')}. INV-18's own ratios (3.2x to 3.8x at 70B; speed-first cheaper in two of three 8B cells) used the old capacity-first side and are superseded.")
    K["r4"] = (f"INV-16 (R4): KV per token is a model property that is changing. At BF16, per token: dense GQA 327,680 B, latent attention 92,160 B (0.28x), a 5:1 sliding-window hybrid about 62,000 B (0.19x, an assumed average over the `agent` trace), Mixtral-8x22B 229,376 B. "
               + (f"INV-20 (R4, {dated}) re-ran INV-16's ladder cell (coding shape, 90% tool share, dense 70B) with a measured capacity: the speed-first design is {x(lad[0]['ratio'])} dearer at full KV (INV-16 had {x(min(o['earlier']['inv16']['ladder_ratios']))} to {x(max(o['earlier']['inv16']['ladder_ratios']))}); "
                  + (f"INV-21 (R4) closed the speed-first brackets with a ceiling of 10,240 sessions: the speed-first cost falls with KV (from {l21[0]['cost_speed']:.3f} to {l21[-1]['cost_speed']:.3f} dollars a task) but the capacity-first cost falls as fast, the ratio is {x(min(r['ratio'] for r in l21))} to {x(max(r['ratio'] for r in l21))} at every step down to 1/16 of dense KV per token, and no crossover is found at this cell. " if l21 else "the speed-first brackets below full KV did not close, so those ratios are upper bounds. ")
                  + "INV-16's sessions-per-chip figures (capacity-first KV-limited at dense, busy-limited at a quarter) came from the old probe and are not repeated. " if lad else "The KV ladder was not re-run with a measured capacity, so INV-16's sessions-per-chip figures and its 'no crossover' reading are not repeated. "))
    K["r9"] = (f"INV-18 (R4) simulated the stage fill that INV-10 assumed. At 70B (40 stages) the busiest stage stays 34% to 38% busy up to 900 sessions in progress and the per-token p95 reaches 31 ms, so the number of stages (a token must cross all 40) sets the latency, not the stage busy time; "
               f"at 8B (4 stages) the KV capacity binds (92% to 99% used) with the busiest stage 81% to 93% busy. INV-20 (R4) bracketed the per-stage model at two 70B anchors (one seed): {stg.rstrip('; ')}. The stage link (NVLink 5 preset, illustrative) was not varied; link busy time was recorded in every run and is in the JSON. ")
    K["r10"] = ("INV-16 (R4) added Mixtral-8x22B (141B parameters, 39B active, config.json; no open model of about 70B active was found): on INV-15's 3 x 3 map the speed-first design was 24.5x to 79.5x dearer per task with the old capacity probe "
                "(not re-run with a measured capacity; INV-20 re-ran only the dense shape, where the same probe had given 25.6x to 52.6x and the measured capacity gives " + (f"{x(s70['cost_ratio_min'])} to {x(s70['cost_ratio_max'])}" if s70 else "") + "), so that range is superseded and the MoE ordering is untested; "
                "6 chips per instance for the four-stack chip and 392 for the speed-first design; a DeepSeek-V3 shape (256 experts, latent attention) did not resolve (the speed-first design needs over 640 chips; the four-stack chip's 61-stage pipeline misses the latency target without overlap)." + m21)
    K["r12a"] = (f"INV-15 (R4), corrected by INV-20 ({dated}): over a map of agent workloads from coding to reasoning-heavy shapes, none of {s70['cells']} points (70B, two seeds) or {s8['cells']} (8B, one seed) makes the speed-first SRAM design cheaper than the capacity-first four-stack chip "
                 f"with a measured capacity ({x(s70['cost_ratio_min'])} to {x(s70['cost_ratio_max'])} dearer at 70B, {cx} in the coding corner in the map's pipeline model{c21}; INV-15 had {x(o70['cost_ratio_min'])} to {x(o70['cost_ratio_max'])}), so a build case for a speed-first design rests on latency and on the value of time, not on cost per task. ")
    K["r12b"] = (f"INV-17 (R4, post-processed) prices the latency, recomputed in INV-20 from the bracketed costs: the speed-first design wins on total cost per task (device cost plus the value of the time someone waits) above a break-even value of time of {dl(s70['v_star_min'])} to {dl(s70['v_star_max'])} an hour for Llama-3-70B "
                 f"and {dl(s8['v_star_min'])} to {dl(s8['v_star_max'])} for 8B (p50 task latency; INV-17 had {dl(ev['v_star_range_70b'][0])} to {dl(ev['v_star_range_70b'][1])} and {dl(ev['v_star_range_8b'][0])} to {dl(ev['v_star_range_8b'][1])} with the old probe). "
                 f"An unattended agent makes it win nowhere; a waiting developer, loaded at {dl(dev[0])} to {dl(dev[2])} an hour (BLS May 2025 software-developer wages over the June 2026 wage share of compensation), makes it the cheaper total in {wins[0]} to {wins[2]} of {npts} points at 70B (the map and the three measured workloads). "
                 f"On the three measured workloads at 70B the break-even is {dl(pre['agent-measured']['v_star'])}, {dl(pre['agent']['v_star'])} and {dl(pre['agent-public']['v_star'])} an hour. Tool time is shared by both designs, so the break-even rises with tool share "
                 f"({dl(b70['tool_share'][0]['v_star_min'])} to {dl(b70['tool_share'][0]['v_star_max'])} at 2% to {dl(b70['tool_share'][-1]['v_star_min'])} to {dl(b70['tool_share'][-1]['v_star_max'])} at 90%): the case for a speed-first design is interactive, human-waiting work, and it holds only while the cluster is kept at {ip} sessions in progress. "
                 "INV-10's bubble-filling upper estimate no longer applies: the bracketed capacity already measures the full pipeline.")
    K["ip"] = ip
    return K


K = _inv20()


def _inv22():
    """Figures of INV-22 (the prompt-lookup drafter) for row 8, formatted from `inv22_ngram_drafter.json`, so the row text cannot drift from
    the data. Empty when the file is not there."""
    path = os.path.join(ROOT, "results", "investigation", "inv22_ngram_drafter.json")
    if not os.path.exists(path):
        return {}
    o = json.load(open(path))
    c2, c8 = o["l4_check"]
    sc = o["scale"]
    cen = "%g" % sc["central_share"]
    cells = sc["cells"]
    sg = lambda v: f"{v:+.1f}%"                                                                    # noqa: E731
    rg = lambda xs: f"{sg(min(xs))} to {sg(max(xs))}"                                              # noqa: E731
    lk = lambda cv: [c["lookup"][cv][cen]["energy_j_p50"] for c in cells]                         # noqa: E731
    return {"l4": f"{sg(c2['variants']['lookup']['j_per_task_pct'])} and {sg(c8['variants']['lookup']['j_per_task_pct'])}",
            "meas": f"{sg(c2['measured']['j_per_task_pct'])} and {sg(c8['measured']['j_per_task_pct'])}",
            "err": f"{abs(c2['error_pp']['j_per_task']):.1f} and {abs(c8['error_pp']['j_per_task']):.1f}",
            "tok8": f"{c8['variants']['lookup']['tokens_per_s_per_user_pct']:+.0f}% against the measured {c8['measured']['tokens_per_s_per_user_pct']:+.0f}%",
            "cen": cen, "power": rg(lk("power")), "linear": rg(lk("linear")), "head": rg([c["head"]["energy_j_p50"] for c in cells]),
            "beats": sum(1 for c in cells if c["lookup"]["power"][cen]["energy_j_p50"] < c["head"]["energy_j_p50"]), "n": len(cells),
            "zero": rg([c["lookup"]["power"]["0"]["energy_j_p50"] for c in cells])}


K22 = _inv22()


def _inv22b():
    """Figures of INV-22b (the respec GPU run scored against the INV-22 prediction) for row 8, formatted from `inv22b_respec_score.json`.
    Empty when the file is not there."""
    path = os.path.join(ROOT, "results", "investigation", "inv22b_respec_score.json")
    if not os.path.exists(path):
        return {}
    o = json.load(open(path))
    m, a, ps = o["mean"]["metrics"], o["mean"]["acceptance"], o["prompt_share"]
    sg = lambda v: f"{v:+.1f}%"                                                                    # noqa: E731
    rng = lambda x: f"{sg(x['predicted_linear_pct'])} to {sg(x['predicted_power_pct'])}"           # noqa: E731
    j, lat, tp = m["j_per_task_pct"], m["task_latency_p50_pct"], m["tokens_per_s_per_user_pct"]
    return {"j": sg(j["measured_pct"]), "j_rng": rng(j), "j_pp": f"{abs(j['error_pp']):.1f}", "j_reps": ", ".join(sg(v) for v in j["repeat_values_pct"]),
            "lat": sg(lat["measured_pct"]), "lat_rng": rng(lat), "lat_pos": lat["position"],
            "lat_reps": ", ".join(f"{r['metrics']['task_latency_p50_pct']['position']}" for r in o["repeats"]),
            "tp": sg(tp["measured_pct"]), "tp_rng": rng(tp), "tp_pp": f"{abs(tp['error_pp']):.0f}",
            "acc": f"{a['mean_acceptance_length']:.2f}", "acc_lines": f"{a['line_mean_acceptance_length']:.2f}", "acc_rng": f"{a['predicted_linear']:.2f} to {a['predicted_power']:.2f}",
            "acc1": f"{o['first_run']['mean_acceptance_length_pooled']:.2f}", "draft": f"{100 * a['draft_acceptance']:.0f}%",
            "share2": f"{ps['respec_v2']['share_output_weighted_all']:.2f}", "share1": f"{ps['first_run_v1']['share_output_weighted_all']:.2f}",
            "implied": f"{o['implied_share']['of_measured_mean_acceptance_length']:.2f}"}


K22B = _inv22b()


def _inv25():
    """Figures of INV-25 (bottlenecks of the reference GPU systems, RQ-17) for rows 8, 9 and 11, read from `inv25_reference_bottlenecks.json`, so the
    row text cannot drift from the data. Empty when the file is not there."""
    path = os.path.join(ROOT, "results", "investigation", "inv25_reference_bottlenecks.json")
    if not os.path.exists(path):
        return {}
    o = json.load(open(path))
    cs = [c for c in o["cells"] if c.get("cf_verdict")]
    allc = o["cells"]
    p = lambda v, d=0: f"{v * 100:.{d}f}%"                                                          # noqa: E731
    rg = lambda xs, d=0: f"{p(min(xs), d)} to {p(max(xs), d)}"                                      # noqa: E731
    prim = lambda k: len([c for c in cs if c["cf_verdict"]["limit"] == k])                          # noqa: E731
    kvr = len([c for c in cs if c["cf_verdict"]["recovers"]["kvcap"]])
    hs = lambda c: c["thresholds"]["scheduling"]["host_scheduler_200us_exposed_share_of_instance_time"]   # noqa: E731
    over = [c for c in allc if c["task_budget_share"]["host"] > 0.05]
    tool = [c["task_budget_share"]["tool"] for c in allc]
    dec = [c["task_budget_share"]["decode"] for c in allc]
    ia = [c for c in cs if c["workload"] == "interactive"]
    hl = max(c["utilisation"]["host_link"] for c in allc)
    base = (f"INV-25 (R4, {len(allc)} cells: Llama-3-70B, Llama-3-8B and Mixtral-8x7B on 8 x H100 and 8 x B200 with vLLM-style serving, the author's interactive, the public-trajectory and a reasoning-heavy workload; capacity by INV-19's bracketing probe; "
            "one seed; results/investigation/inv25_reference_bottlenecks.md): ")
    r8 = (base + f"where the target is lost, doubling one resource of the device at the first missing burst gives the largest gain from HBM bandwidth in {prim('HBM bandwidth')} of {len(cs)} cells, from KV capacity in {prim('KV capacity')} and from compute (prefill of long contexts) in {prim('compute')} "
          f"({len([c for c in ia if c['cf_verdict']['limit'] == 'compute'])} of {len(ia)} interactive cells); decode is {rg([c['device_time_share']['decode'] for c in allc])} of device time and {rg(dec)} of task wall time at capacity, prefill {rg([c['device_time_share']['prefill'] for c in allc])} of device time (an attribution).")
    r9 = (base + f"the host link is not a bandwidth limit (at most {p(hl)} of a PCIe Gen5 x16 link at capacity), the scale-up link at most {p(max(c['utilisation']['scale_up_share_of_busy'] * (1 - c['device_time_share']['idle']) for c in allc))} of device time and board power at most "
          f"{p(max(c['utilisation']['board_w'] / c['utilisation']['tdp_w'] for c in allc))} of the limit; KV swaps stall steps because the simulator serialises them with compute: that costs more than 5% of task wall time in {len(over)} of {len(allc)} cells (the public-trajectory workload, up to {p(max(c['task_budget_share']['host'] for c in allc))}), and an overlapped copy engine is the software fix.")
    r11 = (base + f"a host scheduler at INV-12's 200 µs base, re-run at each cell's capacity count, exposes {rg([hs(c) for c in allc], 1)} of device time against mean steps of {min(c['thresholds']['scheduling']['mean_step_s'] for c in allc) * 1e3:.0f} to {max(c['thresholds']['scheduling']['mean_step_s'] for c in allc) * 1e3:.0f} ms; "
            f"a decision of {min(c['thresholds']['scheduling']['host_decision_time_for_5pct_of_step_s'] for c in allc) * 1e3:.1f} ms or more would cost 5% of a step.")
    r4 = (base + f"KV capacity is the first limit in {prim('KV capacity')} of {len(cs)} cells and the second (its doubling alone regains the target) in {kvr}; the KV pool is 90% or more occupied at most capacity runs, which includes the prefix cache filling free memory, so occupancy alone overstates the limit.")
    r6 = (base + f"tool wait is {rg(tool)} of a capacity-loaded task's wall time, so it is not the dominant part there (decode is); no chip changes it.")
    return {"r4": r4, "r6": r6, "r8": r8, "r9": r9, "r11": r11}


K25 = _inv25()
def _inv22c():
    """Figures of INV-22c (natural-stop L4 run, prompt-lookup replay on recorded agent text) for row 8, from `inv22c_lookup_real_text.json`.
    Empty when the file is not there."""
    path = os.path.join(ROOT, "results", "investigation", "inv22c_lookup_real_text.json")
    if not os.path.exists(path):
        return {}
    o = json.load(open(path))
    g, r = o["gpu"], o["replay"]
    pa, ds = r["pooled"]["all"], r["datasets"]
    sg = lambda v: f"{v:+.1f}%"                                                                    # noqa: E731
    lp = g["loops"]["baseline"]["by_n"]["8"]["share_of_requests"]
    return {"j": sg(g["mean"]["metrics"]["j_per_task_pct"]["change_of_means_pct"]), "stopped": g["repetition"]["baseline"]["requests_stopped_before_planned_length"],
            "reqs": g["repetition"]["baseline"]["requests"], "loop8": f"{100 * lp:.0f}%", "self": f"{100 * g['repetition']['baseline']['self_share']:.0f}%",
            "acc_l4": f"{g['mean']['acceptance']['mean_acceptance_length']:.2f}", "turns": f"{pa['turns']:,}",
            "acc": f"{pa['recent']['mean_acceptance_length']:.2f}", "tps": f"{pa['recent']['tokens_per_step']:.2f}",
            "acc_rng": f"{min(d['all']['recent']['mean_acceptance_length'] for d in ds.values()):.2f} to {max(d['all']['recent']['mean_acceptance_length'] for d in ds.values()):.2f}",
            "tps_rng": f"{min(d['all']['recent']['tokens_per_step'] for d in ds.values()):.2f} to {max(d['all']['recent']['tokens_per_step'] for d in ds.values()):.2f}",
            "look": f"{100 * pa['lookup_share']:.0f}%", "look_l4": f"{100 * g['repetition']['baseline']['lookup_share']:.0f}%",
            "call_tps": f"{r['pooled']['by_segment']['call']['recent']['tokens_per_step']:.2f}", "text_tps": f"{r['pooled']['by_segment']['text']['recent']['tokens_per_step']:.2f}",
            "save": f"{100 * (1 - 1 / pa['recent']['tokens_per_step']):.0f}%", "save_l4": f"{100 * (1 - 1 / g['mean']['acceptance']['mean_acceptance_length']):.0f}%",
            "loops_real": f"{100 * r['pooled']['loops']['all']['8'] / r['pooled']['loops']['all']['turns']:.0f}%",
            "n_traj": r["pooled"]["trajectories"]}


K22C = _inv22c()


def _inv23():
    """Figures of INV-23 (timed public traces, TraceLab) for row 1, read from `inv23_timed_public_traces.json`. Empty when the file is not there."""
    path = os.path.join(ROOT, "results", "investigation", "inv23_timed_public_traces.json")
    if not os.path.exists(path):
        return {}
    o = json.load(open(path))
    C, A, cmp_ = o["classes"], o["author"]["classes"], {m["comparison"]: m for m in o["call_length_by_model"]["matched_percent_change"]}
    sh = lambda a: round(100 * a["tool_wait_vs_model_time"]["tool_share_of_task_time"])                  # noqa: E731
    ci, cu, cl, xi, xu = (C[k] for k in ("claude_interactive", "claude_unattended", "claude_unattended_long", "codex_interactive", "codex_unattended"))
    mt = lambda a: a["model_time_s"]["p50"]                                                              # noqa: E731
    gm = lambda k: next(v for n, v in cmp_.items() if n.startswith(k))                                   # noqa: E731
    sg = lambda v: f"{v:+.0f}%"                                                                          # noqa: E731
    return {"n_claude": ci["sessions"] + cu["sessions"], "n_i": ci["sessions"], "n_u": cu["sessions"], "n_codex": xi["sessions"] + xu["sessions"],
            "users": o["meta"]["users_pseudonymous"], "ci": sh(ci), "cu": sh(cu), "cl": sh(cl), "xi": sh(xi), "xu": sh(xu),
            "ai": sh(A["interactive"]), "asub": sh(A["subagent"]), "aun": sh(A["unattended"]),
            "p99i": round(ci["tool_wait_s"]["p99"]), "p99u": round(cu["tool_wait_s"]["p99"]), "p50i": f"{ci['tool_wait_s']['p50']:.2f}", "p50u": f"{cu['tool_wait_s']['p50']:.2f}",
            "cs_lo": f"{100 * min(ci['cached_share_token_weighted'], cu['cached_share_token_weighted'], xi['cached_share_token_weighted']):.1f}",
            "cs_hi": f"{100 * max(ci['cached_share_token_weighted'], cu['cached_share_token_weighted'], xi['cached_share_token_weighted']):.1f}",
            "first": round(ci["first_step_total_input"]["p50"] / 1000), "mti": f"{mt(ci):.1f}", "mta": f"{mt(A['interactive']):.1f}",
            "fan": f"{100 * ci['agent_call_step_share']:.1f}", "afan": f"{100 * A['interactive']['agent_call_step_share']:.1f}",
            "opus_sub_mt": f"{gm('author: sub-agent Opus 5.5 against interactive')['model_time_p50']:+.0f}%",
            "opus_sub_out": sg(gm("author: sub-agent Opus 5.5 against interactive")["output_p50"]),
            "son_mt": sg(gm("author: sub-agent Sonnet 5.5 against one-brief")["model_time_p50"]),
            "tier_mt": sg(gm("author: sub-agent Opus 5.5 against sub-agent")["model_time_p50"]),
            "tl_out": sg(gm("TraceLab Claude: Opus unattended against")["output_p50"]), "tl_mt": sg(gm("TraceLab Claude: Opus unattended against")["model_time_p50"]),
            "tl_son": sg(gm("TraceLab Claude: claude-sonnet-4-6")["output_p50"]), "tl_cx": sg(gm("TraceLab Codex: gpt-5.5 unattended against")["output_p50"]),
            "tl_p90u": f"{cl['tool_wait_s']['p90']:.1f}", "sub_p90": round(A["subagent"]["tool_wait_s"]["p90"])}


K23 = _inv23()


def _inv24():
    """Figures of INV-24 (usage mix and the independently timed workloads) for rows 1, 3, 4, 6 and 12, read from `inv24_usage_mix.json`. Empty when the file is not there."""
    path = os.path.join(ROOT, "results", "investigation", "inv24_usage_mix.json")
    if not os.path.exists(path):
        return {}
    o = json.load(open(path))
    INT, UNA, SUB = "agent-timed-public-interactive", "agent-timed-public-unattended", "agent-measured-subagent"
    cs, M, P = o["capacity_vs_speed"], o["mixes"], o["presets"]
    x = lambda v: f"{v:.1f}x" if v < 10 else f"{v:.0f}x"                                           # noqa: E731
    p = lambda v: f"{v * 100:.0f}%"                                                                # noqa: E731
    d = lambda v: f"${v:.2f}"                                                                      # noqa: E731
    dec = {r["finding"]: r for r in o["decisive"]["rows"]}
    n_ok, n = sum(1 for r in o["decisive"]["rows"] if r["survives"]), len(o["decisive"]["rows"])
    ig = dec["idle gating on energy per task"]["values"]
    sram = {w: v["sram-asic"] for w, v in next(r for r in o["decisive"]["rows"] if r["kind"] == "idle_by_system")["values"].items()}
    ie, un, sub = cs["70b"][INT + "-first10"], cs["70b"][UNA], cs["70b"][SUB]
    r = lambda k: M[k]["pair"]["ratio"]                                                            # noqa: E731
    kw = {k: M[k]["capacity"]["kv_waiting_gb_per_100_sessions"] for k in ("mix-int80", "mix-today", "mix-unatt80")}
    sh = lambda q: f"{p(P[q]['measured_tool_share'])} measured, {p(sum(P[q]['sim_tool_share_70b_gpu']) / 2)} simulated (70B on H100 and B200)"   # noqa: E731
    K = {}
    K["r1"] = (f" INV-24 (R4, decisive cells of INV-13 on TraceLab's timed presets, {sh(INT)} for interactive and {sh(UNA)} for unattended 50+ steps; the author's sub-agent class as the heavy tail): "
               f"{n_ok} of {n} decisive findings keep their sign on all five workloads (prefix caching, speculation, FP8 KV, idle gating and the `all` stack gain on every one); "
               f"the best single lever, the best tool-wait KV policy and the claim that a KV policy adds under 10% of energy over a prefix cache do not hold at 20% to 48% tool share (they differ by workload), so those were checked only at 55% to 88% and are narrowed. "
               f"The simulated tool shares sit 8 to 9 points above the measured ones for TraceLab and the author's interactive preset sits 23 points below; they are not within 5 points.")
    K["r3"] = (f" INV-24 (R4, bracketing probe, 70B two seeds): on TraceLab unattended the capacity-first design is {x(un['cost_ratio'])} cheaper per successful task ({d(un['usd_capacity'])} against {d(un['usd_speed'])}) and {x(sub['cost_ratio'])} on the author's sub-agent class, so the winner holds there. "
               f"On TraceLab interactive turns the winner changes: the capacity-first design misses a 2 s first token on every cold first call at any load, and with 10 s allowed for a session's first call (an assumption) it holds about {ie['in_flight_capacity']:.0f} sessions and the speed-first design is cheaper ({x(ie['cost_ratio'])}; {x(o['steady_checks'][0]['ratio_steady'])} to {x(o['steady_checks'][1]['ratio_steady'])} at steady arrivals); at 8B capacity-first still wins ({x(cs['8b'][INT + '-first10']['cost_ratio'])}). "
               f"The cause is first-call prefill and the first-token target, not tool share.")
    K["r4"] = (f" INV-24 (R4, 70B, FP8 KV, capacity-first design at its capacity point): the KV demand of sessions waiting for a tool rises from {kw['mix-int80']:.0f} GB per 100 sessions in flight at 80% interactive sessions to {kw['mix-today']:.0f} (today's TraceLab ratio) and {kw['mix-unatt80']:.0f} at 80% unattended; "
               f"keeping KV over tool waits is the best single policy on both timed presets (the best alone on the earlier workloads varied).")
    K["r6"] = (f" INV-24 (R4, median cell, tool shares 46% and 48%): idle gating saves {p(ig[INT])} of energy per task on TraceLab interactive and {p(ig[UNA])} on unattended, against 12% on the public preset at 87%, and {p(sram[INT])} and {p(sram[UNA])} on the SRAM chip ({p(sram['agent-public'])} there); "
               f"the saving follows utilisation at 0.1 sessions a second rather than tool share, so it falls from the 87% preset as expected but not in the order of tool share. Still an assumed 50% of static power.")
    K["r12"] = (f" INV-24 (R4): the cost ratio speed-first over capacity-first is {x(r('mix-int80'))} at 80% interactive sessions, {x(r('mix-today'))} at TraceLab's session ratio and {x(r('mix-unatt80'))} at 80% unattended (sub-agent as the unattended part {x(r('mix-today-sub'))} to {x(r('mix-unatt80-sub'))}): the lead narrows, not widens, with unattended share, and v* is {d(M['mix-int80']['pair']['v_star'])}, {d(M['mix-today']['pair']['v_star'])} and {d(M['mix-unatt80']['pair']['v_star'])} an hour. "
                f"In an interactive-dominated mix (76% of calls) the speed-first design is at parity or cheaper, so the build case for a capacity-first chip rests on the share of unattended work.")
    return K


K24 = _inv24()


def _inv26():
    """Figures of INV-26 (capacity-first without HBM, RQ-19) for rows 3, 4 and 12, read from `inv26_memory_without_hbm.json`. Empty when the file is not there.
    Each sentence block stays under the 70-word paragraph rule."""
    path = os.path.join(ROOT, "results", "investigation", "inv26_memory_without_hbm.json")
    if not os.path.exists(path):
        return {}
    o = json.load(open(path))
    V = o["verdict"]
    c8 = [c for c in V["cells"] if c["size"] == "8b"]
    f8 = V["fp8_70b"]
    x = lambda v: f"{v:.1f}x"                                                                       # noqa: E731
    rg = lambda xs: f"{x(min(xs))} to {x(max(xs))}"                                                 # noqa: E731
    rows = o["rows"]
    bw = [r for r in rows if r.get("binding") and r["status"] == "bracketed" and r["design"].split("-tp")[0].split("-fp8")[0] in ("lp2", "lp4", "lp8", "ddr5-8", "lp4-sram")]
    bwn = len([r for r in bw if r["binding"].get("named") == "memory bandwidth"])
    base = "INV-26 (R4, 70B and 8B, two workloads, one seed): "
    K = {}
    K["r3"] = (" " + base + f"weights in LPDDR5X or DDR5 instead of HBM do not pay. At 8B the best no-HBM chip costs {rg([c['no_hbm_over_hbm'] for c in c8])} the four-stack chip and {rg([c['no_hbm_over_gpu'] for c in c8])} the best GPU. "
               f"At 70B no BF16 design meets the 30 ms target; in FP8 only eight 8-channel LPDDR5X chips per instance do, at {rg([f['no_hbm_over_gpu'] for f in f8])} the best GPU.")
    K["r4"] = (" " + base + f"KV capacity does not limit a chip without HBM (64 to 512 GB per chip beside the weights); doubling memory bandwidth is the doubling that regains the latency target in {bwn} of {len(bw)} bracketed cells.")
    K["r12"] = (" " + base + f"without HBM the build case fails: no cell beats the best GPU, and the design loses to the speed-first design on the interactive workload at both sizes. "
                f"What this implies for a design without HBM: not an interactive 70B-class chip on LPDDR5X or DDR5; an 8B-class chip, at {rg([c['no_hbm_over_gpu'] for c in c8])} the best GPU, or secure HBM first.")
    return K


K26 = _inv26()


def _inv27():
    """Figures of INV-27 (physical feasibility, RQ-23 to RQ-25) for rows 3, 9 and 12, read from `inv27_physical_feasibility.json`. Empty when the file is not there.
    Each block is a first estimate and stays at 70 words or fewer."""
    path = os.path.join(ROOT, "results", "investigation", "inv27_physical_feasibility.json")
    if not os.path.exists(path):
        return {}
    o = json.load(open(path))
    D = {d["key"]: d for d in o["designs"]}
    pk = [r for r in o["packages"] if r["iface"] == "LPDDR5X x64 packages" and r["soc_mm"] == 70 and "vertical" in r["variant"]][0]
    big = [r for r in o["on_package"] if r["design"].startswith("610")][0]
    sens = [x for x in o["sensitivity"] if x.get("case") in ("none", "high") and x.get("size") == "8b" and x.get("workload") == "interactive"]
    lo, hi = min(x["lp8_over_gpu"] for x in sens), max(x["lp8_over_gpu"] for x in sens)
    base = "INV-27 (first estimate, pending the owner's board review): "
    K = {}
    K["r3"] = (" " + base + f"only the 4-channel LPDDR5X chip (8 packages on one die, 0.61 TB/s, 128 GB) builds on one package. The 8-channel chip needs two dies, a pad-limited die of about {big['die_mm2']:.0f} mm2, "
               f"or a 70 mm board package with {pk['packages']} packages at 8,533 MT/s ({pk['bw_gbs'] / 1000:.2f} TB/s).")
    K["r9"] = (" " + base + f"a 45 kW air rack holds {D['hbm-4']['devices_per_air_rack']} four-stack chips or {D['lp8']['devices_per_air_rack']} 8-channel LPDDR5X chips; a 250 kW liquid rack {D['hbm-4']['devices_per_liquid_rack']} and {D['lp8']['devices_per_liquid_rack']}. "
               f"Core current is about {D['lp8']['core_current_a']:.0f} A ({D['lp8']['vrm_phases']} phases), {D['b200']['core_current_a']:.0f} A for B200 ({D['b200']['vrm_phases']}).")
    K["r12"] = (" " + base + f"facility cost of $8,000 to $20,000 per kW leaves 8-channel LPDDR5X at {lo:.2f}x to {hi:.2f}x the best GPU (8B interactive). Interposer and HBM supply are the gating items at small volume (judgement from public statements).")
    return K


K27 = _inv27()


def _inv27b():
    """Figures of INV-27b (routing layers and core power delivery with load steps) for rows 3 and 6, read from `inv27b_routing_and_power.json`. Empty when the file is not there.
    Each block is a first estimate and stays at 70 words or fewer."""
    path = os.path.join(ROOT, "results", "investigation", "inv27b_routing_and_power.json")
    if not os.path.exists(path):
        return {}
    o = json.load(open(path))
    lp16 = [r for r in o["routing"] if r["name"] == "LPDDR5X, 16 packages at 70 mm"][0]
    lat, vert = lp16["stack"]["3/3 lateral 12 V"], lp16["stack"]["3/3 vertical 48 V"]
    g = [x for x in o["gating"] if x["key"] == "lp8"][0]
    base = "INV-27b (first estimate, pending the owner's board review): "
    K = {}
    K["r3"] = (" " + base + f"routing does not cap the package counts outside a CEM card: 16 LPDDR5X packages need {lp16['escape']['3/3']['memory_layers']} memory layers, "
               f"a board of {lat['total']} layers and {lat['thickness_mm']} mm with 12 V delivery or {vert['total']} layers and {vert['thickness_mm']} mm with vertical 48 V.")
    K["r6"] = (" " + base + f"waking all tiles from a parked state is a {g['dI_a']} A step on the 8-channel chip. A 12 V regulator falls 15 times slower than it rises, "
               f"so wake and release must be staged: {g['staged_wake_us']:.0f} µs and {g['staged_release_us']:.0f} µs, {g['cost_pct_of_token']}% of a 30 ms token.")
    return K


K27B = _inv27b()


ROWS = [
    dict(id=1, decision="What the workload looks like to the chip",
         answers_with="INV-01 trace generator; INV-03 statistics of recorded sessions (measured interactive, sub-agent, unattended and hardware-design classes); INV-11 statistics of three published trajectory datasets (second source); INV-23 statistics of TraceLab, a timed public corpus (third source)",
         rungs=["trace"],
         current_answer="Input dominates: whole-context input to output ratio 340 to 520 to 1; 97% to 98.5% of the input of later steps is a cached prefix "
                        "(median step 99.6%); the first call already carries 37,000 to 65,000 tokens; total tool wait over total model time is 1.1 "
                        "(interactive), 5.1 (sub-agent), 7.1 (unattended, 8 sessions); 72% of interactive sessions fan out, but only 2.8% of steps do "
                        "and by 1.19 calls (sequential, not wide). Method: statistics of 33 sessions and 783 sub-agent files of one author's coding "
                        "agent on one provider (trace statistics, not a ladder rung); the provider's cache hit rate is a lower bound. "
                        "Second source (INV-11, trace statistics of 4,497 sampled trajectories from three published datasets: SWE-agent with Llama 3, "
                        "SWE-agent with Claude Sonnet, OpenHands with Qwen3-Coder; tokens counted with one open tokenizer): the shape holds, the scale does not. "
                        "96.9% of later-step input is the previous step's whole input (an upper bound on exact-prefix reuse, derived, not measured; 95.5% to 97.6% by dataset), "
                        "whole input to output is 118 to 1 (86 to 135) against 340 to 411 to 1, the first call carries a median 2,000 tokens against 15,000 to 65,000, "
                        "and the median input at step 51 or later is 43,000 against 173,000 to 327,000: benchmark tasks run in a context 5 to 10 times smaller. "
                        "These scaffolds issue one call per step (0% parallel) and spawn no sub-agents, so they say nothing on fan-out. "
                        "None of those three datasets has timestamps. "
                        "Three workloads (INV-13, R4, the decisive cells of INV-06, INV-08, INV-09 and INV-12 on the assumed trace, the measured one and the public-trace preset, whose tool waits are borrowed from the measured author): 22 of 29 findings keep their sign and winner on all three "
                        "(prefix caching, speculation, FP8 KV, idle gating and the `all` stack gain on every workload; swap loses on the SRAM chip with 70B on every workload; the four-HBM-stack chip is cheapest for 70B and Mixtral and no SRAM placement beats the best GPU on any; tool execution is 88%, 55% and 87% of task time on the best stack; the host-scheduling exposed share at a 200 µs base stays under 5%). "
                        "What changes with the workload: the size of the prefix-caching gain (cost per successful task -63%, -42%, -29%), which tool-wait KV policy is best alone (keep, adaptive, keep), the extra energy the policy adds on a prefix cache (5%, 22%, 5%) and the cheapest 8B placement (B200 on the measured workload)."
                        + " " + K["r1"]
                        + (" Third source, with timings (INV-23, trace statistics of TraceLab v0.0.2, arXiv 2606.30560, CC BY 4.0: {n_claude:,} Claude Code sessions ({n_i:,} interactive, {n_u:,} unattended) and {n_codex:,} Codex sessions of {users} users, October 2025 to July 2026; "
                           "tool wait is the wall time from tool call to result, model time the client's view; aggregates only): the long tool tail holds (p99 tool wait {p99i} s interactive and {p99u} s unattended against medians of {p50i} s and {p50u} s) "
                           "but the high tool share does not: tool wait is {ci}% of task time in Claude interactive, {cu}% unattended ({cl}% in sessions of 50 or more steps) and {xi}% and {xu}% in Codex, against {ai}% (interactive), {asub}% (sub-agent) and {aun}% (8 unattended sessions) "
                           "for the author through the same code, so the 88% and 87% of the assumed trace and of the public preset with borrowed waits are above anything TraceLab measures, and the 55% of the author's measured workload is nearest to its interactive figure. The shape holds (token-weighted cached share {cs_lo}% to {cs_hi}%), the first call is smaller ({first},000 tokens against 65,000), "
                           "interactive model time is longer ({mti} s against {mta} s) and sub-agent calls are rarer ({fan}% of interactive steps against {afan}%). Call length by model: the author's 3.2 s against 4.8 s gap is the model "
                           "(Opus 5.5 sub-agent against interactive calls: model time {opus_sub_mt}, output {opus_sub_out}; Sonnet 5.5 sub-agent against one-brief: {son_mt}; Opus against Sonnet in the same unattended class: {tier_mt} on model time), "
                           "while in TraceLab unattended Opus calls have {tl_out} output and {tl_mt} model time against interactive ones (Sonnet {tl_son}, Codex gpt-5.5 {tl_cx} on output): unattended calls are somewhat simpler there for Opus, not for every model. "
                           "No simulation has used the new timed presets (`agent-timed-public*`) yet.".format(**K23) if K23 else "")
                        + K24.get("r1", ""),
         sources=["results/investigation/inv24_usage_mix.md", "results/investigation/inv03_real_traces.md", "results/investigation/inv03_trace_stats.json", "model/agent_traces.py (INV-01)",
                  "results/investigation/inv11_public_traces.md", "results/investigation/inv11_public_traces.json (preset fit_params.agent_public)",
                  "results/investigation/inv23_timed_public_traces.md", "results/investigation/inv23_timed_public_traces.json (presets agent-timed-public*)",
                  "results/investigation/inv15_speed_vs_capacity.md"],
         confidence="partial", next_step="Re-run INV-13's decisive cells on the timed presets (`agent-timed-public-interactive` and `-unattended`, with the author's `interactive` and `subagent` presets as the heavier-tail bracket) in INV-24 (usage mix) and the bottleneck analysis (RQ-17): "
                   "the public preset ran in INV-13 on borrowed waits (0.25x to 4x moves no sign) and a measured source now exists. Fan-out is still one author's measurement, and the unattended class is two populations that disagree (TraceLab's 4,030 unattended Claude sessions mix sub-agent files, headless runs and short tasks; "
                   "p90 tool wait 4 s against 170 s for the author's 783 sub-agent files): a source that labels sub-agent sessions would settle it.",
         rqs=["RQ-5", "RQ-13", "RQ-14", "RQ-15", "RQ-16"]),
    dict(id=2, decision="The metric: cost and energy per successful task",
         answers_with="Per-task metrics of the system simulator (`agent_metrics.py`): latency split into model, queue and tool time; energy per task with static power shared by latency; "
                      "cost per successful task from device-seconds and an assumed price per device-hour; success from an assumed parse-failure and retry model",
         rungs=["R4"],
         current_answer="The metric exists and is used by every system result. Why it matters (R4, Llama-3-8B, assumed `agent` trace, 16 sessions at 0.1 sessions/s): the illustrative SRAM chip is "
                        "about 4x faster per user than an H100 (899 against 219 tokens/s/user, all levers) yet costs 2.3x more per successful task ($0.160 against $0.071) "
                        "because 127 s of a 142 s task is tool waiting and 89% of its energy is the static power of 16 chips that wait. Per-call speed is the wrong target on its own. "
                        "Inputs that are assumptions: parse-failure probability 0.05, price per device-hour, SLOs (2 s TTFT, 30 ms TPOT)."
                        " INV-04b (R1-GPU): First measurement (R1-GPU, INV-04, Colab L4, Llama-3.2-1B, vLLM 0.34.0, one repeat, synthetic scaled workload): energy per task read from the GPU's energy counter, idle-inclusive, tool waits (capped at 5 s) inside the window. A lever that changes the amount of output changes what a task is: structured output cut the output tokens per task by 49% to 55% because the model stops when the JSON is complete, so its -25% energy per task was not a speed-up, and the all-levers stack's -57% to -59% includes that effect. Energy per task is therefore reported with the output tokens per task and with the energy per output token (the analysis now flags any lever that moves the output by more than 5%). Prefix caching, which leaves the output unchanged, cut energy per task by 15% (concurrency 2) to 36% (concurrency 8); the simulator's sign agreed in 7 of 9 comparable rows, the two that differ being the n-gram speculation rows (re-run pending).",
         sources=["Disaggregated_Inference_Sim src/disagg_sim/agent_metrics.py", "results/investigation/inv02_system_levers.md", "results/investigation/inv04_gpu_energy_l4.md"],
         confidence="partial", next_step="Replace the assumed parse-failure probability with a rate measured on a GPU run (INV-04 harness); add a measured price basis. Next: add output validity to the harness before the next structured run (the first run parsed nothing, so it gives no parse-failure rate).",
         rqs=["RQ-7"]),
    dict(id=3, decision="Where the weights live",
         answers_with="INV-08 memory-hierarchy sweep: seven weight placements of one generic chip family (all weights in SRAM over N chips, SRAM as a cache over HBM3e or LPDDR5X, HBM3e only) on three models and two workloads, against H100 and B200 on the same software stack; INV-05 node table for energies",
         rungs=["R4"],
         current_answer="Weights in DRAM at high bandwidth won on cost per successful task: a chip with four HBM3e stacks and no SRAM was cheapest in 5 of 6 cells (Llama-3-8B, `agent`: $0.0117 against $0.0184 for B200; 70B $0.0658 against $0.0868; Mixtral-8x7B $0.0288 against $0.0357; R4, INV-08). "
                        "A 0.25 GiB SRAM cache in front of one HBM stack is at parity with an H100 (8B $0.0193 against $0.0198). All weights in SRAM over 24 to 560 chips cost 5 to 34 times the best GPU as modelled, yet held the latency target at 54 to 55 sessions for 70B at 65,000-token contexts where the GPUs and the four-stack chip hold 15 to 16. "
                        "INV-10 then added micro-batch pipelining across stages to the simulator and re-ran the pipelined placements: the best all-SRAM placement per cell still cost 3.7 to 31 times the best GPU (9.0 to 7.0, 5.5 to 3.7, 32.7 to 31.1, 7.5 to 5.9, 20.0 to 17.8 and 4.9 to 3.8 times, floor to modelled; R4), closing 1% to 35% of the gap to an ideal-pipeline bound, and no cell's cheapest placement changed. The bound needs several times the sequences in flight (a pipeline re-reads each stage's weights per micro-batch) and the all-SRAM systems are limited by the KV that fits in SRAM. If extra sessions could fill the pipeline bubbles (assumed, an upper estimate) SRAM plus attached HBM would win two long-context cells. Before INV-10: an ideal-pipeline bound puts the SRAM systems at 0.21x (70B, long context) and 0.31x (Mixtral) of the best GPU's cost and at 0.97x for 70B on the shorter trace, so the SRAM result is a floor, not a verdict. "
                        "The generic chip's lead rests on an assumed price rule and reverses when DRAM cost doubles. "
                        "INV-13 (R4) re-ran the screen on a third workload, the public-trace preset: the four-stack chip is cheapest in all three models (8B $0.0047 against $0.0081 for B200, 70B $0.0317 against $0.0405), the best SRAM placement costs 1.1 to 37 times the best GPU, and the lead reverses at DRAM cost x2 as before; "
                        "on the measured workload the 8B winner is B200, so the 8B answer depends on the workload while 70B and Mixtral do not."
                        + " " + K["r3"] + K24.get("r3", "") + K26.get("r3", "") + K27.get("r3", "") + K27B.get("r3", ""),
         sources=["results/investigation/inv27b_routing_and_power.md", "results/investigation/inv27_physical_feasibility.md", "results/investigation/inv26_memory_without_hbm.md", "results/investigation/inv24_usage_mix.md", "results/investigation/inv08_memory_hierarchy.md", "results/investigation/inv08_memory_hierarchy.json", "Disaggregated_Inference_Sim examples/memory_hierarchy.json", "results/investigation/inv10_pipeline_overlap.md", "results/investigation/inv10_pipeline_overlap.json",
                  "results/investigation/inv15_speed_vs_capacity.md", "results/investigation/inv16_model_churn.md"],
         confidence="assumed", next_step="Measure a pipelined multi-chip system, or saturation runs with many more sessions, to settle whether the pipeline bubbles can be filled; replace the price rule with quotes; run FP8 weights (not run here).",
         rqs=["RQ-11", "RQ-15", "RQ-19"]),
    dict(id=4, decision="Where the KV lives, and how much per session",
         answers_with="INV-08 memory-hierarchy sweep (KV in SRAM, in the DRAM tier of the weights, parked to host DRAM or a local LPDDR5X pool for tool waits); INV-02 and INV-06 KV policies",
         rungs=["R4"],
         current_answer="KV per token at FP8 is 65.5 kB (Llama-3-8B, Mixtral-8x7B) and 164 kB (Llama-3-70B): a 65,000-token context is 4.3 GB and 10.7 GB. Sessions per chip at the latency target (capacity estimate, R4, INV-08): Llama-3-8B 14.8 per H100 on the assumed trace and 6.3 on the 65,000-token trace; 70B 1.4 per H100 (4 H100 per instance) and 7.1 per B200 (2 B200 per instance) on the assumed trace. "
                        "Where KV is parked during a tool wait barely changes cost: host DRAM over PCIe Gen5 +3% (median) and a local LPDDR5X pool +0.5% against keeping it in device memory (41 matched pairs; range -64% to +18%). "
                        "KV in SRAM limits the all-SRAM placements: Llama-3-8B costs $0.62 per task with KV in SRAM against $0.165 with KV in attached HBM. Host memory for parking is assumed unlimited and each chip has its own link. "
                        + K["r4"] + K24.get("r4", "") + K26.get("r4", ""),
         sources=["results/investigation/inv27_physical_feasibility.md", "results/investigation/inv26_memory_without_hbm.md", "results/investigation/inv24_usage_mix.md", "results/investigation/inv08_memory_hierarchy.md", "results/investigation/inv02_system_levers.md", "results/investigation/inv06_screening.md", "results/investigation/inv16_model_churn.md"],
         confidence="partial", next_step="Saturation runs with more than 60 sessions in place of the utilisation-law extrapolation; a finite parking tier with eviction.",
         rqs=["RQ-2", "RQ-5", "RQ-6", "RQ-15", "RQ-19"]),
    dict(id=5, decision="Which levers go in silicon and which stay in software",
         answers_with="INV-06 screening: every simulator lever ranked, sensitivity to the uncertain inputs, routed to the rung that verifies it",
         rungs=["R4"],
         current_answer="Software levers (verify on a GPU): prefix caching, chunked prefill, speculative decoding, FP8 KV, structured output. Silicon candidates, in order: idle power "
                        "through tool waits, KV park and resume, the token-mask datapath. Method: one-at-a-time and stacked sweep, 2,124 runs, 12 cells, median over cells (R4, INV-06). "
                        "Prefix caching alone: -46% cost per successful task (range -16% to -73%); the tool-wait KV policy adds a median 6% of energy per task on top of a prefix cache; "
                        "the token-mask datapath is worth 1% to 4% of energy per task at system level and rests on the assumed parse-failure probability; the LM-head skip about 1%. "
                        "INV-13 (R4, 6 cells per workload) re-ran eight levers (prefix, keep, swap, adaptive, speculation, FP8 KV, idle gating, the `all` stack) on a third workload: each keeps its sign, prefix caching's cost gain is -63%, -42% and -29% on the assumed, measured and public-trace workloads, and the best single tool-wait policy is keep, adaptive and keep, so the choice between policies is not settled by this screen.",
         sources=["results/investigation/inv06_screening.md", "results/investigation/inv06_screening.json", "results/investigation/inv06_gpu_predictions.json"],
         confidence="partial", next_step="Run the GPU verification set (owner: Colab T4 or L4, notebooks/gpu_power_colab.ipynb); measure the idle-gating mechanism on the engine.",
         rqs=["RQ-3", "RQ-4"]),
    dict(id=6, decision="Power through tool waits",
         answers_with="Idle-gating lever and the idle-power axis of the INV-06 screening; engine idle power on the board (R1, not yet run)",
         rungs=["R4"],
         current_answer="Idle power dominates a chip that waits: 89% of the energy of the illustrative SRAM chip's task is static (R4, INV-02). Clock enables and power gating through waits are "
                        "never worse and save 1% of energy per task on H100 and B200 but 5% to 12% on the SRAM chip and up to 31% with tool waits x4 (R4, INV-06). The saving rests on an assumed "
                        "50% of static power while idle (range 25% to 75%, no source); wake latency is not modelled. "
                        "On the public-trace workload (INV-13, R4, tool waits borrowed from the measured author) the saving is larger: 12% of energy per task in the median cell, 35% on the SRAM chip, 7% on H100 and 11% on B200, because tool waits are a larger share of the task there."
                        " INV-04b (R1-GPU): First measurement (R1-GPU, L4, one repeat, tool waits capped at 5 s): the GPU idles at 28.8 to 32.9 W with the model loaded (40% to 46% of its 72 W limit, 60 s with no request in flight), and idle power is 45% to 73% of the energy of a task (energy of the window minus active energy, active meaning the measured idle power subtracted over the window): 45% to 51% for the baseline at concurrency 8 and 2, 65% to 73% with all levers on. The pool that gating could draw on is large on a real GPU too, as the simulator found for the SRAM chip (89%). The 50% saving of that pool when gated is still an assumption: no gating was applied, and idle power was not measured between the steps of a busy session."
                        + K24.get("r6", "") + K27B.get("r6", ""),
         sources=["results/investigation/inv27b_routing_and_power.md", "results/investigation/inv06_screening.md", "results/investigation/inv02_system_levers.md", "results/investigation/inv04_gpu_energy_l4.md", "results/investigation/inv24_usage_mix.md"],
         confidence="assumed", next_step="Measure the engine's idle power with and without clock and block-RAM enables on the board (R1), including the wake cost; sweep static power in INV-08's cost chart. Next: measure idle power in the gaps between a session's steps while other sessions run (the 20 Hz power log against request timestamps).",
         rqs=["RQ-9", "RQ-15"]),
    dict(id=7, decision="Number formats and accuracy",
         answers_with="Weight and activation precision on the engine (Q8.8, w8a8: R2/R3); KV format in the system simulator (R4); accuracy by next-token agreement (not simulated at system level)",
         rungs=["R4"],
         current_answer="FP8 KV gives a median 9% lower task latency and 4% lower energy per task, not robust across the screen's inputs (R4, INV-06); INT4 KV 11% and 5%, simulation only. "
                        "The simulator carries no accuracy: the accuracy cost of a format is not answered here.",
         sources=["results/investigation/inv06_screening.md", "results/investigation/inv02_system_levers.md"],
         confidence="partial", next_step="Next-token agreement of the KV and weight formats on the engine's golden model (RQ-1, RQ-2); a perplexity check on a GPU run.",
         rqs=["RQ-1", "RQ-2"]),
    dict(id=8, decision="Compute against bandwidth, separate prefill and decode, speculative-decoding support",
         answers_with="System simulator: disaggregation, chunked prefill, speculative decoding and concurrency levers; roofline device models; the engine's cycle structure (R2/R3)",
         rungs=["R2", "R3", "R4"],
         current_answer="Disaggregation without a prefix cache loses on agent workloads (median task latency 14% worse, energy 8% worse, cost 9% worse; R4, INV-06, not robust); chunked prefill gains 7% "
                        "latency and 5% cost; speculative decoding with an MTP head gains 18% latency and 19% cost at an assumed acceptance of 0.7 (energy gain 8%, sign not robust); "
                        "offered load x3 raises tokens/s/device by 16% and cuts tokens/s/user by 7%. Speculation needs weight reuse that the built engine (one multiply-accumulate unit) does not give (R3)."
                        " INV-04b (R1-GPU): First GPU measurement (R1-GPU, L4, 1B model, one repeat): chunked prefill changed energy per task by +2.6% (concurrency 2) and -4.7% (concurrency 8) and fp8 KV cache by +0.1% and -7.8%, within what one repeat cannot separate; prefix caching cut it by 15% to 36%. N-gram speculation accepted 62% of drafted tokens (mean acceptance length 3.5 of at most 5, from the server log) and cut energy per task by 25% to 33% with tokens/s/user +127% to +207% on synthetic prompts that repeat about twice as much as typical source code: the simulator's committed prediction (+7% to +10% energy per task, tokens/s/user -3% to -6%, from a draft head that costs compute at an assumed acceptance of 0.5) has the wrong sign, and even at its acceptance of 0.7 it gives -1% to -6% and +37% to +39%. The prediction's drafter model is the larger part of the miss (an n-gram lookup costs no compute); whether the measured acceptance holds on real tool results is not known; the re-run with a non-repeating prompt generator is INV-22b below. Speculation by draft head and by n-gram lookup are different mechanisms for the engine: the lookup needs no weight reuse, only a match against the context and a verify step."
                        + (f" INV-22 (R4, calibrated on that one run): a simulator drafter of the n-gram kind (no draft compute, a CPU search of the context, acceptance a function of the repeated-4-gram share of the context, fitted to the run's server log) gives {K22['l4']} energy per task against the measured {K22['meas']}, errors of {K22['err']} points; it is a consistency check on the same run, not a prediction, and it overstates speed at concurrency 8 (tokens/s/user {K22['tok8']}). "
                           f"On the twelve screen cells at a share of {K22['cen']} (no share was measured on any agent trace) the lookup changes energy per task by {K22['power']} on the calibrated curve and {K22['linear']} on a proportional one, the draft head by {K22['head']}; the lookup is ahead of the head in {K22['beats']} of {K22['n']} cells on the calibrated curve and costs energy in every cell when nothing repeats ({K22['zero']}); its assumed CPU search cost decides the result on the fastest chip." if K22 else "")
                        + (f" INV-22b (R1-GPU, Colab L4, Llama-3.2-1B, vLLM 0.34.0, concurrency 8, 24 sessions, three repeats, version-2 prompts, outputs forced to their planned length): scored against the INV-22 prediction committed before the run, n-gram speculation changed energy per task by {K22B['j']} against a predicted {K22B['j_rng']} (repeats {K22B['j_reps']}; {K22B['j_pp']} points past the range edge, a larger saving than predicted), task latency p50 by {K22B['lat']} against {K22B['lat_rng']} ({K22B['lat_pos']} the range on the mean; per repeat {K22B['lat_reps']}) and tokens/s/user by {K22B['tp']} against {K22B['tp_rng']} ({K22B['tp_pp']} points above). Mean acceptance length was {K22B['acc']} per verify step ({K22B['acc_lines']} as the mean of the server log's lines; {K22B['draft']} of drafted tokens accepted) against a predicted {K22B['acc_rng']}: the acceptance curve of INV-22 is not confirmed and is not re-fitted. "
                           f"The cause is not the prompts: their repeated-4-gram share fell to {K22B['share2']} (from {K22B['share1']} in the first run) while acceptance rose from {K22B['acc1']} to {K22B['acc']}, and the calibrated curve would need a share of {K22B['implied']}. What matched was therefore text outside the prompts as built, probably the model's own forced-length output (a 1B model at temperature 0 past its natural stop loops or copies; the harness builds each later step's context from that output); the run stored no output, so this is not measured. "
                           "Settled: with outputs forced to length, an n-gram drafter saved energy and time on this GPU by more than the simulator predicted. Not settled: acceptance on a larger model, or on a chip with a slower or faster CPU search; no figure from this run is a figure for an agent." if K22B else "")
                        + (f" INV-22c (R1-GPU for the first part, trace replay for the second): the natural-stop re-run of the same L4 job changed nothing ({K22C['stopped']} of {K22C['reqs']} baseline requests stopped early; energy per task {K22C['j']}; mean acceptance length {K22C['acc_l4']}), so the early-stop explanation is ruled out; the repetition is the 1B model's own output at temperature 0 ({K22C['self']} of its 4-token windows repeat an earlier window of the same output, and {K22C['loop8']} of requests hold one 4-gram at least 8 times). The L4 n-gram gain therefore came mainly from a 1B model repeating itself on synthetic prompts. Replayed on {K22C['turns']} recorded assistant turns from {K22C['n_traj']:,} public agent trajectories (three datasets, written by other models, software repair only), an n-gram drafter of the vLLM kind (draft 4, match 2 to 4 tokens, most recent occurrence) has a mean acceptance length of {K22C['acc']} on drafting steps ({K22C['acc_rng']} by dataset) against {K22C['acc_l4']} on the L4. That is {K22C['tps']} tokens per forward step ({K22C['tps_rng']}), a saving of about {K22C['save']} of the decode steps before verify and search costs, against about {K22C['save_l4']} on the L4. The lookup share of the output windows is {K22C['look']} against {K22C['look_l4']}, and only {K22C['loops_real']} of real turns loop in the same sense. For a chip design: a lookup engine is worth having as a cheap block, not as the reason to choose a chip. The gain sits in the call part of a turn (commands, paths and arguments quoted from earlier text: {K22C['call_tps']} tokens per step) and not in free prose ({K22C['text_tps']}). The INV-22 acceptance curve does not transfer to real text and is not re-fitted: at the real context's repeated-4-gram share the curve gives about 3.8 and the replay 2.7 to 3.1. The replay is exact on recorded text and not a prediction for the serving model's own sampling." if K22C else "")
                        + (" " + K25["r8"] if K25 else ""),
         sources=["results/investigation/inv06_screening.md", "results/investigation/inv02_system_levers.md", "results/investigation/inv04_gpu_energy_l4.md", "results/investigation/inv22_ngram_drafter.md", "results/investigation/inv22b_respec_score.md", "results/investigation/inv22c_lookup_real_text.md"],
         confidence="partial", next_step="GPU check of speculative decoding and chunked prefill; INV-08 compares compute-rich and bandwidth-rich chips on the same stack. Next: the replay needs the serving model's own text (a larger model on agent prompts with the harness's outputs stored), tool definitions in the context, and the engine's match rule checked against the vLLM source; a real-agent GPU run would replace the synthetic prompts. Until then the INV-22 acceptance curve stays unconfirmed.",
         rqs=["RQ-7", "RQ-8", "RQ-10", "RQ-12", "RQ-17"]),
    dict(id=9, decision="Scale-out: chips per model, links, host link",
         answers_with="INV-08 capacity rule (smallest tensor x pipeline split whose heaviest stage fits 65% of its chips' weight memory) and the simulator's scale-up link model (all-reduce, stage hops, all-to-all)",
         rungs=["R4"],
         current_answer="Chips per model from the rule: Llama-3-8B 1 (H100, B200, four-stack chip), 2 (one HBM stack), 24 (1 GiB SRAM per chip, KV in HBM), 32 (SRAM only); 70B 4 H100, 2 B200, 3 four-stack chips, 280 or 560 SRAM chips; Mixtral-8x7B 2, 1, 2, 112 or 192. "
                        "The embedding table (first stage) and LM head (last) set the split, which can double an SRAM placement's chips. The chip-to-chip link is the NVLink 5 preset (900 GB/s one way) and the host link PCIe Gen5 x16 per chip, both illustrative and not varied; link time is not broken out. INV-10 (R4) models the activation hop between stages (tokens per micro-batch x hidden x 2 bytes over the chip-to-chip link) and shows that, with pipelining modelled, the stage count of an all-SRAM instance (4 to 80) sets how many sequences must be in flight to keep its chips busy: the stage busy fraction is 2% to 33% across the re-runs. R4, INV-08 and INV-10. "
                        + K["r9"]
                        + (" " + K25["r9"] if K25 else "") + K27.get("r9", ""),
         sources=["results/investigation/inv27_physical_feasibility.md", "results/investigation/inv08_memory_hierarchy.md", "Disaggregated_Inference_Sim examples/memory_hierarchy.json (chips_per_model)", "results/investigation/inv10_pipeline_overlap.md"],
         confidence="assumed", next_step="Vary link bandwidth and latency; report the share of step time in communication (INV-10 charges one activation hop per stage boundary and per-stage busy time, but does not vary the link).",
         rqs=["RQ-17"]),
    dict(id=10, decision="Model mix: dense or mixture-of-experts",
         answers_with="INV-08 sweep on Mixtral-8x7B (8 experts, top-2, 46.7B parameters, 12.9B active; arXiv:2401.04088) next to Llama-3-8B and 70B; expert parallelism over the tensor group",
         rungs=["R4"],
         current_answer="Mixtral-8x7B cost 0.44x of the dense 70B per task on the four-stack chip ($0.0288 against $0.0658, `agent`) and 0.41x on B200, and needed 0.4x the SRAM chips (112 against 280). By the simulator's expert-touch rule a batch of 16 or more touches 7.9 of 8 experts per layer, so decode reads nearly all 46.7B weights: the saving is in compute and KV, not weight traffic. "
                        "Expert imbalance 1.2 (busiest chip over the mean) is an assumption, range 1.0 to 1.6, not varied. R4, INV-08; one MoE model. "
                        + " " + K["r10"],
         sources=["results/investigation/inv08_memory_hierarchy.md", "Disaggregated_Inference_Sim examples/memory_hierarchy.json", "results/investigation/inv16_model_churn.md"],
         confidence="partial", next_step="Vary the imbalance; add a finer-grained MoE (many small experts); measure the router on a GPU.",
         rqs=[]),
    dict(id=11, decision="Who schedules: on-chip runtime or host",
         answers_with="INV-12: an opt-in scheduling-placement model in the system simulator (host, on-chip, or host one step ahead; round trip, host scheduler time and the prefix-cache and KV-policy decision events), swept over H100, the four-HBM-stack chip and the SRAM chip, Llama-3-8B and 70B, the two agent workloads",
         rungs=["R4"],
         current_answer="The host can schedule at the step times of these agent workloads (5 to 24 ms, small batches): a host round trip of 2 to 50 µs adds 0.1% to 1.1% of device busy time; host scheduler computation is what costs, 200 µs per decision adds 0.9% to 3.5% (at most 4.2% in any run) and 2 ms adds 8% to 27% "
                        "(task latency p50 about +11%, cost per successful task about +13%) when every step waits; a host that decides one step ahead hides all but 0.04%, and an on-chip decision of 200 cycles adds under 0.005% (R4, INV-12, 480 runs, 24 cells, one seed). "
                        "Break-even: host scheduling costs more than 5% of decode time when the step is shorter than 20 times the decision time (0.5 to 1.4 ms for a 20 to 70 µs decision, 4 to 5 ms for 200 to 250 µs, 40 ms for 2 ms), without overlap. "
                        "The prefix-cache hit check and the KV-policy choice fit inside a tool wait (at most about 2 ms against a 0.04 to 0.9 s median wait, trace INV-03) and can stay on the host; the per-step sampled-token and stop handling, and batch formation if steps fall below that rule, belong on the chip. "
                        "INV-13 (R4) repeated the 200 µs host-base cells on the public-trace workload: the exposed share is 1.1% to 4.3% (median 2.5%) against 1.0% to 3.4% and 0.8% to 3.3% on the other two, still under 5%; one step ahead and on-chip stay under 0.02%. "
                        "Caveat: step times are the simulator's cost model, host scheduler times and the linear decision-time form are assumptions, one seed, nothing measured on hardware; a decode step under 1 ms moves the answer to on-chip or overlapped."
                        + (" " + K25["r11"] if K25 else ""),
         sources=["results/investigation/inv12_who_schedules.md", "results/investigation/inv12_who_schedules.json", "results/investigation/inv12_sched_placement_raw.json",
                  "results/investigation/inv02_system_levers.md", "results/investigation/inv03_real_traces.md"],
         confidence="partial", next_step="Time the host-API round trip on the board (REQ-INV-11) to place the 2 to 50 µs range; measure a decode step under 1 ms on the engine; second seed; check on a GPU server that a one-step-ahead scheduler hides the decision at the batch sizes of agent sessions.",
         rqs=["RQ-17"]),
    dict(id=12, decision="Is it worth building: cost per successful task against a GPU baseline",
         answers_with="INV-08 cost per successful task at the capacity estimate for the generic chip family against H100 and B200; capital cost by a stated rule (die area, DRAM, package; an H100 set to $3.00 per hour)",
         rungs=["R4"],
         current_answer="As modelled, a four-HBM3e-stack chip with a 350 mm2 logic allowance is 19% to 36% cheaper per successful task than the best of H100 and B200 in 5 of 6 cells and 63% dearer in the sixth (8B, 65,000-token trace); no SRAM-based placement beats the GPUs as simulated, and INV-10's pipeline-overlap model did not change that (the best SRAM placement per cell is still 3.7 to 31 times the best GPU; R4; only under an assumed bubble-filling upper estimate does SRAM plus attached HBM undercut the GPUs in two long-context cells, and the four-stack chip still wins at M = pp). "
                        "The margin is smaller than the assumptions' range: with DRAM cost x2 the chip is 9% to 39% dearer, priced as an H100 it wins 11% for 8B and loses 6% and 13% for 70B and Mixtral, and with the logic allowance doubled its lead falls to 2% to 8% for 70B and Mixtral. Not a basis for a build decision. R4, INV-08. "
                        + K["r12a"]
                        + K["r12b"] + K24.get("r12", "") + K26.get("r12", "") + K27.get("r12", ""),
         sources=["results/investigation/inv27_physical_feasibility.md", "results/investigation/inv26_memory_without_hbm.md", "results/investigation/inv24_usage_mix.md", "results/investigation/inv08_memory_hierarchy.md", "results/investigation/inv08_memory_hierarchy.json", "results/investigation/inv10_pipeline_overlap.md",
                  "results/investigation/inv15_speed_vs_capacity.md", "results/investigation/inv17_value_of_latency.md", "results/investigation/inv20_corrected_crossover.md"],
         confidence="assumed", next_step="Quotes or published prices for die, HBM and LPDDR; a measured cost basis; a measured value of an agent-hour (INV-17 brackets it at $5 to $200 an hour, assumed); measure the sessions in progress a speed-first cluster holds at the latency target (the cost per task assumes it is kept that full) before reopening SRAM placements.",
         rqs=["RQ-15", "RQ-19"]),
    dict(id=13, decision="Verification and bring-up",
         answers_with="Bit-exact engine against the golden model (R2); cycles per stage in simulation (R2); the engine on the board (R1); the confirmation loop and device calibration (INV-07)",
         rungs=["R2"],
         current_answer="The built engine (2 layers, d_model 64) is bit-exact against its golden model and its R2 cycle counts are logged per stage; R3 reproduces them (REQ-INV-5). The board run (R1) and "
                        "any scaled configuration have not been run, so nothing measured on hardware stands behind a system-level figure. INV-07 prepares a device-calibration suite for GPUs; no measurement exists.",
         sources=["results/investigation/inv01_probe_stages.json", "results/investigation/inv01_model_check.json", "docs/investigation.md (Device calibration and the confirmation loop)"],
         confidence="partial", next_step="R1 board run of the built engine (REQ-PERF-1); scaled RTL configurations for REQ-INV-10; the owner's GPU runs.",
         rqs=[]),
    dict(id=14, decision="How tool calls flow through the system", answers_with="INV-09", rungs=[], current_answer="INV-09", sources=[], confidence="not started",
         next_step="INV-09", rqs=[]),
]


def row14(rows):
    """Row 14 is INV-09's: read its `design_decisions_row14.json` (its own keys) and map it onto this schema."""
    path = os.path.join(ROOT, "results", "investigation", "design_decisions_row14.json")
    if not os.path.exists(path):
        return
    r = json.load(open(path))
    row = [x for x in rows if x["id"] == 14][0]
    row.update(decision=r["decision"], answers_with="INV-09 tool-call statistics from real agent sessions, and the tool-calling levers of the system simulator: " + "; ".join(r["options_considered"]),
               rungs=["R4", "trace"], current_answer=r["finding"] + " Recommendation: " + r["recommendation"] + " Assumptions: " + "; ".join(r["assumptions"]) + ".",
               sources=r["evidence"], confidence="partial",
               next_step="Verify on a GPU: " + r["verify_on"]["gpu"] + "; on the engine: " + r["verify_on"]["rtl"] + "; simulation only for now: " + r["verify_on"]["simulation_only"] + ".")


def render(rows):
    lines = ["| # | Decision | What answers it, and on which rung | Current answer | Confidence | Next step | RQs |", "|---|---|---|---|---|---|---|"]
    for r in rows:
        rung = ", ".join(r["rungs"]) if r["rungs"] else "none yet"
        lines.append(f"| {r['id']} | {r['decision']} | {r['answers_with']} (rung: {rung}) | {r['current_answer']} | {r['confidence']} | {r['next_step']} | "
                     f"{', '.join(r['rqs']) if r['rqs'] else 'none'} |")
    return "\n".join(lines)


def main():
    row14(ROWS)
    data = {**SCHEMA, "title": "Design decisions of a token-in, token-out inference system for agent workloads (INV-08)", "rows": ROWS}
    with open(OUT, "w") as f:
        json.dump(data, f, indent=1)
        f.write("\n")
    doc = open(DOC).read()
    block = f"{START}\n{render(ROWS)}\n{END}"
    if START in doc:
        doc = re.sub(re.escape(START) + ".*?" + re.escape(END), lambda m: block, doc, flags=re.S)
    else:
        raise SystemExit("markers not in docs/investigation.md: add the section first")
    open(DOC, "w").write(doc)


if __name__ == "__main__":
    main()
