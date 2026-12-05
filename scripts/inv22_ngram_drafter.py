#!/usr/bin/env python3
"""INV-22: a prompt-lookup (n-gram) drafter in the simulator, calibrated on the first L4 run, and what it means at scale.

    python3 scripts/inv22_ngram_drafter.py --simulate --sim-dir ../Disaggregated_Inference_Sim [--tokenizer-json T] [--scale-json S]
        runs the L4 consistency check and the prediction for the next GPU run in the simulator (venv python with the lab's
        `tokenizers` for the prompt shares), reads the at-scale sweep S (the simulator's `examples/ngram_drafter.json`), and writes
        `results/investigation/inv22_sim_runs.json` (raw simulator output) and the dated prediction file
        `results/investigation/inv22_respec_prediction_2026-12-05.json`
    python3 scripts/inv22_ngram_drafter.py
        post-processing only (no simulation): reads `inv22_sim_runs.json`, the L4 zip's server log and analysis, and writes
        `results/investigation/inv22_ngram_drafter.json` and `.md`

Rung R4 for the simulator; R1-GPU for the one measured run it is calibrated on. The simulator's drafter is
`Speculative(drafter="lookup")` (`disagg_sim/speculative.py`): no draft compute, a CPU search of the context, acceptance
`q_j(s) = s ** theta_j` of the repeated-4-gram share `s` of the context, one exponent per drafted position, fitted to the L4 run's
server log (pooled per-position acceptance of its 2,650 verify steps) and the share of that run's prompts. No number below is typed
by hand: every figure is read from the inputs.
"""
import argparse
import json
import math
import os
import re
import statistics
import sys
import time
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "gpu_power"))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
RES = os.path.join(ROOT, "results", "investigation")
ZIP = os.path.join(ROOT, "results", "gpu_power", "colab_l4_2026-12-04", "gpu_power_results.zip")
ANALYSIS = os.path.join(ROOT, "results", "gpu_power", "colab_l4_2026-12-04", "analysis", "inv04_gpu_energy.json")
COMMITTED = os.path.join(RES, "inv06_gpu_predictions.json")
RAW = os.path.join(RES, "inv22_sim_runs.json")
OUT_JSON, OUT_MD = os.path.join(RES, "inv22_ngram_drafter.json"), os.path.join(RES, "inv22_ngram_drafter.md")
PREDICTION = os.path.join(RES, "inv22_respec_prediction_2026-12-05.json")
SCHEMA = "inv22_ngram_drafter_v1"
GAMMA = 4                                   # num_speculative_tokens of the first run and of the respec run (common.server_cmd)
COST = 1.0e-8                               # seconds of CPU per context token per row per step: ASSUMPTION (the simulator default)
L4_CONC = (2, 8)
RESPEC_REPEATS = (0, 1, 2)
RESPEC_CONC = 8
BAND = (0.5, 2.0)                           # the prediction's share band: x0.5 and x2 of the measured share of that repeat's prompts
REAL_SHARES = {"Python files": 0.179, "Markdown files": 0.256, "build logs and reports": 0.628}   # inv04_gpu_energy_l4.md, 3,913-token chunks


# ----------------------------------------------------------------------------------------- calibration (inputs: the L4 zip)
def pooled_position_rates(log_text, gamma=GAMMA):
    """Pooled per-position acceptance of a vLLM `SpecDecoding metrics` log: each line gives Accepted, Drafted and the per-position
    rates over its interval; the interval's verify steps are Drafted / gamma, so the pooled rate of position j is the step-weighted
    mean of the line rates. Returns (rates, verify steps, accepted, drafted, mean acceptance length, per-line mean)."""
    acc = dr = 0
    steps, pos, lens = 0.0, [0.0] * gamma, []
    for m in re.finditer(r"Mean acceptance length: ([\d.]+).*?Accepted: (\d+) tokens, Drafted: (\d+) tokens, "
                         r"Per-position acceptance rate: ([\d., ]+?), Avg Draft", log_text):
        lens.append(float(m.group(1)))
        a, d = int(m.group(2)), int(m.group(3))
        r = [float(x) for x in m.group(4).split(",")]
        st = d / gamma
        steps += st
        acc += a
        dr += d
        for j in range(gamma):
            pos[j] += r[j] * st
    rates = [p / steps for p in pos]
    return {"rates": rates, "verify_steps": steps, "accepted": acc, "drafted": dr, "log_lines": len(lens),
            "mean_acceptance_length_pooled": 1.0 + acc / steps, "mean_acceptance_length_line_mean": statistics.mean(lens)}


def zip_log(path=ZIP):
    with zipfile.ZipFile(path) as z:
        return z.read("logs/spec_ngram.server.log").decode("utf-8", "replace")


def prompt_share_rows(tokenizer_json, generator, runs, defaults=None):
    """The prompts of a run as the harness builds them, without the model's own output (not saved), and the repeated-4-gram share of
    each: rows (concurrency, session, step, prompt tokens, planned output tokens, share). `runs` is a list of (seed, n sessions)."""
    import common
    import loadgen
    from tokenizers import Tokenizer
    tk = Tokenizer.from_file(tokenizer_json)

    class Tok:
        def encode(self, text, add_special_tokens=False):
            return tk.encode(text, add_special_tokens=False).ids
    ts = loadgen.TokenSource(Tok(), seed=0, generator=generator)
    params, _ = loadgen.scaled_params(loadgen.load_fit(common.TRACE_CLASS), 16384, max_steps=common.MAX_STEPS, max_output=common.MAX_OUTPUT)
    rows = []
    for seed, n in runs:
        for sid, t in enumerate(loadgen.build_sessions(params, n, seed)):
            ctx = ts.ids("system", t["shared_prefix_tokens"])
            for k, st in enumerate(t["steps"][:common.MAX_STEPS]):
                prompt = ctx + ts.ids("s%d-in%d" % (sid, k), st["new_input_tokens"])
                if len(prompt) + st["output_tokens"] >= 16384:
                    break
                rows.append((seed, sid, k, len(prompt), st["output_tokens"], loadgen.repeated_ngram_share(prompt)))
                ctx = prompt
    return rows


def weighted_share(rows):
    w = sum(r[4] for r in rows)
    return sum(r[4] * r[5] for r in rows) / w


# ----------------------------------------------------------------------------------------- simulator runs (--simulate)
def sim_run(gpu, sim_model, max_len, spec, conc, n_sessions, seed, levers=None):
    """One L4-style simulator run of the harness's scaled sessions, the closed loop of predict.py, with `spec` as the Speculative."""
    import statistics as st
    import common
    import loadgen
    import predict
    from disagg_sim.agent_metrics import task_table
    from disagg_sim.hardware import DEVICE_PRESETS, MODELS
    from disagg_sim.metrics import summarise
    from disagg_sim.sim import SimConfig, simulate
    d = predict.harness_defaults()
    pcfg = common.SWEEP_PRESETS["colab"]
    params, _ = loadgen.scaled_params(loadgen.load_fit(d["trace_class"]), max_len, max_steps=d["max_steps"], max_output=d["max_output"])
    tasks = predict.sim_tasks(loadgen.build_sessions(params, n_sessions, seed), d["max_steps"], d["wait_cap_s"], max_len)
    cfg = SimConfig(model=MODELS[sim_model], device=DEVICE_PRESETS[gpu], devices_per_instance=1, mode="colocated", n_colocated=1,
                    kv_policy="paged", max_decode_batch=max(pcfg["concurrency"]), sample_dt=10.0, batch_policy="prefill-priority",
                    max_num_batched_tokens=max(8192, max_len), speculative=spec)
    res = simulate(cfg, predict.closed_loop(tasks, conc, seed))
    rows = task_table(res, p_parse=0.0)
    m = summarise(res)
    tp = [1.0 / r.tpot for r in res.requests if r.finish is not None and r.tpot]
    out = {"j_per_task": m["energy"]["total_J"] / max(1, len(rows)), "task_latency_p50_s": st.median(x["latency_s"] for x in rows),
           "tokens_per_s_per_user": st.mean(tp), "window_s": res.horizon, "sessions_finished": len(rows)}
    sp = m.get("scheduler", {}).get("speculative")
    if sp:
        out["tokens_per_verify"], out["draft_time_frac"] = sp["tokens_per_verify"], sp["draft_time_frac"]
    return out


def simulate_all(sim_dir, tokenizer_json, scale_json):
    import subprocess
    sys.path.insert(0, os.path.join(sim_dir, "src"))
    import common
    import predict
    from disagg_sim.hardware import DEVICE_PRESETS
    from disagg_sim.speculative import LOOKUP_CALIBRATION, Speculative
    committed = json.load(open(COMMITTED))
    raw = {"schema": "inv22_sim_runs_v1", "generated": time.strftime("%Y-%m-%d"),
           "simulator_commit": subprocess.run(["git", "-C", sim_dir, "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip(),
           "simulator_calibration_constants": {"share": LOOKUP_CALIBRATION["share"], "position_rates": list(LOOKUP_CALIBRATION["position_rates"])},
           "lookup_cost_s_per_token": COST, "gamma": GAMMA}
    # calibration share: the L4 run's 95 prompts (6 sessions at concurrency 2, seed 2; 24 sessions at concurrency 8, seed 8)
    rows = prompt_share_rows(tokenizer_json, 1, [(2, 6), (8, 24)])
    raw["calibration"] = {"tokenizer": "Qwen2.5-1.5B-Instruct tokenizer.json (stand-in: the Llama one is gated)", "prompt_generator": 1,
                          "requests": len(rows), "output_tokens": sum(r[4] for r in rows), "share_output_token_weighted": weighted_share(rows),
                          "share_request_mean": statistics.mean(r[5] for r in rows),
                          "per_concurrency": {str(c): {"requests": sum(1 for r in rows if r[0] == c),
                                                       "output_tokens": sum(r[4] for r in rows if r[0] == c),
                                                       "share": weighted_share([r for r in rows if r[0] == c])} for c in L4_CONC}}
    s0 = raw["calibration"]["share_output_token_weighted"]
    gpu, sim_model, max_len = "l4", "llama3.2-1b", 16384
    l4 = []
    for conc in L4_CONC:
        n = max(4, min(common.SWEEP_PRESETS["colab"]["sessions_per_run"], 3 * conc))
        b = sim_run(gpu, sim_model, max_len, None, conc, n, conc)
        row = {"concurrency": conc, "baseline": b,
               "committed_baseline_j_per_task": next(r["pred"]["j_per_task"] for r in committed["rows"] if r["gpu"] == "l4" and
                                                     r["sweep_preset"] == "colab" and r["concurrency"] == conc and r["config"] == "baseline"),
               "head_alpha_0.5": sim_run(gpu, sim_model, max_len, Speculative("mtp", GAMMA, 0.5), conc, n, conc),
               "lookup": sim_run(gpu, sim_model, max_len, Speculative("mtp", GAMMA, 0.7, 0, "lookup", s0, COST), conc, n, conc),
               "lookup_cost_x10": sim_run(gpu, sim_model, max_len, Speculative("mtp", GAMMA, 0.7, 0, "lookup", s0, COST * 10), conc, n, conc),
               "lookup_cost_x100": sim_run(gpu, sim_model, max_len, Speculative("mtp", GAMMA, 0.7, 0, "lookup", s0, COST * 100), conc, n, conc),
               "lookup_cost_0": sim_run(gpu, sim_model, max_len, Speculative("mtp", GAMMA, 0.7, 0, "lookup", s0, 0.0), conc, n, conc)}
        l4.append(row)
    raw["l4_check"] = l4
    # prediction for the next run (respec preset): version-2 prompts, concurrency 8, 24 sessions, three repeats, seed 1000 * repeat + 8
    pcfg = common.SWEEP_PRESETS["respec"]
    n = max(4, min(pcfg["sessions_per_run"], 3 * RESPEC_CONC))
    shares = {}
    for rep in RESPEC_REPEATS:
        rr = prompt_share_rows(tokenizer_json, 2, [(1000 * rep + RESPEC_CONC, n)])
        shares[rep] = {"requests": len(rr), "output_tokens": sum(r[4] for r in rr), "share": weighted_share(rr),
                       "share_first_prompt_mean": statistics.mean(r[5] for r in rr if r[2] == 0)}
    respec = {"shares": {str(k): v for k, v in shares.items()}, "gpus": {}}
    for key, (sim_key, cc) in predict.GPUS.items():
        mem_gb = DEVICE_PRESETS[sim_key].mem_capacity / 1e9
        choice = common.pick_model(mem_gb, cc, True)
        per = {"model": choice["model"], "sim_model": choice["sim_model"], "max_model_len": choice["max_model_len"], "repeats": {}}
        for rep in RESPEC_REPEATS:
            seed, s = 1000 * rep + RESPEC_CONC, shares[rep]["share"]
            ml, sm = choice["max_model_len"], choice["sim_model"]
            r = {"seed": seed, "share": s, "baseline": sim_run(sim_key, sm, ml, None, RESPEC_CONC, n, seed)}
            r["lookup"] = sim_run(sim_key, sm, ml, Speculative("mtp", GAMMA, 0.7, 0, "lookup", s, COST), RESPEC_CONC, n, seed)
            for tag, f in (("share_x0.5", BAND[0]), ("share_x2", BAND[1])):
                r[tag] = sim_run(sim_key, sm, ml, Speculative("mtp", GAMMA, 0.7, 0, "lookup", min(1.0, s * f), COST), RESPEC_CONC, n, seed)
            r["lookup_cost_x10"] = sim_run(sim_key, sm, ml, Speculative("mtp", GAMMA, 0.7, 0, "lookup", s, COST * 10), RESPEC_CONC, n, seed)
            r["linear"] = sim_run(sim_key, sm, ml, Speculative("mtp", GAMMA, 0.7, 0, "lookup", s, COST, curve="linear"), RESPEC_CONC, n, seed)
            per["repeats"][str(rep)] = r
        respec["gpus"][key] = per
    raw["respec"] = respec
    raw["scale"] = json.load(open(scale_json))
    json.dump(raw, open(RAW, "w"), indent=1, sort_keys=True)
    open(RAW, "a").write("\n")
    print("wrote", RAW)
    return json.load(open(RAW))                 # the post-processing always starts from the file, as the test does


# ----------------------------------------------------------------------------------------- post-processing
def pct(x, b):
    return 100.0 * (x - b) / b


def exponents(rates, s0):
    return [math.log(q) / math.log(s0) for q in rates]


def rates_at(share, thetas):
    return [share ** t for t in thetas]


def l4_block(raw, analysis):
    """The consistency check: simulator J/task and speed change against the measured ones of the same run."""
    deltas = {(d["concurrency"], d["config"]): d for d in analysis["deltas"]}
    rows = []
    for r in raw["l4_check"]:
        c, b = r["concurrency"], r["baseline"]
        m = deltas[(c, "spec_ngram")]
        row = {"concurrency": c, "baseline_j_per_task": b["j_per_task"], "committed_baseline_j_per_task": r["committed_baseline_j_per_task"],
               "baseline_equals_committed": abs(b["j_per_task"] - r["committed_baseline_j_per_task"]) < 1e-9 * b["j_per_task"],
               "measured": {"j_per_task_pct": m["j_per_task"]["pct"], "tokens_per_s_per_user_pct": m["tokens_per_s_per_user"]["pct"],
                            "task_latency_p50_pct": m["task_latency_p50_s"]["pct"], "tpot_p50_pct": m["tpot_p50_s"]["pct"]},
               "variants": {}}
        for k in ("head_alpha_0.5", "lookup", "lookup_cost_0", "lookup_cost_x10", "lookup_cost_x100"):
            v = r[k]
            row["variants"][k] = {"j_per_task_pct": pct(v["j_per_task"], b["j_per_task"]),
                                  "tokens_per_s_per_user_pct": pct(v["tokens_per_s_per_user"], b["tokens_per_s_per_user"]),
                                  "task_latency_p50_pct": pct(v["task_latency_p50_s"], b["task_latency_p50_s"]),
                                  "tokens_per_verify": v.get("tokens_per_verify"), "draft_time_frac": v.get("draft_time_frac")}
        lk = row["variants"]["lookup"]
        row["error_pp"] = {"j_per_task": lk["j_per_task_pct"] - row["measured"]["j_per_task_pct"],
                           "tokens_per_s_per_user": lk["tokens_per_s_per_user_pct"] - row["measured"]["tokens_per_s_per_user_pct"],
                           "task_latency_p50": lk["task_latency_p50_pct"] - row["measured"]["task_latency_p50_pct"]}
        row["committed_head_prediction_error_pp"] = row["variants"]["head_alpha_0.5"]["j_per_task_pct"] - row["measured"]["j_per_task_pct"]
        row["sign_lookup"] = "agrees" if lk["j_per_task_pct"] * row["measured"]["j_per_task_pct"] > 0 else "differs"
        rows.append(row)
    return rows


def scale_block(scale):
    """At-scale tables from the simulator's runs: per cell, each drafter's change from the cell's baseline, on both acceptance curves."""
    runs = scale["runs"]
    key = lambda j: (j["model"], j["system"], j["preset"])
    cells = {}
    for r in runs:
        j = r["job"]
        tag = j["lever"]
        if tag in ("spec-lookup", "stack4+lookup"):
            tag += ":%s:%g" % (j.get("ngram_curve", "power"), j["ngram_share"]) + (
                ":cost%g" % (j["lookup_cost"] / scale["lookup_cost_s_per_token"]) if "lookup_cost" in j else "")
        cells.setdefault(key(j), {})[tag] = r
    metrics = ("energy_j_p50", "latency_s_p50", "usd_per_successful_task", "tok_s_user_p50")
    central, curves = scale["central_share"], scale["curves"]
    out = {"cells": [], "shares": scale["shares"], "central_share": central, "curves": curves}
    for (model, system, preset), c in sorted(cells.items()):
        b, sb = c["base"], c["stack4"]
        ch = lambda x, y: {m: pct(x[m], y[m]) for m in metrics}
        extra = lambda x: {"tokens_per_verify": x["tokens_per_verify"], "draft_time_frac": x["draft_time_frac"]}
        cell = {"model": model, "system": system, "preset": preset, "devices": b["devices"],
                "baseline": {m: b[m] for m in metrics}, "head": dict(ch(c["spec"], b), **extra(c["spec"])), "lookup": {}, "lookup_cost": {},
                "stack4": {"baseline": {m: sb[m] for m in metrics}, "head": ch(c["all"], sb), "lookup": {}}, "break_even_share": {},
                "beats_head_share": {}}
        for cv in curves:
            ss = scale["shares"]
            tg = lambda s: "spec-lookup:%s:%g" % ("power" if s == 0 else cv, s)       # share 0 is the same run on either curve
            cell["lookup"][cv] = {"%g" % s: dict(ch(c[tg(s)], b), **extra(c[tg(s)])) for s in ss}
            cell["lookup_cost"][cv] = {"x%g" % x: ch(c["spec-lookup:%s:%g:cost%g" % (cv, central, x)], b) for x in scale["cost_multipliers"]}
            cell["stack4"]["lookup"][cv] = ch(c["stack4+lookup:%s:%g" % (cv, central)], sb)
            cell["break_even_share"][cv], cell["beats_head_share"][cv] = {}, {}
            for m in ("energy_j_p50", "latency_s_p50", "usd_per_successful_task"):
                # share at which the lookup's change equals 0 (the baseline's) / the head's, linear in share between the runs
                cell["break_even_share"][cv][m] = crossing([(s, cell["lookup"][cv]["%g" % s][m]) for s in ss], 0.0)
                cell["beats_head_share"][cv][m] = crossing([(s, cell["lookup"][cv]["%g" % s][m] - cell["head"][m]) for s in ss], 0.0)
        out["cells"].append(cell)
    return out


def crossing(points, level):
    """Smallest x at which the piecewise-linear curve through `points` falls to `level` (decreasing through it); 0.0 if it starts at
    or below, None if it never gets there."""
    pts = sorted(points)
    if pts[0][1] <= level:
        return pts[0][0]
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if y0 > level >= y1:
            return x0 + (x1 - x0) * (y0 - level) / (y0 - y1)
    return None


def respec_block(raw):
    """The prediction for the next run, per GPU: change in J per task, tokens/s/user and task latency of `spec_ngram` against baseline."""
    out = {}
    thetas = exponents(raw["simulator_calibration_constants"]["position_rates"], raw["simulator_calibration_constants"]["share"])
    for gpu, g in raw["respec"]["gpus"].items():
        reps = {}
        for rep, r in g["repeats"].items():
            b = r["baseline"]
            ent = {"seed": r["seed"], "share": r["share"], "predicted_position_rates": rates_at(r["share"], thetas),
                   "baseline_j_per_task": b["j_per_task"]}
            q0, s0 = raw["simulator_calibration_constants"]["position_rates"], raw["simulator_calibration_constants"]["share"]
            for tag in ("lookup", "linear", "share_x0.5", "share_x2", "lookup_cost_x10"):
                v = r[tag]
                f = BAND[0] if tag == "share_x0.5" else BAND[1] if tag == "share_x2" else 1.0
                ent[tag] = {"j_per_task_pct": pct(v["j_per_task"], b["j_per_task"]),
                            "tokens_per_s_per_user_pct": pct(v["tokens_per_s_per_user"], b["tokens_per_s_per_user"]),
                            "task_latency_p50_pct": pct(v["task_latency_p50_s"], b["task_latency_p50_s"]),
                            "mean_acceptance_length": (1.0 + sum(min(1.0, x * r["share"] / s0) for x in q0)) if tag == "linear" else
                            1.0 + sum(rates_at(min(1.0, r["share"] * f), thetas))}
            ent["linear_position_rates"] = [min(1.0, x * r["share"] / s0) for x in q0]
            reps[rep] = ent
        mean = lambda tag, k: statistics.mean(e[tag][k] for e in reps.values())
        out[gpu] = {"model": g["model"], "sim_model": g["sim_model"], "repeats": reps,
                    "mean": {tag: {k: mean(tag, k) for k in ("j_per_task_pct", "tokens_per_s_per_user_pct", "task_latency_p50_pct",
                                                              "mean_acceptance_length")}
                             for tag in ("lookup", "linear", "share_x0.5", "share_x2", "lookup_cost_x10")}}
    return out


def build(raw):
    analysis = json.load(open(ANALYSIS))
    cal = pooled_position_rates(zip_log())
    s0 = raw["calibration"]["share_output_token_weighted"]
    consts = raw["simulator_calibration_constants"]
    out = {"schema": SCHEMA, "rung": "R4 (system simulation) calibrated on one R1-GPU run (Colab L4, 4 Dec 2026, one repeat)",
           "simulator_commit": raw["simulator_commit"], "date": raw["generated"],
           "calibration": {"source": "results/gpu_power/colab_l4_2026-12-04 (zip: logs/spec_ngram.server.log)", "gamma": GAMMA,
                           "pooled": cal, "share": raw["calibration"], "theta": exponents(consts["position_rates"], consts["share"]),
                           "simulator_constants": consts,
                           "constants_equal_inputs": all(abs(a - b) < 5e-5 for a, b in zip(consts["position_rates"], cal["rates"])) and
                           abs(consts["share"] - s0) < 5e-5},
           "l4_check": l4_block(raw, analysis), "scale": scale_block(raw["scale"]), "respec_prediction": respec_block(raw),
           "assumptions": {"lookup_cost_s_per_token": raw["lookup_cost_s_per_token"], "gamma_lookup": GAMMA, "real_file_shares": REAL_SHARES}}
    return out


def f1(x):
    return "%+.1f%%" % x


def f0(x):
    return "%+.0f%%" % x


def render(o):
    L, w = [], None
    w = L.append
    cal = o["calibration"]
    p = cal["pooled"]
    w("# INV-22: a prompt-lookup (n-gram) drafter in the simulator, and why the first GPU run missed it")
    w("")
    w("Rung R4 (system simulation) for the model and the at-scale table; R1-GPU for the one run the acceptance is calibrated on (Colab L4, "
      "Llama-3.2-1B, vLLM 0.34.0, one repeat). Simulator commit `%s`. Raw simulator output: `inv22_sim_runs.json`; this file is written by "
      "`scripts/inv22_ngram_drafter.py` from it, the run's zip and `analysis/inv04_gpu_energy.json`." % o["simulator_commit"])
    w("")
    w("## Headlines")
    w("")
    l4 = o["l4_check"]
    c2, c8 = l4
    w("1. **The committed prediction missed because it modelled a different drafter.** It used a one-layer draft head that costs compute, at an "
      "assumed acceptance of 0.5 per drafted token: %s and %s J per task (concurrency 2 and 8). The run used vLLM's n-gram (prompt-lookup) "
      "drafter, which runs no model. With a drafter of that kind, at the acceptance the run measured, the simulator gives %s and %s against "
      "the measured %s and %s." % (f1(c2["variants"]["head_alpha_0.5"]["j_per_task_pct"]), f1(c8["variants"]["head_alpha_0.5"]["j_per_task_pct"]),
                                   f1(c2["variants"]["lookup"]["j_per_task_pct"]), f1(c8["variants"]["lookup"]["j_per_task_pct"]),
                                   f1(c2["measured"]["j_per_task_pct"]), f1(c8["measured"]["j_per_task_pct"])))
    w("2. **This is a consistency check, not a prediction.** The acceptance (the per-position rates and the share of repeated text) is "
      "calibrated on the same run. The energy and speed change is not fitted: the simulator's cost model was committed before the run and "
      "has no free parameter that touches the measured energy, but the number that decides the sign (accepted tokens per step) comes from "
      "that run. Errors against the run: %+.1f and %+.1f percentage points on energy per task. Speed is overstated, most at concurrency 8: "
      "tokens/s/user %s against the measured %s (%+.0f and %+.0f points at concurrency 2 and 8) and task latency %s against %s. The simulator has no "
      "per-step host cost for the speculative path (scheduling, rejection sampling); that was not tested as the cause."
      % (c2["error_pp"]["j_per_task"], c8["error_pp"]["j_per_task"], f0(c8["variants"]["lookup"]["tokens_per_s_per_user_pct"]),
         f0(c8["measured"]["tokens_per_s_per_user_pct"]), c2["error_pp"]["tokens_per_s_per_user"], c8["error_pp"]["tokens_per_s_per_user"],
         f1(c8["variants"]["lookup"]["task_latency_p50_pct"]), f1(c8["measured"]["task_latency_p50_pct"])))
    sc = o["scale"]
    cen = "%g" % sc["central_share"]
    cells = sc["cells"]
    ev = lambda c, cv: c["lookup"][cv][cen]["energy_j_p50"]
    beat = {cv: sum(1 for c in cells if ev(c, cv) < c["head"]["energy_j_p50"]) for cv in sc["curves"]}
    rng = lambda xs: "%s to %s" % (f1(min(xs)), f1(max(xs)))
    w("3. **At scale, which drafter pays depends on the share of repeated text in the context, which no trace measured.** At a repeated-4-gram "
      "share of %s the lookup's energy per task against the same cell's baseline is %s on the calibrated (power) curve and %s on the proportional "
      "(linear) curve; the draft head's is %s. The lookup beats the head on energy per task in %d of %d cells on the power curve and in %d of %d "
      "on the linear curve. With nothing repeating (share 0) the lookup costs %s energy per task in every cell; it breaks even at a share of "
      "%.2f to %.2f on the linear curve (power curve: at most %.2f). INV-03 and INV-11 hold token counts, not text, so the share is an axis, "
      "not a result." % (cen, rng([ev(c, "power") for c in cells]), rng([ev(c, "linear") for c in cells]),
                         rng([c["head"]["energy_j_p50"] for c in cells]), beat["power"], len(cells), beat["linear"], len(cells),
                         rng([c["lookup"]["power"]["0"]["energy_j_p50"] for c in cells]),
                         min(c["break_even_share"]["linear"]["energy_j_p50"] for c in cells),
                         max(c["break_even_share"]["linear"]["energy_j_p50"] for c in cells),
                         max(c["break_even_share"]["power"]["energy_j_p50"] for c in cells)))
    x10 = {cv: [c for c in cells if c["lookup_cost"][cv]["x10"]["energy_j_p50"] > 0] for cv in sc["curves"]}
    x10l = {cv: [c for c in cells if c["lookup_cost"][cv]["x10"]["latency_s_p50"] > 0] for cv in sc["curves"]}
    w("4. **The CPU search cost decides the result on the fastest chip with long contexts.** At ten times the assumed cost (1e-07 s per context "
      "token per row, serial) the lookup uses more energy per task than the baseline in %d of %d cells on the power curve and %d of %d on the linear "
      "curve (%s), and takes longer per task in %d and %d; at a tenth of the cost nothing changes sign. The assumed cost has no measurement behind it; "
      "a lookup that overlaps the GPU step or runs in parallel threads removes the effect." % (
          len(x10["power"]), len(cells), len(x10["linear"]), len(cells),
          ", ".join("%s %s %s" % (c["model"], c["system"], c["preset"]) for c in x10["power"]) or "none", len(x10l["power"]), len(x10l["linear"])))
    lg = o["respec_prediction"]["l4"]["mean"]
    w("5. **Prediction for the next L4 run (respec, version-2 prompts, share about %.2f):** energy per task %s to %s against the baseline and mean "
      "acceptance length %.2f to %.2f, the range between the two curves (`inv22_respec_prediction_2026-12-05.json`, committed before the run)."
      % (statistics.mean(r["share"] for r in o["respec_prediction"]["l4"]["repeats"].values()), f1(lg["linear"]["j_per_task_pct"]),
         f1(lg["lookup"]["j_per_task_pct"]), lg["linear"]["mean_acceptance_length"], lg["lookup"]["mean_acceptance_length"]))
    w("")
    w("## Method")
    w("")
    w("| Item | Value and how it was obtained |")
    w("|---|---|")
    w("| Mechanism modelled | vLLM's `ngram` speculative method (prompt lookup): the last 2 to 4 tokens of a request are searched for in its own earlier "
      "tokens; the tokens that followed the match are the draft; the target model verifies them in one pass. It runs on the CPU, with no draft "
      "model (vLLM docs, \"Speculative Decoding\", n-gram method; `vllm/v1/spec_decode/ngram_proposer.py`; prompt lookup decoding: Saxena 2023, "
      "github.com/apoorvumang/prompt-lookup-decoding; LLMA, Yang et al., arXiv:2304.04487) |")
    w("| Simulator option | `Speculative(drafter=\"lookup\", gamma, ngram_share, lookup_s_per_token)`; `drafter=\"head\"` (default) is the earlier model, "
      "bit-identical (golden digests of INV-02, INV-06, INV-07, INV-08 and INV-10 pass) |")
    w("| What the lookup costs | no draft compute, no draft weights, no draft KV; the verify pass is the target's, over gamma + 1 positions for every row "
      "(a row with no match would verify one position in vLLM: the simulator over-costs those rows); a CPU search of %g s per context token "
      "per row per step, serial over the rows, added to the step (ASSUMPTION, no measurement; x0.1 and x10 are run) |" % o["assumptions"]["lookup_cost_s_per_token"])
    w("| Acceptance model | `q_j(s) = s ** theta_j`: the probability that at least j drafted tokens of a step are accepted, a power of the share `s` of the "
      "context's 4-token windows that repeat an earlier window; one draw per step, positions nested; end points 0 to 0 and 1 to 1; the family "
      "is chosen for those end points, not tested on a second share |")
    w("| Calibration data | the L4 run's server log (`SpecDecoding` lines: %d lines, %d verify steps, %d of %d drafted tokens accepted = %.1f%%), pooled "
      "per-position acceptance %s; mean acceptance length %.2f pooled over steps (%.2f as the mean of the log lines) |"
      % (p["log_lines"], round(p["verify_steps"]), p["accepted"], p["drafted"], 100.0 * p["accepted"] / p["drafted"],
         ", ".join("%.3f" % q for q in p["rates"]), p["mean_acceptance_length_pooled"], p["mean_acceptance_length_line_mean"]))
    sh = cal["share"]
    w("| Calibration share | the repeated-4-gram share of the %d prompts of that run, rebuilt with the harness's own generator (version 1) and seeds, "
      "weighted by planned output tokens: %.4f (%d requests and %d output tokens, equal to the run's `requests_ok` and `output_tokens`); the "
      "model's own output is not in the prompt (not saved in the zip); Qwen2.5 tokenizer as a stand-in for the gated Llama one |"
      % (sh["requests"], sh["share_output_token_weighted"], sh["requests"], sh["output_tokens"]))
    w("| Fitted exponents | theta = %s (one per position, `ln q_j / ln s`) |" % ", ".join("%.3f" % t for t in cal["theta"]))
    w("| Simulator constants equal these inputs | %s |" % ("yes" if cal["constants_equal_inputs"] else "NO"))
    w("| Caveat on the pooled rates | the server log holds every line of the server's life, the warm-up sessions (another seed) and the two runs; the share "
      "is that of the measured sessions only |")
    w("")
    w("## 1. L4 consistency check (calibrated on the same run)")
    w("")
    w("Simulator on the datasheet L4 preset (as the committed prediction), the harness's scaled sessions, gamma %d. Baseline J per task equals the "
      "committed prediction's baseline: %s. Change from the same concurrency's baseline." % (
          GAMMA, "yes at both concurrencies" if all(r["baseline_equals_committed"] for r in l4) else "NO"))
    w("")
    w("| Quantity | Conc | Committed prediction (head, alpha 0.5) | Lookup, calibrated | Measured | Lookup minus measured |")
    w("|---|---|---|---|---|---|")
    for r in l4:
        v, m = r["variants"], r["measured"]
        w("| J per task | %d | %s | %s | %s | %+.1f points |" % (r["concurrency"], f1(v["head_alpha_0.5"]["j_per_task_pct"]), f1(v["lookup"]["j_per_task_pct"]),
                                                                  f1(m["j_per_task_pct"]), r["error_pp"]["j_per_task"]))
        w("| Tokens/s/user | %d | %s | %s | %s | %+.0f points |" % (r["concurrency"], f0(v["head_alpha_0.5"]["tokens_per_s_per_user_pct"]),
                                                                    f0(v["lookup"]["tokens_per_s_per_user_pct"]), f0(m["tokens_per_s_per_user_pct"]),
                                                                    r["error_pp"]["tokens_per_s_per_user"]))
        w("| Task latency p50 | %d | %s | %s | %s | %+.1f points |" % (r["concurrency"], f1(v["head_alpha_0.5"]["task_latency_p50_pct"]),
                                                                       f1(v["lookup"]["task_latency_p50_pct"]), f1(m["task_latency_p50_pct"]),
                                                                       r["error_pp"]["task_latency_p50"]))
    w("")
    w("Sign of the energy change: lookup %s the measurement at both concurrencies; the committed head prediction differs at both. Tokens per verify "
      "step in the simulator: %.2f (concurrency 2) and %.2f (concurrency 8), against the closed form %.2f and the log's %.2f." % (
          "agrees with" if all(r["sign_lookup"] == "agrees" for r in l4) else "does not agree with",
          l4[0]["variants"]["lookup"]["tokens_per_verify"], l4[1]["variants"]["lookup"]["tokens_per_verify"], 1 + sum(
              q for q in rates_at(sh["share_output_token_weighted"], cal["theta"])), p["mean_acceptance_length_pooled"]))
    w("")
    w("Sensitivity to the CPU search cost (the one assumed input of this check), J per task change:")
    w("")
    w("| Conc | cost 0 | x1 (%g s per token) | x10 | x100 | Measured |" % o["assumptions"]["lookup_cost_s_per_token"])
    w("|---|---|---|---|---|---|")
    for r in l4:
        v = r["variants"]
        w("| %d | %s | %s | %s | %s | %s |" % (r["concurrency"], f1(v["lookup_cost_0"]["j_per_task_pct"]), f1(v["lookup"]["j_per_task_pct"]),
                                              f1(v["lookup_cost_x10"]["j_per_task_pct"]), f1(v["lookup_cost_x100"]["j_per_task_pct"]),
                                              f1(r["measured"]["j_per_task_pct"])))
    w("")
    w("Reading. The gap the committed prediction showed (about 40 and 35 points) closes to about %.0f and %.0f points once the drafter is "
      "modelled as what it is. What this does not show: that the acceptance model transfers to another share (one share was used to fit it), "
      "that 62%% acceptance holds on real tool output, or that the forced output length (`ignore_eos`) did not raise the acceptance "
      "(the output text was not saved). The respec run measures the first of those." % (abs(c2["error_pp"]["j_per_task"]), abs(c8["error_pp"]["j_per_task"])))
    w("")
    w("## 2. At scale: the speculative lever with both drafters on the INV-06 cells")
    w("")
    w("Llama-3-8B and 70B on H100, B200 and the SRAM chip, the `agent` and `agent-measured` traces, seed 1, the INV-06 reference arrival rate, "
      "two colocated instances (INV-06's cells). Head: INV-06's lever (MTP head, gamma 3, alpha 0.7). Lookup: gamma %d, repeated-4-gram share %s "
      "unless a table says otherwise, CPU cost %g s per context token, on two acceptance curves that agree at the calibration share and differ "
      "elsewhere: `power` (`q_j = s ** theta_j`, the calibrated model, concave) and `linear` (proportional to the share; below the calibration share 0.37 the lower bracket, above it the higher; "
      "`min(1, q_j(s0) s / s0)`). One run fixes neither shape. Change from the same cell's baseline (no speculation, no other lever); negative is "
      "better for energy, latency and cost. Energy and latency are medians per task, cost is per successful task (INV-06 conventions)."
      % (GAMMA, cen, o["assumptions"]["lookup_cost_s_per_token"]))
    w("")
    w("Share %s is the median of this repository's Markdown files read as tool-result-like text (3,913-token chunks, `inv04_gpu_energy_l4.md`); "
      "Python files give 0.18, build logs and reports 0.63, the L4 run's prompts 0.37. It is a placeholder for the share of real agent "
      "context, which no file here measures." % cen)
    w("")
    w("| Model | System | Trace | Devices | Head: energy | latency | cost | Lookup, power: energy | latency | cost | Lookup, linear: energy | latency | cost | Tokens per verify: head, power, linear |")
    w("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for c in cells:
        h, k, l = c["head"], c["lookup"]["power"][cen], c["lookup"]["linear"][cen]
        w("| %s | %s | %s | %d | %s | %s | %s | %s | %s | %s | %s | %s | %s | %.2f, %.2f, %.2f |" % (
            c["model"], c["system"], c["preset"], c["devices"],
            f1(h["energy_j_p50"]), f1(h["latency_s_p50"]), f1(h["usd_per_successful_task"]),
            f1(k["energy_j_p50"]), f1(k["latency_s_p50"]), f1(k["usd_per_successful_task"]),
            f1(l["energy_j_p50"]), f1(l["latency_s_p50"]), f1(l["usd_per_successful_task"]),
            h["tokens_per_verify"], k["tokens_per_verify"], l["tokens_per_verify"]))
    w("")
    w("### Where each drafter pays, by repeated-4-gram share")
    w("")
    w("Energy per task change from the cell's baseline at each share, with the head for comparison. \"Break-even\" is the share at which the lookup's "
      "energy (or latency) per task equals the baseline's, \"beats head\" the share above which its energy per task is below the head's (linear "
      "between the runs; \"none\" when not reached by 0.63). Share 0 is the same run on both curves: nothing is accepted, so the lookup is pure cost.")
    w("")

    def sh_(x):
        return "none" if x is None else "%.2f" % x
    for cv in sc["curves"]:
        w("**Curve `%s`**" % cv)
        w("")
        w("| Model | System | Trace | " + " | ".join("share %g" % s for s in sc["shares"]) + " | Head | Break-even, energy | Break-even, latency | Beats head, energy |")
        w("|" + "---|" * (len(sc["shares"]) + 7))
        for c in cells:
            w("| %s | %s | %s | " % (c["model"], c["system"], c["preset"]) + " | ".join(f1(c["lookup"][cv]["%g" % s]["energy_j_p50"]) for s in sc["shares"]) +
              " | %s | %s | %s | %s |" % (f1(c["head"]["energy_j_p50"]), sh_(c["break_even_share"][cv]["energy_j_p50"]),
                                           sh_(c["break_even_share"][cv]["latency_s_p50"]), sh_(c["beats_head_share"][cv]["energy_j_p50"])))
        w("")
    w("### Sensitivity to the CPU search cost, at share %s" % cen)
    w("")
    w("| Model | System | Trace | Power: energy x0.1 | x1 | x10 | Power: latency x0.1 | x1 | x10 | Linear: energy x0.1 | x1 | x10 | Linear: latency x0.1 | x1 | x10 |")
    w("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for c in cells:
        row = []
        for cv in sc["curves"]:
            lc, k = c["lookup_cost"][cv], c["lookup"][cv][cen]
            row += [f1(lc["x0.1"]["energy_j_p50"]), f1(k["energy_j_p50"]), f1(lc["x10"]["energy_j_p50"]),
                    f1(lc["x0.1"]["latency_s_p50"]), f1(k["latency_s_p50"]), f1(lc["x10"]["latency_s_p50"])]
        w("| %s | %s | %s | %s |" % (c["model"], c["system"], c["preset"], " | ".join(row)))
    w("")
    w("### On top of the four other levers")
    w("")
    w("Prefix cache, adaptive tool-wait KV, chunked prefill and FP8 KV on; change from that stack when the head (INV-06's `all`) or the lookup "
      "(share %s, both curves) is added." % cen)
    w("")
    w("| Model | System | Trace | Head: energy | latency | cost | Lookup, power: energy | latency | cost | Lookup, linear: energy | latency | cost |")
    w("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for c in cells:
        h, k, l = c["stack4"]["head"], c["stack4"]["lookup"]["power"], c["stack4"]["lookup"]["linear"]
        w("| %s | %s | %s | %s |" % (c["model"], c["system"], c["preset"], " | ".join(
            f1(x[m]) for x in (h, k, l) for m in ("energy_j_p50", "latency_s_p50", "usd_per_successful_task"))))
    w("")
    w("## 3. Prediction for the next GPU run (respec preset, 3 repeats)")
    w("")
    w("Committed before that run: `inv22_respec_prediction_2026-12-05.json`. The run replays baseline, `spec_ngram` and `structured` at "
      "concurrency 8, 24 sessions, 3 repeats (seeds 8, 1008, 2008), with the version-2 prompt generator. The prediction is for the `spec_ngram` "
      "rows against the baseline of the same repeat. It uses the lookup drafter at the repeated-4-gram share of each repeat's own prompts "
      "(version-2 generator, same method as the calibration share) and the committed cost assumption. Because one run cannot say how acceptance "
      "falls with the share, the prediction is the range between the two curves (at these shares linear gives lower acceptance, power higher); it is not a point.")
    w("")
    w("| GPU (model) | Mean share of the 3 repeats | Predicted J per task, linear to power | Predicted tokens/s/user | Predicted mean acceptance length | Power curve, share x0.5 to x2: J per task | Power curve, cost x10: J per task |")
    w("|---|---|---|---|---|---|---|")
    for gpu, g in o["respec_prediction"].items():
        m = g["mean"]
        share = statistics.mean(r["share"] for r in g["repeats"].values())
        w("| %s (%s) | %.3f | %s to %s | %s to %s | %.2f to %.2f | %s to %s | %s |" % (
            gpu, g["model"], share, f1(m["linear"]["j_per_task_pct"]), f1(m["lookup"]["j_per_task_pct"]),
            f0(m["linear"]["tokens_per_s_per_user_pct"]), f0(m["lookup"]["tokens_per_s_per_user_pct"]),
            m["linear"]["mean_acceptance_length"], m["lookup"]["mean_acceptance_length"],
            f1(m["share_x0.5"]["j_per_task_pct"]), f1(m["share_x2"]["j_per_task_pct"]), f1(m["lookup_cost_x10"]["j_per_task_pct"])))
    w("")
    w("What the run can show: whether the J per task and the mean acceptance length (the `SpecDecoding` log line) land inside the range, and "
      "whether the sign holds; which curve it falls nearer to is the first measurement of how acceptance depends on the share. What it cannot "
      "separate: the share of the text from the effect of the forced output length. A mean acceptance length above the range at version-2 prompts "
      "would point to the output text (the model repeating itself under `ignore_eos`), not to the prompts.")
    w("")
    w("## Limits")
    w("")
    w("- One measured run (one repeat, 1B model, L4) fixes the acceptance curve at one share. The `power` family is an interpolation with correct end "
      "points and a steep rise at low shares (q_1 = 0.62 at a share of 0.1); the `linear` one is its opposite bracket (lower below the calibration share of 0.37, higher above it). Neither is tested at any "
      "other share. Break-even shares and the margin over the head at low shares are properties of these two shapes, not findings.")
    w("- The share of the L4 run's prompts excludes the model's own output, which a prompt-lookup drafter also matches against; the real "
      "generation text (forced to a fixed length) may repeat more or less than the prompts.")
    w("- No repeated-n-gram share was measured on real agent context. INV-03 and INV-11 carry token counts and cached shares (a different "
      "quantity: the share of a prompt that is an earlier prompt's prefix), not text. The at-scale tables are over a share axis.")
    w("- The CPU search cost is an assumption (%g s per context token per row, serial); it matters most on fast chips with long contexts (the SRAM chip "
      "rows). vLLM may overlap or parallelise it; the x0.1 and x10 rows bound that." % o["assumptions"]["lookup_cost_s_per_token"])
    w("- Every simulated row verifies gamma + 1 positions even when the lookup found no match; vLLM verifies one. At small batch on a memory-bound "
      "GPU the difference is small; on a compute-bound chip it overstates the cost of low shares.")
    w("- Board power only for the measured run; the simulator's energy is board-side as well. CPU energy of the lookup is not counted.")
    steps = [(a - b, c, cv) for c in cells for cv in sc["curves"] for a, b in zip(
        [c["lookup"][cv]["%g" % s]["energy_j_p50"] for s in sc["shares"]], [c["lookup"][cv]["%g" % s]["energy_j_p50"] for s in sc["shares"]][1:])]
    bad = [x for x in steps if x[0] < 0]
    w("- The at-scale runs are one seed (1), one arrival rate, two colocated instances; no run-to-run spread. The effect of that noise is visible: "
      "energy per task rises with the share in %d of %d steps between neighbouring shares by at most %.1f points (a median over 16 to 24 tasks "
      "and different acceptance draws), so differences of a point or two between rows are not results." % (
          len(bad), len(steps), max(-x[0] for x in bad) if bad else 0.0))
    w("")
    return "\n".join(L) + "\n"


def prediction_file(o, raw):
    """The dated prediction for the respec run: rows for `spec_ngram` at concurrency 8, per GPU and repeat, plus the mean."""
    r = o["respec_prediction"]
    rows = []
    for gpu, g in r.items():
        for rep, e in g["repeats"].items():
            rows.append({"gpu": gpu, "sweep_preset": "respec", "concurrency": RESPEC_CONC, "config": "spec_ngram", "repeat": int(rep), "seed": e["seed"],
                         "prompt_share_repeated_4gram": e["share"], "baseline_j_per_task_pred": e["baseline_j_per_task"],
                         "pred_delta_pct_power_curve": {k: e["lookup"][k] for k in ("j_per_task_pct", "tokens_per_s_per_user_pct", "task_latency_p50_pct")},
                         "pred_delta_pct_linear_curve": {k: e["linear"][k] for k in ("j_per_task_pct", "tokens_per_s_per_user_pct", "task_latency_p50_pct")},
                         "pred_range_j_per_task_pct": [e["linear"]["j_per_task_pct"], e["lookup"]["j_per_task_pct"]],
                         "pred_power_curve_share_x0.5_to_x2_j_per_task_pct": [e["share_x0.5"]["j_per_task_pct"], e["share_x2"]["j_per_task_pct"]],
                         "pred_cost_x10_delta_j_per_task_pct": e["lookup_cost_x10"]["j_per_task_pct"],
                         "pred_mean_acceptance_length_range": [e["linear"]["mean_acceptance_length"], e["lookup"]["mean_acceptance_length"]],
                         "pred_position_acceptance_rates_power_curve": e["predicted_position_rates"],
                         "pred_position_acceptance_rates_linear_curve": e["linear_position_rates"]})
    return {"schema": "inv22_respec_prediction_v1", "date": "2026-12-05", "simulator_commit": o["simulator_commit"],
            "committed_before_any_respec_run": True,
            "rung": "R4 (simulator, prompt-lookup drafter calibrated on the first L4 run at one share); no data of the respec run was used",
            "model": ("Speculative(drafter=\"lookup\", gamma 4, share = repeated-4-gram share of each repeat's version-2 prompts); acceptance "
                      "q_j(s) = s ** theta_j fitted to the 4 Dec 2026 L4 run (inv22_ngram_drafter.json, calibration); CPU search 1e-8 s per "
                      "context token per row (assumption)"),
            "what_to_compare": ["delta of J per task of spec_ngram against baseline, same repeat, concurrency 8",
                                "mean acceptance length and per-position acceptance rates in the spec_ngram server log (`SpecDecoding` lines)",
                                "tokens/s/user and task latency p50 change"],
            "range": "between the linear (lower) and power (upper) acceptance curves at each repeat's measured share; not a confidence interval, and the truth may lie outside it",
            "not_predicted": "the effect of the forced output length (ignore_eos) on acceptance; structured output; any other lever",
            "workload": {"trace_class": "interactive", "prompt_generator": 2, "sessions_per_run": 24, "repeats": 3,
                         "seed": "1000 * repeat + 8", "tool_wait_cap_s": 5.0},
            "gpus": {k: {"model": v["model"], "sim_model": v["sim_model"]} for k, v in r.items()},
            "mean_over_repeats": {k: v["mean"] for k, v in r.items()}, "rows": rows,
            "earlier_predictions_untouched": ["inv06_gpu_predictions.json (committed 4 Dec 2026, simulator e963e96)"]}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--simulate", action="store_true")
    ap.add_argument("--sim-dir")
    ap.add_argument("--tokenizer-json")
    ap.add_argument("--scale-json")
    a = ap.parse_args(argv)
    if a.simulate:
        sys.path.insert(0, os.path.join(a.sim_dir, "src"))
        raw = simulate_all(os.path.abspath(a.sim_dir), a.tokenizer_json, a.scale_json)
    else:
        raw = json.load(open(RAW))
    o = build(raw)
    json.dump(o, open(OUT_JSON, "w"), indent=1, sort_keys=True)
    open(OUT_JSON, "a").write("\n")
    open(OUT_MD, "w").write(render(o))
    if a.simulate:
        json.dump(prediction_file(o, raw), open(PREDICTION, "w"), indent=1, sort_keys=True)
        open(PREDICTION, "a").write("\n")
        print("wrote", PREDICTION)
    print("wrote", OUT_JSON, OUT_MD)


if __name__ == "__main__":
    main()
