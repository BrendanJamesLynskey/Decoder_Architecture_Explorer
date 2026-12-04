#!/usr/bin/env python3
"""The simulator's predictions for the GPU sweep, written BEFORE any GPU run (INV-06).

    <simulator .venv>/bin/python scripts/gpu_power/predict.py --sim-dir ../Disaggregated_Inference_Sim \
        --out results/investigation/inv06_gpu_predictions.json

For each GPU of the plan (T4, L4, A100 40 GB, H100), each configuration of ``common.lever_plan`` and each concurrency of the sweep
presets, one simulator run of the harness's own scaled agent sessions (``loadgen.scaled_params`` / ``build_sessions``, the same
seeds, the same step cap, tool-wait cap and token caps as ``harness.py``'s defaults), a closed loop of ``concurrency`` session
threads, on the DATASHEET preset of the GPU. No fitted device model is used (INV-07's ``--device-model``): these are the
uncalibrated predictions, kind (a) of docs/investigation.md's confirmation loop, so comparing them with the measurement is a test of
the model, not a fit. Commit this file before any GPU run; ``analyse.py`` reads it and reports predicted against measured.

What is predicted, per row: task (session) latency p50, mean tokens/s/user (mean of 1/TPOT over steps), tokens/s/GPU (output tokens
over the whole window, tool waits included) and energy per task (static power over the window plus dynamic energy), each as a value
and as a change from the same GPU's baseline at the same concurrency.

Where the simulator cannot predict a lever, the row says so instead of carrying a number: ``structured`` is a NULL prediction (the
simulator has no mask-cost model: its predicted change is exactly 0, so the measured change IS the error); ``kv_fp8`` on a GPU below
compute capability 8.0 is skipped (the harness skips it too); n-gram speculation uses the simulator's one-layer ``mtp`` drafter as a
near-free stand-in with an ASSUMED acceptance rate (0.5, range 0.3 to 0.7; nothing here measures n-gram acceptance on tool-output
text); the closed loop is exact for the thread count but the harness's tool waits are lognormal and the simulator replays the same
capped waits (no draw), and the warm-up phase (its prefix-cache warming) is not simulated.
"""
import argparse
import json
import os
import statistics
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common  # noqa: E402
import loadgen  # noqa: E402

SCHEMA = "inv06_gpu_predictions_v1"
# plan GPU -> (simulator preset, compute capability, HF token assumed present so the gated Llama is used)
GPUS = {"t4": ("t4", 7.5), "l4": ("l4", 8.9), "a100-40g": ("a100-40g", 8.0), "h100": ("h100", 9.0)}
ALPHA_NGRAM = 0.5                 # ASSUMPTION: acceptance per drafted n-gram token on tool-output-like text
ALPHA_RANGE = (0.3, 0.7)
GAMMA = 4                         # --speculative-config num_speculative_tokens (common.server_cmd)
METRICS = ("task_latency_p50_s", "tokens_per_s_per_user", "tokens_per_s_per_gpu", "j_per_task")


def harness_defaults():
    """The harness's argparse defaults for the workload (kept in common so the predictions and the sweep cannot drift)."""
    return {"trace_class": common.TRACE_CLASS, "max_steps": common.MAX_STEPS, "max_output": common.MAX_OUTPUT,
            "wait_cap_s": common.WAIT_CAP_S}


def sim_tasks(sessions, max_steps, wait_cap_s, max_model_len):
    """The harness's sessions as simulator tasks: the step cap, the tool-wait cap (and no wait after a session's last step) and the
    context stop of ``loadgen.run_session`` (a step whose prompt plus output would reach the model length ends the session)."""
    out = []
    for t in sessions:
        steps, ctx = [], t["shared_prefix_tokens"]
        for k, st in enumerate(t["steps"][:max_steps]):
            prompt = ctx + st["new_input_tokens"]
            if prompt + st["output_tokens"] >= max_model_len:
                break
            steps.append(dict(st, tool_wait_ms=min(st["tool_wait_ms"], wait_cap_s * 1000)))
            ctx = prompt + st["output_tokens"]
        if steps:
            steps[-1] = dict(steps[-1], tool_wait_ms=0.0)
            out.append(dict(t, steps=steps))
    return out


def closed_loop(tasks, concurrency, seed):
    """Simulator requests for ``tasks`` replayed by ``concurrency`` session threads: the first ``concurrency`` sessions start at 0 and
    session j + concurrency starts the moment session j ends (the same chain the harness's thread pool makes)."""
    from disagg_sim.workload import agent_sessions
    reqs = agent_sessions(tasks, 1.0, len(tasks), seed)
    # agent_sessions cycles the parents in order, so session i is tasks[i]
    first, last = {}, {}
    for r in reqs:
        if r.agent == 0:
            first.setdefault(r.task, r)
            last[r.task] = r
    for sid in sorted(first):
        f = first[sid]
        f.arrival = 0.0
        if sid >= concurrency:
            f.after, f.think = last[sid - concurrency].rid, 0.0
    return reqs


def simulate_one(gpu, sim_model, max_len, lev, conc, n_sessions, preset_cfg, defaults, alpha=ALPHA_NGRAM):
    from dataclasses import replace
    from disagg_sim.agent_metrics import task_table
    from disagg_sim.hardware import DEVICE_PRESETS, MODELS
    from disagg_sim.metrics import summarise
    from disagg_sim.sim import SimConfig, simulate
    from disagg_sim.speculative import Speculative
    params, info = loadgen.scaled_params(loadgen.load_fit(defaults["trace_class"]), max_len, max_steps=defaults["max_steps"],
                                         max_output=defaults["max_output"])
    seed = conc                                           # harness: seed = 1000 * repeat + concurrency, repeat 0
    sessions = loadgen.build_sessions(params, n_sessions, seed)
    tasks = sim_tasks(sessions, defaults["max_steps"], defaults["wait_cap_s"], max_len)
    cfg = SimConfig(model=MODELS[sim_model], device=DEVICE_PRESETS[gpu], devices_per_instance=1, mode="colocated", n_colocated=1,
                    kv_policy="paged", max_decode_batch=max(preset_cfg["concurrency"]), sample_dt=10.0,
                    batch_policy="chunked" if lev.chunked_prefill else "prefill-priority",
                    max_num_batched_tokens=2048 if lev.chunked_prefill else max(8192, max_len),
                    prefix_caching=lev.prefix_caching, kv_format="fp8" if lev.kv_fp8 else "bf16",
                    speculative=Speculative("mtp", GAMMA, alpha) if lev.spec_ngram else None)
    res = simulate(cfg, closed_loop(tasks, conc, seed))
    rows = task_table(res, p_parse=0.0)
    m = summarise(res)
    toks = sum(r.output_len for r in res.requests if r.finish is not None)
    tp = [1.0 / r.tpot for r in res.requests if r.finish is not None and r.tpot]
    lat = sorted(x["latency_s"] for x in rows)
    return {"sessions": len(tasks), "sessions_finished": len(rows), "rejected": len(res.rejected), "window_s": res.horizon,
            "task_latency_p50_s": statistics.median(lat) if lat else None,
            "tokens_per_s_per_user": statistics.mean(tp) if tp else None,
            "tokens_per_s_per_gpu": toks / res.horizon if res.horizon else None,
            "j_per_task": m["energy"]["total_J"] / max(1, len(rows)),
            "scale": info["scale"]}


def predict(sim_dir=None, presets=("colab", "full"), gpus=None, quick=False):
    import subprocess
    out_rows, plan_gpus = [], {}
    defaults = harness_defaults()
    for key in (gpus or GPUS):
        sim_key, cc = GPUS[key]
        from disagg_sim.hardware import DEVICE_PRESETS
        mem_gb = DEVICE_PRESETS[sim_key].mem_capacity / 1e9
        choice = common.pick_model(mem_gb, cc, True)
        plan_gpus[key] = {"sim_device": sim_key, "device": DEVICE_PRESETS[sim_key].name, "memory_gb": round(mem_gb, 1),
                          "compute_capability": cc, "model": choice["model"], "sim_model": choice["sim_model"],
                          "dtype": choice["dtype"], "max_model_len": choice["max_model_len"]}
        for pname in presets:
            pcfg = common.SWEEP_PRESETS[pname]
            for conc in pcfg["concurrency"]:
                n_sessions = max(4, min(pcfg["sessions_per_run"], 3 * conc))
                base = None
                for lev in common.lever_plan("levers"):
                    row = {"gpu": key, "sweep_preset": pname, "concurrency": conc, "config": lev.name, "levers": lev.to_dict()}
                    if lev.kv_fp8 and cc < 8.0:
                        row["skipped"] = "kv_fp8 needs compute capability 8.0 or later (the harness skips it on this GPU)"
                        out_rows.append(row)
                        continue
                    alphas = [ALPHA_NGRAM] if not lev.spec_ngram else [ALPHA_NGRAM, *ALPHA_RANGE]
                    for alpha in alphas:
                        r = simulate_one(sim_key, choice["sim_model"], choice["max_model_len"], lev, conc, n_sessions, pcfg,
                                         defaults, alpha)
                        if lev.name == "baseline":
                            base = r
                        rr = dict(row, **({"alpha_assumption": alpha} if lev.spec_ngram else {}))
                        rr["pred"] = {k: r[k] for k in METRICS}
                        rr["sessions"], rr["window_s"], rr["rejected"] = r["sessions"], r["window_s"], r["rejected"]
                        if base is not None:
                            rr["delta_pct"] = {k: (100.0 * (r[k] - base[k]) / base[k] if r[k] is not None and base[k] else None)
                                               for k in METRICS}
                        if lev.structured:
                            rr["note"] = ("NULL prediction: the simulator has no constrained-decoding (mask) cost, so the change "
                                          "attributable to `structured` alone is exactly 0; the measured change is the model's "
                                          "error" + (" for this lever" if lev.name == "structured" else
                                                     ", and the other levers' predictions apply to the rest"))
                        if lev.spec_ngram:
                            rr["note"] = ("n-gram speculation: the simulator's one-layer `mtp` drafter stands in for a near-free "
                                          "drafter, gamma 4, acceptance %.1f is an ASSUMPTION (range %.1f to %.1f rows)" %
                                          (alpha, *ALPHA_RANGE))
                        out_rows.append(rr)
    commit = ""
    if sim_dir:
        commit = subprocess.run(["git", "-C", sim_dir, "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    return {"schema": SCHEMA, "generated": time.strftime("%Y-%m-%d"), "simulator_commit": commit,
            "rung": "R4 (simulator) on DATASHEET presets, uncalibrated: kind (a) of the confirmation loop; no measured data was used",
            "committed_before_any_gpu_run": True,
            "workload": {**defaults, "closed_loop": "concurrency session threads; session j + C starts when session j ends",
                         "sessions_per_run": "max(4, min(preset cap, 3 x concurrency)), seed = concurrency (repeat 0)"},
            "gpus": plan_gpus, "metrics": list(METRICS),
            "assumptions": [
                "n-gram speculative acceptance %.1f per drafted token (range %.1f to %.1f): ASSUMPTION" % (ALPHA_NGRAM, *ALPHA_RANGE),
                "the drafter is the simulator's one-layer `mtp` draft, a stand-in for a near-free n-gram drafter",
                "`structured` has no simulator model: null prediction (0 change)",
                "datasheet power: idle_w, pj/FLOP and pj/byte of the presets are illustrative (README), the T4 and L4 ones most of all",
                "no warm-up phase, no network or tokenisation time, tool waits are the capped means the harness replays",
                "one repeat, no run-to-run spread is predicted"],
            "rows": out_rows}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim-dir", default=os.path.abspath(os.path.join(HERE, "..", "..", "..", "Disaggregated_Inference_Sim")))
    ap.add_argument("--out", default=os.path.join(HERE, "..", "..", "results", "investigation", "inv06_gpu_predictions.json"))
    ap.add_argument("--gpus", nargs="+", choices=sorted(GPUS))
    ap.add_argument("--presets", nargs="+", default=["colab", "full"])
    a = ap.parse_args(argv)
    sys.path.insert(0, os.path.join(a.sim_dir, "src"))
    res = predict(a.sim_dir, a.presets, a.gpus)
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)
    print("wrote", a.out, len(res["rows"]), "rows")


if __name__ == "__main__":
    main()
