#!/usr/bin/env python3
"""The simulator's predictions for the rented DGX Spark (GB10) run, written BEFORE any run (INV-26, R4).

    <simulator .venv>/bin/python scripts/gpu_power/predict_gb10.py --sim-dir ../Disaggregated_Inference_Sim \
        --out results/investigation/inv26_gb10_prediction_2026-12-05.json

Same pattern as ``predict.py`` (INV-06): one simulator run of the harness's own scaled agent sessions (``loadgen.scaled_params`` /
``build_sessions``, the same seeds, step cap, tool-wait cap and token caps as the harness defaults), a closed loop of ``concurrency``
session threads, on the DATASHEET preset ``gb10`` of the simulator (``hardware.GB10``: NVIDIA's public 128 GB LPDDR5x at 273 GB/s and
GB10 TDP 140 W; the compute rates and the static power are assumptions, marked in the preset). No fitted device model is used and no
measured Spark data exists: the numbers are the model's, to be scored against the run (kind (a) of the confirmation loop).

Cells. Llama-3.1-8B-Instruct at concurrency 1, 4, 8 and 16, in BF16 and with FP8 weights (vLLM ``--quantization fp8``), each with the
harness's ``baseline`` and ``prefix_cache`` configurations, at the harness's default maximum context of 32,768 tokens for a 30 GB or
larger device (``common.MODEL_TABLE``; the author's interactive trace class scaled so a session ends at 60% of it, about 19,700
tokens). One 70B cell family: Llama-3.1-70B-Instruct with FP8 weights and FP8 KV cache (70.6 GB of weights; 4-bit would leave more
KV room but the harness has no 4-bit path), maximum context 16,384, concurrency 1, 4 and 8.

Per cell: tokens/s per user (mean of 1/TPOT), tokens/s total (output tokens over the whole window, tool waits included), J per task
(static power over the window plus dynamic energy; the whole SoC as the simulator models it, not the GPU-only reading), task latency
p50, the KV capacity in sessions (the pool left after the weights, at the planned mean session length and at the full model length),
the idle power share (static energy over total) and the expected binding limit. Binding limit: the larger of the memory time and the
compute time of one decode step at the cell's concurrency and mean context (bandwidth against compute, arithmetic on the preset), unless
the KV pool holds fewer sessions than the concurrency (then KV capacity).

Not predicted: run-to-run spread, warm-up, tokeniser and network time (localhost), thermal throttling of a 140 W part, and the CPU
side of the SoC (vLLM's host work shares the same LPDDR5x and is not in the simulator).
"""
import argparse
import json
import os
import statistics
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common  # noqa: E402
import loadgen  # noqa: E402
import predict as p06  # noqa: E402

SCHEMA = "inv26_gb10_prediction_v1"
CONC_8B = (1, 4, 8, 16)
CONC_70B = (1, 4, 8)
VLLM_MEM_UTIL = 0.80          # ASSUMPTION: --gpu-memory-utilization for the unified pool (the CPU and the OS share the 128 GB)
ACT_GB = {"llama3-8b": 3.0, "llama3-70b": 6.0}      # ASSUMPTION: activation, CUDA graph and runtime reserve out of the pool
CELLS = [  # (id, sim model, weights, max_model_len, concurrencies, configs)
    ("8b-bf16", "llama3-8b", "bf16", 32768, CONC_8B, ("baseline", "prefix_cache")),
    ("8b-fp8", "llama3-8b", "fp8", 32768, CONC_8B, ("baseline", "prefix_cache")),
    ("70b-fp8", "llama3-70b", "fp8", 16384, CONC_70B, ("kv_fp8",)),
]
METRICS = ("task_latency_p50_s", "tokens_per_s_per_user", "tokens_per_s_total", "j_per_task", "idle_power_share", "kv_capacity_sessions")


def device():
    from dataclasses import replace
    from disagg_sim.hardware import GB10
    return replace(GB10, mem_capacity=GB10.mem_capacity * VLLM_MEM_UTIL / 0.9)     # the simulator uses 90% of it: the harness's 0.80


def model_of(sim_model, weights):
    from dataclasses import replace
    from disagg_sim.hardware import MODELS
    m = MODELS[sim_model]
    return replace(m, weight_bytes=1.0) if weights == "fp8" else m


def lever_of(name):
    for lev in common.lever_plan("levers"):
        if lev.name == name:
            return lev
    raise ValueError(name)


def kv_capacity(model, kv_fp8, max_len, mean_ctx, sim_model):
    dev = device()
    w_bytes = _weight_bytes(model)
    pool = dev.mem_capacity * 0.9 - w_bytes - ACT_GB[sim_model] * 1e9
    per_tok = model.kv_bytes_per_token * (0.5 if kv_fp8 else 1.0)
    return {"pool_gb": round(pool / 1e9, 1), "kv_bytes_per_token": per_tok, "tokens": int(pool // per_tok),
            "sessions_at_mean_context": round(pool / (per_tok * mean_ctx), 1), "sessions_at_max_len": round(pool / (per_tok * max_len), 1)}


def _weight_bytes(model):
    per_layer = model.params_per_layer
    params = model.n_layers * per_layer + 2 * model.vocab * model.d_model
    return params * model.weight_bytes


def decode_step_limit(model, conc, mean_ctx, kv_fp8, dev, compute_fp8):
    """Memory time against compute time of one decode step (batch = conc) on the preset: which is larger."""
    w = _weight_bytes(model)
    kv = conc * mean_ctx * model.kv_bytes_per_token * (0.5 if kv_fp8 else 1.0)
    t_mem = (w + kv) / (dev.mem_bw * dev.bw_eff)
    params = w / model.weight_bytes
    rate = dev.peak_flops * dev.flops_eff * (dev.format_speedup("fp8") if compute_fp8 else 1.0)
    t_cmp = 2 * params * conc / rate
    return t_mem, t_cmp


def simulate_cell(sim_model, weights, lev, conc, max_len, defaults):
    from dataclasses import replace
    from disagg_sim.agent_metrics import task_table
    from disagg_sim.metrics import summarise
    from disagg_sim.sim import SimConfig, simulate
    params, info = loadgen.scaled_params(loadgen.load_fit(defaults["trace_class"]), max_len, max_steps=defaults["max_steps"],
                                         max_output=defaults["max_output"])
    n_sessions = max(4, min(common.SWEEP_PRESETS["gb10"]["sessions_per_run"], 3 * conc))
    sessions = loadgen.build_sessions(params, n_sessions, conc)
    tasks = p06.sim_tasks(sessions, defaults["max_steps"], defaults["wait_cap_s"], max_len)
    fp8 = weights == "fp8"
    cfg = SimConfig(model=model_of(sim_model, weights), device=device(), devices_per_instance=1, mode="colocated", n_colocated=1,
                    kv_policy="paged", max_decode_batch=max(CONC_8B), sample_dt=10.0,
                    batch_policy="chunked" if lev.chunked_prefill else "prefill-priority",
                    max_num_batched_tokens=2048 if lev.chunked_prefill else max(8192, max_len),
                    prefix_caching=lev.prefix_caching, kv_format="fp8" if lev.kv_fp8 else "bf16",
                    weight_format="fp8" if fp8 else "bf16", compute_format="fp8" if fp8 else "bf16")
    res = simulate(cfg, p06.closed_loop(tasks, conc, conc))
    rows = task_table(res, p_parse=0.0)
    m = summarise(res)
    toks = sum(r.output_len for r in res.requests if r.finish is not None)
    tp = [1.0 / r.tpot for r in res.requests if r.finish is not None and r.tpot]
    lat = sorted(x["latency_s"] for x in rows)
    ctxs = [r.prompt_len + r.output_len for r in res.requests if r.finish is not None]
    return {"sessions": len(tasks), "sessions_finished": len(rows), "rejected": len(res.rejected), "window_s": res.horizon,
            "task_latency_p50_s": statistics.median(lat) if lat else None,
            "tokens_per_s_per_user": statistics.mean(tp) if tp else None,
            "tokens_per_s_total": toks / res.horizon if res.horizon else None,
            "j_per_task": m["energy"]["total_J"] / max(1, len(rows)),
            "idle_power_share": m["energy"]["breakdown"]["static"], "scale": info["scale"],
            "mean_context_tokens": statistics.mean(ctxs) if ctxs else None, "max_context_tokens": max(ctxs) if ctxs else None}


def predict(sim_dir=None):
    defaults = p06.harness_defaults()
    dev = device()
    rows = []
    for cell_id, sim_model, weights, max_len, concs, configs in CELLS:
        model = model_of(sim_model, weights)
        for cfg_name in configs:
            lev = lever_of(cfg_name)
            for conc in concs:
                r = simulate_cell(sim_model, weights, lev, conc, max_len, defaults)
                mean_ctx = r["mean_context_tokens"] or 0.6 * max_len
                kv = kv_capacity(model, lev.kv_fp8, max_len, mean_ctx, sim_model)
                t_mem, t_cmp = decode_step_limit(model, conc, mean_ctx, lev.kv_fp8, dev, weights == "fp8")
                limit = "KV capacity" if kv["sessions_at_mean_context"] < conc else ("memory bandwidth" if t_mem >= t_cmp else "compute")
                r["kv_capacity_sessions"] = kv["sessions_at_mean_context"]
                rows.append({"cell": cell_id, "model": sim_model, "weights": weights, "max_model_len": max_len, "config": cfg_name,
                             "concurrency": conc, "pred": {k: r[k] for k in METRICS}, "kv": kv,
                             "decode_step_s": {"memory": t_mem, "compute": t_cmp}, "expected_binding_limit": limit,
                             "sessions": r["sessions"], "sessions_finished": r["sessions_finished"], "window_s": r["window_s"],
                             "rejected": r["rejected"], "mean_context_tokens": r["mean_context_tokens"], "scale": r["scale"]})
    commit = ""
    if sim_dir:
        commit = subprocess.run(["git", "-C", sim_dir, "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    return {"schema": SCHEMA, "generated": time.strftime("%Y-%m-%d"), "simulator_commit": commit,
            "rung": "R4 (simulator) on the DATASHEET preset gb10, uncalibrated: kind (a) of the confirmation loop; no measured Spark data was used",
            "committed_before_any_gpu_run": True,
            "device": {"preset": "gb10", "source": "NVIDIA DGX Spark page, read 5 Dec 2026: 128 GB LPDDR5x unified, 256-bit, 273 GB/s, GB10 TDP 140 W, "
                       "'up to 1 PFLOP FP4' with sparsity", "memory_gb": 128, "bandwidth_gb_s": 273, "tdp_w": dev.tdp_w,
                       "bf16_tflops_assumed": dev.peak_flops / 1e12, "fp8_tflops_assumed": dev.peak_flops * 2 / 1e12,
                       "static_w_assumed": dev.idle_w, "pj_per_flop_assumed": dev.pj_per_flop, "pj_per_byte_assumed": dev.pj_per_byte,
                       "vllm_gpu_memory_utilization_assumed": VLLM_MEM_UTIL},
            "workload": {**defaults, "closed_loop": "concurrency session threads; session j + C starts when session j ends",
                         "sessions_per_run": "max(4, min(48, 3 x concurrency)), seed = concurrency (repeat 0)",
                         "context": "interactive class scaled so a session ends near 60% of max_model_len"},
            "metrics": list(METRICS),
            "assumptions": [
                "BF16 compute 125 TFLOP/s and FP8 250 TFLOP/s dense: derived from the public 1 PFLOP FP4 (sparse) figure by halving for dense and stepping by 2 per format (ASSUMPTION; NVIDIA lists no FP8 or BF16 rate)",
                "static power 25 W for the whole SoC (ASSUMPTION, range 15 to 40); J per task and the idle share follow it directly, and the measured GPU-only NVML reading may not include the CPU side",
                "FP8 weights: vLLM --quantization fp8; the simulator takes 1 byte per weight and FP8 compute; if the Spark runs weight-only FP8 the compute time rises but the bandwidth-bound cells do not change",
                "memory pool: vLLM --gpu-memory-utilization 0.80 of the 128 GB (ASSUMPTION), minus weights and an activation reserve of 3 GB (8B) or 6 GB (70B)",
                "the 70B cell uses FP8 weights; a 4-bit model is not in the harness",
                "no warm-up phase, no network or tokenisation time, tool waits are the capped means the harness replays",
                "no thermal or power throttling; one repeat, no run-to-run spread is predicted"],
            "rows": rows}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim-dir", default=os.path.abspath(os.path.join(HERE, "..", "..", "..", "Disaggregated_Inference_Sim")))
    ap.add_argument("--out", default=os.path.join(HERE, "..", "..", "results", "investigation",
                                                  "inv26_gb10_prediction_" + time.strftime("%Y-%m-%d") + ".json"))
    a = ap.parse_args(argv)
    sys.path.insert(0, os.path.join(a.sim_dir, "src"))
    res = predict(a.sim_dir)
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)
    print("wrote", a.out, len(res["rows"]), "rows")


if __name__ == "__main__":
    main()
