#!/usr/bin/env python3
"""Shared definitions of the device-calibration suite (INV-07): the results-zip format, the benchmark plans, the
efficiency-curve forms and their evaluation.

Nothing here needs a GPU, torch or vLLM. bench.py measures, synth.py makes a synthetic zip from known curves for the
tests, fit.py fits. The curve forms are the ones Disaggregated_Inference_Sim/src/disagg_sim/fitted.py evaluates.

Results zip (schema "device_bench_v1"):
    env.json         GPU, driver, CUDA, torch, vLLM, attention kernel, clocks, MIG state, mode, plan, skipped list
    points.jsonl     one JSON object per measurement, see POINT below
    power/*.csv      raw NVML logs (INV-04 logger columns), where a real run made them
POINT: {"bench", "params": {...}, "rep", "time_s" (per iteration), "iters", "bytes" (moved per iteration),
        "flops" (per iteration), "power_w", "energy_j" (over the timed window), "energy_method", "window_s"}
Benchmarks: membw_stream, membw_gather, matmul, attn_decode, attn_prefill, host_copy, engine_step, power_idle, power_util.
"""
import math

SCHEMA_BENCH = "device_bench_v1"
SCHEMA_FIT = "device_fit_v1"

# Llama-3.1-8B shapes (the simulator's llama3-8b): grouped-query attention with 32 query and 8 KV heads of 128.
N_HEADS, N_KV_HEADS, HEAD_DIM = 32, 8, 128
KV_BYTES_PER_TOKEN_PER_LAYER = 2 * N_KV_HEADS * HEAD_DIM * 2        # K and V, bf16
BLOCK_TOKENS = 16                                                    # vLLM's default KV block
BLOCK_BYTES = BLOCK_TOKENS * KV_BYTES_PER_TOKEN_PER_LAYER            # one layer's block: 64 KiB

MATMUL_SHAPES = [(1024, 1024), (4096, 4096), (6144, 4096), (14336, 4096), (4096, 14336), (8192, 8192), (28672, 8192)]   # (N, K)
M_GRID = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192]
POWER_KINDS = ("matmul", "stream", "decode")
HOST_DIRS = (("h2d", True), ("h2d", False), ("d2h", True), ("d2h", False))        # (direction, pinned)

# Plan parameters. min_time_s: each timed window runs for at least this long (so the power window is meaningful);
# repeats: independent windows per point; idle_s: the idle states; duty_s: each duty-cycled power window.
MODES = {
    "quick": {"min_time_s": 0.15, "repeats": 1, "idle_s": 8.0, "duty_s": 4.0, "duties": [0.25, 1.0],
              "stream_k": [14, 18, 22, 26], "gather_k": [0, 4, 8, 12],
              "m": [1, 16, 256, 2048], "shapes": [(4096, 4096), (14336, 4096)],
              "decode_batch": [1, 16], "decode_ctx": [128, 2048], "prefill_seq": [256, 2048], "prefill_batch": [1],
              "host_k": [16, 20, 24], "engine_batch": [1, 8], "engine_ctx": [128, 1024], "engine_steps": 16,
              "fp8": True},
    "full": {"min_time_s": 1.0, "repeats": 5, "idle_s": 60.0, "duty_s": 15.0, "duties": [0.1, 0.25, 0.5, 0.75, 1.0],
             "stream_k": list(range(12, 33)), "gather_k": list(range(0, 15)),
             "m": M_GRID, "shapes": MATMUL_SHAPES,
             "decode_batch": [1, 4, 16, 64, 256], "decode_ctx": [128, 512, 2048, 8192, 32768],
             "prefill_seq": [128, 512, 2048, 8192, 32768], "prefill_batch": [1, 4],
             "host_k": list(range(16, 31)), "engine_batch": [1, 2, 4, 8, 16, 32, 64, 128, 256],
             "engine_ctx": [128, 1024, 4096, 16384], "engine_steps": 48, "fp8": True},
}
ENGINE_TOKEN_CAP = 262144          # skip engine points whose B x ctx exceeds this (prefill time, KV memory)
ENGINE_MODEL_LOAD_MIN = {"quick": 2.0, "full": 5.0}     # vLLM start-up estimate, minutes, per model loaded
ENGINE_POINT_S = {"quick": 6.0, "full": 20.0}           # estimate per engine point, seconds
SETUP_MIN = {"quick": 3.0, "full": 10.0}                # context creation, allocations, the tiny-model overhead run


def plan_points(mode):
    """The microbenchmark points of a mode (no GPU needed): a list of {"bench", "params"} in run order. The power states
    and the engine sweep are separate steps of bench.py; see plan_summary."""
    c = MODES[mode]
    pts = []
    for k in c["stream_k"]:
        pts.append({"bench": "membw_stream", "params": {"buffer_bytes": 2 ** k}})
    for k in c["gather_k"]:
        for pattern in ("random", "sequential"):
            pts.append({"bench": "membw_gather", "params": {"blocks": 2 ** k, "block_bytes": BLOCK_BYTES, "pattern": pattern}})
    for dtype in ("bf16", "fp8") if c["fp8"] else ("bf16",):
        for n, k in c["shapes"]:
            for m in c["m"]:
                pts.append({"bench": "matmul", "params": {"m": m, "n": n, "k": k, "dtype": dtype}})
    for b in c["decode_batch"]:
        for ctx in c["decode_ctx"]:
            pts.append({"bench": "attn_decode", "params": {"batch": b, "ctx": ctx}})
    for b in c["prefill_batch"]:
        for s in c["prefill_seq"]:
            pts.append({"bench": "attn_prefill", "params": {"batch": b, "seq": s}})
    for direction, pinned in HOST_DIRS:
        for k in c["host_k"]:
            pts.append({"bench": "host_copy", "params": {"bytes": 2 ** k, "direction": direction, "pinned": pinned}})
    return pts


def engine_points(mode):
    c = MODES[mode]
    return [{"bench": "engine_step", "params": {"batch": b, "ctx": x, "steps": c["engine_steps"]}}
            for b in c["engine_batch"] for x in c["engine_ctx"] if b * x <= ENGINE_TOKEN_CAP]


def plan_summary(mode):
    """Run-time estimate of a mode, in minutes, by step. These are PLANNING ESTIMATES from the plan, not measurements:
    each microbenchmark window runs min_time_s plus about 0.3 s of set-up and warm-up; the engine figures are assumptions.
    The Colab quick run prints its own measured time, which checks the per-window part."""
    c = MODES[mode]
    pts = plan_points(mode)
    by = {}
    for p in pts:
        by[p["bench"]] = by.get(p["bench"], 0) + 1
    per_window = c["min_time_s"] + 0.3
    rows = [(b, n, n * c["repeats"] * per_window / 60.0) for b, n in sorted(by.items())]
    n_util = len(POWER_KINDS) * len(c["duties"])
    rows.append(("power_idle (unloaded, allocated)", 2, 2 * (c["idle_s"] + 10.0) / 60.0))
    rows.append(("power_util (duty-cycled)", n_util, n_util * (c["duty_s"] + 1.0) / 60.0))
    ne = len(engine_points(mode))
    rows.append(("engine_step (vLLM, 8B-class model, 2 runs per point)", ne,
                 (ENGINE_MODEL_LOAD_MIN[mode] + ne * ENGINE_POINT_S[mode] / 60.0)))
    rows.append(("engine overhead (tiny model) and idle with the engine loaded", 2,
                 ENGINE_MODEL_LOAD_MIN[mode] * 0.6 + (c["idle_s"] + 10.0) / 60.0 + 1.0))
    rows.append(("set-up (context, allocations)", 1, SETUP_MIN[mode]))
    return rows, sum(r[2] for r in rows)


# --------------------------------------------------------------------------------------------- curve forms
def sat1(x, e_max, x_half):
    """e_max x / (x + x_half): saturating. Also the latency-plus-bandwidth model, time = t0 + x / bw_max."""
    return e_max * x / (x + x_half)


def sat2(x, y, e_max, x_half, y_half):
    return e_max * x / (x + x_half) * y / (y + y_half)


def pwl(x, xs, ys):
    """Piecewise-linear in log x between knots, flat beyond the first and last."""
    if x <= xs[0]:
        return ys[0]
    if x >= xs[-1]:
        return ys[-1]
    lo, hi = 0, len(xs) - 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if xs[mid] <= x:
            lo = mid
        else:
            hi = mid
    u = (math.log(x) - math.log(xs[lo])) / (math.log(xs[hi]) - math.log(xs[lo]))
    return ys[lo] + (ys[hi] - ys[lo]) * u


def eval_curve(c, x, y=None):
    """Evaluate a curve dict {"form", "params"} as written by fit.py."""
    f, q = c["form"], c["params"]
    if f == "saturating":
        return sat1(x, q["e_max"], q["x_half"])
    if f == "sat2":
        return sat2(x, y, q["e_max"], q["x_half"], q["y_half"])
    if f == "pwl":
        return pwl(x, q["x"], q["y"])
    raise ValueError("unknown curve form " + f)


def point_key(rec):
    """Identity of a measurement point across repeats."""
    return (rec["bench"], tuple(sorted((k, v) for k, v in rec["params"].items())))
