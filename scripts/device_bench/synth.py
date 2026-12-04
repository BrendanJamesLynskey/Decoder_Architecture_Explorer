#!/usr/bin/env python3
"""A synthetic results zip from KNOWN curves plus noise, for testing fit.py and the simulator (INV-07). Never a result.

The zip has the real format (device_common.py) and is made by the same run_suite as a real run, with SyntheticBackend in place of
the GPU. Every record's environment says ``"synthetic": true`` and the GPU name starts with SYNTHETIC; fit.py copies the flag
into its JSON and the simulator puts it in the device name, so a fit of this data cannot be mistaken for a measurement.

TRUE holds the curves the generator draws from. The engine step uses the same formulas as the simulator's fitted model
(Disaggregated_Inference_Sim/src/disagg_sim/fitted.py), so the engine part of the test checks that fit.py's output, loaded
by the simulator, reproduces what generated it: a round-trip check, not an independent validation of the model.

    python3 synth.py OUT_DIR [--mode quick|full] [--seed 0] [--noise 0.02]
"""
import argparse
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bench  # noqa: E402
import device_common as common  # noqa: E402

# Peaks of the H100 SXM preset (the simulator's datasheet values): the fictional GPU is an H100 with these curves.
PEAKS = {"peak_flops": 989e12, "mem_bw": 3.35e12, "mem_capacity": 80e9, "tdp_w": 700.0, "fp8_speedup": 2.0}

TRUE = {
    "mem_stream": {"form": "saturating", "params": {"e_max": 0.88, "x_half": 1.5e6}},
    "mem_gather": {"form": "saturating", "params": {"e_max": 0.70, "x_half": 4.0e6}},          # random block order
    "mem_gather_sequential": {"form": "saturating", "params": {"e_max": 0.85, "x_half": 2.0e6}},
    "matmul_bf16": {"form": "sat2", "params": {"e_max": 0.78, "x_half": 48.0, "y_half": 8.0e5}},
    "matmul_fp8": {"form": "sat2", "params": {"e_max": 0.62, "x_half": 96.0, "y_half": 8.0e5}},
    "attn_decode": {"form": "sat2", "params": {"e_max": 0.85, "x_half": 300.0, "y_half": 6.0}},
    "attn_prefill": {"form": "sat2", "params": {"e_max": 0.60, "x_half": 700.0, "y_half": 1.5}},
    "host_h2d_pinned": {"form": "saturating", "params": {"e_max": 26e9, "x_half": 120e3}},
    "host_h2d_pageable": {"form": "saturating", "params": {"e_max": 11e9, "x_half": 400e3}},
    "host_d2h_pinned": {"form": "saturating", "params": {"e_max": 25e9, "x_half": 100e3}},
    "host_d2h_pageable": {"form": "saturating", "params": {"e_max": 9e9, "x_half": 500e3}},
}
TRUE_POWER = {"idle_w": 62.0, "loaded_idle_w": 88.0, "engine_idle_w": 90.0, "pj_per_flop": 0.65, "pj_per_byte": 52.0}
TRUE_OVERHEAD_S = 0.35e-3
# Llama-3.1-8B as the simulator's llama3-8b has it, and a tiny model's weights (Qwen2.5-0.5B, bf16).
MODEL = {"sim_model": "llama3-8b", "matmul_params": 7504658432, "weight_bytes_streamed": 15009316864,
         "embedding_row_bytes": 8192.0, "kv_bytes_per_token": 131072.0, "n_layers": 32, "d_model": 4096, "d_ff": 14336}
TINY_WEIGHT_BYTES = 0.99e9


def _curve(name, x, y=None):
    return common.eval_curve(TRUE[name], x, y)


def true_engine_step(b, ctx, overhead=TRUE_OVERHEAD_S):
    """The simulator's fitted decode step (fitted.py / CostModel._fit_tc_tm), from the TRUE curves."""
    m = MODEL
    flops = 2 * m["matmul_params"] * b + 4 * m["n_layers"] * m["d_model"] * (ctx * b + b)
    wb = m["weight_bytes_streamed"] + b * m["embedding_row_bytes"]
    kvb = (ctx * b + b) * m["kv_bytes_per_token"]
    tc = flops / (PEAKS["peak_flops"] * _curve("matmul_bf16", max(b, 1), m["d_ff"] * m["d_model"]))
    tm = wb / (PEAKS["mem_bw"] * _curve("mem_stream", wb))
    tm += kvb / (PEAKS["mem_bw"] * _curve("attn_decode", kvb / m["kv_bytes_per_token"] / b, b))
    return max(tc, tm) + overhead


class SyntheticBackend:
    def __init__(self, seed=0, noise=0.02):
        self.rng = random.Random(seed)
        self.noise = noise
        self.clock = 0.0
        self.power = {}

    def _n(self):
        return self.rng.lognormvariate(0.0, self.noise)

    def _window(self, seconds, watts):
        w = (self.clock, self.clock + seconds)
        self.clock += seconds + 1.0
        self.power[w] = min(PEAKS["tdp_w"], max(0.0, watts + self.rng.gauss(0.0, 1.2)))
        return w

    def _power(self, flops_per_s, bytes_per_s, base=None):
        base = TRUE_POWER["loaded_idle_w"] if base is None else base
        return base + (flops_per_s * TRUE_POWER["pj_per_flop"] + bytes_per_s * TRUE_POWER["pj_per_byte"]) * 1e-12

    def env(self):
        return {"name": "SYNTHETIC H100 (test generator, not a measurement)", "synthetic": True, "preset_hint": "h100",
                "peaks": PEAKS, "memory_gb": 80.0, "compute_capability": 9.0, "driver": "synthetic", "mig_enabled": False,
                "whole_device": True, "energy_counter": True, "power_limit_w": PEAKS["tdp_w"],
                "attention_kernel": {"name": "synthetic", "version": None, "module": None},
                "torch": None, "cuda": None, "vllm": None, "engine_model": "synthetic Llama-3.1-8B",
                "engine_model_shape": MODEL, "true_curves": TRUE, "true_power": TRUE_POWER, "true_overhead_s": TRUE_OVERHEAD_S}

    def raw_files(self):
        return {}

    def close(self):
        pass

    def window_power(self, w):
        return {"power_w": self.power[w], "energy_j": self.power[w] * (w[1] - w[0]), "energy_method": "synthetic"}

    # rate (bytes/s or flops/s) -> time, with noise; then power from the achieved rates
    def measure(self, bench_name, p, min_time_s):
        pk = PEAKS
        if bench_name == "membw_stream":
            nb = 2.0 * p["buffer_bytes"]
            rate = pk["mem_bw"] * _curve("mem_stream", nb)
            t, flops = nb / rate * self._n(), 0.0
        elif bench_name == "membw_gather":
            nb = 2.0 * p["blocks"] * p["block_bytes"]
            rate = pk["mem_bw"] * _curve("mem_gather" if p["pattern"] == "random" else "mem_gather_sequential", nb)
            t, flops = nb / rate * self._n(), 0.0
        elif bench_name == "matmul":
            m, n, k = p["m"], p["n"], p["k"]
            flops = 2.0 * m * n * k
            fp8 = p["dtype"] == "fp8"
            if fp8 and m < 16:
                raise bench.Skip("torch._scaled_mm needs M, N, K multiples of 16")
            peak = pk["peak_flops"] * (pk["fp8_speedup"] if fp8 else 1.0)
            t = flops / (peak * _curve("matmul_fp8" if fp8 else "matmul_bf16", m, n * k)) * self._n()
            nb = (1.0 if fp8 else 2.0) * (m * k + n * k) + 2.0 * m * n
        elif bench_name == "attn_decode":
            b, ctx = p["batch"], p["ctx"]
            nb = 2.0 * b * ctx * common.N_KV_HEADS * common.HEAD_DIM * 2
            flops = 4.0 * b * ctx * common.N_HEADS * common.HEAD_DIM
            t = nb / (pk["mem_bw"] * _curve("attn_decode", ctx, b)) * self._n()
        elif bench_name == "attn_prefill":
            b, s = p["batch"], p["seq"]
            flops = 2.0 * b * common.N_HEADS * common.HEAD_DIM * s * (s + 1)
            nb = 2.0 * b * s * (common.N_HEADS + 2 * common.N_KV_HEADS) * common.HEAD_DIM
            t = flops / (pk["peak_flops"] * _curve("attn_prefill", s, b)) * self._n()
        elif bench_name == "host_copy":
            nb, flops = float(p["bytes"]), 0.0
            key = "host_%s_%s" % (p["direction"], "pinned" if p["pinned"] else "pageable")
            t = nb / _curve(key, nb) * self._n()
        else:
            raise ValueError(bench_name)
        iters = max(1, int(min_time_s / t))
        w = self._window(iters * t, self._power(flops / t, nb / t) if bench_name != "host_copy" else TRUE_POWER["loaded_idle_w"] + 6.0)
        return {"time_s": t, "iters": iters, "bytes": nb, "flops": flops, "window": w}

    def idle(self, state, seconds):
        base = {"unloaded": TRUE_POWER["idle_w"], "allocated": TRUE_POWER["loaded_idle_w"]}[state]
        return {"time_s": seconds, "iters": 1, "bytes": 0.0, "flops": 0.0, "window": self._window(seconds, base)}

    def duty(self, kind, duty, seconds):
        pk = PEAKS
        if kind == "matmul":
            flops_full, bytes_full = pk["peak_flops"] * _curve("matmul_bf16", 8192, 8192 * 8192), 0.0
            bytes_full = flops_full / 8192 * 3.0                   # operand traffic of an 8192^3 bf16 matmul, order of magnitude
        elif kind == "stream":
            flops_full, bytes_full = 0.0, pk["mem_bw"] * _curve("mem_stream", 2.0 * 2 ** 31)
        else:
            bytes_full = pk["mem_bw"] * _curve("attn_decode", 4096, 64)
            flops_full = bytes_full * (common.N_HEADS / common.N_KV_HEADS)        # 2 FLOP per bf16 value, 4 values per 2 bytes... order of magnitude
        fr, br = duty * flops_full * self._n(), duty * bytes_full * self._n()
        w = self._window(seconds, self._power(fr, br))
        return {"time_s": seconds, "iters": 1, "bytes": br * seconds, "flops": fr * seconds, "window": w,
                "flops_per_s": fr, "bytes_per_s": br}

    def engine(self, mode):
        c = common.MODES[mode]
        recs = []
        recs.append({"bench": "power_idle", "params": {"state": "engine_loaded"}, "rep": 0, "time_s": c["idle_s"], "iters": 1,
                     "bytes": 0.0, "flops": 0.0, "window": self._window(c["idle_s"], TRUE_POWER["engine_idle_w"])})
        for i, p in enumerate(common.engine_points(mode)):
            b, ctx = p["params"]["batch"], p["params"]["ctx"]
            t = true_engine_step(b, ctx) * self._n()
            recs.append({"bench": "engine_step", "params": {"batch": b, "ctx": ctx, "steps": c["engine_steps"], "role": "sweep",
                                                            "model": "synthetic Llama-3.1-8B"}, "rep": i, "time_s": t,
                         "iters": c["engine_steps"], "bytes": 0.0, "flops": 0.0,
                         "window": self._window(t * c["engine_steps"], TRUE_POWER["engine_idle_w"] + 150.0)})
        for i in range(5):                         # the near-empty step: a tiny model at batch 1, 16 cached tokens
            wb = TINY_WEIGHT_BYTES
            t = (wb / (PEAKS["mem_bw"] * _curve("mem_stream", wb)) + TRUE_OVERHEAD_S) * self._n()
            recs.append({"bench": "engine_step", "params": {"batch": 1, "ctx": 16, "steps": c["engine_steps"], "role": "overhead",
                                                            "model": "synthetic tiny", "weight_bytes": wb}, "rep": i,
                         "time_s": t, "iters": c["engine_steps"], "bytes": 0.0, "flops": 0.0,
                         "window": self._window(t * c["engine_steps"], TRUE_POWER["engine_idle_w"] + 20.0)})
        return recs, []


def make_zip(out_dir, mode="full", seed=0, noise=0.02):
    zpath, records, env = bench.run_suite(mode, SyntheticBackend(seed, noise), out_dir, log=lambda *_: None)
    return zpath


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out_dir")
    ap.add_argument("--mode", choices=sorted(common.MODES), default="full")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--noise", type=float, default=0.02)
    a = ap.parse_args()
    print(make_zip(a.out_dir, a.mode, a.seed, a.noise))
