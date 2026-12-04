#!/usr/bin/env python3
"""Fit efficiency curves and a power model to a device_bench results zip (INV-07).

    python3 fit.py RESULTS.zip --preset h100 --out-dir results/investigation        # fit, write .json and .md
    python3 fit.py RESULTS.zip --peaks flops=989e12,bw=3.35e12,mem=80e9,tdp=700,fp8=2 --out-dir /tmp/x
    python3 fit.py --check results/investigation/inv07_device_h100.json NEW_RESULTS.zip      # confirmation, no re-fit

Writes ``inv07_device_<gpu>.json`` (schema below) and ``inv07_device_<gpu>.md`` (the write-up). The JSON is what the simulator
reads: ``disagg-sim --device-model fitted:inv07_device_h100.json``.

What is fitted (efficiency = achieved rate / datasheet peak; the peaks come from the simulator's preset, so the efficiencies
and the simulator use the same denominators):
    mem_stream    bytes moved per kernel -> fraction of peak bandwidth            saturating  e_max x / (x + x_half)
    mem_gather    paged KV-block gather (random order) -> fraction of peak bw     saturating
    matmul_bf16   (M, N K) -> fraction of peak bf16 FLOP/s                        sat2  e_max M/(M+m_half) NK/(NK+nk_half)
    matmul_fp8    the same against the fp8 peak (bf16 peak x the preset's fp8 multiple)
    attn_decode   (context per sequence, sequences) -> fraction of peak bandwidth sat2
    attn_prefill  (sequence length, batch) -> fraction of peak bf16 FLOP/s        sat2
    host_<dir>_<pinned|pageable>   bytes -> bandwidth in bytes/s                  saturating (e_max in B/s)
  1-D curves can be written as piecewise-linear interpolation instead (--form pwl); both forms' held-out errors are reported.
    overhead      per-step engine overhead: the near-empty step (tiny model, batch 1) minus the tiny model's weight-stream time
    power         P = loaded_idle + pj_per_flop x FLOP/s + pj_per_byte x byte/s, non-negative least squares on every timed
                  window and duty-cycled load that has a power reading (host copies excluded: their bytes are not HBM traffic)

Held out: about 20% of the points of each benchmark, chosen at random with --seed (default 0) and stratified by benchmark; the
error is the relative error of the achieved rate (for a time, the same up to 1/(1+e)). The curves are fitted to the other
80% for that report, then refitted to all points for the file (stated in the write-up).

JSON schema "device_fit_v1":
  schema, gpu (NVML name), preset (simulator preset), datasheet {peak_flops, mem_bw, mem_capacity, tdp_w, fp8_speedup, source},
  env {driver, cuda, torch, vllm, attention kernel, whole_device, ...},
  fit {seed, holdout_fraction, n_points, n_train, n_holdout, source_zip, synthetic, form, mode, created},
  curves {name: {form, params, x, y, quality {n_train, train {mape, median_ape, p90_ape, r2}, n_holdout, holdout {...}}}},
     form "saturating" params {e_max, x_half}; "sat2" {e_max, x_half, y_half}; "pwl" {x: [...], y: [...]}
  overhead {step_s, method, raw_near_empty_s, tiny_weight_stream_s},
  power {idle_w, loaded_idle_w, loaded_idle_source, pj_per_flop, pj_per_byte, quality {...}},
  holdout {points: {curve: [params, ...]}, per_curve: {...}},
  engine_check {n, mape, rows: [...]} when the simulator was found, limitations [...].
"""
import argparse
import datetime
import json
import math
import os
import random
import statistics
import subprocess
import sys
import zipfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import device_common as common  # noqa: E402

REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
GPU_PRESET = [("B200", "b200"), ("H200", "h200"), ("H100", "h100"), ("L4", "l4"), ("T4", "t4")]
LIMITATIONS = [
    "Efficiency curves are functions of shape only: clocks, temperature and neighbours are not modelled; the run records "
    "the SM clock, and a throttled run gives lower efficiencies.",
    "Matmul efficiency is fitted over (M, N K) with one product form; wave quantisation and kernel-selection steps appear "
    "as scatter, not as structure. The simulator evaluates it at M = tokens in the step, N = d_ff, K = d_model.",
    "Prefill attention is timed at the matmul efficiency in the simulator; its curve is fitted and reported only.",
    "The power model is linear in FLOP/s and byte/s. NVML board power excludes the host and cooling; windows shorter than "
    "NVML's averaging interval are smoothed.",
    "The engine step is checked, not fitted: the simulator's prediction against the real vLLM step is reported as a test of "
    "the whole model.",
]


# ------------------------------------------------------------------------------------------------ loading
def load_zip(path):
    with zipfile.ZipFile(path) as z:
        env = json.loads(z.read("env.json"))
        recs = [json.loads(l) for l in z.read("points.jsonl").decode().splitlines() if l.strip()]
    if env.get("schema") != common.SCHEMA_BENCH:
        raise SystemExit("%s: not a %s zip" % (path, common.SCHEMA_BENCH))
    return env, recs


def median_points(records):
    """One point per (bench, params): the median over repeats of every numeric field."""
    groups = {}
    for r in records:
        groups.setdefault(common.point_key(r), []).append(r)
    out = []
    for key, rs in groups.items():
        p = dict(bench=rs[0]["bench"], params=rs[0]["params"])
        for f in ("time_s", "bytes", "flops", "power_w", "energy_j", "flops_per_s", "bytes_per_s"):
            vals = [r[f] for r in rs if r.get(f) is not None]
            p[f] = statistics.median(vals) if vals else None
        p["n_rep"] = len(rs)
        out.append(p)
    return out


def parse_peaks(text):
    m = {"flops": "peak_flops", "bw": "mem_bw", "mem": "mem_capacity", "tdp": "tdp_w", "fp8": "fp8_speedup"}
    d = {}
    for kv in text.split(","):
        k, v = kv.split("=")
        d[m[k.strip()]] = float(v)
    d.setdefault("fp8_speedup", None)
    return d


def find_sim(arg):
    for c in [arg, os.environ.get("DISAGG_SIM_DIR"), os.path.join(REPO, "..", "Disaggregated_Inference_Sim"),
              os.path.expanduser("~/Claude_sandbox/Disaggregated_Inference_Sim")]:
        if c and os.path.isdir(os.path.join(c, "src", "disagg_sim")):
            return os.path.abspath(c)
    return None


def sim_cmd(sim_dir, *args):
    py = os.environ.get("DISAGG_SIM_PYTHON")
    for c in (py, os.path.join(sim_dir, ".venv", "bin", "python"),
              os.path.expanduser("~/Claude_sandbox/Disaggregated_Inference_Sim/.venv/bin/python"), sys.executable):
        if c and os.path.exists(c):
            py = c
            break
    env = dict(os.environ, PYTHONPATH=os.path.join(sim_dir, "src"))
    r = subprocess.run([py, "-m", "disagg_sim.fitted", *args],
                       capture_output=True, text=True, env=env, timeout=300)
    if r.returncode != 0:
        raise RuntimeError(r.stderr[-500:])
    return json.loads(r.stdout)


def preset_for(env, arg):
    if arg:
        return arg
    if env.get("preset_hint"):
        return env["preset_hint"]
    name = env.get("name", "")
    for k, v in GPU_PRESET:
        if k in name:
            return v
    if "A100" in name:
        return "a100" if env.get("memory_gb", 0) > 60 else "a100-40g"
    raise SystemExit("cannot tell the simulator preset from the GPU name %r: pass --preset" % name)


# ------------------------------------------------------------------------------------------------ datasets
def datasets(points, pk):
    """name -> list of dicts {x, y, key} where x is a float (1-D) or (x1, x2) and y the efficiency (or B/s for host)."""
    d = {}

    def add(name, p, x, y):
        d.setdefault(name, []).append({"x": x, "y": y, "params": p["params"]})

    fp8 = pk.get("fp8_speedup")
    for p in points:
        b, q = p["bench"], p["params"]
        if not p.get("time_s"):
            continue
        rate_b = p["bytes"] / p["time_s"]
        rate_f = p["flops"] / p["time_s"]
        if b == "membw_stream":
            add("mem_stream", p, p["bytes"], rate_b / pk["mem_bw"])
        elif b == "membw_gather":
            add("mem_gather" if q["pattern"] == "random" else "mem_gather_sequential", p, p["bytes"], rate_b / pk["mem_bw"])
        elif b == "matmul":
            if q["dtype"] == "fp8":
                if fp8:
                    add("matmul_fp8", p, (q["m"], q["n"] * q["k"]), rate_f / (pk["peak_flops"] * fp8))
            else:
                add("matmul_bf16", p, (q["m"], q["n"] * q["k"]), rate_f / pk["peak_flops"])
        elif b == "attn_decode":
            add("attn_decode", p, (q["ctx"], q["batch"]), rate_b / pk["mem_bw"])
        elif b == "attn_prefill":
            add("attn_prefill", p, (q["seq"], q["batch"]), rate_f / pk["peak_flops"])
        elif b == "host_copy":
            add("host_%s_%s" % (q["direction"], "pinned" if q["pinned"] else "pageable"), p, p["bytes"], rate_b)
    return d


# ------------------------------------------------------------------------------------------------ fitting
def _rel_fit(g, y):
    """e minimising sum ((e g - y) / y)^2: closed form."""
    w = 1.0 / (y * y)
    return float((w * g * y).sum() / (w * g * g).sum())


def _rel_err(e, g, y):
    return float((((e * g - y) / y) ** 2).sum())


def fit_sat1(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)

    def at(h):
        g = x / (x + h)
        e = _rel_fit(g, y)
        return _rel_err(e, g, y), e, h
    lo, hi = math.log10(x.min()) - 2.0, math.log10(x.max()) + 2.0
    best = min(at(10 ** t) for t in np.linspace(lo, hi, 241))
    for _ in range(3):                                  # refine around the best on a finer grid
        c = math.log10(best[2])
        step = (hi - lo) / 240.0
        best = min([best] + [at(10 ** t) for t in np.linspace(c - step, c + step, 41)])
        hi, lo = c + step, c - step
    return {"e_max": best[1], "x_half": best[2]}


def fit_sat2(x1, x2, y):
    x1, x2, y = np.asarray(x1, float), np.asarray(x2, float), np.asarray(y, float)

    def at(h1, h2):
        g = (x1 / (x1 + h1)) * (x2 / (x2 + h2))
        e = _rel_fit(g, y)
        return _rel_err(e, g, y), e, h1, h2
    r1 = (math.log10(x1.min()) - 2.0, math.log10(x1.max()) + 2.0)
    r2 = (math.log10(x2.min()) - 2.0, math.log10(x2.max()) + 2.0)
    best = min(at(10 ** a, 10 ** b) for a in np.linspace(*r1, 49) for b in np.linspace(*r2, 49))
    s1, s2 = (r1[1] - r1[0]) / 48.0, (r2[1] - r2[0]) / 48.0
    for _ in range(3):
        c1, c2 = math.log10(best[2]), math.log10(best[3])
        best = min([best] + [at(10 ** a, 10 ** b) for a in np.linspace(c1 - s1, c1 + s1, 21)
                             for b in np.linspace(c2 - s2, c2 + s2, 21)])
        s1, s2 = s1 / 10.0, s2 / 10.0
    return {"e_max": best[1], "x_half": best[2], "y_half": best[3]}


def fit_pwl(x, y):
    """Knots at every distinct x, y the mean there."""
    by = {}
    for a, b in zip(x, y):
        by.setdefault(float(a), []).append(b)
    xs = sorted(by)
    return {"x": xs, "y": [float(np.mean(by[k])) for k in xs]}


def fit_curve(data, form):
    two_d = isinstance(data[0]["x"], tuple)
    ys = [r["y"] for r in data]
    if two_d:
        return {"form": "sat2", "params": fit_sat2([r["x"][0] for r in data], [r["x"][1] for r in data], ys)}
    xs = [r["x"] for r in data]
    if form == "pwl":
        return {"form": "pwl", "params": fit_pwl(xs, ys)}
    return {"form": "saturating", "params": fit_sat1(xs, ys)}


def predict(curve, r):
    x = r["x"]
    return common.eval_curve(curve, x[0], x[1]) if isinstance(x, tuple) else common.eval_curve(curve, x)


def quality(curve, rows):
    """Relative error of the achieved rate on ``rows``, plus R^2 of the efficiency."""
    if not rows:
        return None
    y = np.array([r["y"] for r in rows])
    p = np.array([predict(curve, r) for r in rows])
    ape = np.abs(p - y) / y
    ss_res, ss_tot = float(((y - p) ** 2).sum()), float(((y - y.mean()) ** 2).sum())
    return {"n": len(rows), "mape": float(ape.mean()), "median_ape": float(np.median(ape)),
            "p90_ape": float(np.percentile(ape, 90)), "max_ape": float(ape.max()),
            "r2": (1.0 - ss_res / ss_tot) if ss_tot > 0 else None}


def split(n_by_name, seed, frac):
    """Held-out indices per dataset: round(frac n), at least 1 when n >= 5, chosen at random, stratified by dataset."""
    rng = random.Random(seed)
    out = {}
    for name in sorted(n_by_name):
        n = n_by_name[name]
        k = int(round(frac * n))
        if n >= 5:
            k = max(k, 1)
        idx = list(range(n))
        rng.shuffle(idx)
        out[name] = sorted(idx[:k])
    return out


def nnls2(A, b):
    """Non-negative least squares for two unknowns."""
    x, *_ = np.linalg.lstsq(A, b, rcond=None)
    if (x >= 0).all():
        return x
    best = None
    for keep in (0, 1):
        col = A[:, keep:keep + 1]
        v = float(np.linalg.lstsq(col, b, rcond=None)[0][0])
        v = max(v, 0.0)
        r = float(((col[:, 0] * v - b) ** 2).sum())
        if best is None or r < best[0]:
            best = (r, keep, v)
    out = np.zeros(2)
    out[best[1]] = best[2]
    return out


POWER_BENCH = ("membw_stream", "membw_gather", "matmul", "attn_decode", "attn_prefill", "power_util")


def power_rows(points, tdp=None):
    """Rows for the power fit. A window at 97% or more of the board limit is left out: there the clocks throttle and power
    stops being linear in the achieved rates (the count is reported)."""
    rows = []
    for p in points:
        if p["bench"] not in POWER_BENCH or p.get("power_w") is None:
            continue
        if tdp and p["power_w"] >= 0.97 * tdp:
            continue
        if p["bench"] == "power_util":
            fr, br = p.get("flops_per_s"), p.get("bytes_per_s")
            if fr is None or br is None:
                continue
        else:
            fr, br = p["flops"] / p["time_s"], p["bytes"] / p["time_s"]
        rows.append({"bench": p["bench"], "f": fr, "b": br, "p": p["power_w"], "params": p["params"]})
    return rows


def fit_power(rows, base):
    A = np.array([[r["f"] * 1e-12, r["b"] * 1e-12] for r in rows])
    y = np.array([r["p"] - base for r in rows])
    # Fit on the power above the base, in units of W per (TFLOP/s) and W per (TB/s): pJ per FLOP and pJ per byte.
    x = nnls2(A, y)
    return {"pj_per_flop": float(x[0]), "pj_per_byte": float(x[1])}


def power_quality(coef, base, rows):
    if not rows:
        return None
    p = np.array([base + coef["pj_per_flop"] * r["f"] * 1e-12 + coef["pj_per_byte"] * r["b"] * 1e-12 for r in rows])
    y = np.array([r["p"] for r in rows])
    ape = np.abs(p - y) / y
    return {"n": len(rows), "mape": float(ape.mean()), "median_ape": float(np.median(ape)), "max_ape": float(ape.max()),
            "mean_abs_w": float(np.abs(p - y).mean())}


def idle_powers(points):
    d = {p["params"]["state"]: p["power_w"] for p in points if p["bench"] == "power_idle" and p.get("power_w") is not None}
    return d


def overhead_from(points, curves, pk):
    near = [p for p in points if p["bench"] == "engine_step" and p["params"].get("role") == "overhead"]
    if not near:
        return None
    raw = statistics.median([p["time_s"] for p in near])
    wb = near[0]["params"].get("weight_bytes")
    stream = 0.0
    method = "median near-empty step (tiny model, batch 1, 16 cached tokens); the tiny model's weight bytes were not recorded, so no stream time was subtracted"
    if wb:
        stream = wb / (pk["mem_bw"] * common.eval_curve(curves["mem_stream"], wb))
        method = ("median near-empty step (tiny model, batch 1, 16 cached tokens) minus the time to stream the tiny model's "
                  "weights at the fitted streaming efficiency")
    return {"step_s": max(raw - stream, 0.0), "method": method, "raw_near_empty_s": raw, "tiny_weight_stream_s": stream}


# ------------------------------------------------------------------------------------------------ the fit
def run_fit(env, records, pk, preset, seed, frac, form, source, sim_dir, mode=None):
    points = median_points(records)
    ds = datasets(points, pk)
    split_idx = split({k: len(v) for k, v in ds.items()}, seed, frac)
    curves, hold_pts, per_curve = {}, {}, {}
    for name in sorted(ds):
        rows = ds[name]
        if len(rows) < 3:
            continue
        hold = set(split_idx[name])
        train = [r for i, r in enumerate(rows) if i not in hold]
        test = [r for i, r in enumerate(rows) if i in hold]
        c_train = fit_curve(train, form)
        c_all = fit_curve(rows, form)
        alt = "pwl" if form != "pwl" else "saturating"
        alt_q = None
        if not isinstance(rows[0]["x"], tuple):
            alt_q = quality(fit_curve(train, alt), test)
        curves[name] = dict(c_all)
        curves[name]["x"] = "bytes" if name.startswith(("mem_", "host_")) else ("(M, N*K)" if name.startswith("matmul") else
                                                                                  ("(context per sequence, sequences)" if name == "attn_decode" else "(sequence length, batch)"))
        curves[name]["y"] = "bytes/s" if name.startswith("host_") else "fraction of peak " + (
            "bandwidth" if name in ("attn_decode",) or name.startswith("mem_") else "FLOP/s")
        curves[name]["quality"] = {"n_train": len(train), "train": quality(c_train, train), "n_holdout": len(test),
                                   "holdout": quality(c_train, test), "fit_all": quality(c_all, rows),
                                   "holdout_other_form": ({"form": alt, **alt_q} if alt_q else None)}
        hold_pts[name] = [r["params"] for r in test]
        per_curve[name] = curves[name]["quality"]["holdout"]
    missing = [k for k in ("mem_stream", "matmul_bf16", "attn_decode") if k not in curves]
    if missing:
        raise SystemExit("the zip has too few points for: %s" % ", ".join(missing))
    # power
    idle = idle_powers(points)
    if "unloaded" not in idle:
        raise SystemExit("no idle (unloaded) power window in the zip")
    loaded_src = "engine_loaded" if "engine_loaded" in idle else "allocated"
    if loaded_src not in idle:
        raise SystemExit("no loaded-idle power window in the zip")
    base = idle[loaded_src]
    prow = power_rows(points, pk.get("tdp_w"))
    n_capped = sum(1 for p in points if p["bench"] in POWER_BENCH and p.get("power_w") is not None and pk.get("tdp_w") and p["power_w"] >= 0.97 * pk["tdp_w"])
    pidx = split({b: sum(1 for r in prow if r["bench"] == b) for b in POWER_BENCH if any(r["bench"] == b for r in prow)}, seed + 1, frac)
    seen, tr, te = {}, [], []
    for r in prow:
        i = seen.get(r["bench"], 0)
        seen[r["bench"]] = i + 1
        (te if i in pidx[r["bench"]] else tr).append(r)
    coef_all = fit_power(prow, base)
    coef_train = fit_power(tr, base)
    power = {"idle_w": idle["unloaded"], "loaded_idle_w": base, "loaded_idle_source": loaded_src,
             "pj_per_flop": coef_all["pj_per_flop"], "pj_per_byte": coef_all["pj_per_byte"],
             "idle_states_w": idle, "n_windows_at_board_limit_excluded": n_capped,
             "quality": {"n_train": len(tr), "train": power_quality(coef_train, base, tr), "n_holdout": len(te),
                         "holdout": power_quality(coef_train, base, te), "fit_all": power_quality(coef_all, base, prow)},
             "model": "P = loaded_idle + pj_per_flop x FLOP/s + pj_per_byte x byte/s (non-negative least squares)"}
    oh = overhead_from(points, curves, pk)
    if oh is None:
        raise SystemExit("no near-empty engine step in the zip: the per-step overhead cannot be fitted")
    n_pts = sum(len(v) for v in ds.values())
    out = {"schema": common.SCHEMA_FIT, "gpu": env.get("name"), "preset": preset,
           "datasheet": dict(pk, source="Disaggregated_Inference_Sim preset %s" % preset if not env.get("peaks") else "synthetic test peaks"),
           "env": {k: env.get(k) for k in ("driver", "cuda", "torch", "vllm", "attention_kernel", "whole_device", "mig_enabled",
                                           "power_limit_w", "energy_counter", "memory_gb", "compute_capability", "engine_model",
                                           "mode", "wall_s", "nvidia_smi_clocks")},
           "fit": {"seed": seed, "holdout_fraction": frac, "n_points": n_pts, "n_train": n_pts - sum(len(v) for v in split_idx.values()),
                   "n_holdout": sum(len(v) for v in split_idx.values()), "source_zip": source, "synthetic": bool(env.get("synthetic")),
                   "form": form, "mode": env.get("mode"), "created": datetime.date.today().isoformat(),
                   "note": "held-out errors come from curves fitted to the other points; the curves in this file are refitted to all points"},
           "curves": curves, "overhead": oh, "power": power,
           "holdout": {"points": hold_pts, "per_curve": per_curve},
           "skipped": env.get("skipped"), "limitations": LIMITATIONS}
    out["engine_check"] = engine_check(out, points, env, sim_dir)
    return out


def engine_check(fit, points, env, sim_dir):
    """The simulator's decode-step prediction (this fit, loaded as the simulator loads it) against the engine's measured step."""
    rows = [p for p in points if p["bench"] == "engine_step" and p["params"].get("role") == "sweep"]
    shape = env.get("engine_model_shape") or {}
    sim_model = env.get("engine_sim_model") or shape.get("sim_model")
    if not rows:
        return {"status": "no engine sweep in the zip"}
    if not sim_dir or not sim_model:
        return {"status": "not run: simulator not found or the engine model has no simulator preset"}
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        fp, qp = os.path.join(d, "fit.json"), os.path.join(d, "q.json")
        json.dump({k: v for k, v in fit.items() if k != "engine_check"}, open(fp, "w"))
        q = [{"model": sim_model, "batch": p["params"]["batch"], "ctx": p["params"]["ctx"]} for p in rows]
        json.dump(q, open(qp, "w"))
        try:
            pred = sim_cmd(sim_dir, "predict", fp, qp)
        except Exception as e:
            return {"status": "the simulator failed: %s" % e}
    out = []
    for p, t in zip(rows, pred):
        out.append({"batch": p["params"]["batch"], "ctx": p["params"]["ctx"], "measured_s": p["time_s"], "predicted_s": t,
                    "error": (t - p["time_s"]) / p["time_s"]})
    ape = [abs(r["error"]) for r in out]
    return {"status": "ok", "sim_model": sim_model, "n": len(out), "mape": float(np.mean(ape)), "median_ape": float(np.median(ape)),
            "max_ape": float(np.max(ape)), "rows": sorted(out, key=lambda r: (r["batch"], r["ctx"]))}


# ------------------------------------------------------------------------------------------------ write-up
def pct(x):
    return "n/a" if x is None else "%.1f%%" % (100.0 * x)


def fmt_params(c):
    q = c["params"]
    if c["form"] == "pwl":
        return "%d knots" % len(q["x"])
    return ", ".join("%s=%.4g" % (k, v) for k, v in q.items())


def write_md(fit, path):
    f, env = fit, fit["env"]
    L = ["# Device calibration: %s (INV-07)" % f["gpu"], ""]
    if f["fit"]["synthetic"]:
        L += ["**SYNTHETIC DATA. This fit was made from the test generator's data. It is not a measurement of any GPU.**", ""]
    L += ["Fitted %s from `%s` (mode `%s`) with the simulator preset `%s` as the datasheet." % (f["fit"]["created"], f["fit"]["source_zip"],
                                                                                          f["fit"]["mode"], f["preset"]), "",
          "## Setup", "", "| Item | Value |", "|---|---|"]
    for k in ("gpu",):
        L.append("| GPU | %s |" % f["gpu"])
    for k in ("driver", "cuda", "torch", "vllm", "memory_gb", "power_limit_w", "whole_device", "energy_counter", "engine_model", "wall_s"):
        L.append("| %s | %s |" % (k, env.get(k)))
    ak = env.get("attention_kernel") or {}
    L.append("| attention kernel | %s %s |" % (ak.get("name"), ak.get("version") or ""))
    ds = f["datasheet"]
    L += ["| datasheet peaks | bf16 %.0f TFLOP/s, bandwidth %.2f TB/s, memory %.0f GB, board limit %.0f W (%s) |" % (
        ds["peak_flops"] / 1e12, ds["mem_bw"] / 1e12, ds["mem_capacity"] / 1e9, ds["tdp_w"], ds["source"]), "",
        "Method: each timed window runs at least the plan's minimum time with NVML power at 10 to 20 Hz; a point is the median over "
        "repeats. Efficiency is the achieved rate over the datasheet peak. About %d%% of each benchmark's points (seed %d) are held "
        "out, chosen at random and stratified by benchmark; curves fitted to the rest give the held-out errors below, then the file's "
        "curves are refitted to all %d points. Error is the relative error of the achieved rate." % (
            int(round(100 * f["fit"]["holdout_fraction"])), f["fit"]["seed"], f["fit"]["n_points"]), "",
        "## Curves", "", "| Curve | Form and parameters | n (train / held out) | Train MAPE | **Held-out MAPE** | Held-out p90 | R2 (train) | Other form held-out MAPE |",
        "|---|---|---|---|---|---|---|---|"]
    for name, c in sorted(f["curves"].items()):
        q = c["quality"]
        ho = q["holdout"] or {}
        oth = q["holdout_other_form"]
        L.append("| `%s` (x: %s) | %s %s | %d / %d | %s | **%s** | %s | %s | %s |" % (
            name, c["x"], c["form"], fmt_params(c), q["n_train"], q["n_holdout"], pct((q["train"] or {}).get("mape")),
            pct(ho.get("mape")), pct(ho.get("p90_ape")), "n/a" if not (q["train"] or {}).get("r2") else "%.3f" % q["train"]["r2"],
            ("%s: %s" % (oth["form"], pct(oth["mape"]))) if oth else "n/a"))
    o = f["overhead"]
    L += ["", "## Per-step overhead", "", "%.3f ms. Method: %s. Raw near-empty step %.3f ms, tiny-model weight stream %.3f ms." % (
        1e3 * o["step_s"], o["method"], 1e3 * o["raw_near_empty_s"], 1e3 * o["tiny_weight_stream_s"])]
    pw = f["power"]
    q = pw["quality"]
    L += ["", "## Power", "", "| Quantity | Value |", "|---|---|", "| idle, nothing loaded | %.1f W |" % pw["idle_w"],
          "| idle with the model loaded (%s) | %.1f W |" % (pw["loaded_idle_source"], pw["loaded_idle_w"]),
          "| dynamic energy per FLOP | %.3f pJ |" % pw["pj_per_flop"], "| dynamic energy per HBM byte | %.1f pJ |" % pw["pj_per_byte"],
          "| held-out error (%d windows) | MAPE %s, mean absolute %.1f W |" % (q["n_holdout"], pct((q["holdout"] or {}).get("mape")),
                                                                       (q["holdout"] or {}).get("mean_abs_w", float("nan"))), "",
          "Model: %s. Every timed window with a power reading and every duty-cycled load is a row, except %d windows at 97%% or more of the board limit (the clocks throttle there)." % (pw["model"], pw["n_windows_at_board_limit_excluded"])]
    ec = f.get("engine_check") or {}
    L += ["", "## End-to-end check against the real engine", ""]
    if ec.get("status") == "ok":
        L += ["Simulator decode-step time (this fit, `%s`) against the measured vLLM step. Not used in the fit.  MAPE %s, median %s, max %s over %d points." % (
            ec["sim_model"], pct(ec["mape"]), pct(ec["median_ape"]), pct(ec["max_ape"]), ec["n"]), "",
            "| batch | context | measured ms | predicted ms | error |", "|---|---|---|---|---|"]
        for r in ec["rows"]:
            L.append("| %d | %d | %.3f | %.3f | %+.1f%% |" % (r["batch"], r["ctx"], 1e3 * r["measured_s"], 1e3 * r["predicted_s"], 100 * r["error"]))
    else:
        L.append(str(ec.get("status")))
    sk = env.get("skipped") or f.get("skipped") or []
    L += ["", "## Skipped points", "", "%d (reasons in the JSON)." % len(sk), "", "## Limitations", ""] + ["- " + s for s in f["limitations"]]
    L += ["", "## Schema", "", "Documented in `scripts/device_bench/fit.py` (module docstring) and `docs/investigation.md`.", ""]
    open(path, "w").write("\n".join(L))


# ------------------------------------------------------------------------------------------------ confirmation check
def check(fit, env, records, pk, sim_dir):
    """Predicted against measured for a NEW zip, using an existing fit (no re-fit). The error a curve states is the largest of its
    train MAPE, held-out MAPE and held-out 90th-percentile error; it misses when its mean error on the new points exceeds
    1.5 times that (a margin for the scatter of one more run). A miss is the trigger for a re-fit (docs/investigation.md,
    "Confirmation loop")."""
    points = median_points(records)
    ds = datasets(points, pk)
    rows = []
    for name, c in sorted(fit["curves"].items()):
        if name not in ds:
            continue
        q = quality({"form": c["form"], "params": c["params"]}, ds[name])
        ho, tr = c["quality"]["holdout"] or {}, c["quality"]["train"] or {}
        stated = max([v for v in (ho.get("mape"), ho.get("p90_ape"), tr.get("mape")) if v is not None], default=None)
        rows.append({"curve": name, "n": q["n"], "new_mape": q["mape"], "stated_error": stated,
                     "limit": None if stated is None else 1.5 * stated,
                     "miss": bool(stated is not None and q["mape"] > 1.5 * stated)})
    ec = engine_check(fit, points, env, sim_dir)
    return {"curves": rows, "engine_check": ec, "refit_needed": any(r["miss"] for r in rows)}


# ------------------------------------------------------------------------------------------------ main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("zip", help="device_bench_results.zip")
    ap.add_argument("--check", metavar="FIT_JSON", help="confirmation: predicted vs measured for this zip with an existing fit")
    ap.add_argument("--preset", help="simulator preset for the datasheet peaks (default: from the GPU name)")
    ap.add_argument("--peaks", help="explicit peaks, e.g. flops=989e12,bw=3.35e12,mem=80e9,tdp=700,fp8=2 (overrides --preset)")
    ap.add_argument("--sim-dir", help="Disaggregated_Inference_Sim checkout (default: $DISAGG_SIM_DIR or the sibling repo)")
    ap.add_argument("--out-dir", default=os.path.join(REPO, "results", "investigation"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--holdout", type=float, default=0.2)
    ap.add_argument("--form", choices=["saturating", "pwl"], default="saturating", help="form of the 1-D curves")
    ap.add_argument("--name", help="file stem suffix (default: the preset)")
    a = ap.parse_args(argv)
    env, recs = load_zip(a.zip)
    sim_dir = find_sim(a.sim_dir)
    if a.check:
        fit = json.load(open(a.check))
        pk = fit["datasheet"]
        res = check(fit, env, recs, pk, sim_dir)
        print(json.dumps(res, indent=1))
        return 1 if res["refit_needed"] else 0
    preset = preset_for(env, a.preset)
    if a.peaks:
        pk = parse_peaks(a.peaks)
    elif env.get("peaks"):
        pk = env["peaks"]
    elif sim_dir:
        pk = sim_cmd(sim_dir, "preset", preset)
    else:
        raise SystemExit("no datasheet peaks: pass --peaks, or --preset with the simulator checked out (--sim-dir)")
    fit = run_fit(env, recs, pk, preset, a.seed, a.holdout, a.form, os.path.basename(a.zip), sim_dir)
    os.makedirs(a.out_dir, exist_ok=True)
    stem = os.path.join(a.out_dir, "inv07_device_%s" % (a.name or preset))
    json.dump(fit, open(stem + ".json", "w"), indent=1)
    write_md(fit, stem + ".md")
    print("wrote %s.json and .md" % stem)
    return 0


if __name__ == "__main__":
    sys.exit(main())
