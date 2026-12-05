#!/usr/bin/env python3
"""Turn gpu_power_results.zip into the INV-04 write-up (JSON, Markdown, charts) and the simulator comparison.

    python3 scripts/gpu_power/analyse.py gpu_power_results.zip            # writes results/investigation/inv04_*
    python3 scripts/gpu_power/analyse.py RESULTS.zip --out DIR --no-sim

Outputs in --out (default results/investigation): inv04_gpu_energy.json, inv04_gpu_energy.md,
inv04_energy_pareto.png, inv04_interactivity_vs_throughput.png, inv04_lever_deltas.png and, when the simulator has a
preset for the measured device and model, inv04_sim_vs_measured.png.

With the INV-06 predictions file (results/investigation/inv06_gpu_predictions.json, written by predict.py before any GPU run) the
write-up also reports each lever's predicted against measured change, with the error in percentage points (--predictions PATH).

A results zip whose runs carry "synthetic": true (the test fixture) is refused unless --allow-synthetic is given, and
the write-up then opens with a banner. No result is invented: a missing figure is reported as missing.
"""
import argparse
import json
import math
import os
import re
import statistics
import subprocess
import sys
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
import common  # noqa: E402

DEFAULT_OUT = os.path.join(ROOT, "results", "investigation")
DEFAULT_PREDICTIONS = os.path.join(ROOT, "results", "investigation", "inv06_gpu_predictions.json")
DEFAULT_SIM = os.path.abspath(os.path.join(ROOT, "..", "Disaggregated_Inference_Sim"))

METRICS = {   # name -> (getter, unit, higher_is_better or None)
    "j_per_token_incl_idle": (lambda r: r["energy"]["idle_inclusive_j_per_output_token"], "J/token", False),
    "j_per_token_active": (lambda r: r["energy"]["active_j_per_output_token"], "J/token", False),
    "j_per_task": (lambda r: r["energy"]["j_per_task"], "J/task", False),
    "mean_power_w": (lambda r: r["energy"]["mean_power_w"], "W", None),
    "idle_power_w": (lambda r: r["idle"]["power_w"], "W", None),
    "task_latency_p50_s": (lambda r: (r["latency"].get("session_latency_s") or {}).get("p50"), "s", False),
    "tokens_per_s_per_gpu": (lambda r: r["throughput"]["tokens_per_s_per_gpu"], "tok/s", True),
    "tokens_per_s_per_user": (lambda r: r["throughput"]["tokens_per_s_per_user"], "tok/s", True),
    "ttft_p50_s": (lambda r: r["latency"]["ttft_s"]["p50"], "s", False),
    "ttft_p95_s": (lambda r: r["latency"]["ttft_s"]["p95"], "s", False),
    "tpot_p50_s": (lambda r: r["latency"]["tpot_s"]["p50"], "s", False),
    "tpot_p95_s": (lambda r: r["latency"]["tpot_s"]["p95"], "s", False),
    "prefix_cache_hit_rate": (lambda r: (r.get("prefix_cache") or {}).get("rate"), "fraction", True),
    "window_s": (lambda r: r["timing"]["window_s"], "s", None),
    "output_tokens_per_task": (lambda r: (r["latency"]["output_tokens"] / r["timing"]["sessions_done"]
                                         if r["latency"].get("output_tokens") and r["timing"].get("sessions_done") else None),
                               "tokens", None),
}
WORKLOAD_CHANGE_PCT = 5.0       # a lever that moves the output tokens per task by more than this changed the workload
ORDER = ["baseline", "prefix_cache", "kv_fp8", "chunked_prefill", "spec_ngram", "structured", "all_on"]


def load_zip(path):
    runs, env, status = [], None, None
    with zipfile.ZipFile(path) as z:
        for n in sorted(z.namelist()):
            if n.startswith("runs/") and n.endswith(".json") and not n.endswith("_outputs.json"):
                runs.append(json.loads(z.read(n)))
            elif n == "env.json":
                env = json.loads(z.read("env.json"))
            elif n == "sweep_status.json":
                status = json.loads(z.read(n))
    return runs, env, status


def spread(xs):
    xs = [x for x in xs if x is not None]
    if not xs:
        return None
    return {"mean": statistics.mean(xs), "sd": statistics.stdev(xs) if len(xs) > 1 else None, "min": min(xs),
            "max": max(xs), "n": len(xs)}


def aggregate(runs):
    """Per (config, concurrency): mean, sample sd, min, max and n over the repeats, for every metric."""
    groups = {}
    for r in runs:
        groups.setdefault((r["config"], r["concurrency"]), []).append(r)
    out = []
    for (cfg, conc), rs in groups.items():
        row = {"config": cfg, "concurrency": conc, "repeats": len(rs), "levers": rs[0]["levers"],
               "energy_method": sorted({r["energy"]["method"] for r in rs}),
               "sessions_done": [r["timing"]["sessions_done"] for r in rs],
               "failed_requests": sum(r["latency"]["requests_failed"] for r in rs)}
        for m, (g, _u, _h) in METRICS.items():
            row[m] = spread([g(r) for r in rs])
        out.append(row)
    key = lambda x: (ORDER.index(x["config"]) if x["config"] in ORDER else 99, x["config"], x["concurrency"])
    return sorted(out, key=key)


def deltas(agg):
    """Each configuration's change against the baseline at the same concurrency, in per cent of the baseline mean.
    'beyond_spread' is true when the change is larger than the larger of the two sample sds (needs 2+ repeats on both);
    with one repeat it is None, never true: a single run has no spread to compare with."""
    base = {a["concurrency"]: a for a in agg if a["config"] == "baseline"}
    out = []
    for a in agg:
        b = base.get(a["concurrency"])
        if a["config"] == "baseline" or b is None:
            continue
        d = {"config": a["config"], "concurrency": a["concurrency"]}
        for m in ("j_per_task", "j_per_token_incl_idle", "j_per_token_active", "tokens_per_s_per_gpu",
                  "tokens_per_s_per_user", "ttft_p50_s", "tpot_p50_s", "mean_power_w", "task_latency_p50_s",
                  "output_tokens_per_task"):
            x, y = a[m], b[m]
            if x and y and y["mean"]:
                pct = 100.0 * (x["mean"] - y["mean"]) / y["mean"]
                sds = [s for s in (x["sd"], y["sd"]) if s is not None]
                beyond = None if len(sds) < 2 else abs(x["mean"] - y["mean"]) > max(sds)
                d[m] = {"pct": pct, "beyond_spread": beyond}
        out.append(d)
    return out


def pareto_front(points):
    """Indices of points not dominated in (higher throughput, lower energy per token)."""
    keep = []
    for i, (x, y) in enumerate(points):
        if not any((x2 >= x and y2 <= y) and (x2 > x or y2 < y) for j, (x2, y2) in enumerate(points) if j != i):
            keep.append(i)
    return keep


# --------------------------------------------------------------------------------------------- simulator
SIM_DEVICES = [("B200", "b200"), ("H100", "h100"), ("A100", "a100"), ("T4", "t4"), ("L4", "l4")]    # NVML name -> simulator preset
SIM_LEVER_FLAGS = {"baseline": [], "prefix_cache": ["--prefix-caching"], "kv_fp8": ["--kv-format", "fp8"],
                   "chunked_prefill": ["--batch-policy", "chunked"]}
SIM_NOT_MODELLED = {"spec_ngram": "the simulator has no n-gram speculation (its speculative mode needs a draft model "
                                  "and an assumed acceptance rate)",
                    "structured": "the simulator has no constrained-decoding lever",
                    "all_on": "the combination includes levers the simulator does not model"}


def sim_device(gpu):
    name = gpu.get("name", "")
    for key, preset in SIM_DEVICES:
        # whole-word match for the short names: "L4" must not match "L40S" (no preset), "T4" not "GT4xx"
        if re.search(r"(?<![A-Za-z0-9])%s(?![A-Za-z0-9])" % key, name) if len(key) <= 2 else key in name:
            if preset == "a100":
                return "a100-40g" if gpu.get("memory_gb", 80) < 60 else "a100"
            return preset
    return None


def sim_command(sim_dir, device, model, run, flags):
    w = run["workload"]["summary"]
    t = run["timing"]
    turns = max(1, int(round(w["steps_per_session"])))
    sessions = max(1, t["sessions_done"])
    args = ["--mode", "colocated", "--prefill", "1", "--decode", "0", "--devices-per-instance", "1",
            "--device", device, "--model", model, "--kv-policy", "paged", "--seed", "1", "--json",
            "--rate", "%.4f" % max(run["throughput"]["tasks_per_s"], 1e-3), "--requests", str(sessions * turns),
            "--turns", str(turns), "--think", "%.3f" % (w["tool_wait_ms_mean_capped"] / 1000.0),
            "--prompt", str(int(w["new_input_per_later_step"] or w["first_input_tokens"])),
            "--output", str(int(max(1, w["output_per_step"]))), "--system-prompts", "1",
            "--system-len", str(int(w["system_tokens"]))] + flags
    py = os.path.join(sim_dir, ".venv", "bin", "python")
    return [py if os.path.exists(py) else sys.executable, "-m", "disagg_sim"] + args


def sim_compare(agg, runs, env, sim_dir, device_model=None):
    """The R4 GPU energy model against the measurement, same model, device and levers, where a preset exists. With
    ``device_model`` (an INV-07 fit file) every row also carries the fitted-device prediction (``fitted_*``): the two kinds of
    check docs/investigation.md keeps, (a) the uncalibrated datasheet model and (b) the fitted model, against the same measurement."""
    gpu = ((env or {}).get("gpu")) or runs[0]["meta"].get("gpu", {})
    device = sim_device(gpu)
    model = (runs[0]["meta"].get("model") or {}).get("sim_model")
    out = {"device_name": gpu.get("name"), "sim_device": device, "sim_model": model, "rows": [], "unavailable": []}
    if device is None:
        out["reason"] = "no simulator device preset for %r (presets: h100, a100, a100-40g, h200, b200, gb200, t4, l4)" % gpu.get("name")
        return out
    if model is None:
        out["reason"] = "the model has no simulator preset (llama3.2-1b and llama3-8b exist)"
        return out
    if not os.path.isdir(sim_dir):
        out["reason"] = "simulator not found at %s" % sim_dir
        return out
    for a in agg:
        cfg = a["config"]
        if cfg not in SIM_LEVER_FLAGS:
            out["unavailable"].append({"config": cfg, "concurrency": a["concurrency"], "reason": SIM_NOT_MODELLED.get(cfg, "not modelled")})
            continue
        rs = [r for r in runs if r["config"] == cfg and r["concurrency"] == a["concurrency"]]
        run = rs[0]
        flags = list(SIM_LEVER_FLAGS[cfg])
        if cfg == "chunked_prefill":
            flags += ["--max-num-batched-tokens", "2048"]
        cmd = sim_command(sim_dir, device, model, run, flags)
        env_ = dict(os.environ, PYTHONPATH=os.path.join(sim_dir, "src"))
        try:
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=300, env=env_)
            m = json.loads(p.stdout)
        except Exception as e:
            out["unavailable"].append({"config": cfg, "concurrency": a["concurrency"], "reason": "simulator run failed: %s" % e})
            continue
        e = m["energy"]
        sessions = max(1, run["timing"]["sessions_done"])
        row = {"config": cfg, "concurrency": a["concurrency"], "sim_cmd": " ".join(cmd[1:]),
               "sim_j_per_token": e["J_per_output_token"], "sim_j_per_task": e["total_J"] / sessions,
               "sim_ttft_p50_s": m["latency_s"]["ttft"]["p50"], "sim_tpot_p50_s": m["latency_s"]["tpot"]["p50"],
               "sim_avg_power_w": e["avg_power_W"]}
        for key, meas in (("j_per_token", a["j_per_token_incl_idle"]), ("j_per_task", a["j_per_task"]),
                          ("ttft_p50_s", a["ttft_p50_s"]), ("tpot_p50_s", a["tpot_p50_s"]),
                          ("avg_power_w", a["mean_power_w"])):
            if meas and meas["mean"]:
                row["measured_" + key] = meas["mean"]
                row["error_pct_" + key] = 100.0 * (row["sim_" + key] - meas["mean"]) / meas["mean"]
        if device_model:
            try:
                p2 = subprocess.run(cmd + ["--device-model", "fitted:" + device_model], capture_output=True, text=True, timeout=300, env=env_)
                m2 = json.loads(p2.stdout)
                e2 = m2["energy"]
                row.update({"fitted_j_per_token": e2["J_per_output_token"], "fitted_j_per_task": e2["total_J"] / sessions,
                            "fitted_ttft_p50_s": m2["latency_s"]["ttft"]["p50"], "fitted_tpot_p50_s": m2["latency_s"]["tpot"]["p50"],
                            "fitted_avg_power_w": e2["avg_power_W"]})
                for key in ("j_per_token", "j_per_task", "ttft_p50_s", "tpot_p50_s", "avg_power_w"):
                    if "measured_" + key in row:
                        row["error_pct_fitted_" + key] = 100.0 * (row["fitted_" + key] - row["measured_" + key]) / row["measured_" + key]
            except Exception as ex:
                row["fitted_unavailable"] = "fitted-device run failed: %s" % ex
        out["rows"].append(row)
    if out["rows"]:
        errs = [abs(r["error_pct_j_per_token"]) for r in out["rows"] if "error_pct_j_per_token" in r]
        out["summary"] = {"rows": len(out["rows"]), "median_abs_error_pct_j_per_token": statistics.median(errs) if errs else None,
                          "max_abs_error_pct_j_per_token": max(errs) if errs else None}
        ferrs = [abs(r["error_pct_fitted_j_per_token"]) for r in out["rows"] if "error_pct_fitted_j_per_token" in r]
        if device_model:
            out["summary"]["fitted_device_model"] = device_model
            out["summary"]["fitted_median_abs_error_pct_j_per_token"] = statistics.median(ferrs) if ferrs else None
            out["summary"]["fitted_max_abs_error_pct_j_per_token"] = max(ferrs) if ferrs else None
    out["method"] = ("Simulator run colocated on one device, paged KV, sessions at the measured session rate, turns = mean "
                     "steps, think time = mean capped tool wait (the simulator draws it exponentially, the harness "
                     "lognormally), new input per turn = mean new input of later steps, system prompt of the scaled length. "
                     "Error = (simulator - measured) / measured, measured idle-inclusive.")
    return out


# --------------------------------------------------------------------------------------------- predictions (INV-06)
PRED_METRICS = [("task_latency_p50_s", "task latency p50"), ("tokens_per_s_per_user", "tok/s/user"),
                ("tokens_per_s_per_gpu", "tok/s/GPU"), ("j_per_task", "J/task")]


def pred_gpu_key(gpu):
    """The predictions file's GPU key for a measured device: the simulator preset name, when the plan covers it."""
    return sim_device(gpu)


def prediction_check(agg, dl, env, runs, pred_path):
    """Each lever's predicted change against the measured change (both in per cent of the same-concurrency baseline), with the error
    in percentage points (predicted - measured) and whether the sign agrees. The predictions were written before any GPU run
    (predict.py, committed first): this is a test of the datasheet-preset model, not a fit. Absent file or GPU: says so."""
    out = {"file": pred_path, "rows": [], "unavailable": []}
    if not pred_path or not os.path.exists(pred_path):
        out["reason"] = "no predictions file at %s (run predict.py with the simulator's interpreter)" % pred_path
        return out
    pred = json.load(open(pred_path))
    gpu = ((env or {}).get("gpu")) or runs[0]["meta"].get("gpu", {})
    key = pred_gpu_key(gpu)
    if key is None or key not in pred.get("gpus", {}):
        out["reason"] = "the predictions cover %s; the measured device %r is not one of them" % (sorted(pred.get("gpus", {})), gpu.get("name"))
        return out
    out.update({"gpu": key, "simulator_commit": pred.get("simulator_commit"), "rung": pred.get("rung"),
                "model_predicted_for": pred["gpus"][key].get("model"), "model_measured": (runs[0]["meta"].get("model") or {}).get("model")})
    cap = ((env or {}).get("sweep") or {}).get("sessions_per_run")
    rows = [r for r in pred["rows"] if r["gpu"] == key]
    presets = sorted({r["sweep_preset"] for r in rows})
    preset = next((p for p in presets if common.SWEEP_PRESETS[p]["sessions_per_run"] == cap), presets[0] if presets else None)
    for d in dl:
        cands = [r for r in rows if r["config"] == d["config"] and r["concurrency"] == d["concurrency"] and r["sweep_preset"] == preset]
        if not cands:
            out["unavailable"].append({"config": d["config"], "concurrency": d["concurrency"], "reason": "no prediction for this configuration"})
            continue
        central = cands[0]
        if central.get("skipped"):
            out["unavailable"].append({"config": d["config"], "concurrency": d["concurrency"], "reason": central["skipped"]})
            continue
        row = {"config": d["config"], "concurrency": d["concurrency"], "note": central.get("note")}
        for m, _label in PRED_METRICS:
            if m not in d or "delta_pct" not in central or central["delta_pct"].get(m) is None:
                continue
            p = central["delta_pct"][m]
            lo_hi = [c["delta_pct"][m] for c in cands if c.get("delta_pct", {}).get(m) is not None]
            row[m] = {"predicted_pct": p, "measured_pct": d[m]["pct"], "error_pp": p - d[m]["pct"],
                      "sign_agrees": (p > 0) == (d[m]["pct"] > 0) if abs(p) > 0.5 and abs(d[m]["pct"]) > 0.5 else None,
                      "predicted_range_pct": [min(lo_hi), max(lo_hi)] if len(lo_hi) > 1 else None,
                      "beyond_spread": d[m]["beyond_spread"]}
        out["rows"].append(row)
    summ = {}
    for m, _l in PRED_METRICS:
        errs = [r[m]["error_pp"] for r in out["rows"] if m in r]
        signs = [r[m]["sign_agrees"] for r in out["rows"] if m in r and r[m]["sign_agrees"] is not None]
        if errs:
            summ[m] = {"rows": len(errs), "median_abs_error_pp": statistics.median(abs(e) for e in errs),
                       "max_abs_error_pp": max(abs(e) for e in errs), "sign_agrees": sum(signs), "sign_compared": len(signs)}
    out["summary"] = summ
    out["method"] = ("Change from the baseline at the same concurrency, predicted by the simulator on the datasheet preset (predict.py; "
                     "written before the run) against measured. error_pp = predicted - measured, in percentage points. sign_agrees is "
                     "left empty when either change is under 0.5%.")
    return out


# --------------------------------------------------------------------------------------------- charts
def charts(agg, dl, sim, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    pal = ["#4c78a8", "#f58518", "#54a24b", "#b279a2", "#e45756", "#72b7b2", "#9d755d", "#bab0ac"]
    cfgs = [c for c in ORDER if any(a["config"] == c for a in agg)] + sorted({a["config"] for a in agg} - set(ORDER))
    col = {c: pal[i % len(pal)] for i, c in enumerate(cfgs)}
    files = []

    def rows_of(c):
        return sorted([a for a in agg if a["config"] == c], key=lambda a: a["concurrency"])

    fig, ax = plt.subplots(figsize=(7, 4.6))
    for c in cfgs:
        rs = [a for a in rows_of(c) if a["tokens_per_s_per_gpu"] and a["tokens_per_s_per_user"]]
        if rs:
            ax.plot([a["tokens_per_s_per_gpu"]["mean"] for a in rs], [a["tokens_per_s_per_user"]["mean"] for a in rs],
                    "-o", color=col[c], label=c, ms=4)
            for a in rs:
                ax.annotate(str(a["concurrency"]), (a["tokens_per_s_per_gpu"]["mean"], a["tokens_per_s_per_user"]["mean"]),
                            fontsize=7, xytext=(3, 3), textcoords="offset points")
    ax.set_xlabel("tokens/s per GPU (output tokens over the whole window, tool waits included)")
    ax.set_ylabel("tokens/s per user (mean of 1/TPOT)")
    ax.set_title("Interactivity against throughput; point labels are concurrency")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)
    f = os.path.join(out, "inv04_interactivity_vs_throughput.png")
    fig.tight_layout()
    fig.savefig(f, dpi=140)
    plt.close(fig)
    files.append(f)

    pts, lab = [], []
    for a in agg:
        if a["tokens_per_s_per_gpu"] and a["j_per_token_incl_idle"]:
            pts.append((a["tokens_per_s_per_gpu"]["mean"], a["j_per_token_incl_idle"]["mean"]))
            lab.append(a)
    fig, ax = plt.subplots(figsize=(7, 4.6))
    for c in cfgs:
        xs = [(p, l) for p, l in zip(pts, lab) if l["config"] == c]
        ax.scatter([p[0] for p, _ in xs], [p[1] for p, _ in xs], color=col[c], label=c, s=28)
    fr = sorted(pareto_front(pts), key=lambda i: pts[i][0])
    ax.plot([pts[i][0] for i in fr], [pts[i][1] for i in fr], "k--", lw=1, label="Pareto front")
    ax.set_xlabel("tokens/s per GPU")
    ax.set_ylabel("energy per output token, idle-inclusive (J)")
    ax.set_title("Energy against throughput (lower right is better)")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)
    f = os.path.join(out, "inv04_energy_pareto.png")
    fig.tight_layout()
    fig.savefig(f, dpi=140)
    plt.close(fig)
    files.append(f)

    concs = sorted({d["concurrency"] for d in dl})
    if dl:
        fig, ax = plt.subplots(figsize=(7.5, 4.4))
        names = [c for c in cfgs if c != "baseline"]
        w = 0.8 / max(len(concs), 1)
        for k, cn in enumerate(concs):
            ys = [next((d["j_per_task"]["pct"] for d in dl if d["config"] == c and d["concurrency"] == cn and "j_per_task" in d), 0.0)
                  for c in names]
            ax.bar([i + k * w for i in range(len(names))], ys, w, label="concurrency %d" % cn, color=pal[k % len(pal)])
        ax.axhline(0, color="k", lw=0.8)
        ax.set_xticks([i + 0.4 - w / 2 for i in range(len(names))])
        ax.set_xticklabels(names, rotation=20, fontsize=8)
        ax.set_ylabel("energy per task against baseline (%)")
        ax.set_title("Lever deltas (negative is less energy per task)")
        ax.legend(fontsize=7)
        ax.grid(alpha=0.3, axis="y")
        f = os.path.join(out, "inv04_lever_deltas.png")
        fig.tight_layout()
        fig.savefig(f, dpi=140)
        plt.close(fig)
        files.append(f)

    if sim and sim.get("rows"):
        fig, ax = plt.subplots(figsize=(6, 4.6))
        for r in sim["rows"]:
            if "measured_j_per_token" in r:
                ax.scatter(r["measured_j_per_token"], r["sim_j_per_token"], color=col.get(r["config"], "k"))
                ax.annotate("%s c%d" % (r["config"], r["concurrency"]), (r["measured_j_per_token"], r["sim_j_per_token"]),
                            fontsize=6, xytext=(3, 3), textcoords="offset points")
        lo = min(min(r["measured_j_per_token"], r["sim_j_per_token"]) for r in sim["rows"] if "measured_j_per_token" in r) * 0.8
        hi = max(max(r["measured_j_per_token"], r["sim_j_per_token"]) for r in sim["rows"] if "measured_j_per_token" in r) * 1.2
        ax.plot([lo, hi], [lo, hi], "k--", lw=0.8)
        ax.set_xlabel("measured, J per output token (idle-inclusive)")
        ax.set_ylabel("simulator, J per output token")
        ax.set_title("R4 GPU energy model against measurement")
        ax.grid(alpha=0.3)
        f = os.path.join(out, "inv04_sim_vs_measured.png")
        fig.tight_layout()
        fig.savefig(f, dpi=140)
        plt.close(fig)
        files.append(f)
    return files


# --------------------------------------------------------------------------------------------- write-up
def fmt(s, nd=3, pct=False):
    if not s:
        return "n/a"
    m = s["mean"]
    t = ("%.1f%%" % (100 * m)) if pct else ("%.*g" % (nd, m))
    if s["sd"] is not None:
        t += " ± %.*g" % (2, (100 * s["sd"]) if pct else s["sd"])
    return t


def pctfmt(d, m):
    x = d.get(m)
    if not x:
        return "n/a"
    t = "%+.1f%%" % x["pct"]
    if x["beyond_spread"] is False:
        t += " (within spread)"
    elif x["beyond_spread"] is None:
        t += " (n=1, no spread)"
    return t


def markdown(res, files):
    r0 = res["env"] or {}
    gpu = res["gpu"]
    L = []
    w = L.append
    w("# Investigation INV-04: measured GPU energy for agentic serving")
    w("")
    if res["synthetic"]:
        w("> **SYNTHETIC FIXTURE. These numbers were generated by a test and are not measurements.**")
        w("")
    w("Source: `%s`. Every figure below states how it was obtained; nothing here is a simulation except the section "
      "that says so." % res["source_zip"])
    w("")
    w("## Headline")
    w("")
    for h in res["headline"]:
        w("- " + h)
    w("")
    w("## Setup")
    w("")
    w("| Item | Value |")
    w("|---|---|")
    w("| GPU | %s, %s GB, compute capability %s, power limit %s W, MIG: %s |" % (
        gpu.get("name"), gpu.get("memory_gb"), gpu.get("compute_capability"), gpu.get("power_limit_w"), gpu.get("mig_enabled")))
    w("| Driver, CUDA runtime | %s, %s |" % (gpu.get("driver"), r0.get("cuda_runtime")))
    pk = r0.get("packages", {})
    w("| vLLM, torch, transformers, nvidia-ml-py | %s, %s, %s, %s |" % (pk.get("vllm"), pk.get("torch"), pk.get("transformers"), pk.get("nvidia-ml-py")))
    w("| Model | %s, max length %s |" % (res["model"].get("model"), res["model"].get("max_model_len")))
    sc = res["scaling"]
    if sc:
        w("| Workload | INV-03 fit, class `%s`; lengths scaled by %s (fit system+user+steps x growth to %.0f%% of the model length), steps capped at %s, tool waits capped at %s s, fan-out off |" % (
            res.get("trace_class", "interactive"), sc.get("scale"), 100 * sc.get("context_fraction", 0), sc.get("max_steps"), res["tool_wait_cap_s"]))
    w("| Energy source | %s |" % ", ".join(res["energy_methods"]))
    w("| Repeats | %s per configuration and concurrency |" % res["repeats"])
    pg = r0.get("prompt_generator")
    if pg:                              # absent in zips made before 4 Dec 2026 (generator version 1)
        w("| Prompt generator | version %s |" % pg.get("version"))
    w("")
    w("## Results")
    w("")
    w("Mean ± sample sd over the repeats (no sd with one repeat). Energy is idle-inclusive: the whole window, tool waits included.")
    w("")
    w("| Config | Conc | tok/s/GPU | tok/s/user | TTFT p50/p95 (s) | TPOT p50/p95 (ms) | J/token (incl. idle) | J/token (active) | J/task | Mean W | Idle W | Prefix hit |")
    w("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for a in res["aggregate"]:
        w("| %s | %d | %s | %s | %s / %s | %s / %s | %s | %s | %s | %s | %s | %s |" % (
            a["config"], a["concurrency"], fmt(a["tokens_per_s_per_gpu"]), fmt(a["tokens_per_s_per_user"]),
            fmt(a["ttft_p50_s"]), fmt(a["ttft_p95_s"]), fmt(_ms(a["tpot_p50_s"])), fmt(_ms(a["tpot_p95_s"])),
            fmt(a["j_per_token_incl_idle"]), fmt(a["j_per_token_active"]), fmt(a["j_per_task"]),
            fmt(a["mean_power_w"], 3), fmt(a["idle_power_w"], 3), fmt(a["prefix_cache_hit_rate"], 3, True)))
    w("")
    w("## Lever deltas against the baseline (same concurrency)")
    w("")
    w("| Config | Conc | J/task | J/token (incl. idle) | tok/s/GPU | tok/s/user | TTFT p50 | TPOT p50 | Task latency p50 |")
    w("|---|---|---|---|---|---|---|---|---|")
    for d in res["deltas"]:
        w("| %s | %d | %s | %s | %s | %s | %s | %s | %s |" % (d["config"], d["concurrency"], pctfmt(d, "j_per_task"),
          pctfmt(d, "j_per_token_incl_idle"), pctfmt(d, "tokens_per_s_per_gpu"), pctfmt(d, "tokens_per_s_per_user"),
          pctfmt(d, "ttft_p50_s"), pctfmt(d, "tpot_p50_s"), pctfmt(d, "task_latency_p50_s")))
    w("")
    w("### Workload check: output tokens per task")
    w("")
    changed = [d for d in res["deltas"] if d.get("output_tokens_per_task") and abs(d["output_tokens_per_task"]["pct"]) > WORKLOAD_CHANGE_PCT]
    if not changed:
        w("Output tokens per task (completion tokens of the window over sessions done) stay within %.0f%% of the baseline in every "
          "configuration: the levers did not change the amount of output, so J/task compares like with like." % WORKLOAD_CHANGE_PCT)
    for d in changed:
        w("- `%s` at concurrency %d: output tokens per task %+.1f%% against the baseline. The lever changed the workload (the "
          "model stopped earlier or later), so J/task and task latency are not a like-for-like speed-up; compare J/token." % (
              d["config"], d["concurrency"], d["output_tokens_per_task"]["pct"]))
    w("")
    w("Charts: `%s`." % "`, `".join(os.path.basename(f) for f in files))
    w("")
    w("## Comparison with the R4 simulator (`Disaggregated_Inference_Sim`)")
    w("")
    s = res["sim"]
    if not s or not s.get("rows"):
        w("Not available for this run: %s." % ((s or {}).get("reason") or "no comparable configuration"))
    else:
        w("Device `%s`, model `%s`. %s" % (s["sim_device"], s["sim_model"], s["method"]))
        w("")
        w("| Config | Conc | J/token sim | J/token measured | error | J/task sim | J/task measured | error | TPOT p50 error |")
        w("|---|---|---|---|---|---|---|---|---|")
        for r in s["rows"]:
            w("| %s | %d | %.3g | %s | %s | %.3g | %s | %s | %s |" % (
                r["config"], r["concurrency"], r["sim_j_per_token"], _g(r.get("measured_j_per_token")), _e(r.get("error_pct_j_per_token")),
                r["sim_j_per_task"], _g(r.get("measured_j_per_task")), _e(r.get("error_pct_j_per_task")), _e(r.get("error_pct_tpot_p50_s"))))
        if s.get("summary"):
            w("")
            w("Median absolute error of J per token: %s%%; maximum: %s%%. The simulator's power coefficients are datasheet-based and labelled illustrative; this table is their first calibration against a measurement." % (
                _g(s["summary"]["median_abs_error_pct_j_per_token"]), _g(s["summary"]["max_abs_error_pct_j_per_token"])))
    for u in (s or {}).get("unavailable", []):
        w("- `%s` at concurrency %s not compared: %s." % (u["config"], u["concurrency"], u["reason"]))
    w("")
    w("## Predicted against measured (INV-06, datasheet presets)")
    w("")
    pc = res.get("prediction_check") or {}
    if not pc.get("rows"):
        w("Not available for this run: %s." % (pc.get("reason") or "no comparable configuration"))
    else:
        w("Simulator %s, GPU `%s`. %s" % (pc.get("simulator_commit"), pc["gpu"], pc["method"]))
        w("")
        w("| Config | Conc | " + " | ".join("%s: pred / meas / err" % l for _m, l in PRED_METRICS) + " |")
        w("|---|---|" + "---|" * len(PRED_METRICS))
        for r in pc["rows"]:
            cells = []
            for m, _l in PRED_METRICS:
                x = r.get(m)
                cells.append("n/a" if not x else "%+.1f%% / %+.1f%% / %+.1f pp%s" % (
                    x["predicted_pct"], x["measured_pct"], x["error_pp"], "" if x["sign_agrees"] in (None, True) else " (sign differs)"))
            w("| %s | %d | %s |" % (r["config"], r["concurrency"], " | ".join(cells)))
        w("")
        for m, l in PRED_METRICS:
            sm = (pc.get("summary") or {}).get(m)
            if sm:
                w("- %s: median absolute error %.1f pp, maximum %.1f pp over %d rows; sign agrees in %d of %d comparable rows." % (
                    l, sm["median_abs_error_pp"], sm["max_abs_error_pp"], sm["rows"], sm["sign_agrees"], sm["sign_compared"]))
        if pc.get("model_predicted_for") != pc.get("model_measured"):
            w("- The predictions were made for `%s`; the measured run served `%s`: the comparison is only partly like for like." % (
                pc.get("model_predicted_for"), pc.get("model_measured")))
    for u in (pc or {}).get("unavailable", []):
        w("- `%s` at concurrency %s has no prediction to compare: %s." % (u["config"], u["concurrency"], u["reason"]))
    w("")
    w("## Method notes")
    w("")
    w("- **What NVML measures.** Board power of the GPU: die, HBM and board losses. It excludes the host CPU, DRAM, network "
      "and cooling, so a rack-level energy figure is higher by those shares.")
    w("- **Sampling.** NVML is polled at %s Hz. Its power reading is averaged inside the driver over an interval of roughly "
      "0.1 to 1 s depending on the part, so it smooths short bursts. Where the GPU has the cumulative energy counter, run "
      "energy is the counter's difference between the window ends (counter and integral agree to %s); otherwise power is "
      "integrated with the trapezoid rule. The method is named per row." % (
          res["hz"], res["counter_vs_integral_text"]))
    w("- **Idle-inclusive and active.** Idle power is measured for the idle period of each run with the model loaded and no "
      "requests. Active energy subtracts that idle power over the window. Tool waits are inside the window, as in a real "
      "agent fleet, so idle-inclusive figures depend on the wait cap and on concurrency.")
    w("- **Load.** Closed loop, a fixed number of sessions per run, a warm-up with other sessions first (so a shared prefix "
      "is already cached when prefix caching is on). Sessions are synthetic: lengths come from the INV-03 fit and are "
      "scaled down; prompt text is synthetic tool-output-like text, so n-gram speculation sees a plausible but not real "
      "acceptance rate. The last sessions of a window run at lower concurrency (tail effect).")
    w("- **Shared tenancy.** A rented or Colab GPU may share the host, the power budget and the PCIe fabric with other "
      "tenants; a MIG slice shares the board's power reading. The harness refuses MIG unless told otherwise. Neighbour "
      "load cannot be observed from inside the VM, so the repeat spread is the only check.")
    w("- **Which parts.** Colab offers older parts (T4, L4, A100), so a figure for a modern part (H100, B200) needs the "
      "rented-GPU run (`scripts/gpu_power/rented_gpu.md`). Figures from different parts are not interchangeable.")
    w("- **Clocks and thermals.** SM and memory clocks and temperature are logged per sample; throttling shows as a clock drop "
      "in the CSV. Runs are not thermally equilibrated beyond the idle period and warm-up.")
    w("")
    return "\n".join(L) + "\n"


def _ms(s):
    if not s:
        return None
    return {k: (v * 1000 if isinstance(v, (int, float)) and k in ("mean", "sd", "min", "max") else v) for k, v in s.items()}


def _g(x):
    return "n/a" if x is None else "%.3g" % x


def _e(x):
    return "n/a" if x is None else "%+.0f%%" % x


def headline(agg, dl, sim, synthetic, pred=None):
    h = []
    base = [a for a in agg if a["config"] == "baseline"]
    if not base:
        return ["No baseline configuration in the results; lever deltas are not available."]
    for conc in sorted({a["concurrency"] for a in agg}):
        cand = [d for d in dl if d["concurrency"] == conc and "j_per_task" in d]
        if cand:
            best = min(cand, key=lambda d: d["j_per_task"]["pct"])
            tag = {True: "beyond the repeat spread", False: "within the repeat spread", None: "single repeat, no spread"}[best["j_per_task"]["beyond_spread"]]
            h.append("At concurrency %d the largest change in energy per task is `%s`: %+.1f%% against the baseline (%s)." % (
                conc, best["config"], best["j_per_task"]["pct"], tag))
    if sim and sim.get("summary"):
        s = sim["summary"]
        h.append("The R4 simulator's J per token differs from the measurement by a median of %s%% (maximum %s%%) over %d configurations." % (
            _g(s["median_abs_error_pct_j_per_token"]), _g(s["max_abs_error_pct_j_per_token"]), s["rows"]))
    elif sim:
        h.append("No simulator comparison for this device and model: %s." % sim.get("reason", "none comparable"))
    if pred and pred.get("summary"):
        for m, l in PRED_METRICS:
            sm = pred["summary"].get(m)
            if sm:
                h.append("Predicted against measured change in %s (datasheet-preset simulator, predictions written before the run): "
                         "median absolute error %.1f percentage points over %d configurations." % (l, sm["median_abs_error_pp"], sm["rows"]))
    if synthetic:
        h.append("These are synthetic test numbers; no conclusion may be drawn from them.")
    return h


def analyse(zip_path, out_dir, sim_dir=DEFAULT_SIM, use_sim=True, allow_synthetic=False, device_model=None,
            predictions=DEFAULT_PREDICTIONS):
    runs, env, status = load_zip(zip_path)
    if not runs:
        raise SystemExit("no runs/*.json in %s" % zip_path)
    empty = [r for r in runs if not (r.get("latency") or {}).get("requests_ok")]
    if empty:
        names = ", ".join("%s c=%s r=%s" % (r["config"], r["concurrency"], r.get("repeat")) for r in empty)
        errs = sorted({e for r in empty for e in (r.get("latency") or {}).get("errors", [])})[:5]
        print("excluded, no successful requests in the window: %s%s" % (names, ("; errors: " + "; ".join(errs)) if errs else ""))
        runs = [r for r in runs if r not in empty]
        if not runs:
            raise SystemExit("no run in %s served a request: the load generator or the server failed, so there is "
                             "nothing to analyse (see the notebook's sweep output or sweep_status.json)" % zip_path)
    synthetic = any(r.get("synthetic") for r in runs)
    if synthetic and not allow_synthetic:
        raise SystemExit("the zip holds synthetic fixture runs; pass --allow-synthetic and a scratch --out to analyse it")
    os.makedirs(out_dir, exist_ok=True)
    agg = aggregate(runs)
    dl = deltas(agg)
    sim = sim_compare(agg, runs, env, sim_dir, device_model) if use_sim else {"reason": "--no-sim", "rows": [], "unavailable": []}
    cvi = [r["energy"]["counter_vs_integral"] for r in runs if r["energy"].get("counter_vs_integral")]
    res = {
        "schema": "inv04_gpu_energy_v1", "synthetic": synthetic, "source_zip": os.path.basename(zip_path),
        "env": env, "gpu": runs[0]["meta"].get("gpu", {}), "model": runs[0]["meta"].get("model", {}),
        "scaling": runs[0]["workload"].get("scaling"), "trace_class": (runs[0]["workload"].get("scaling") or {}).get("trace_class", "interactive"),
        "tool_wait_cap_s": runs[0]["workload"].get("tool_wait_cap_s"), "repeats": max(a["repeats"] for a in agg),
        "energy_methods": sorted({m for a in agg for m in a["energy_method"]}), "hz": (env or {}).get("sweep", {}).get("hz", 20),
        "counter_vs_integral": spread(cvi),
        "counter_vs_integral_text": ("%.1f%% to %.1f%% over runs" % (100 * min(cvi) - 100, 100 * max(cvi) - 100)) if cvi else "not applicable (no counter on this GPU)",
        "status": status, "aggregate": agg, "deltas": dl, "sim": sim,
        "prediction_check": prediction_check(agg, dl, env, runs, predictions),
        "headline": None,
        "metric_units": {m: u for m, (_g_, u, _h) in METRICS.items()},
    }
    res["headline"] = headline(agg, dl, sim, synthetic, res["prediction_check"])
    res["counter_vs_integral_text"] = res["counter_vs_integral_text"].replace("+-", "")
    files = charts(agg, dl, sim, out_dir)
    with open(os.path.join(out_dir, "inv04_gpu_energy.json"), "w") as f:
        json.dump(res, f, indent=1, sort_keys=True, default=str)
    with open(os.path.join(out_dir, "inv04_gpu_energy.md"), "w") as f:
        f.write(markdown(res, files))
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("zip")
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--sim-dir", default=DEFAULT_SIM)
    ap.add_argument("--no-sim", action="store_true")
    ap.add_argument("--allow-synthetic", action="store_true")
    ap.add_argument("--device-model", metavar="FIT_JSON", help="an INV-07 device fit (inv07_device_<gpu>.json): every simulator row "
                    "also gets the fitted-device prediction, beside the uncalibrated one (the confirmation loop's two checks)")
    ap.add_argument("--predictions", default=DEFAULT_PREDICTIONS, help="the INV-06 predictions file (predict.py), written before the run")
    a = ap.parse_args(argv)
    r = analyse(a.zip, a.out, a.sim_dir, not a.no_sim, a.allow_synthetic, a.device_model, a.predictions)
    print("\n".join(r["headline"]))


if __name__ == "__main__":
    main()
