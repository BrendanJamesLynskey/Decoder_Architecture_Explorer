#!/usr/bin/env python3
"""INV-26b: score the GB10 (DGX Spark) run against the prediction committed before it.

    python3 scripts/gpu_power/score_gb10.py gb10_results_<date>.zip            # or the gb10_out directory
    python3 scripts/gpu_power/score_gb10.py ZIP [--prediction P] [--out-dir D] [--tol 10] [--max-cv 10] [--no-chart]

Reads the zip written by `run_gb10.sh` (per stage: `runs/*.json`, `env.json`, `logs/*.server.log`, `sweep_status.json`; at the top:
`run_manifest.json`) and the committed prediction (`results/investigation/inv26_gb10_prediction_2026-12-05.json`, never written).
Writes `inv26b_gb10_score.json`, `inv26b_gb10_score.md` (generated from the JSON) and `inv26b_gb10_tokens_per_user.png`
into `results/investigation/` (or --out-dir).

What is scored, per cell (stage, configuration, concurrency); the pairing is the one in `inv26_gb10_run_plan.md`:
  * tokens/s per user      mean of 1/TPOT over the measured window       (run.throughput.tokens_per_s_per_user)
  * tokens/s total         output tokens over the window                 (run.throughput.tokens_per_s_per_gpu)
  * task latency p50       session latency p50                           (run.latency.session_latency_s.p50)
  * KV capacity, sessions  vLLM's logged "GPU KV cache size: N tokens" divided by the run's mean prompt length per request
                           (prompt tokens over successful requests: the context a request carries, history included)
  * GPU-domain J per task  active J per task (window energy minus the run's idle power x window) against the dynamic part of the
                           prediction, j_per_task x (1 - idle_power_share). Measured energy is the GPU domain at 1 Hz: a lower bound
                           on the box. The idle-inclusive J per task against the whole-SoC prediction is shown as a ratio only.
  * binding limit          tokens/s per user against the bandwidth roofline: 273 GB/s over the bytes read per token. Floor of bytes =
                           the weights (parameters x bytes per weight); the KV read at the mean context is added for the implied
                           bandwidth. Read by the reader, not a hidden verdict: the fraction is printed with a plain label.
Position: `inside` when the mean over repeats is within --tol percent of the predicted value, else `above` or `below`. Error is
(measured - predicted) / predicted in percent, on the mean, with each repeat's error and min, max, standard deviation and
coefficient of variation beside it. Repeats disagree when the coefficient of variation exceeds --max-cv or their positions differ.
Not scorable on this machine (listed, never estimated): box-level J per task and the idle share of the box.
Nothing here needs a GPU. A missing stage, a failed configuration, a failed run, an empty power trace and a partial zip are
reported in the output, never raised.
"""
import argparse
import glob
import json
import math
import os
import re
import statistics
import sys
import time
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
RES = os.path.join(ROOT, "results", "investigation")
PREDICTION = os.path.join(RES, "inv26_gb10_prediction_2026-12-05.json")
SCHEMA = "inv26b_gb10_score_v1"
BANDWIDTH_GB_S = 273.0

# Parameters of the models in the stages (model cards: Llama-3.1-8B 8.03 billion, Llama-3.1-70B 70.55 billion) and bytes per weight.
PARAMS_B = {"llama3-8b": 8.03, "llama3-70b": 70.55}
BYTES_PER_WEIGHT = {"bf16": 2.0, "fp8": 1.0}
STAGE_ORDER = ["8b-bf16", "8b-fp8", "70b-fp8"]
METRICS = [  # (key, label, unit, digits)
    ("tokens_per_s_per_user", "tokens/s per user", "tok/s", 2),
    ("tokens_per_s_total", "tokens/s total", "tok/s", 2),
    ("task_latency_p50_s", "task latency p50", "s", 1),
    ("kv_capacity_sessions", "KV capacity", "sessions", 1),
    ("j_per_task_gpu_dynamic", "GPU-domain J per task (lower bound)", "J", 0),
]
NOT_SCORABLE = [
    {"quantity": "j_per_task (box level)", "reason": "the prediction is the whole SoC with a static 25 W assumed; the machine reports GPU-domain "
     "power only (nvidia-smi power.draw at 1 Hz), so CPU, memory and board energy are not measured; the GPU-domain figure is a lower bound"},
    {"quantity": "idle_power_share", "reason": "the idle share of the box cannot be measured here; the GPU-domain idle power is reported as "
     "such (about 4 W on the smoke check), which is a different quantity"},
]


# ---------------------------------------------------------------------------------------------------- reading the input
class Source:
    """A results zip or a results directory, as a flat list of '/'-separated names and a reader."""

    def __init__(self, path):
        self.path = path
        self.z = None
        if os.path.isdir(path):
            self._names = sorted(os.path.relpath(f, path).replace(os.sep, "/")
                                 for f in glob.glob(os.path.join(path, "**", "*"), recursive=True) if os.path.isfile(f))
        else:
            self.z = zipfile.ZipFile(path)
            self._names = sorted(n for n in self.z.namelist() if not n.endswith("/"))

    def names(self):
        return self._names

    def read(self, name):
        if self.z is not None:
            return self.z.read(name)
        with open(os.path.join(self.path, name), "rb") as f:
            return f.read()

    def json(self, name):
        """The parsed JSON of a member, or (None, message) when it is unreadable."""
        try:
            return json.loads(self.read(name).decode("utf-8", "replace")), None
        except Exception as e:  # noqa: BLE001 - any bad member is reported, not raised
            return None, "%s unreadable (%s: %s)" % (name, type(e).__name__, str(e)[:80])


def split_stage(name):
    """('<prefix>/<stage>', 'runs/x.json') for a member under a runs/ folder, else None. The stage is the folder holding runs/."""
    parts = name.split("/")
    if "runs" in parts[:-1]:
        i = parts.index("runs")
        return "/".join(parts[:i]), "/".join(parts[i:])
    return None


def stage_name(prefix):
    return prefix.split("/")[-1] if prefix else ""


def kv_tokens_from_log(text):
    """vLLM logs 'GPU KV cache size: 635,833 tokens'. Returns the last such number, or None."""
    hits = re.findall(r"GPU KV cache size:\s*([0-9][0-9,]*)\s*tokens", text)
    return int(hits[-1].replace(",", "")) if hits else None


def load_run(src, name, issues):
    r, err = src.json(name)
    if err:
        issues.append(err)
        return None
    if not isinstance(r, dict) or r.get("schema") != "gpu_power_run_v1":
        issues.append("%s: not a gpu_power_run_v1 record, skipped" % name)
        return None
    return r


def power_trace_empty(src, prefix, run):
    """True when the run has no power samples: the record says so, or its CSV holds no data rows."""
    en = run.get("energy") or {}
    if not en.get("samples") or not run.get("sample_rows") or en.get("window_j") in (None, 0, 0.0):
        return True
    csv = run.get("power_csv")
    if csv:
        n = (prefix + "/" if prefix else "") + csv
        if n in src.names():
            try:
                rows = [l for l in src.read(n).decode("utf-8", "replace").splitlines() if l.strip()]
            except Exception:  # noqa: BLE001
                return False
            return len(rows) <= 1
    return False


def read_stages(src):
    """{stage: {"prefix", "runs": [(run, power_empty)], "status", "kv_tokens": {config: n}, "issues": [...], "env"}}."""
    stages = {}
    names = src.names()
    for n in names:
        sp = split_stage(n)
        if not sp:
            continue
        prefix, rel = sp
        st = stages.setdefault(stage_name(prefix) or "(root)", {"prefix": prefix, "runs": [], "status": None, "kv_tokens": {},
                                                               "issues": [], "env": None, "idle_w": []})
        if rel.endswith(".json") and not rel.endswith("_outputs.json"):
            r = load_run(src, n, st["issues"])
            if r is not None:
                st["runs"].append((r, power_trace_empty(src, prefix, r)))
    for stage, st in stages.items():
        p = st["prefix"] + "/" if st["prefix"] else ""
        if p + "sweep_status.json" in names:
            s, err = src.json(p + "sweep_status.json")
            if err:
                st["issues"].append(err)
            elif isinstance(s, list):
                st["status"] = s
        if p + "env.json" in names:
            e, err = src.json(p + "env.json")
            if err:
                st["issues"].append(err)
            elif isinstance(e, dict):
                st["env"] = {"vllm": (e.get("packages") or {}).get("vllm"), "platform": e.get("platform"),
                             "gpu": (e.get("gpu") or {}).get("name") if isinstance(e.get("gpu"), dict) else None}
        for n in names:
            if n.startswith(p + "logs/") and n.endswith(".server.log"):
                cfg = os.path.basename(n)[:-len(".server.log")]
                try:
                    k = kv_tokens_from_log(src.read(n).decode("utf-8", "replace"))
                except Exception as e:  # noqa: BLE001
                    k = None
                    st["issues"].append("%s unreadable (%s)" % (n, type(e).__name__))
                if k is not None:
                    st["kv_tokens"][cfg] = k
        st["idle_w"] = [r["idle"]["power_w"] for r, _ in st["runs"] if isinstance(r.get("idle"), dict) and r["idle"].get("power_w") is not None]
    manifest = None
    for n in names:
        if os.path.basename(n) == "run_manifest.json" and n.count("/") <= 1:
            manifest, _ = src.json(n)
            break
    return stages, manifest


# ---------------------------------------------------------------------------------------------------- numbers
def num(x):
    return x if isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) else None


def get(d, *path):
    for k in path:
        if not isinstance(d, dict):
            return None
        d = d.get(k)
    return num(d)


def spread(xs):
    xs = [x for x in xs if x is not None]
    if not xs:
        return None
    m = statistics.mean(xs)
    sd = statistics.stdev(xs) if len(xs) > 1 else None
    return {"n": len(xs), "mean": m, "min": min(xs), "max": max(xs), "sd": sd,
            "cv_pct": (100.0 * sd / m if sd is not None and m else None)}


def err_pct(measured, predicted):
    if measured is None or not predicted:
        return None
    return 100.0 * (measured - predicted) / predicted


def position(e, tol):
    if e is None:
        return None
    return "inside" if abs(e) <= tol else ("above" if e > 0 else "below")


def score_metric(pred, per_repeat, tol, max_cv, note=None, label=None):
    """One predicted value against the per-repeat measured values (None where a repeat has none)."""
    vals = [v for v in per_repeat if v is not None]
    sp = spread(vals)
    out = {"predicted": pred, "per_repeat": per_repeat, "spread": sp, "note": note, "label": label}
    if not sp:
        out.update(measured=None, error_pct=None, position=None, per_repeat_error_pct=[None] * len(per_repeat),
                   repeats_agree=None, status="no data")
        return out
    errs = [err_pct(v, pred) for v in per_repeat]
    positions = {position(e, tol) for e in errs if e is not None}
    cv = sp["cv_pct"]
    agree = None
    if len(vals) > 1:
        agree = not ((cv is not None and cv > max_cv) or len(positions) > 1)
    e = err_pct(sp["mean"], pred)
    out.update(measured=sp["mean"], error_pct=e, position=position(e, tol), per_repeat_error_pct=errs, repeats_agree=agree,
               status="scored")
    return out


# ---------------------------------------------------------------------------------------------------- scoring
def roofline(row, stage, mean_ctx, conc, per_user):
    """Bandwidth roofline reading of the measured tokens/s per user. None where an input is missing."""
    p_b = PARAMS_B.get(row.get("model"))
    bpw = BYTES_PER_WEIGHT.get(row.get("weights"))
    if p_b is None or bpw is None:
        return {"status": "no roofline: unknown model or weight format %s/%s" % (row.get("model"), row.get("weights"))}
    w_bytes = p_b * 1e9 * bpw
    ceiling = BANDWIDTH_GB_S * 1e9 / w_bytes
    out = {"bandwidth_gb_s": BANDWIDTH_GB_S, "weights_gb": w_bytes / 1e9, "weights_only_ceiling_tok_s_per_user": ceiling,
           "predicted_step_memory_s": (row.get("decode_step_s") or {}).get("memory"), "measured_tok_s_per_user": per_user}
    if per_user is None:
        out["status"] = "no measured tokens/s per user"
        return out
    frac = per_user / ceiling
    out["fraction_of_weights_only_ceiling"] = frac
    kvb = num(row.get("kv", {}).get("kv_bytes_per_token"))
    if kvb is not None and mean_ctx is not None:
        step_bytes = w_bytes + conc * mean_ctx * kvb          # upper estimate: every session is decoding at once
        out["bytes_per_step_gb_upper"] = step_bytes / 1e9
        out["implied_bandwidth_gb_s_upper"] = step_bytes * per_user / 1e9
        out["implied_fraction_upper"] = step_bytes * per_user / (BANDWIDTH_GB_S * 1e9)
    f = out.get("implied_fraction_upper", frac)
    if f > 1.05:
        out["reading"] = "above the roofline: the bytes model is wrong for this run (for example weights held in fewer bytes, or fewer sessions decoding than the concurrency); bandwidth cannot be read as the limit from this number"
    elif f >= 0.6:
        out["reading"] = "near the roofline: consistent with memory bandwidth as the binding limit"
    else:
        out["reading"] = "well below the roofline: memory bandwidth alone does not explain the step time; look at tool waits, prefill, scheduling or compute"
    out["status"] = "read"
    return out


def score_cell(row, stage, st, tol, max_cv):
    cfg, conc = row["config"], row["concurrency"]
    cell = {"stage": stage, "config": cfg, "concurrency": conc, "predicted": row["pred"], "issues": [], "metrics": {}}
    runs = sorted([(r, e) for r, e in (st["runs"] if st else []) if r.get("config") == cfg and r.get("concurrency") == conc],
                  key=lambda t: t[0].get("repeat", 0))
    if st is None:
        cell["state"] = "missing"
        cell["issues"].append("stage %s is not in the zip (not run, or the zip is partial)" % stage)
        return cell
    for s in st["status"] or []:
        if s.get("config") == cfg and s.get("status") != "ok":
            cell["issues"].append("configuration %s: status %s%s" % (cfg, s.get("status"),
                                  " (%s)" % s["error"] if s.get("error") else ""))
    good, bad = [], []
    for r, empty in runs:
        lat = r.get("latency") or {}
        if not lat.get("requests_ok"):
            bad.append(r)
            cell["issues"].append("repeat %s: no successful requests (%s failed)" % (r.get("repeat"), lat.get("requests_failed", "?")))
            continue
        if lat.get("requests_failed"):
            cell["issues"].append("repeat %s: %d requests failed" % (r.get("repeat"), lat["requests_failed"]))
        t = r.get("timing") or {}
        if num(t.get("sessions_done")) is not None and num(t.get("sessions_planned")) is not None and t["sessions_done"] < t["sessions_planned"]:
            cell["issues"].append("repeat %s: %d of %d sessions finished" % (r.get("repeat"), t["sessions_done"], t["sessions_planned"]))
        if r.get("synthetic"):
            cell["synthetic"] = True
        good.append((r, empty))
    cell["repeats_found"] = len(runs)
    cell["repeats_used"] = len(good)
    if not good:
        cell["state"] = "failed" if (runs or cell["issues"]) else "missing"
        if not runs:
            cell["issues"].append("no run records for this cell")
        return cell
    cell["state"] = "scored" if not bad else "partial"
    pred = row["pred"]
    mean_ctx = []
    for r, _ in good:
        lat = r["latency"]
        n = lat.get("requests_ok")
        mean_ctx.append(lat["prompt_tokens"] / n if num(lat.get("prompt_tokens")) is not None and n else None)
    per = lambda f: [f(r) for r, _ in good]  # noqa: E731
    cell["metrics"]["tokens_per_s_per_user"] = score_metric(pred["tokens_per_s_per_user"], per(lambda r: get(r, "throughput", "tokens_per_s_per_user")), tol, max_cv)
    cell["metrics"]["tokens_per_s_total"] = score_metric(pred["tokens_per_s_total"], per(lambda r: get(r, "throughput", "tokens_per_s_per_gpu")), tol, max_cv)
    cell["metrics"]["task_latency_p50_s"] = score_metric(pred["task_latency_p50_s"], per(lambda r: get(r, "latency", "session_latency_s", "p50")), tol, max_cv)
    # KV capacity
    kv_tok = st["kv_tokens"].get(cfg)
    if kv_tok is None:
        cell["metrics"]["kv_capacity_sessions"] = score_metric(pred["kv_capacity_sessions"], [None] * len(good), tol, max_cv,
                                                               note="no 'GPU KV cache size' line in logs/%s.server.log" % cfg)
    else:
        sess = [kv_tok / c if c else None for c in mean_ctx]
        m = score_metric(pred["kv_capacity_sessions"], sess, tol, max_cv,
                         note="logged KV cache %d tokens (predicted %s); mean prompt length per request %s tokens (the prediction's mean context: %s)"
                         % (kv_tok, row["kv"]["tokens"], ", ".join("%.0f" % c if c else "n/a" for c in mean_ctx), "%.0f" % row["mean_context_tokens"]))
        m["kv_tokens_logged"], m["kv_tokens_predicted"] = kv_tok, row["kv"]["tokens"]
        m["kv_tokens_error_pct"] = err_pct(kv_tok, row["kv"]["tokens"])
        cell["metrics"]["kv_capacity_sessions"] = m
    # Energy: GPU domain, a lower bound
    dyn = pred["j_per_task"] * (1.0 - pred["idle_power_share"])
    active, whole, empties = [], [], []
    for r, empty in good:
        if empty:
            empties.append(r.get("repeat"))
            active.append(None)
            whole.append(None)
        else:
            active.append(get(r, "energy", "active_j_per_task"))
            whole.append(get(r, "energy", "j_per_task"))
    note = "GPU domain only (nvidia-smi power.draw at 1 Hz, integrated): a lower bound on the box. Predicted value = the prediction's j_per_task x (1 - idle_power_share), its dynamic compute and memory part (whole-SoC j_per_task %.0f J, idle share %.2f)." % (pred["j_per_task"], pred["idle_power_share"])
    if empties:
        msg = "repeat %s: the power trace is empty, no J per task for it" % ", ".join(str(e) for e in empties)
        cell["issues"].append(msg)
        note += " " + msg + "."
    m = score_metric(dyn, active, tol, max_cv, note=note, label="lower bound")
    sw = spread(whole)
    m["idle_inclusive_j_per_task"] = sw["mean"] if sw else None
    m["whole_soc_predicted_j_per_task"] = pred["j_per_task"]
    m["idle_inclusive_over_whole_soc_ratio"] = (sw["mean"] / pred["j_per_task"]) if sw else None
    cell["metrics"]["j_per_task_gpu_dynamic"] = m
    # Binding limit
    ctx = [c for c in mean_ctx if c is not None]
    per_user = cell["metrics"]["tokens_per_s_per_user"].get("measured")
    rl = roofline(row, stage, statistics.mean(ctx) if ctx else None, conc, per_user)
    rl["predicted_binding_limit"] = row.get("expected_binding_limit")
    cell["binding"] = rl
    return cell


def concurrency_curves(cells):
    """Total tokens/s against concurrency per (stage, config): measured and predicted, as ratios to concurrency 1."""
    out = {}
    for c in cells:
        m = c["metrics"].get("tokens_per_s_total")
        if m:
            out.setdefault((c["stage"], c["config"]), {})[c["concurrency"]] = (m["predicted"], m.get("measured"))
    res = []
    for (stage, cfg), d in sorted(out.items()):
        base = d.get(1)
        rows = []
        for conc in sorted(d):
            p, mm = d[conc]
            rows.append({"concurrency": conc, "predicted_total": p, "measured_total": mm,
                         "predicted_vs_c1": (p / base[0] if base and base[0] else None),
                         "measured_vs_c1": (mm / base[1] if base and base[1] and mm is not None else None)})
        res.append({"stage": stage, "config": cfg, "points": rows})
    return res


def score(src, prediction, tol=10.0, max_cv=10.0):
    stages, manifest = read_stages(src)
    cells, warnings = [], []
    pred_stages = [s for s in STAGE_ORDER if any(r["cell"] == s for r in prediction["rows"])] + \
                  sorted({r["cell"] for r in prediction["rows"]} - set(STAGE_ORDER))
    for s in sorted(set(stages) - set(pred_stages)):
        warnings.append("stage folder '%s' has no prediction and is not scored" % s)
    if not stages:
        warnings.append("no stage with a runs/ folder was found in the input: nothing to score")
    for s, st in stages.items():
        for i in st["issues"]:
            warnings.append("%s: %s" % (s, i))
        for x in st["status"] or []:
            if x.get("status") != "ok":
                warnings.append("%s: configuration %s did not finish (%s%s)" % (s, x.get("config"), x.get("status"), ": " + x["error"] if x.get("error") else ""))
        if st["runs"] and any(r.get("synthetic") for r, _ in st["runs"]):
            warnings.append("%s: runs are marked synthetic (a test fixture): not a measurement" % s)
    for row in prediction["rows"]:
        cells.append(score_cell(row, row["cell"], stages.get(row["cell"]), tol, max_cv))
    stage_summary = []
    for s in pred_stages:
        mine = [c for c in cells if c["stage"] == s]
        present = s in stages
        n_scored = sum(1 for c in mine if c["state"] in ("scored", "partial"))
        why = None
        if not present:
            why = "not in the zip" + (" (70b-fp8 runs only with WITH_70B=1)" if s == "70b-fp8" else "")
        stage_summary.append({"stage": s, "present": present, "cells_predicted": len(mine), "cells_scored": n_scored,
                              "idle_gpu_w_mean": (statistics.mean(stages[s]["idle_w"]) if present and stages[s]["idle_w"] else None),
                              "env": stages[s]["env"] if present else None, "why_absent": why})
    scored = [c for c in cells if c["state"] in ("scored", "partial")]
    counts = {}
    for c in scored:
        for k, m in c["metrics"].items():
            if m.get("position"):
                counts.setdefault(k, {"inside": 0, "above": 0, "below": 0})[m["position"]] += 1
    disagree = [{"stage": c["stage"], "config": c["config"], "concurrency": c["concurrency"], "metric": k}
                for c in scored for k, m in c["metrics"].items() if m.get("repeats_agree") is False]
    return {"schema": SCHEMA, "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "inputs": {"results": os.path.basename(os.path.abspath(src.path)), "prediction_schema": prediction.get("schema"),
                       "prediction_generated": prediction.get("generated"), "simulator_commit": prediction.get("simulator_commit"),
                       "run_manifest": manifest},
            "tolerance_pct": tol, "max_cv_pct": max_cv, "bandwidth_gb_s": BANDWIDTH_GB_S,
            "synthetic": any(c.get("synthetic") for c in cells), "stages": stage_summary, "cells": cells,
            "concurrency_curves": concurrency_curves(cells), "position_counts": counts, "repeats_disagree": disagree,
            "not_scorable": NOT_SCORABLE, "warnings": warnings}


# ---------------------------------------------------------------------------------------------------- output
def f(x, d=1):
    return "n/a" if x is None else ("%.*f" % (d, x))


def fpct(x):
    return "n/a" if x is None else "%+.1f%%" % x


def render_md(d):
    L = []
    L.append("# INV-26b: the GB10 run scored against its committed prediction")
    L.append("")
    if d["synthetic"]:
        L.append("> **Synthetic input.** The runs read here are marked synthetic (a test fixture). Nothing below is a measurement.")
        L.append("")
    inp = d["inputs"]
    L.append("Generated by `scripts/gpu_power/score_gb10.py` from `%s` and the prediction committed before the run (`%s`, simulator commit %s, "
             "generated %s). This file is produced from `inv26b_gb10_score.json`." % (inp["results"], inp["prediction_schema"], inp["simulator_commit"], inp["prediction_generated"]))
    L.append("Position is `inside` when the mean over repeats is within %.0f%% of the predicted value, else `above` or `below`; error = (measured - predicted) / predicted. "
             "Repeats disagree when their coefficient of variation exceeds %.0f%% or their positions differ." % (d["tolerance_pct"], d["max_cv_pct"]))
    L.append("")
    if d.get("chart"):
        L.append("![predicted and measured tokens/s per user by concurrency](%s)" % d["chart"])
        L.append("")
    L.append("## Stages")
    L.append("")
    L.append("| stage | in the zip | cells predicted | cells scored | GPU idle W (mean) | note |")
    L.append("|---|---|---|---|---|---|")
    for s in d["stages"]:
        L.append("| %s | %s | %d | %d | %s | %s |" % (s["stage"], "yes" if s["present"] else "no", s["cells_predicted"], s["cells_scored"], f(s["idle_gpu_w_mean"]), s["why_absent"] or ""))
    L.append("")
    if d["warnings"]:
        L.append("## Warnings")
        L.append("")
        for w in d["warnings"]:
            L.append("- " + w)
        L.append("")
    L.append("## Position counts")
    L.append("")
    if d["position_counts"]:
        L.append("| quantity | inside | above | below |")
        L.append("|---|---|---|---|")
        for k, label, _, _ in METRICS:
            c = d["position_counts"].get(k)
            if c:
                L.append("| %s | %d | %d | %d |" % (label, c["inside"], c["above"], c["below"]))
    else:
        L.append("No cell was scored.")
    L.append("")
    if d["repeats_disagree"]:
        L.append("Repeats disagree in %d value(s): %s." % (len(d["repeats_disagree"]), "; ".join("%s %s c=%d %s" % (x["stage"], x["config"], x["concurrency"], x["metric"]) for x in d["repeats_disagree"])))
        L.append("")
    for s in d["stages"]:
        cells = [c for c in d["cells"] if c["stage"] == s["stage"]]
        L.append("## Stage %s" % s["stage"])
        L.append("")
        if not s["present"]:
            L.append("Not in the zip: %d predicted cells have no measurement." % len(cells))
            L.append("")
            continue
        for key, label, unit, dg in METRICS:
            L.append("### %s (%s)" % (label, unit))
            L.append("")
            L.append("| config | conc | predicted | measured (mean) | error | position | repeats (min to max, sd) | agree | per-repeat error |")
            L.append("|---|---|---|---|---|---|---|---|---|")
            for c in cells:
                m = c["metrics"].get(key)
                if not m:
                    pv = c["predicted"]["j_per_task"] * (1 - c["predicted"]["idle_power_share"]) if key == "j_per_task_gpu_dynamic" else c["predicted"].get(key)
                    L.append("| %s | %d | %s | n/a | n/a | %s | | | |" % (c["config"], c["concurrency"], f(pv, dg), "no data (%s)" % c["state"]))
                    continue
                sp = m["spread"]
                rng = "%s to %s, sd %s" % (f(sp["min"], dg), f(sp["max"], dg), f(sp["sd"], dg)) if sp else ""
                agree = {True: "yes", False: "NO", None: "n/a"}[m["repeats_agree"]]
                L.append("| %s | %d | %s | %s | %s | %s | %s | %s | %s |" % (
                    c["config"], c["concurrency"], f(m["predicted"], dg), f(m["measured"], dg), fpct(m["error_pct"]),
                    m["position"] or "no data", rng, agree, ", ".join(fpct(e) for e in m["per_repeat_error_pct"])))
            L.append("")
            if key == "j_per_task_gpu_dynamic":
                L.append("Measured is the active GPU-domain energy per task (window energy minus the run's idle power times the window), a lower bound on the box. "
                         "Predicted is the dynamic part of the prediction, j_per_task x (1 - idle_power_share). Box-level J per task is not scorable here. "
                         "Idle-inclusive GPU-domain J per task against the whole-SoC prediction, for reading only (not scored):")
                L.append("")
                L.append("| config | conc | GPU-domain J/task (idle-inclusive) | whole-SoC predicted J/task | ratio |")
                L.append("|---|---|---|---|---|")
                for c in cells:
                    m = c["metrics"].get(key)
                    if m:
                        L.append("| %s | %d | %s | %s | %s |" % (c["config"], c["concurrency"], f(m["idle_inclusive_j_per_task"], 0), f(m["whole_soc_predicted_j_per_task"], 0),
                                                              f(m["idle_inclusive_over_whole_soc_ratio"], 2)))
                L.append("")
            if key == "kv_capacity_sessions":
                L.append("Logged KV cache size in tokens against the predicted one:")
                L.append("")
                L.append("| config | logged tokens | predicted tokens | error |")
                L.append("|---|---|---|---|")
                seen = set()
                for c in cells:
                    m = c["metrics"].get(key)
                    if m and "kv_tokens_logged" in m and c["config"] not in seen:
                        seen.add(c["config"])
                        L.append("| %s | %d | %d | %s |" % (c["config"], m["kv_tokens_logged"], m["kv_tokens_predicted"], fpct(m["kv_tokens_error_pct"])))
                L.append("")
        L.append("### Binding limit: tokens/s per user against the %.0f GB/s roofline" % d["bandwidth_gb_s"])
        L.append("")
        L.append("| config | conc | predicted limit | weights GB | ceiling tok/s/user (weights only) | measured | fraction of ceiling | implied GB/s (KV at mean context, all sessions decoding) | reading |")
        L.append("|---|---|---|---|---|---|---|---|---|")
        for c in cells:
            b = c.get("binding")
            if not b:
                continue
            L.append("| %s | %d | %s | %s | %s | %s | %s | %s | %s |" % (
                c["config"], c["concurrency"], b.get("predicted_binding_limit"), f(b.get("weights_gb")), f(b.get("weights_only_ceiling_tok_s_per_user"), 2),
                f(b.get("measured_tok_s_per_user"), 2), f(b.get("fraction_of_weights_only_ceiling"), 2), f(b.get("implied_bandwidth_gb_s_upper")),
                b.get("reading") or b.get("status")))
        L.append("")
        L.append("Total tokens/s against concurrency, as a multiple of concurrency 1:")
        L.append("")
        L.append("| config | conc | predicted total | predicted x c1 | measured total | measured x c1 |")
        L.append("|---|---|---|---|---|---|")
        for cv in d["concurrency_curves"]:
            if cv["stage"] != s["stage"]:
                continue
            for p in cv["points"]:
                L.append("| %s | %d | %s | %s | %s | %s |" % (cv["config"], p["concurrency"], f(p["predicted_total"], 2), f(p["predicted_vs_c1"], 2), f(p["measured_total"], 2), f(p["measured_vs_c1"], 2)))
        L.append("")
        bad = [c for c in cells if c["issues"]]
        if bad:
            L.append("### Issues")
            L.append("")
            for c in bad:
                L.append("- %s c=%d (%s): %s" % (c["config"], c["concurrency"], c["state"], "; ".join(c["issues"])))
            L.append("")
    L.append("## Not scorable here")
    L.append("")
    for n in d["not_scorable"]:
        L.append("- **%s**: %s." % (n["quantity"], n["reason"]))
    L.append("")
    return "\n".join(L)


def chart(d, path):
    """Predicted against measured tokens/s per user by concurrency: one panel per stage (BF16, FP8), a line per configuration."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:  # noqa: BLE001
        return "chart skipped (matplotlib unavailable: %s)" % type(e).__name__
    stages = [s for s in ("8b-bf16", "8b-fp8") if any(c["stage"] == s for c in d["cells"])]
    fig, axes = plt.subplots(1, len(stages), figsize=(5.6 * len(stages), 4.2), squeeze=False)
    colours = {"baseline": "#1f6fb2", "prefix_cache": "#c2571a"}
    for ax, s in zip(axes[0], stages):
        label = {"8b-bf16": "Llama-3.1-8B, BF16", "8b-fp8": "Llama-3.1-8B, FP8"}[s]
        any_data = False
        for cfg in ("baseline", "prefix_cache"):
            cs = sorted([c for c in d["cells"] if c["stage"] == s and c["config"] == cfg], key=lambda c: c["concurrency"])
            xs = [c["concurrency"] for c in cs]
            ax.plot(xs, [c["predicted"]["tokens_per_s_per_user"] for c in cs], "--o", color=colours[cfg], mfc="none", label="predicted, %s" % cfg)
            pts = [(c["concurrency"], c["metrics"]["tokens_per_s_per_user"]) for c in cs if c["metrics"].get("tokens_per_s_per_user", {}).get("measured") is not None]
            if pts:
                any_data = True
                ax.errorbar([p[0] for p in pts], [p[1]["measured"] for p in pts],
                            yerr=[[p[1]["measured"] - p[1]["spread"]["min"] for p in pts], [p[1]["spread"]["max"] - p[1]["measured"] for p in pts]],
                            fmt="-o", color=colours[cfg], capsize=3, label="measured, %s (mean, min to max)" % cfg)
        b = next((c.get("binding") for c in d["cells"] if c["stage"] == s and c.get("binding", {}).get("weights_only_ceiling_tok_s_per_user")), None)
        if b:
            ax.axhline(b["weights_only_ceiling_tok_s_per_user"], color="#555", ls=":", lw=1, label="%.0f GB/s over the weights" % d["bandwidth_gb_s"])
        ax.set_xscale("log", base=2)
        ax.set_xticks([1, 4, 8, 16])
        ax.set_xticklabels(["1", "4", "8", "16"])
        ax.set_xlabel("concurrency (sessions in flight)")
        ax.set_ylabel("tokens/s per user")
        ax.set_title(label + ("" if any_data else " (no measured data)"))
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7, loc="lower left")
    if d["synthetic"]:
        fig.suptitle("SYNTHETIC FIXTURE, not a measurement", color="#b00020")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results", help="gb10_results_<date>.zip, or the gb10_out directory")
    ap.add_argument("--prediction", default=PREDICTION, help="the committed prediction JSON (read only)")
    ap.add_argument("--out-dir", default=RES, help="where inv26b_gb10_score.{json,md} and the chart go")
    ap.add_argument("--tol", type=float, default=10.0, help="percent: inside when |error| is at most this (default 10)")
    ap.add_argument("--max-cv", type=float, default=10.0, help="percent: repeats disagree above this coefficient of variation (default 10)")
    ap.add_argument("--no-chart", action="store_true")
    a = ap.parse_args(argv)
    try:
        with open(a.prediction) as fh:
            prediction = json.load(fh)
    except (OSError, ValueError) as e:
        sys.exit("cannot read the prediction %s: %s" % (a.prediction, e))
    try:
        src = Source(a.results)
    except (OSError, zipfile.BadZipFile) as e:
        sys.exit("cannot read the results %s: %s" % (a.results, e))
    d = score(src, prediction, a.tol, a.max_cv)
    os.makedirs(a.out_dir, exist_ok=True)
    jp, mp, cp = (os.path.join(a.out_dir, n) for n in ("inv26b_gb10_score.json", "inv26b_gb10_score.md", "inv26b_gb10_tokens_per_user.png"))
    if not a.no_chart:
        msg = chart(d, cp)
        if msg:
            d["warnings"].append(msg)
        else:
            d["chart"] = os.path.basename(cp)
    with open(jp, "w") as fh:
        json.dump(d, fh, indent=1, sort_keys=True)
    with open(mp, "w") as fh:
        fh.write(render_md(d))
    n = sum(1 for c in d["cells"] if c["state"] in ("scored", "partial"))
    print("scored %d of %d predicted cells; %d warning(s); wrote %s and %s" % (n, len(d["cells"]), len(d["warnings"]), jp, mp))
    for w in d["warnings"]:
        print("  warning:", w)


if __name__ == "__main__":
    main()
