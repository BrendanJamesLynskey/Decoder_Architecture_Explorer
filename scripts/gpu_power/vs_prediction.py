#!/usr/bin/env python3
"""INV-04b: the first measured GPU run set against the committed predictions, one row per configuration and concurrency.

    python3 scripts/gpu_power/vs_prediction.py            # writes results/investigation/inv04_gpu_vs_prediction.json
    python3 scripts/gpu_power/vs_prediction.py --check    # exit 1 if the committed file differs from what this would write

Reads the run's analysis (results/gpu_power/colab_l4_2026-12-04/analysis/inv04_gpu_energy.json, from analyse.py) and
diagnosis (diagnosis.json, from diagnose.py), and the predictions committed before the run
(results/investigation/inv06_gpu_predictions.json, never edited). The predicted figure is taken from the predictions file
(n-gram speculation and all-on at the assumed acceptance of 0.5) and must equal the one the analysis recorded; a mismatch
stops the script. A sign is compared only when both changes are at least 0.5% in size (the method of analyse.py).
The reading of each row is the INV-04 write-up's (results/investigation/inv04_gpu_energy_l4.md), not a computed value.
"""
import json
import os
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
RUN = "results/gpu_power/colab_l4_2026-12-04"
ANALYSIS = f"{RUN}/analysis/inv04_gpu_energy.json"
DIAGNOSIS = f"{RUN}/diagnosis.json"
PRED = "results/investigation/inv06_gpu_predictions.json"
OUT = "results/investigation/inv04_gpu_vs_prediction.json"
WRITEUP = "results/investigation/inv04_gpu_energy_l4.md"
SIGN_MIN = 0.5          # percent; both changes must be at least this large for a sign to be compared
OUTPUT_MOVED = 5.0      # percent; output tokens per task moving more than this is a changed workload (analyse.py)
ALPHA = 0.5             # the assumed n-gram acceptance the committed prediction is quoted at

ORDER = ["prefix_cache", "kv_fp8", "chunked_prefill", "spec_ngram", "structured", "all_on"]
# the write-up's reading of each configuration ("Predicted against measured" table and "Diagnosis" sections)
READING = {
    "prefix_cache": ("like for like", "Same output tokens per task as the baseline."),
    "kv_fp8": ("like for like", "Same output tokens per task as the baseline."),
    "chunked_prefill": ("like for like", "Same output tokens per task as the baseline."),
    "spec_ngram": ("different mechanism",
                   "Same output tokens per task as the baseline. The prediction used a one-layer draft head that costs compute, at an assumed acceptance of 0.5; "
                   "the run used n-gram lookup, which costs none. Harness artefact suspected for the prompt text; re-run pending."),
    "structured": ("workload changed",
                   "The model stops when the JSON is complete, so the task asks for about half the output; the prediction was no change. "
                   "Harness artefact suspected; re-run pending. Validity of the output was not checked."),
    "all_on": ("contaminated",
               "Contains structured output, so the task asks for less output and the change is not a clean test of the stack."),
}
SUSPECT = {"spec_ngram", "structured"}


def load(rel):
    with open(os.path.join(ROOT, rel), encoding="utf-8") as f:
        return json.load(f)


def sign_of(pred, meas):
    if abs(pred) < SIGN_MIN or abs(meas) < SIGN_MIN:
        return "not compared"
    return "agrees" if (pred > 0) == (meas > 0) else "differs"


def build():
    ana, dia, pred = load(ANALYSIS), load(DIAGNOSIS), load(PRED)
    pc = {(r["config"], r["concurrency"]): r for r in ana["prediction_check"]["rows"]}
    delta = {(r["config"], r["concurrency"]): r for r in ana["deltas"]}
    agg = {(r["config"], r["concurrency"]): r for r in ana["aggregate"]}
    tok = {(r["config"], r["concurrency"]): r for r in dia["tokens_per_task"]}
    ptab = {}
    for r in pred["rows"]:
        if r["gpu"] == "l4" and r["sweep_preset"] == "colab":
            if r.get("alpha_assumption") in (None, ALPHA):
                ptab[(r["config"], r["concurrency"])] = r
    rows = []
    for cfg in ORDER:
        for conc in (2, 8):
            k = (cfg, conc)
            p = ptab[k]["delta_pct"]["j_per_task"]
            m = pc[k]["j_per_task"]["measured_pct"]
            if abs(p - pc[k]["j_per_task"]["predicted_pct"]) > 1e-9:
                sys.exit(f"vs_prediction.py: committed prediction for {k} differs from the one in the analysis")
            sign = sign_of(p, m)
            rec = pc[k]["j_per_task"]["sign_agrees"]
            if (sign == "agrees") != (rec is True) or (sign == "differs") != (rec is False):
                sys.exit(f"vs_prediction.py: sign for {k} differs from analyse.py's")
            rng = pc[k]["j_per_task"]["predicted_range_pct"]
            base_tok = tok[("baseline", conc)]["output_tokens_per_task"]
            out_pct = 100.0 * (tok[k]["output_tokens_per_task"] / base_tok - 1.0)
            if abs(out_pct - delta[k]["output_tokens_per_task"]["pct"]) > 1e-6:
                sys.exit(f"vs_prediction.py: output tokens for {k} differ between diagnosis and analysis")
            reading, why = READING[cfg]
            rows.append({
                "config": cfg, "concurrency": conc, "reading": reading, "reading_note": why,
                "harness_artefact_suspected": cfg in SUSPECT, "rerun_pending": cfg in SUSPECT,
                "j_per_task_predicted_pct": p, "j_per_task_predicted_range_pct": rng,
                "j_per_task_measured_pct": m, "error_pp": p - m, "sign": sign,
                "j_per_task_baseline_j": agg[("baseline", conc)]["j_per_task"]["mean"], "j_per_task_measured_j": agg[k]["j_per_task"]["mean"],
                "output_tokens_per_task": tok[k]["output_tokens_per_task"], "output_tokens_per_task_vs_baseline_pct": out_pct,
                "workload_changed_by_output_tokens": abs(out_pct) > OUTPUT_MOVED,
            })
    for r in rows:      # the reading must agree with the data it summarises
        assert (r["reading"] in ("workload changed", "contaminated")) == r["workload_changed_by_output_tokens"], r["config"]
    cmp_ = [r for r in rows if r["sign"] != "not compared"]
    clean = [r for r in rows if r["config"] in ("prefix_cache", "kv_fp8", "chunked_prefill")]
    idle = [v["idle_power_w"]["mean"] for v in agg.values()]
    spec = dia["speculative_acceptance"]["spec_ngram"]
    return {
        "schema": "inv04_gpu_vs_prediction_v1",
        "rung_measured": "R1-GPU", "rung_predicted": "R4",
        "method": "Change in joules per task from the baseline at the same concurrency, in per cent. Predicted: the simulator on the datasheet L4 preset, committed before the run "
                  "(inv06_gpu_predictions.json; n-gram speculation and all-on at an assumed acceptance of 0.5). Measured: Llama-3.2-1B on one NVIDIA L4 under vLLM, "
                  "energy from the GPU's cumulative counter, one repeat per point. A sign is compared only when both changes are at least 0.5% in size.",
        "device": ana["gpu"]["name"], "model": ana["model"]["model"], "date": "2026-12-04", "repeats": ana["repeats"],
        "sources": {"analysis": ANALYSIS, "diagnosis": DIAGNOSIS, "predictions": PRED, "write_up": WRITEUP},
        "rows": rows,
        "summary": {
            "rows": len(rows), "sign_compared": len(cmp_), "sign_agrees": sum(r["sign"] == "agrees" for r in cmp_),
            "sign_differs": [f'{r["config"]}@{r["concurrency"]}' for r in rows if r["sign"] == "differs"],
            "median_abs_error_pp_all_rows": statistics.median(abs(r["error_pp"]) for r in rows),
            "median_abs_error_pp_clean_rows": statistics.median(abs(r["error_pp"]) for r in clean),
            "clean_rows": len(clean),
            "idle_power_w_min": min(idle), "idle_power_w_max": max(idle), "power_limit_w": ana["gpu"]["power_limit_w"],
            "ngram_acceptance_measured": spec["rate"], "ngram_mean_acceptance_length": spec["mean_acceptance_length"],
        },
    }


def main():
    text = json.dumps(build(), indent=1) + "\n"
    path = os.path.join(ROOT, OUT)
    if "--check" in sys.argv:
        if not os.path.exists(path) or open(path, encoding="utf-8").read() != text:
            sys.exit(f"{OUT} is stale; run python3 scripts/gpu_power/vs_prediction.py")
        print(f"{OUT} is up to date")
        return
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
