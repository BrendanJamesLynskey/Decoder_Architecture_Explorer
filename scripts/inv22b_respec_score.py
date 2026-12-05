#!/usr/bin/env python3
"""INV-22b: score the respec GPU run (Colab L4, 5 Dec 2026) against the INV-22 prediction, and test why acceptance stayed high.

    python3 scripts/inv22b_respec_score.py [--zip Z] [--tokenizer-json T]

Reads the committed prediction (`results/investigation/inv22_respec_prediction_2026-12-05.json`, never rewritten) and the run's zip
(`runs/*.json`, `logs/spec_ngram.server.log`), and writes `results/investigation/inv22b_respec_score.json` and `.md`.

Rung: R1-GPU for the measured values (one Colab L4, Llama-3.2-1B-Instruct, vLLM 0.34.0, concurrency 8, 24 sessions, 3 repeats);
R4 for the prediction. Every figure is read from the inputs; nothing is typed by hand.

Method notes:
  * Change of a repeat = spec_ngram against baseline of the same repeat (same seed, so the same sessions).
  * Predicted range of a metric at a repeat = the lower and upper of the linear-curve and power-curve values of the committed prediction.
    Position: `inside`, `above` (measured change higher than the range) or `below` (lower). Error = distance to the nearest edge of the
    range in percentage points (0 when inside; negative when below, positive when above). `beyond spread` compares that distance with the
    sample standard deviation of the measured change over the three repeats.
  * Acceptance per repeat: the server log has one `SpecDecoding` line per 10 s of activity, for the server's whole life. Lines are cut
    into repeats at gaps of 15 s or more (the 20 s idle phase between runs has no lines); a cut is accepted only if it gives exactly as
    many groups as there are repeats. The warm-up requests of each run (another seed) fall in the group of that run.
  * Prompt share: the repeated-4-gram share of the prompts as the harness builds them (loadgen.py), rebuilt with the tokenizer given
    (the Llama tokenizer is gated; the Qwen2.5 one is the stand-in the prediction used). The model's own output, which the harness
    appends to the context of later steps, is not in these prompts and is not stored in the run.
"""
import argparse
import json
import math
import os
import re
import statistics
import sys
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "gpu_power"))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
RES = os.path.join(ROOT, "results", "investigation")
RUN = os.path.join(ROOT, "results", "gpu_power", "colab_l4_respec_2026-12-05")
ZIP = os.path.join(RUN, "gpu_power_results.zip")
PREDICTION = os.path.join(RES, "inv22_respec_prediction_2026-12-05.json")
CALIBRATION = os.path.join(RES, "inv22_ngram_drafter.json")
OUT_JSON, OUT_MD = os.path.join(RES, "inv22b_respec_score.json"), os.path.join(RES, "inv22b_respec_score.md")
SCHEMA = "inv22b_respec_score_v1"
CONC, GAMMA, GAP_S = 8, 4, 15.0
GPU = "l4"
METRICS = (("j_per_task_pct", "J per task"), ("task_latency_p50_pct", "Task latency p50"),
           ("tokens_per_s_per_user_pct", "Tokens/s/user"))
GETTERS = {"j_per_task_pct": lambda r: r["energy"]["j_per_task"],
           "task_latency_p50_pct": lambda r: r["latency"]["session_latency_s"]["p50"],
           "tokens_per_s_per_user_pct": lambda r: r["throughput"]["tokens_per_s_per_user"]}
LINE = re.compile(r"(\d\d)-(\d\d) (\d\d):(\d\d):(\d\d) .*?SpecDecoding metrics: Mean acceptance length: ([\d.]+).*?Accepted: (\d+) tokens, "
                  r"Drafted: (\d+) tokens, Per-position acceptance rate: ([\d., ]+?), Avg Draft")


def pct(x, b):
    return 100.0 * (x - b) / b


def load_zip(path):
    with zipfile.ZipFile(path) as z:
        runs = {}
        for n in z.namelist():
            m = re.fullmatch(r"runs/(\w+?)_c(\d+)_r(\d+)\.json", n)
            if m:
                runs[(m.group(1), int(m.group(2)), int(m.group(3)))] = json.loads(z.read(n))
        return runs, z.read("logs/spec_ngram.server.log").decode("utf-8", "replace"), json.loads(z.read("env.json"))


# ----------------------------------------------------------------------------------------------- acceptance from the server log
def log_lines(text):
    out = []
    for m in LINE.finditer(text):
        mo, d, h, mi, s = (int(x) for x in m.groups()[:5])
        out.append({"t_s": ((d * 24 + h) * 60 + mi) * 60 + s, "mean_len": float(m.group(6)), "accepted": int(m.group(7)),
                    "drafted": int(m.group(8)), "rates": [float(x) for x in m.group(9).split(",")]})
    return out


def pool(lines):
    """Pooled acceptance of the lines: verify steps = drafted / gamma, tokens out = accepted + one per step."""
    acc, dr = sum(x["accepted"] for x in lines), sum(x["drafted"] for x in lines)
    steps = dr / GAMMA
    rates = [sum(x["rates"][j] * x["drafted"] / GAMMA for x in lines) / steps for j in range(GAMMA)]
    return {"lines": len(lines), "verify_steps": steps, "accepted": acc, "drafted": dr, "draft_acceptance": acc / dr,
            "tokens_out": acc + steps, "mean_acceptance_length": 1.0 + acc / steps, "line_mean_acceptance_length": statistics.mean(x["mean_len"] for x in lines),
            "position_rates": rates}


def split_repeats(lines, n):
    groups, cur = [], [lines[0]]
    for a, b in zip(lines, lines[1:]):
        if b["t_s"] - a["t_s"] >= GAP_S:
            groups.append(cur)
            cur = []
        cur.append(b)
    groups.append(cur)
    return groups if len(groups) == n else None


# ----------------------------------------------------------------------------------------------- prediction and measured change
def predicted(pred, rep):
    r = next(x for x in pred["rows"] if x["gpu"] == GPU and x["config"] == "spec_ngram" and x["repeat"] == rep and x["concurrency"] == CONC)
    out = {}
    for k, _ in METRICS:
        v = (r["pred_delta_pct_linear_curve"][k], r["pred_delta_pct_power_curve"][k])
        out[k] = {"linear": v[0], "power": v[1], "low": min(v), "high": max(v)}
    lo, hi = r["pred_mean_acceptance_length_range"]
    out["mean_acceptance_length"] = {"linear": lo, "power": hi, "low": min(lo, hi), "high": max(lo, hi)}
    out["share"] = r["prompt_share_repeated_4gram"]
    return out


def place(value, lo, hi):
    if value < lo:
        return "below", value - lo
    if value > hi:
        return "above", value - hi
    return "inside", 0.0


def mean_range(pred):
    m = pred["mean_over_repeats"][GPU]
    out = {}
    for k, _ in METRICS + (("mean_acceptance_length", ""),):
        v = (m["linear"][k], m["lookup"][k])
        out[k] = {"linear": v[0], "power": v[1], "low": min(v), "high": max(v)}
    return out


def score(runs, log, pred, reps):
    lines = log_lines(log)
    groups = split_repeats(lines, len(reps))
    rows, accs = [], []
    for i, rep in enumerate(reps):
        b, s = runs[("baseline", CONC, rep)], runs[("spec_ngram", CONC, rep)]
        p = predicted(pred, rep)
        row = {"repeat": rep, "seed": s["seed"], "prompt_share_predicted_on": p["share"], "metrics": {}}
        for k, _ in METRICS:
            m = pct(GETTERS[k](s), GETTERS[k](b))
            pos, err = place(m, p[k]["low"], p[k]["high"])
            row["metrics"][k] = {"measured_pct": m, "predicted_low_pct": p[k]["low"], "predicted_high_pct": p[k]["high"],
                                 "predicted_linear_pct": p[k]["linear"], "predicted_power_pct": p[k]["power"], "position": pos, "error_pp": err}
        if groups:
            a = pool(groups[i])
            pos, err = place(a["mean_acceptance_length"], p["mean_acceptance_length"]["low"], p["mean_acceptance_length"]["high"])
            row["acceptance"] = dict(a, predicted_linear=p["mean_acceptance_length"]["linear"], predicted_power=p["mean_acceptance_length"]["power"],
                                     predicted_low=p["mean_acceptance_length"]["low"], predicted_high=p["mean_acceptance_length"]["high"],
                                     position=pos, error=err, output_tokens_of_run=s["latency"]["output_tokens"],
                                     tokens_out_over_run_output=a["tokens_out"] / s["latency"]["output_tokens"])
            accs.append(a)
        rows.append(row)
    mr = mean_range(pred)
    mean = {"metrics": {}}
    for k, _ in METRICS:
        vals = [r["metrics"][k]["measured_pct"] for r in rows]
        m = pct(statistics.mean(GETTERS[k](runs[("spec_ngram", CONC, r)]) for r in reps),
                statistics.mean(GETTERS[k](runs[("baseline", CONC, r)]) for r in reps))      # change of the repeat means, as analyse.py
        sd = statistics.stdev(vals) if len(vals) > 1 else None
        pos, err = place(m, mr[k]["low"], mr[k]["high"])
        mean["metrics"][k] = {"measured_pct": m, "repeat_values_pct": vals, "repeat_sd_pp": sd, "min_pct": min(vals), "max_pct": max(vals),
                              "mean_of_repeat_changes_pct": statistics.mean(vals),
                              "predicted_linear_pct": mr[k]["linear"], "predicted_power_pct": mr[k]["power"],
                              "predicted_low_pct": mr[k]["low"], "predicted_high_pct": mr[k]["high"], "position": pos, "error_pp": err,
                              "beyond_spread": (abs(err) > sd) if sd is not None and err else False,
                              "mean_inside_but_a_repeat_outside": pos == "inside" and any(r["metrics"][k]["position"] != "inside" for r in rows)}
    allp = pool(lines)
    pos, err = place(allp["mean_acceptance_length"], mr["mean_acceptance_length"]["low"], mr["mean_acceptance_length"]["high"])
    mean["acceptance"] = dict(allp, predicted_linear=mr["mean_acceptance_length"]["linear"], predicted_power=mr["mean_acceptance_length"]["power"], predicted_low=mr["mean_acceptance_length"]["low"], predicted_high=mr["mean_acceptance_length"]["high"],
                              position=pos, error=err, cut_into_repeats=bool(groups))
    return rows, mean, lines


# ----------------------------------------------------------------------------------------------- why acceptance stayed high
def implied_share(target_len, thetas):
    """Share at which the calibrated power curve gives this mean acceptance length (bisection); None above its end point."""
    f = lambda s: 1.0 + sum(s ** t for t in thetas)
    if target_len >= f(1.0):
        return None
    lo, hi = 0.0, 1.0
    for _ in range(80):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if f(mid) < target_len else (lo, mid)
    return (lo + hi) / 2


def prompt_shares(tokenizer_json, reps):
    """Repeated-4-gram share of the prompts of each respec repeat (version 2) and, for the comparison, of the first run's (version 1)."""
    import inv22_ngram_drafter as ng
    out = {"tokenizer": os.path.basename(os.path.dirname(os.path.dirname(os.path.dirname(tokenizer_json)))) if tokenizer_json else None}
    for gen, runs, label in ((2, [(1000 * r + CONC, 24) for r in reps], "respec_v2"), (1, [(2, 6), (CONC, 24)], "first_run_v1")):
        rr = ng.prompt_share_rows(tokenizer_json, gen, runs)
        per = {}
        for seed, _ in runs:
            sel = [x for x in rr if x[0] == seed]
            first = [x for x in sel if x[2] == 0]
            later = [x for x in sel if x[2] > 0]
            per[str(seed)] = {"requests": len(sel), "output_tokens": sum(x[4] for x in sel), "share_output_weighted": ng.weighted_share(sel),
                              "share_request_mean": statistics.mean(x[5] for x in sel),
                              "share_first_prompts": statistics.mean(x[5] for x in first), "requests_first": len(first),
                              "share_later_prompts_new_text_only": statistics.mean(x[5] for x in later) if later else None,
                              "mean_prompt_tokens": statistics.mean(x[3] for x in sel)}
        out[label] = {"per_seed": per, "share_output_weighted_all": ng.weighted_share(rr), "requests": len(rr)}
    return out


def build(zip_path, tokenizer_json):
    pred = json.load(open(PREDICTION))
    cal = json.load(open(CALIBRATION))
    runs, log, env = load_zip(zip_path)
    reps = sorted({k[2] for k in runs if k[0] == "spec_ngram" and k[1] == CONC})
    rows, mean, lines = score(runs, log, pred, reps)
    thetas = cal["calibration"]["theta"]
    cal_pool = cal["calibration"]["pooled"]
    first = {"mean_acceptance_length_pooled": cal_pool["mean_acceptance_length_pooled"], "rates": cal_pool["rates"],
             "prompt_share_v1": cal["calibration"]["share"]["share_output_token_weighted"]}
    out = {"schema": SCHEMA, "rung": "R1-GPU (one Colab L4, Llama-3.2-1B-Instruct, vLLM %s, concurrency %d, 24 sessions, %d repeats) scored against an R4 prediction"
           % (env["packages"]["vllm"], CONC, len(reps)),
           "prediction_file": "results/investigation/inv22_respec_prediction_2026-12-05.json (unchanged)", "run_dir": "results/gpu_power/colab_l4_respec_2026-12-05",
           "prompt_generator": env["prompt_generator"]["version"], "repeats": rows, "mean": mean,
           "first_run": first, "theta": thetas}
    meas_pos = mean["acceptance"]["position_rates"]
    pred_rows = [r for r in pred["rows"] if r["gpu"] == GPU and r["config"] == "spec_ngram"]
    out["position_rates"] = {"measured_pooled": meas_pos,
                             "predicted_power_curve": [statistics.mean(r["pred_position_acceptance_rates_power_curve"][j] for r in pred_rows) for j in range(GAMMA)],
                             "predicted_linear_curve": [statistics.mean(r["pred_position_acceptance_rates_linear_curve"][j] for r in pred_rows) for j in range(GAMMA)],
                             "first_run": first["rates"]}
    out["implied_share"] = {"of_measured_mean_acceptance_length": implied_share(mean["acceptance"]["mean_acceptance_length"], thetas),
                            "per_repeat": [implied_share(r["acceptance"]["mean_acceptance_length"], thetas) if "acceptance" in r else None for r in rows],
                            "method": "share at which the calibrated power curve q_j = s ** theta_j gives the measured mean acceptance length"}
    if tokenizer_json:
        out["prompt_share"] = prompt_shares(tokenizer_json, reps)
    # self-repetition evidence in the run: only what the run stored
    stored = [k for k, r in runs.items() if r.get("output_repetition")]
    out["output_evidence"] = {"stored_in_run": bool(stored), "keys_checked": sorted({k for r in runs.values() for k in r}),
                              "note": ("the run JSON and CSV hold energy, latency and power only; the harness keeps the output token ids in memory to build "
                                       "the next step's context and does not write them out; the server log holds only the aggregated `SpecDecoding` lines")
                              if not stored else "per-run output_repetition summaries present"}
    if stored:
        out["output_evidence"]["per_run"] = {"%s_c%d_r%d" % k: runs[k]["output_repetition"] for k in sorted(stored)}
    return out


# ----------------------------------------------------------------------------------------------- rendering
def f1(x):
    return "%+.1f%%" % x


def render(o):
    L = []
    w = L.append
    m, a = o["mean"], o["mean"]["acceptance"]
    w("# INV-22b: the respec GPU run scored against the INV-22 prediction")
    w("")
    w("Rung: %s. Prediction: `inv22_respec_prediction_2026-12-05.json`, committed before the run and not edited. Run: `%s` (analysis in its `analysis/` folder). "
      "Written by `scripts/inv22b_respec_score.py` from the prediction file and the run's zip." % (o["rung"], o["run_dir"]))
    w("")
    w("Change = spec_ngram against baseline of the same repeat (same seed, same sessions). Predicted range = between the linear and the power acceptance "
      "curve at that repeat's prompt share (not a confidence interval). Error = distance to the nearest edge of the range, in percentage points (negative: "
      "below the range, a larger saving or a larger drop than predicted).")
    w("")
    w("## Headlines")
    w("")
    j, lat, tp = (m["metrics"][k] for k, _ in METRICS)
    def head(name, x, unit="pct"):
        return "%s against a predicted %s to %s (linear to power curve): %s%s" % (
            f1(x["measured_pct"]), f1(x["predicted_linear_pct"]), f1(x["predicted_power_pct"]), x["position"],
            "" if x["position"] == "inside" else ", %.1f points beyond the nearest edge" % abs(x["error_pp"]))
    w("1. **Energy per task, mean of the repeats:** %s. Repeats %s (sample sd %.1f points)." % (head("j", j), ", ".join(f1(x) for x in j["repeat_values_pct"]), j["repeat_sd_pp"]))
    w("2. **Task latency p50, mean:** %s. Repeats %s; per repeat: %s." % (head("l", lat), ", ".join(f1(x) for x in lat["repeat_values_pct"]),
                                                                       ", ".join(r["metrics"]["task_latency_p50_pct"]["position"] for r in o["repeats"])))
    w("3. **Tokens/s/user, mean:** %s. Repeats %s." % (head("t", tp), ", ".join(f1(x) for x in tp["repeat_values_pct"])))
    w("4. **Mean acceptance length: %.2f pooled over verify steps (%.2f as the mean of the %d log lines) against a predicted %.2f to %.2f:** %s the range by %.2f; "
      "the first run, on prompts with about three times the repeated-text share, measured %.2f." % (
          a["mean_acceptance_length"], a["line_mean_acceptance_length"], a["lines"], a["predicted_linear"], a["predicted_power"], a["position"], abs(a["error"]),
          o["first_run"]["mean_acceptance_length_pooled"]))
    ps = o.get("prompt_share")
    if ps:
        w("5. **The prompts do not explain the acceptance.** The repeated-4-gram share of the prompts the harness built is %.3f (version 2) against %.3f for "
          "the first run's (version 1), a fall to %.0f%% of it, while acceptance rose by %.0f%%. On the calibrated power curve the measured acceptance needs "
          "a share of %.2f, %.1f times the prompts' share. The repeated text that the lookup matched was therefore mostly not in the prompts as built; "
          "the model's own earlier output is the candidate (see section 3), and the run did not store it." % (
              ps["respec_v2"]["share_output_weighted_all"], ps["first_run_v1"]["share_output_weighted_all"],
              100.0 * ps["respec_v2"]["share_output_weighted_all"] / ps["first_run_v1"]["share_output_weighted_all"],
              100.0 * (a["mean_acceptance_length"] / o["first_run"]["mean_acceptance_length_pooled"] - 1),
              o["implied_share"]["of_measured_mean_acceptance_length"], o["implied_share"]["of_measured_mean_acceptance_length"] / ps["respec_v2"]["share_output_weighted_all"]))
    w("")
    w("## 1. Score per repeat and as a mean")
    w("")
    w("| Metric | Repeat | Predicted range | Measured | Position | Error (points) |")
    w("|---|---|---|---|---|---|")
    for k, name in METRICS:
        for r in o["repeats"]:
            x = r["metrics"][k]
            w("| %s | %d | %s to %s | %s | %s | %+.1f |" % (name, r["repeat"], f1(x["predicted_linear_pct"]), f1(x["predicted_power_pct"]), f1(x["measured_pct"]),
                                                             x["position"], x["error_pp"]))
        x = m["metrics"][k]
        w("| **%s** | **mean** | %s to %s | %s | %s | %+.1f |" % (name, f1(x["predicted_linear_pct"]), f1(x["predicted_power_pct"]), f1(x["measured_pct"]), x["position"], x["error_pp"]))
    for r in o["repeats"]:
        x = r.get("acceptance")
        if x:
            w("| Mean acceptance length | %d | %.2f to %.2f | %.2f | %s | %+.2f |" % (r["repeat"], x["predicted_linear"], x["predicted_power"], x["mean_acceptance_length"], x["position"], x["error"]))
    w("| **Mean acceptance length** | **pooled** | %.2f to %.2f | %.2f | %s | %+.2f |" % (a["predicted_linear"], a["predicted_power"], a["mean_acceptance_length"], a["position"], a["error"]))
    w("")
    w("Spread and what it means:")
    for k, name in METRICS:
        x = m["metrics"][k]
        w("- %s: repeats %s; sample sd %.1f points; distance to the range %.1f points, %s the spread%s." % (
            name, ", ".join(f1(v) for v in x["repeat_values_pct"]), x["repeat_sd_pp"], abs(x["error_pp"]),
            "beyond" if x["beyond_spread"] else "within", "; the mean is inside the range while a repeat is not" if x["mean_inside_but_a_repeat_outside"] else ""))
    w("")
    w("Acceptance method: the log is cut into repeats at gaps of 15 s or more between `SpecDecoding` lines (%s); each group includes that run's warm-up traffic. "
      "Pooled over all %d lines: %d of %d drafted tokens accepted (%.1f%%), mean acceptance length %.2f (%.2f as the mean of the lines' own figures). "
      "Tokens out per group over the run's output tokens: %s (the excess is the warm-up)." % (
          "cut gave %d groups" % len(o["repeats"]) if a["cut_into_repeats"] else "the cut did not give one group per repeat: pooled figure only",
          a["lines"], a["accepted"], a["drafted"], 100 * a["draft_acceptance"], a["mean_acceptance_length"], a["line_mean_acceptance_length"],
          ", ".join("%.2f" % r["acceptance"]["tokens_out_over_run_output"] for r in o["repeats"] if "acceptance" in r)))
    w("")
    w("Per-position acceptance (probability the j-th drafted token is accepted):")
    w("")
    w("| Position | 1 | 2 | 3 | 4 |")
    w("|---|---|---|---|---|")
    pr = o["position_rates"]
    for label, key in (("Predicted, linear curve", "predicted_linear_curve"), ("Predicted, power curve", "predicted_power_curve"),
                       ("Measured, respec run (pooled)", "measured_pooled"), ("Measured, first run (version 1 prompts)", "first_run")):
        w("| %s | %s |" % (label, " | ".join("%.3f" % x for x in pr[key])))
    w("")
    w("## 2. Prompts: share of repeated text")
    w("")
    if ps:
        w("Repeated-4-gram share of each request's prompt as the harness builds it (`loadgen.repeated_ngram_share`: the share of 4-token windows that "
          "occurred earlier in the same prompt, which is what a prompt-lookup drafter can match), rebuilt with the harness's generator and seeds and "
          "the %s tokenizer as a stand-in for the gated Llama one (token counts differ slightly; the prediction used the same stand-in and its shares "
          "are reproduced below). Model output is not in these prompts." % "Qwen2.5-1.5B-Instruct")
        w("")
        w("| Run | Seed | Requests | Mean prompt tokens | Share, output-weighted | Share, mean of requests | First prompts only | Later prompts (new text only) |")
        w("|---|---|---|---|---|---|---|---|")
        for label, key in (("Respec (version 2)", "respec_v2"), ("First run (version 1)", "first_run_v1")):
            for seed, x in ps[key]["per_seed"].items():
                w("| %s | %s | %d | %.0f | %.3f | %.3f | %.3f | %s |" % (label, seed, x["requests"], x["mean_prompt_tokens"], x["share_output_weighted"],
                                                                         x["share_request_mean"], x["share_first_prompts"],
                                                                         "%.3f" % x["share_later_prompts_new_text_only"] if x["share_later_prompts_new_text_only"] is not None else "none"))
        w("")
        pr_share = [r["prompt_share_predicted_on"] for r in o["repeats"]]
        rebuilt = [ps["respec_v2"]["per_seed"][str(r["seed"])]["share_output_weighted"] for r in o["repeats"]]
        w("The share the prediction assumed (committed file) per repeat: %s; rebuilt here: %s (%s)." % (
            ", ".join("%.4f" % x for x in pr_share), ", ".join("%.4f" % x for x in rebuilt),
            "equal to 4 decimals" if all(abs(a_ - b_) < 5e-5 for a_, b_ in zip(pr_share, rebuilt)) else "differ"))
        w("The shares of real files that INV-04 measured at the same chunk size (Python 0.179, Markdown 0.256, build logs and reports 0.628) are in "
          "`inv04_gpu_energy_l4.md`; the version-2 prompts sit below the first two.")
    else:
        w("Not computed in this run of the scorer: no tokenizer given (`--tokenizer-json`).")
    w("")
    w("What this separates: the INV-22 prediction took each repeat's prompt share as the only input. Acceptance went the other way from that input "
      "between the two runs (share down to about a third, acceptance up). Implied share on the calibrated power curve (the share that curve needs "
      "to give the measured mean acceptance length): %s per repeat, %.2f pooled." % (
          ", ".join("%.2f" % x if x is not None else "none" for x in o["implied_share"]["per_repeat"]), o["implied_share"]["of_measured_mean_acceptance_length"]))
    w("")
    w("## 3. Evidence of self-repetition in the outputs")
    w("")
    oe = o["output_evidence"]
    w("Stored in the run: %s. %s." % ("yes" if oe["stored_in_run"] else "no", oe["note"]))
    w("")
    if not oe["stored_in_run"]:
        w("So the share of the outputs that repeat themselves **cannot be measured from this run**. What the run does show, as indirect evidence only:")
        w("")
        w("- Acceptance is not tracking the prompt share (section 2): a fall of the share to about a third was followed by a rise of acceptance.")
        w("- The mechanism is open to it: the harness forces every output to its planned length (`min_tokens` with `ignore_eos`, at temperature 0, with "
          "outputs of tens of tokens), builds the next step's context from the model's own output tokens (`history_mode` = `server_tokens`), and a 1B "
          "model made to continue past its natural stop on text of random pseudo-words tends to loop or to copy. A loop makes the model's output match "
          "its own earlier output, which a prompt-lookup drafter finds.")
        w("- It is not shown. Natural text from a real agent may also repeat its context (quoting tool output), which is what the drafter is meant to catch. "
          "No figure in this note separates self-repetition from echo of the context.")
        w("")
        w("The INV-22 acceptance curve is therefore **unconfirmed**: it was fitted at one share (version 1 prompts) and the second share did not land on "
          "it. It is not re-fitted: two points, with the second one produced by a different, unmeasured source of repeated text, do not identify a "
          "curve in the share of the prompts.")
    w("")
    w("## 4. What is and is not settled")
    w("")
    w("- Settled (R1-GPU, one L4, one 1B model, three repeats): with the harness as it was run, a prompt-lookup drafter cut energy per task and task "
      "latency and raised per-user speed by more than the simulator predicted, and accepted about %.1f of %d drafted tokens per step on average."
      % (a["accepted"] / (a["drafted"] / GAMMA), GAMMA))
    w("- Not settled: whether that acceptance comes from the context or from the model repeating itself under forced output length. Without that, no figure "
      "from this run carries over to an agent on a chip, a larger model or natural stops.")
    w("- Next step: the `respec_eos` preset (natural stops, output statistics stored); see `scripts/gpu_power/harness.py` and the INV-22b report.")
    return "\n".join(L) + "\n"


def default_tokenizer():
    for p in (os.path.expanduser("~/.local/opt/models/qwen2.5-1.5b/tokenizer.json"),):
        if os.path.exists(p):
            return p
    return None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--zip", default=ZIP)
    ap.add_argument("--tokenizer-json", default=default_tokenizer())
    ap.add_argument("--out-json", default=OUT_JSON)
    ap.add_argument("--out-md", default=OUT_MD)
    a = ap.parse_args(argv)
    o = build(a.zip, a.tokenizer_json)
    json.dump(o, open(a.out_json, "w"), indent=1, sort_keys=True)
    open(a.out_json, "a").write("\n")
    open(a.out_md, "w").write(render(o))
    print("wrote", a.out_json, a.out_md)


if __name__ == "__main__":
    main()
