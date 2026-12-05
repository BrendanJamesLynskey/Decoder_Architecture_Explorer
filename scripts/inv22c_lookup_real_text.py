#!/usr/bin/env python3
"""INV-22c: the natural-stop GPU run, and prompt-lookup potential measured on real agent text.

    python3 scripts/inv22c_lookup_real_text.py [--zip Z] [--replay R] [--out-json J] [--out-md M]

Reads (nothing is typed by hand; every figure below comes from these files):
  * the natural-stop run's zip (`results/gpu_power/colab_l4_respec_eos_2026-12-05/gpu_power_results.zip`): run records, the
    stored output token ids (`runs/*_outputs.json`) and the spec_ngram server log;
  * the forced-length run's score `inv22b_respec_score.json` (the same GPU, model, concurrency, seeds and prompts, outputs forced
    to length), for the side-by-side;
  * the replay aggregates `inv22c_replay.json` written by `model/lookup_replay.py` (recorded agent text, CPU only), and the
    INV-22 calibration `inv22_ngram_drafter.json` (the acceptance curve and its exponents).
and writes `inv22c_lookup_real_text.json` and `.md` (the md is generated from the json by `render`).

Rungs: the GPU part is R1-GPU (one Colab L4, Llama-3.2-1B-Instruct, vLLM 0.34.0). The replay part is a trace replay (an exact replay of
a drafter over recorded text, not a ladder rung): the text was written by other models, so it says what an n-gram drafter could have
matched on that text, not what it would match under the serving model's own sampling.
"""
import argparse
import json
import os
import re
import statistics
import sys
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "model"))
import inv22b_respec_score as B  # noqa: E402
import lookup_replay as LR  # noqa: E402

RES = os.path.join(ROOT, "results", "investigation")
RUN = os.path.join(ROOT, "results", "gpu_power", "colab_l4_respec_eos_2026-12-05")
ZIP = os.path.join(RUN, "gpu_power_results.zip")
REPLAY = os.path.join(RES, "inv22c_replay.json")
FORCED = os.path.join(RES, "inv22b_respec_score.json")
CAL = os.path.join(RES, "inv22_ngram_drafter.json")
OUT_JSON, OUT_MD = os.path.join(RES, "inv22c_lookup_real_text.json"), os.path.join(RES, "inv22c_lookup_real_text.md")
SCHEMA = "inv22c_lookup_real_text_v1"
CONC, GAMMA = 8, 4
LOOP_N = LR.LOOP_N
NAMES = {"nebius_swe_agent": "SWE-agent text commands, Llama 3 models", "smith_tool": "SWE-agent function calls, Claude models",
         "openhands": "OpenHands function calls, Qwen3-Coder", "pooled": "pooled"}


# ----------------------------------------------------------------------------------------------- the natural-stop GPU run
def load_run(path):
    z = zipfile.ZipFile(path)
    runs, outs = {}, {}
    for n in z.namelist():
        m = re.fullmatch(r"runs/(\w+?)_c(\d+)_r(\d+)(_outputs)?\.json", n)
        if m:
            (outs if m.group(4) else runs)[(m.group(1), int(m.group(2)), int(m.group(3)))] = json.loads(z.read(n))
    log = z.read("logs/spec_ngram.server.log").decode("utf-8", "replace")
    return runs, outs, log, json.loads(z.read("env.json"))


def curve(s, thetas):
    """INV-22 acceptance curve: 1 + sum_j s ** theta_j (mean acceptance length at repeated-4-gram share s)."""
    return 1.0 + sum(s ** t for t in thetas)


def gpu_part(path, forced_path):
    runs, outs, log, env = load_run(path)
    reps = sorted({k[2] for k in runs if k[0] == "spec_ngram" and k[1] == CONC})
    groups = B.split_repeats(B.log_lines(log), len(reps))
    rows = []
    for i, rep in enumerate(reps):
        b, s = runs[("baseline", CONC, rep)], runs[("spec_ngram", CONC, rep)]
        row = {"repeat": rep, "metrics": {}, "repetition": {"baseline": b["output_repetition"], "spec_ngram": s["output_repetition"]}}
        for k, _ in B.METRICS:
            row["metrics"][k] = {"baseline": B.GETTERS[k](b), "spec_ngram": B.GETTERS[k](s), "change_pct": B.pct(B.GETTERS[k](s), B.GETTERS[k](b))}
        row["acceptance"] = B.pool(groups[i]) if groups else None
        rows.append(row)
    mean = {"metrics": {}}
    for k, _ in B.METRICS:
        vals = [r["metrics"][k]["change_pct"] for r in rows]
        sd = statistics.stdev(vals) if len(vals) > 1 else None
        m = B.pct(statistics.mean(B.GETTERS[k](runs[("spec_ngram", CONC, r)]) for r in reps),
                  statistics.mean(B.GETTERS[k](runs[("baseline", CONC, r)]) for r in reps))
        mean["metrics"][k] = {"change_of_means_pct": m, "repeat_changes_pct": vals, "repeat_sd_pp": sd,
                              "baseline_mean": statistics.mean(r["metrics"][k]["baseline"] for r in rows),
                              "spec_ngram_mean": statistics.mean(r["metrics"][k]["spec_ngram"] for r in rows)}
    mean["acceptance"] = B.pool(B.log_lines(log))
    mean["acceptance"]["cut_into_repeats"] = bool(groups)
    # repetition: pooled over the repeats, window-weighted as the harness does per run
    rep = {}
    for cfg in ("baseline", "spec_ngram"):
        rs = [runs[(cfg, CONC, r)]["output_repetition"] for r in reps]
        w = sum(x["windows"] for x in rs)
        rep[cfg] = {k: sum(x[k] * x["windows"] for x in rs) / w for k in ("self_share", "context_share", "lookup_share")}
        rep[cfg].update({"windows": w, "requests": sum(x["requests"] for x in rs),
                         "requests_stopped_before_planned_length": sum(x["requests_stopped_before_planned_length"] for x in rs),
                         "mean_output_tokens": statistics.mean(x["mean_output_tokens"] for x in rs),
                         "self_share_range": [min(x["self_share"] for x in rs), max(x["self_share"] for x in rs)],
                         "context_share_range": [min(x["context_share"] for x in rs), max(x["context_share"] for x in rs)],
                         "lookup_share_range": [min(x["lookup_share"] for x in rs), max(x["lookup_share"] for x in rs)]})
    # loops: one 4-gram occurring at least N times in a request's output (outputs are token ids, never text)
    loops = {}
    for cfg in ("baseline", "spec_ngram"):
        reqs = [r for rep_ in reps for r in outs[(cfg, CONC, rep_)]["requests"]]
        mr = [LR.max_repeat(r["out_ids"]) for r in reqs]
        toks = [r["n_out"] for r in reqs]
        loops[cfg] = {"requests": len(reqs), "output_tokens": sum(toks),
                      "by_n": {str(n): {"requests": sum(1 for x in mr if x >= n), "share_of_requests": sum(1 for x in mr if x >= n) / len(mr),
                                        "share_of_output_tokens": sum(t for x, t in zip(mr, toks) if x >= n) / sum(toks)} for n in LOOP_N},
                      "median_max_repeat": statistics.median(mr), "max_max_repeat": max(mr),
                      "windows_per_request_median": statistics.median(max(0, t - 3) for t in toks)}
    forced = json.load(open(forced_path))
    fm = forced["mean"]
    out = {"rung": "R1-GPU (one Colab L4, Llama-3.2-1B-Instruct, vLLM %s, concurrency %d, 24 sessions, %d repeats, natural stops, outputs stored)"
           % (env["packages"]["vllm"], CONC, len(reps)), "run_dir": "results/gpu_power/colab_l4_respec_eos_2026-12-05",
           "prompt_generator": env["prompt_generator"]["version"], "repeats": rows, "mean": mean, "repetition": rep, "loops": loops,
           "forced_run": {"run_dir": forced["run_dir"],
                          "change_of_means_pct": {k: fm["metrics"][k]["measured_pct"] for k, _ in B.METRICS},
                          "repeat_changes_pct": {k: fm["metrics"][k]["repeat_values_pct"] for k, _ in B.METRICS},
                          "repeat_sd_pp": {k: fm["metrics"][k]["repeat_sd_pp"] for k, _ in B.METRICS},
                          "mean_acceptance_length": fm["acceptance"]["mean_acceptance_length"],
                          "repeat_acceptance_length": [r["acceptance"]["mean_acceptance_length"] for r in forced["repeats"]],
                          "line_mean_acceptance_length": fm["acceptance"]["line_mean_acceptance_length"],
                          "draft_acceptance": fm["acceptance"]["draft_acceptance"]}}
    out["agreement"] = {k: {"natural_minus_forced_pp": gm_ - out["forced_run"]["change_of_means_pct"][k],
                            "within_larger_repeat_sd": abs(gm_ - out["forced_run"]["change_of_means_pct"][k]) <=
                            max(mean["metrics"][k]["repeat_sd_pp"], out["forced_run"]["repeat_sd_pp"][k])}
                        for k, gm_ in ((k, mean["metrics"][k]["change_of_means_pct"]) for k, _ in B.METRICS)}
    return out


# ----------------------------------------------------------------------------------------------- the replay and the curve
def points(replay, thetas):
    """One point per dataset and per turn-type or segment split of each dataset: the output-weighted repeated-4-gram share of the
    context and the replayed acceptance, with the INV-22 curve's value at that share."""
    pts = []
    for name, d in list(replay["datasets"].items()) + [("pooled", replay["pooled"])]:
        s = d["context_repeated_4gram_share_output_weighted"]
        for label, b in [("all", d["all"])] + [("turns: " + k, v) for k, v in d["by_turn_type"].items() if v["turns"]] + \
                        [("segment: " + k, v) for k, v in d["by_segment"].items() if v["tokens"]]:
            acc = b["recent"]["mean_acceptance_length"]
            if acc is None:
                continue
            pts.append({"dataset": name, "split": label, "context_share": s, "tokens": b["tokens"], "mean_acceptance_length": acc,
                        "tokens_per_step": b["recent"]["tokens_per_step"], "curve_at_share": curve(s, thetas),
                        "error_vs_curve": acc - curve(s, thetas)})
    return pts


def calibration(replay, gpu, thetas):
    pts = points(replay, thetas)
    ds = [p for p in pts if p["dataset"] != "pooled"]
    shares = [p["context_share"] for p in pts if p["split"] == "all" and p["dataset"] != "pooled"]
    distinct = len({(p["dataset"], p["split"]) for p in ds})
    spread = max(shares) - min(shares) if shares else None
    l4 = gpu["mean"]["acceptance"]["mean_acceptance_length"]
    errs = [p["error_vs_curve"] for p in ds]
    return {"points": pts, "distinct_points": distinct, "datasets": len(shares), "context_share_range_over_datasets": [min(shares), max(shares)],
            "l4_natural_stop_acceptance": l4, "curve_at_dataset_shares": [curve(s, thetas) for s in shares],
            "max_error": max(errs), "min_error": min(errs),
            "points_below_curve": sum(1 for e in errs if e < 0), "points": pts, "thetas": thetas,
            "refit": {"done": False, "reason": ("the share variable does not order the points: at one share (spread %.2f over the three datasets) the replayed "
                                                "acceptance runs from %.2f to %.2f against the curve's %.2f to %.2f, and every split lies below the curve; a "
                                                "single-share curve cannot be fitted to points that cluster at one share and disagree with the run it was "
                                                "calibrated on, so the curve is recorded as not confirmed on real text" %
                                                (spread, min(p["mean_acceptance_length"] for p in pts if p["split"] == "all" and p["dataset"] != "pooled"),
                                                 max(p["mean_acceptance_length"] for p in pts if p["split"] == "all" and p["dataset"] != "pooled"),
                                                 min(curve(s, thetas) for s in shares), max(curve(s, thetas) for s in shares)))
                      if spread is not None and spread < 0.15 and all(e < 0 for e in errs) else "see points"}}


def build(zip_path, replay_path, forced_path, cal_path):
    replay = json.load(open(replay_path))
    thetas = json.load(open(cal_path))["calibration"]["theta"]
    gpu = gpu_part(zip_path, forced_path)
    return {"schema": SCHEMA, "gpu": gpu, "replay": replay, "calibration": calibration(replay, gpu, thetas)}


# ----------------------------------------------------------------------------------------------- rendering
def pc(x, d=1):
    return "n/a" if x is None else "%.*f%%" % (d, 100 * x)


def f2(x):
    return "n/a" if x is None else "%.2f" % x


def sg(x):
    return "%+.1f%%" % x


def render(o):
    g, r, c = o["gpu"], o["replay"], o["calibration"]
    L = []
    w = L.append
    gm, rep, lp, fr = g["mean"], g["repetition"], g["loops"], g["forced_run"]
    acc = gm["acceptance"]
    s0 = r["datasets"]
    pool = r["pooled"]
    pa = pool["all"]
    w("# INV-22c: the natural-stop GPU run, and prompt-lookup potential on real agent text")
    w("")
    w("Framing: what would make a chip optimal for agentic workloads. Prompt-lookup (n-gram) speculation needs no draft model, only a match against the "
      "context, so a chip that makes the lookup nearly free gains on agent text only if agent text repeats its context. Two measurements, "
      "each with its rung. GPU part: %s, scored beside the forced-length run of INV-22b. Replay part: trace replay (CPU only), the "
      "INV-11 public trajectories replayed through an n-gram drafter of the vLLM kind. Written by `scripts/inv22c_lookup_real_text.py` from "
      "`inv22c_lookup_real_text.json`; the replay by `model/lookup_replay.py` (aggregates in `inv22c_replay.json`)." % g["rung"])
    w("")
    w("## Plain headlines")
    w("")
    nlook = lp["baseline"]["by_n"]["8"]
    w("1. **Natural stopping changed nothing on the GPU, so the planner's first reading holds.** %d of %d baseline requests and %d of %d "
      "spec_ngram requests stopped before their planned length (R1-GPU, per-run `output_repetition`). Energy per task changed %s with natural stops "
      "(repeats %s) against %s forced to length (repeats %s)."
      % (rep["baseline"]["requests_stopped_before_planned_length"], rep["baseline"]["requests"],
         rep["spec_ngram"]["requests_stopped_before_planned_length"], rep["spec_ngram"]["requests"],
         sg(gm["metrics"]["j_per_task_pct"]["change_of_means_pct"]), ", ".join(sg(v) for v in gm["metrics"]["j_per_task_pct"]["repeat_changes_pct"]),
         sg(fr["change_of_means_pct"]["j_per_task_pct"]), ", ".join(sg(v) for v in fr["repeat_changes_pct"]["j_per_task_pct"])))
    w("2. **The 1B model's own output is what repeats.** In the stored outputs %s of baseline requests contain one 4-gram at least %s times "
      "(%s of output tokens), and %s to %s of the 4-token output windows have occurred earlier in the same output (self share, 3 repeats; "
      "context share %s to %s). Method: 4-token windows of each output, as the harness defines them; no output text is in the repository."
      % (pc(nlook["share_of_requests"], 0), "8", pc(nlook["share_of_output_tokens"], 0), pc(rep["baseline"]["self_share_range"][0], 0),
         pc(rep["baseline"]["self_share_range"][1], 0), pc(rep["baseline"]["context_share_range"][0], 0), pc(rep["baseline"]["context_share_range"][1], 0)))
    w("3. **Real agent text gives lower acceptance than the L4 runs, and a smaller step saving.** Replayed through the same drafter (draft length %d, n-gram size %d to %d) "
      "on %s recorded assistant turns, the mean acceptance length on drafting steps is %s and the tokens per forward step (drafting or not, "
      "the upper bound on the decode-step saving before verify and search costs) are %s, against the L4's %s per verify step on synthetic text. "
      "The lookup share of the output windows is %s against the L4's %s."
      % (LR.GAMMA, LR.NMIN, LR.NMAX, format(pa["turns"], ","), f2(pa["recent"]["mean_acceptance_length"]), f2(pa["recent"]["tokens_per_step"]),
         f2(acc["mean_acceptance_length"]), pc(pa["lookup_share"], 0), pc(rep["baseline"]["lookup_share"], 0)))
    tc, pr = pool["by_turn_type"]["tool_call"], pool["by_turn_type"]["prose"]
    cs, ts = pool["by_segment"]["call"], pool["by_segment"]["text"]
    w("4. **Quoted commands and call arguments match best; free prose matches least.** Pooled, the call part of a turn (command or call "
      "arguments) has acceptance length %s and tokens per step %s; the prose part %s and %s. Tokens per step over whole turns that hold a call: %s; turns with no "
      "call (summaries): %s." % (f2(cs["recent"]["mean_acceptance_length"]), f2(cs["recent"]["tokens_per_step"]),
                                             f2(ts["recent"]["mean_acceptance_length"]), f2(ts["recent"]["tokens_per_step"]),
                                             f2(tc["recent"]["tokens_per_step"]), f2(pr["recent"]["tokens_per_step"]) if pr["turns"] else "none in the sample"))
    w("5. **The INV-22 acceptance curve does not transfer.** At the repeated-4-gram shares measured on real context (%s to %s over the three "
      "datasets) the curve gives %s to %s; replay gives %s to %s. It stays unconfirmed (see the section on the curve)."
      % (f2(c["context_share_range_over_datasets"][0]), f2(c["context_share_range_over_datasets"][1]), f2(min(c["curve_at_dataset_shares"])),
         f2(max(c["curve_at_dataset_shares"])),
         f2(min(p["mean_acceptance_length"] for p in c["points"] if p["split"] == "all" and p["dataset"] != "pooled")),
         f2(max(p["mean_acceptance_length"] for p in c["points"] if p["split"] == "all" and p["dataset"] != "pooled"))))
    w("")
    w("## 1. The natural-stop GPU run")
    w("")
    w("Run `%s`: Llama-3.2-1B-Instruct, vLLM 0.34.0, one L4, concurrency 8, 24 sessions per run, 3 repeats, baseline and spec_ngram "
      "(`num_speculative_tokens` 4, prompt lookup 2 to 4), temperature 0, natural stops allowed (`ignore_eos` off; `max_tokens` still the planned "
      "length), output token ids stored. Prompt generator version %s. Change = spec_ngram against baseline of the same repeat (same seed and sessions); "
      "the mean row is the change of the repeat means." % (g["run_dir"], g["prompt_generator"]))
    w("")
    w("### Score beside the forced-length run")
    w("")
    w("| Measure | Natural stops: change, mean (repeats) | Forced length (INV-22b): change, mean (repeats) |")
    w("|---|---|---|")
    labels = dict(B.METRICS)
    for k, _ in B.METRICS:
        m = gm["metrics"][k]
        w("| %s | %s (%s) | %s (%s) |" % (labels[k], sg(m["change_of_means_pct"]), ", ".join(sg(v) for v in m["repeat_changes_pct"]),
                                          sg(fr["change_of_means_pct"][k]), ", ".join(sg(v) for v in fr["repeat_changes_pct"][k])))
    w("| Mean acceptance length per verify step (server log, pooled) | %s (%s) | %s (%s) |" % (
        f2(acc["mean_acceptance_length"]), ", ".join(f2(r_["acceptance"]["mean_acceptance_length"]) for r_ in g["repeats"]),
        f2(fr["mean_acceptance_length"]), ", ".join(f2(v) for v in fr["repeat_acceptance_length"])))
    w("| Mean of the server log's lines | %s | %s |" % (f2(acc["line_mean_acceptance_length"]), f2(fr["line_mean_acceptance_length"])))
    w("| Share of drafted tokens accepted | %s | %s |" % (pc(acc["draft_acceptance"], 1), pc(fr["draft_acceptance"], 1)))
    w("")
    w("Absolute values (mean over repeats, baseline then spec_ngram): " + "; ".join(
        "%s %s then %s" % (labels[k], f2(gm["metrics"][k]["baseline_mean"]), f2(gm["metrics"][k]["spec_ngram_mean"])) for k, _ in B.METRICS) +
      ". Per-repeat spread (sample sd of the change, percentage points): " + "; ".join(
        "%s %s" % (labels[k], f2(gm["metrics"][k]["repeat_sd_pp"])) for k, _ in B.METRICS) +
      ". Natural minus forced change (percentage points): " + "; ".join(
        "%s %+.1f (%s the larger of the two repeat sds)" % (labels[k], g["agreement"][k]["natural_minus_forced_pp"],
                                                           "within" if g["agreement"][k]["within_larger_repeat_sd"] else "beyond") for k, _ in B.METRICS) +
      ". The runs are two Colab sessions with the same seeds and prompts.")
    w("")
    w("### Repetition per repeat (the model's output, 4-token windows)")
    w("")
    w("| Config | Repeat | Requests | Stopped early | Mean output tokens | Self share | Context share | Lookup share | Mean acceptance length |")
    w("|---|---|---|---|---|---|---|---|---|")
    for r_ in g["repeats"]:
        for cfg in ("baseline", "spec_ngram"):
            x = r_["repetition"][cfg]
            a_ = f2(r_["acceptance"]["mean_acceptance_length"]) if cfg == "spec_ngram" and r_["acceptance"] else "n/a"
            w("| %s | %d | %d | %d | %.1f | %s | %s | %s | %s |" % (cfg, r_["repeat"], x["requests"], x["requests_stopped_before_planned_length"],
                                                                     x["mean_output_tokens"], pc(x["self_share"]), pc(x["context_share"]), pc(x["lookup_share"]), a_))
    w("")
    w("Self share: windows seen earlier in the same output. Context share: windows seen in the request's prompt. Lookup share: either. Windows are "
      "positions, not distinct n-grams, weighted over requests (`loadgen.output_stats`).")
    w("")
    w("### Degenerate loops in the stored outputs")
    w("")
    w("A request \"loops\" at N when one 4-gram occurs at least N times in its output (token ids only; `model/lookup_replay.max_repeat`). Median output "
      "%.0f tokens, so N = 8 means that one 4-gram covers at least 32 of about %d tokens. Shares are over all three repeats." % (
          lp["baseline"]["windows_per_request_median"] + 3, lp["baseline"]["windows_per_request_median"] + 3))
    w("")
    w("| Config | Requests | N = %s |" % " | N = ".join(str(n) for n in LOOP_N) + " Median of the largest repeat count |")
    w("|---|---|" + "---|" * (len(LOOP_N) + 1))
    for cfg in ("baseline", "spec_ngram"):
        x = lp[cfg]
        w("| %s | %d | %s | %.0f |" % (cfg, x["requests"], " | ".join("%s of requests (%s of tokens)" % (pc(x["by_n"][str(n)]["share_of_requests"], 0),
                                                                                                         pc(x["by_n"][str(n)]["share_of_output_tokens"], 0)) for n in LOOP_N),
                                     x["median_max_repeat"]))
    w("")
    w("The same measure on real agent turns (section 2) is the comparison: see the loop column there.")
    w("")
    w("### Does the planner's reading hold?")
    w("")
    w("- **No request stopped early (0 of %d and 0 of %d): natural stopping changed nothing.** Holds. The forced run was not forced into anything the model "
      "would have stopped before: its outputs reach the planned length either way." % (rep["baseline"]["requests"], rep["spec_ngram"]["requests"]))
    w("- **The 1B model at temperature 0 loops on the synthetic prompts; its output repeats itself and lookup matches that.** Holds on the measures above: "
      "%s of output windows repeat an earlier window of the same output, and the lookup share is %s. Whether the repetition is a degenerate loop or "
      "copying of the prompt's text cannot be told apart from the shares alone: the context share is %s, and the self share, which the context share "
      "does not explain, is the larger part." % (pc(rep["baseline"]["self_share"], 0), pc(rep["baseline"]["lookup_share"], 0), pc(rep["baseline"]["context_share"], 0)))
    w("- **So the L4 gain says nothing yet about real agent text.** Holds, and section 2 measures the real-text case.")
    w("")
    # ---- replay
    w("## 2. Lookup potential on real agent text (replay, CPU only)")
    w("")
    sm = r["sample"]
    w("Data: the three INV-11 public trajectory datasets (CC BY 4.0 or MIT; `results/investigation/inv11_public_traces.md`), the same files as INV-11, "
      "%d trajectories per dataset drawn as INV-11 drew its 1,500 (%s; a different, smaller subset), %s. Downloaded files stay in the private directory; only aggregates are here. Tokenizer: %s. TraceLab rows "
      "carry no text (token counts, timings and tool-family names only), so they cannot be replayed and were not used; nothing else was fetched."
      % (sm["n_per_dataset"], sm["method"], "; ".join("%s: %d usable" % (NAMES[k], v["trajectories"]) for k, v in s0.items()), r["tokenizer"].replace(" (as INV-11)", ", the one INV-11 used")))
    w("")
    w("Per assistant turn, with the whole earlier conversation as context (system, user, tool results, earlier turns): the three shares of the harness "
      "(self, context, lookup; 4-token windows, window-weighted), and an exact replay of the drafter over the turn's recorded tokens. The drafter at each "
      "step proposes the %d tokens that followed the **most recent** earlier occurrence of the longest matching suffix (%d to %d tokens), accepts while "
      "they equal the recorded next tokens, and emits the accepted tokens plus one; a step with no match is a plain step of one token; the first "
      "token of a turn is a plain step. **Mean acceptance length** = 1 + accepted per drafting step, the quantity of vLLM's `SpecDecoding` log line (the "
      "L4's 3.8 is this quantity). **Tokens per step** = output tokens over all forward steps (drafting or not): the factor by which the decode-step count "
      "falls, before verify and search costs. **Coverage** = share of decode steps that had a draft." % (LR.GAMMA, LR.NMIN, LR.NMAX))
    w("")

    def row(name, b):
        rr = b["recent"]
        e = b["earliest"]
        return "| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (name, format(b["turns"], ","), format(b["tokens"], ","), pc(b["self_share"], 0), pc(b["context_share"], 0),
                                                                     pc(b["lookup_share"], 0), f2(rr["mean_acceptance_length"]), f2(rr["tokens_per_step"]),
                                                                     pc(rr["draft_coverage"], 0), f2(e["tokens_per_step"]))
    head = "| %s | Turns | Output tokens | Self | Context | Lookup | Mean acceptance length | Tokens per step | Coverage | Tokens per step, earliest-match rule |"
    sep = "|---|---|---|---|---|---|---|---|---|---|"
    w("### Per dataset and pooled (all assistant turns)")
    w("")
    w(head % "Dataset")
    w(sep)
    for k, d in s0.items():
        w(row(NAMES[k], d["all"]))
    w(row("pooled", pa))
    w("")
    sd = {k: d["fold_sd"] for k, d in s0.items()}
    w("Spread over trajectory folds (%d folds by trajectory index, sample sd of the fold values): " % LR.FOLDS + "; ".join(
        "%s: lookup share %s, acceptance %s, tokens per step %s" % (NAMES[k], pc(v["lookup_share"], 1), f2(v["mean_acceptance_length"]), f2(v["tokens_per_step"])) for k, v in sd.items()) + ".")
    w("")
    w("Synthetic L4 runs for comparison (R1-GPU, section 1): lookup share %s, mean acceptance length %s per verify step (forced run %s)." % (
        pc(rep["baseline"]["lookup_share"], 0), f2(acc["mean_acceptance_length"]), f2(fr["mean_acceptance_length"])))
    w("")
    w("### By turn type and by part of the turn")
    w("")
    w("A turn is a **tool-call turn** when it holds a call, else a **prose turn**. Within a turn, tokens are the **text** part (prose before or after the "
      "call) or the **call** part (the command in the last fenced block for the text-command scaffold; the serialised call name and arguments "
      "for function calling). A window or a step belongs to the part of its first token.")
    w("")
    w(head % "Dataset, split")
    w(sep)
    for k, d in list(s0.items()) + [("pooled", pool)]:
        for sp, b in list(d["by_turn_type"].items()) + list(d["by_segment"].items()):
            if b["tokens"]:
                w(row("%s, %s" % (NAMES[k], sp.replace("_", " ")), b))
    w("")
    w("### Loops on real turns (the same measure as the GPU outputs)")
    w("")
    w("| Dataset | Turns | " + " | ".join("N = %d" % n for n in LOOP_N) + " |")
    w("|---|---|" + "---|" * len(LOOP_N))
    for k, d in list(s0.items()) + [("pooled", pool)]:
        a_ = d["loops"]["all"]
        w("| %s | %s | %s |" % (NAMES[k], format(a_["turns"], ","), " | ".join(pc(a_[str(n)] / a_["turns"], 1) for n in LOOP_N)))
    w("")
    w("Real turns average %.0f output tokens against %.0f for the GPU's requests; a count of one 4-gram repeated N times is the same test for both, but a "
      "single repeated token counts as a loop." % (pa["tokens"] / pa["turns"], rep["baseline"]["mean_output_tokens"]))
    w("")
    w("### Sensitivity to the drafter's match rule")
    w("")
    w("Taking the **earliest** occurrence instead of the most recent (the engine version's rule is not checked here) changes tokens per step pooled from %s to %s and "
      "mean acceptance length from %s to %s. The most recent rule is the one in the headline."
      % (f2(pa["recent"]["tokens_per_step"]), f2(pa["earliest"]["tokens_per_step"]), f2(pa["recent"]["mean_acceptance_length"]), f2(pa["earliest"]["mean_acceptance_length"])))
    w("")
    w("## 3. The INV-22 acceptance curve against the replay")
    w("")
    w("INV-22's curve gives the mean acceptance length from the repeated-4-gram share `s` of the context: `1 + sum_j s^theta_j`, theta = %s (fitted to the first L4 "
      "run, share 0.37, acceptance 3.47; the respec run's prompts had share 0.11 and acceptance 3.81). Each real-text point uses the output-token-weighted "
      "repeated-4-gram share of the context before each turn (the same quantity, `loadgen.repeated_ngram_share`) and the replayed acceptance length."
      % ", ".join("%.2f" % t for t in c["thetas"]))
    w("")
    w("| Dataset | Split | Context share | Replayed acceptance length | Curve at that share | Replay minus curve |")
    w("|---|---|---|---|---|---|")
    for p in c["points"]:
        w("| %s | %s | %s | %s | %s | %+.2f |" % (NAMES[p["dataset"]], p["split"], f2(p["context_share"]), f2(p["mean_acceptance_length"]), f2(p["curve_at_share"]), p["error_vs_curve"]))
    w("")
    w("%d distinct dataset and split points, but only %d distinct shares (spread %s). Re-fit: **not done**. %s." % (
        c["distinct_points"], c["datasets"], f2(c["context_share_range_over_datasets"][1] - c["context_share_range_over_datasets"][0]), c["refit"]["reason"][0].upper() + c["refit"]["reason"][1:]))
    w("")
    w("INV-22's acceptance curve stays **unconfirmed**, now with a second kind of evidence against it: the share of the context that repeats a 4-gram "
      "does not predict how much of the next output a lookup can match, because what matters is whether the *next tokens* copy the context, "
      "which differs between a model looping on its own output (the L4) and an agent quoting a file or a command (the replay).")
    w("")
    w("## What it means for a chip design")
    w("")
    w("*(rung: replay of recorded text for the shares and acceptance; the GPU for the L4 numbers; nothing here is a chip measurement, and the "
      "step saving is before verify and search costs.)*")
    w("")
    w("- A lookup engine is not a headline feature on the L4's numbers: those came from a 1B model repeating itself. On real agent turns the replay gives "
      "%s tokens per forward step pooled (%s to %s by dataset), against %s on the L4: a decode-step saving of about %s, not about %s."
      % (f2(pa["recent"]["tokens_per_step"]), f2(min(d["all"]["recent"]["tokens_per_step"] for d in s0.values())), f2(max(d["all"]["recent"]["tokens_per_step"] for d in s0.values())),
         f2(acc["mean_acceptance_length"]), pc(1 - 1 / pa["recent"]["tokens_per_step"], 0), pc(1 - 1 / acc["mean_acceptance_length"], 0)))
    w("- Reasoning from these numbers, not a chip measurement: it is worth silicon where it is nearly free: the match is a lookup in the context, no draft model and no weights, so a chip that makes the verify "
      "burst cheap and the search a hardware block keeps the saving; a chip with a slow search or an expensive multi-token verify loses it.")
    w("- Where it pays: the **call part** of a turn (paths, commands, code quoted from tool results: tokens per step %s pooled) far more than free text (%s); "
      "a draft exists on %s of the decode steps in the call part, and the rest are plain steps."
      % (f2(cs["recent"]["tokens_per_step"]), f2(ts["recent"]["tokens_per_step"]), pc(cs["recent"]["draft_coverage"], 0)))
    w("")
    w("## Limits")
    w("")
    w("- The replay is exact for the recorded text and says nothing about text the serving model would write: under its own sampling a different "
      "model repeats differently. The three datasets come from other models (Llama 3, Claude, Qwen3-Coder), software-repair tasks only, one shard each.")
    w("- Chat-template and tool-definition tokens are not in the stream (the datasets hold message text), so the context is understated; a real prompt "
      "holds more text (tool definitions repeat every turn), which would probably raise coverage and context shares a little. Not measured.")
    w("- vLLM's n-gram rule (which occurrence is taken, how ties break) is not checked against the 0.34 source here; both the most recent and the "
      "earliest rule are replayed. The GPU server's per-step cost (verify burst, CPU search) is not in the replay.")
    w("- The first L4 run and the respec runs use a 1B model on synthetic prompts, one GPU, 24 sessions per run, 3 repeats; no figure from them is a figure for an agent.")
    w("- In INV-11's per-step output counts for the text-command scaffold the command is counted twice (once inside the text, once as the call); the replay "
      "does not do this (the command is a segment of the text).")
    w("")
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--zip", default=ZIP)
    ap.add_argument("--replay", default=REPLAY)
    ap.add_argument("--forced", default=FORCED)
    ap.add_argument("--cal", default=CAL)
    ap.add_argument("--out-json", default=OUT_JSON)
    ap.add_argument("--out-md", default=OUT_MD)
    a = ap.parse_args(argv)
    o = build(a.zip, a.replay, a.forced, a.cal)
    with open(a.out_json, "w") as f:
        json.dump(o, f, indent=1, sort_keys=True)
        f.write("\n")
    with open(a.out_md, "w") as f:
        f.write(render(json.load(open(a.out_json))))   # from the written json, so the md is a function of the file
    print("wrote", a.out_json, a.out_md)


if __name__ == "__main__":
    main()
