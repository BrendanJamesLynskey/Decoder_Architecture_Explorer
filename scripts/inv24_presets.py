#!/usr/bin/env python3
"""INV-24: build the simulator trace files for the independently timed presets and the author's sub-agent class.

    python3 scripts/inv24_presets.py OUTDIR            # writes the three trace files and inv24_presets.meta.json to OUTDIR

Three workloads, each the INV-01 generator (`model/agent_traces.py`) driven by a fitted parameter block, with two stated changes where a
lognormal cannot hold the measured shape (the generator is not edited; the tool waits are replaced after generation):

* `agent_trace_timed_interactive.jsonl`   `agent-timed-public-interactive` of `inv23_timed_public_traces.json` (TraceLab Claude Code, 3 or more typed messages).
* `agent_trace_timed_unattended.jsonl`    `agent-timed-public-unattended` (TraceLab Claude Code, fewer than 3 typed messages and 50 or more steps).
* `agent_trace_measured_subagent.jsonl`   `fit_params.subagent` of `inv03_trace_stats.json` (the author's sub-agent sessions).

Changes. (1) Where a lognormal sigma is above 2 the fitted mean is far above the plain mean (`observed` block, INV-23), so the plain observed mean is
used for the lognormal's mean: interactive new input per later step (sigma 2.22) 12,096.9 tokens, unattended long outputs (sigma 2.64) 1,245.1 tokens.
(2) The tool wait of every step that has one is drawn from the observed wait quantiles (p5, p25, p50, p75, p90, p95, p99, linear in log time between
them; a floor at a quarter of p5; the top 1% runs from p99 to a maximum solved so that the mean equals the observed mean), because a lognormal with
the observed median and sigma has a mean that is wrong by a factor of 2 to 4 and, matched to the observed mean, a tail of days. The tool waits
therefore reproduce the observed median, quartiles, p90, p95, p99 and mean. (3) The parent tasks are ordered so that every prefix of the file is a
stratified sample of per-task tool time (`balance_order`).
"""
import json
import math
import os
import random
import sys
from dataclasses import replace

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(ROOT, "model"))
import agent_traces as at  # noqa: E402

RES = os.path.join(ROOT, "results", "investigation")
SEED = 1
MAX_CONTEXT = 131072          # Llama-3.1 context, as for agent-measured and agent-public (a stated choice; the dataset has no limit)
FANOUT_STEPS = 8              # as agent-measured and agent-public


def load(name):
    with open(os.path.join(RES, name)) as f:
        return json.load(f)


def wait_knots(o):
    """Quantile knots (u, ms) from an observed wait block (ms), and the maximum that makes the mean equal the observed mean."""
    kn = [(0.0, o["p5"] / 4), (0.05, o["p5"]), (0.25, o["p25"]), (0.5, o["p50"]), (0.75, o["p75"]), (0.9, o["p90"]),
          (0.95, o["p95"]), (0.99, o["p99"])]

    def seg(u0, t0, u1, t1):
        return t0 * (u1 - u0) if abs(t1 - t0) < 1e-12 else (t1 - t0) / math.log(t1 / t0) * (u1 - u0)

    base = sum(seg(*kn[i], *kn[i + 1]) for i in range(len(kn) - 1))
    need = (o["mean"] - base) / 0.01
    t0, lo, hi = o["p99"], o["p99"], o["p99"] * 1e5
    for _ in range(300):
        m = math.sqrt(lo * hi)
        if (m - t0) / math.log(m / t0) < need:
            lo = m
        else:
            hi = m
    return kn + [(1.0, lo)]


def draw_wait(r, knots):
    u = r.random()
    for (u0, t0), (u1, t1) in zip(knots, knots[1:]):
        if u <= u1:
            f = (u - u0) / (u1 - u0)
            return round(math.exp(math.log(t0) + f * (math.log(t1) - math.log(t0))), 3)
    return round(knots[-1][1], 3)


def mean_of(knots):
    tot = 0.0
    for (u0, t0), (u1, t1) in zip(knots, knots[1:]):
        tot += t0 * (u1 - u0) if abs(t1 - t0) < 1e-12 else (t1 - t0) / math.log(t1 / t0) * (u1 - u0)
    return tot


def params_of(block, over):
    p = dict(block)
    for k in ("prefix_reuse_share_later_steps", "wait_sigma_robust_iqr"):
        p.pop(k, None)
    p["short_out"] = tuple(p["short_out"])
    p["fanout_width"] = max(1, round(p.get("fanout_width", 1)))
    p["fanout_steps"] = FANOUT_STEPS
    p["max_context"] = MAX_CONTEXT
    p.pop("steps_max_note", None)
    p.update(over)
    fields = {f for f in at.TraceParams.__dataclass_fields__}
    return replace(at.TraceParams(), **{k: v for k, v in p.items() if k in fields})


def build(name, params, n_tasks, knots, seed=SEED):
    tasks = at.generate(params, n_tasks, seed)
    r = random.Random(seed + 1000)
    for t in tasks:
        for s in t["steps"]:
            if s["tool_wait_ms"] > 0:
                s["tool_wait_ms"] = draw_wait(r, knots)
    return balance_order(tasks)


def balance_order(tasks):
    """Reorder the parent tasks (each with its sub-agent children) so that every prefix is a stratified sample of per-task tool time: sort by total
    tool wait, then take the ranks in bit-reversed order. The simulator takes parent tasks in file order, so a short run of 16 or 24 sessions is not
    dominated by a lucky draw of the heavy tail (a lognormal-like wait has most of its mean in the top 1%). Task ids are renumbered."""
    kids = {}
    for t in tasks:
        if t["parent"] is not None:
            kids.setdefault(t["parent"], []).append(t)
    groups = [[t] + kids.get(t["task"], []) for t in tasks if t["parent"] is None]
    groups.sort(key=lambda g: sum(s["tool_wait_ms"] for t in g for s in t["steps"]))
    n = len(groups)
    m = 1 << (n - 1).bit_length()
    bits = (m - 1).bit_length()
    order = [r for r in (int(format(k, f"0{bits}b")[::-1], 2) if bits else 0 for k in range(m)) if r < n]
    out, tid = [], 0
    for r in order:
        g = groups[r]
        remap = {t["task"]: tid + k for k, t in enumerate(g)}
        for t in g:
            d = dict(t)
            d["task"] = remap[t["task"]]
            d["parent"] = remap[t["parent"]] if t["parent"] is not None else None
            out.append(d)
        tid += len(g)
    return out


def specs():
    inv23, inv03 = load("inv23_timed_public_traces.json"), load("inv03_trace_stats.json")
    pi, pu = inv23["presets"]["agent-timed-public-interactive"], inv23["presets"]["agent-timed-public-unattended"]
    sub = inv03["fit_params"]["subagent"]["params"]
    sub_wait = {k: (v * 1000 if k != "n" else v) for k, v in inv03["classes"]["subagent"]["tool_wait_s"].items()}
    return [
        dict(file="agent_trace_timed_interactive.jsonl", preset="agent-timed-public-interactive", n_tasks=240,
             params=params_of(pi["params"], dict(growth_mean=pi["observed"]["growth_new_input_minus_prev_output"]["mean"])),
             wait=pi["observed"]["tool_wait_ms"], source="inv23_timed_public_traces.json presets.agent-timed-public-interactive",
             changes="growth_mean = observed mean 12,096.9 (fit sigma 2.221 is above 2); waits drawn from the observed quantiles"),
        dict(file="agent_trace_timed_unattended.jsonl", preset="agent-timed-public-unattended", n_tasks=40,
             params=params_of(pu["params"], dict(long_out_mean=pu["observed"]["final_step_output"]["mean"])),
             wait=pu["observed"]["tool_wait_ms"], source="inv23_timed_public_traces.json presets.agent-timed-public-unattended",
             changes="long_out_mean = observed mean 1,245.1 (fit sigma 2.638 is above 2); waits drawn from the observed quantiles"),
        dict(file="agent_trace_measured_subagent.jsonl", preset="agent-measured-subagent", n_tasks=40,
             params=params_of(sub, {}),
             wait=sub_wait, source="inv03_trace_stats.json fit_params.subagent",
             changes="waits drawn from the observed quantiles of classes.subagent.tool_wait_s (mean 36.0 s); the other fields as INV-03 fitted them"),
    ]


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else "."
    os.makedirs(out, exist_ok=True)
    meta = {}
    for s in specs():
        knots = wait_knots(s["wait"])
        tasks = build(s["preset"], s["params"], s["n_tasks"], knots)
        with open(os.path.join(out, s["file"]), "w") as f:
            f.write(at.to_jsonl(tasks))
        waits = sorted(x["tool_wait_ms"] for t in tasks for x in t["steps"] if x["tool_wait_ms"] > 0)
        st = at.stats(tasks)
        st["parent_tasks"] = sum(1 for t in tasks if t["parent"] is None)
        st["wait_median_ms"] = waits[len(waits) // 2]
        st["wait_mean_ms"] = round(sum(waits) / len(waits), 1)
        st["wait_target_mean_ms"] = s["wait"]["mean"]
        st["wait_knots_mean_ms"] = round(mean_of(knots), 1)
        st["wait_max_ms"] = round(knots[-1][1], 1)
        meta[s["file"]] = {"preset": s["preset"], "command": f"python3 scripts/inv24_presets.py (generate, {s['n_tasks']} tasks, seed {SEED}, then waits drawn from the observed quantiles, seed {SEED + 1000})",
                           "source": s["source"], "changes": s["changes"], "max_context": MAX_CONTEXT, "stats": st}
    with open(os.path.join(out, "inv24_presets.meta.json"), "w") as f:
        json.dump(meta, f, indent=1, sort_keys=True)
        f.write("\n")
    print(json.dumps({k: v["stats"] for k, v in meta.items()}, indent=1))


if __name__ == "__main__":
    main()
