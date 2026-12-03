#!/usr/bin/env python3
"""Seeded agent-trace generator (INV-01, R3/R4 workload).

    python3 model/agent_traces.py --preset tiny --tasks 20 --seed 1 > traces_tiny.jsonl
    python3 model/agent_traces.py --preset realistic --tasks 10 --seed 1 --steps-mean 40

Output: JSONL, one task per line, deterministic for a given seed and parameters. A task is
    {"task": id, "parent": id or null, "fork_step": k or null, "shared_prefix_tokens": n, "steps": [step, ...]}
and a step is
    {"new_input_tokens": a,       tokens that must be processed in this call
     "prefix_reused_tokens": b,   tokens in front of them whose KV is reusable (system prompt, tool definitions and
                                  the task's own history); a call without prefix reuse reprocesses them
     "output_tokens": c,
     "tool_wait_ms": w,           wait after this call's output, before the next call (0 for the last step)
     "structured": bool}          output is a structured tool call (a token mask applies)
Context before a step = prefix_reused_tokens; context after = prefix_reused + new_input + output. Fan-out: a sub-agent
is its own task line with "parent" set; its first step reuses the parent's context at the fork as prefix.

Presets (every value has a source or the label "assumption"):
  tiny       fits the engine (context 128, vocabulary 512). All values: assumption (chosen to fit 128 tokens).
  realistic  thousands of tokens, for R4. Source: Manus, "Context Engineering for AI Agents: Lessons from Building
             Manus" (manus.im/blog, 2025): about 50 tool calls per task and an input:output token ratio of about
             100:1. Everything else: assumption (prompt and tool-definition length, per-turn growth, output mix,
             wait distribution, fan-out). The preset's own input:output ratio (every call's whole context counted as
             input) is 150 to 210 for seeds 1 to 3 at 40 tasks, above Manus's 100:1; the tests only require it to
             be input-heavy.
"""
import argparse
import json
import math
import random
import sys
from dataclasses import dataclass, asdict, replace


@dataclass
class TraceParams:
    max_context: int = 128           # hard limit; steps that would exceed it are not generated
    steps_mean: float = 4.0          # steps per task (mean of a shifted geometric, at least 1)
    steps_max: int = 8
    system_tokens: int = 16          # system prompt
    tool_def_tokens: int = 8         # tool definitions
    user_tokens: int = 8             # first user message (new input of step 0)
    growth_mean: float = 6.0         # new input per later step (tool result), lognormal mean
    growth_sigma: float = 0.5        # lognormal sigma of the above
    p_short: float = 0.75            # share of steps whose output is a short structured tool call
    short_out: tuple = (3, 6)        # uniform range, short tool call
    long_out_mean: float = 12.0      # long free-text/reasoning output, lognormal mean
    long_out_sigma: float = 0.5
    wait_median_ms: float = 100.0    # tool wait, lognormal median
    wait_sigma: float = 0.8
    fanout_prob: float = 0.0         # chance per step of spawning sub-agents
    fanout_width: int = 2
    fanout_steps: int = 2            # steps of each sub-agent


PRESETS = {
    "tiny": TraceParams(fanout_prob=0.10),
    "realistic": TraceParams(
        max_context=131072, steps_mean=50.0, steps_max=200,          # steps: Manus (about 50 tool calls per task)
        system_tokens=2000, tool_def_tokens=4000, user_tokens=400,   # assumption
        growth_mean=500.0, growth_sigma=0.9,                         # assumption: tool results of a few hundred to
                                                                     # several thousand tokens
        p_short=0.8, short_out=(40, 200),                            # assumption
        long_out_mean=600.0, long_out_sigma=0.7,                     # assumption
        wait_median_ms=1500.0, wait_sigma=1.0,                       # assumption
        fanout_prob=0.05, fanout_width=3, fanout_steps=8),           # assumption
}


def _logn(r, mean, sigma):
    mu = math.log(mean) - sigma * sigma / 2.0
    return max(1, int(round(r.lognormvariate(mu, sigma))))


def _steps(r, p, ctx, n_steps, first_new, shared):
    """Generate steps for one (sub-)agent starting from context ctx. Returns (steps, fork_contexts)."""
    steps, forks = [], []
    for k in range(n_steps):
        new_in = first_new if k == 0 else _logn(r, p.growth_mean, p.growth_sigma)
        structured = r.random() < p.p_short
        out = r.randint(*p.short_out) if structured else _logn(r, p.long_out_mean, p.long_out_sigma)
        if ctx + new_in + out > p.max_context:
            break
        wait = round(r.lognormvariate(math.log(p.wait_median_ms), p.wait_sigma), 3)
        steps.append({"new_input_tokens": new_in, "prefix_reused_tokens": ctx, "output_tokens": out,
                      "tool_wait_ms": wait, "structured": structured})
        ctx += new_in + out
        forks.append(ctx)
    if steps:
        steps[-1]["tool_wait_ms"] = 0.0
    return steps, forks


def generate(p, n_tasks, seed):
    """Return a list of task dicts (parents followed by their sub-agents)."""
    r = random.Random(seed)
    shared = p.system_tokens + p.tool_def_tokens
    tasks, tid = [], 0
    for _ in range(n_tasks):
        # shifted geometric with the requested mean
        n_steps = 1
        q = 1.0 / max(p.steps_mean, 1.0)
        while n_steps < p.steps_max and r.random() > q:
            n_steps += 1
        steps, forks = _steps(r, p, shared, n_steps, p.user_tokens, shared)
        if not steps:
            continue
        parent = tid
        tasks.append({"task": parent, "parent": None, "fork_step": None, "shared_prefix_tokens": shared,
                      "steps": steps})
        tid += 1
        for k, ctx in enumerate(forks[:-1]):                 # the last step has no tool call to fan out from
            if r.random() < p.fanout_prob:
                for _w in range(p.fanout_width):
                    sub, _ = _steps(r, p, ctx, p.fanout_steps, _logn(r, p.growth_mean, p.growth_sigma), shared)
                    if sub:
                        tasks.append({"task": tid, "parent": parent, "fork_step": k, "shared_prefix_tokens": ctx,
                                      "steps": sub})
                        tid += 1
    return tasks


def to_jsonl(tasks):
    return "".join(json.dumps(t, sort_keys=True, separators=(",", ":")) + "\n" for t in tasks)


def load(path):
    return [json.loads(l) for l in open(path) if l.strip()]


def stats(tasks):
    inp = sum(s["new_input_tokens"] + s["prefix_reused_tokens"] for t in tasks for s in t["steps"])
    out = sum(s["output_tokens"] for t in tasks for s in t["steps"])
    return {"tasks": len(tasks), "steps": sum(len(t["steps"]) for t in tasks), "input_tokens_total": inp,
            "output_tokens_total": out, "input_to_output": round(inp / out, 1) if out else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", choices=sorted(PRESETS), default="tiny")
    ap.add_argument("--tasks", type=int, default=20)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--stats", action="store_true", help="print summary statistics to stderr")
    for f, v in asdict(PRESETS["tiny"]).items():
        if isinstance(v, tuple):
            continue
        ap.add_argument("--" + f.replace("_", "-"), type=type(v), default=None)
    a = ap.parse_args()
    over = {f: getattr(a, f) for f in asdict(PRESETS["tiny"]) if getattr(a, f, None) is not None}
    tasks = generate(replace(PRESETS[a.preset], **over), a.tasks, a.seed)
    sys.stdout.write(to_jsonl(tasks))
    if a.stats:
        print(json.dumps(stats(tasks)), file=sys.stderr)


if __name__ == "__main__":
    main()
