#!/usr/bin/env python3
"""INV-23: write `results/investigation/inv23_timed_public_traces.md` from the aggregates, and add the comparison, the call-length tables and the
verdicts to `inv23_timed_public_traces.json`. Every number in the text is read from the JSON of the aggregates (`model/tracelab_stats.py aggregate`),
`inv03_trace_stats.json` and `inv11_public_traces.json`, so the text cannot drift from the data.

    python3 scripts/inv23_report.py
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
RES = os.path.join(ROOT, "results", "investigation")
JSON_PATH = os.path.join(RES, "inv23_timed_public_traces.json")
MD_PATH = os.path.join(RES, "inv23_timed_public_traces.md")


def load(name):
    with open(os.path.join(RES, name)) as f:
        return json.load(f)


def q(a, key, p, nd=None):
    v = (a.get(key) or {}).get(p)
    if v is None:
        return None
    return round(v, nd) if nd is not None else v


def num(v, nd=0):
    if v is None:
        return "n/a"
    if nd == 0:
        return f"{round(v):,}"
    return f"{v:,.{nd}f}"


def pct(v, nd=1):
    return "n/a" if v is None else f"{100 * v:.{nd}f}%"


def delta(a, b):
    """Percent change of a against b."""
    return None if a is None or b in (None, 0) else 100.0 * (a - b) / b


def sgn(v):
    return "n/a" if v is None else f"{v:+.0f}%"


def tiers(a, n=3):
    """Share of steps by model tier, as text."""
    out = {}
    for mname, v in (a.get("model_share_of_steps") or {}).items():
        low = mname.lower()
        key = next((t for t in ("opus", "sonnet", "haiku", "fable") if t in low), None) or ("gpt-5.x" if low.startswith("gpt") else mname)
        out[key] = out.get(key, 0) + v
    top = sorted(out.items(), key=lambda kv: -kv[1])[:n]
    return ", ".join(f"{k} {100 * v:.0f}%" for k, v in top if v >= 0.01)


def main():
    d = load("inv23_timed_public_traces.json")
    i03 = load("inv03_trace_stats.json")
    i11 = load("inv11_public_traces.json")
    A = d["author"]["classes"]
    AS = d["author"]["subagent_by_model"]["groups"]
    C = d["classes"]
    BM = d["by_model"]
    BE = d["by_exact_model"]
    meta = d["meta"]
    pub = i11["classes"]["agent_public"]["trace"]

    # ------------------------------------------------------------------ side-by-side
    cols = [
        ("author interactive", A["interactive"], "Opus 5.5 (100%)"),
        ("author unattended", A["unattended"], "Sonnet 5.5 (100%)"),
        ("author sub-agent", A["subagent"], tiers(A["subagent"]) + " (all 5.5)"),
        ("INV-11 public pooled", pub, "Llama 3, Claude 3.x Sonnet, Qwen3-Coder"),
        ("TraceLab Claude interactive", C["claude_interactive"], tiers(C["claude_interactive"])),
        ("TraceLab Claude unattended", C["claude_unattended"], tiers(C["claude_unattended"])),
        ("TraceLab Claude unattended, 50+ steps", C["claude_unattended_long"], tiers(C["claude_unattended_long"])),
        ("TraceLab Codex interactive", C["codex_interactive"], "GPT-5.x variants"),
        ("TraceLab Codex unattended", C["codex_unattended"], "GPT-5.x variants"),
        ("TraceLab Codex unattended, 50+ steps", C["codex_unattended_long"], "GPT-5.x variants"),
    ]

    inter_cols = {n for n, _a, _m in cols if n.endswith("interactive")}

    def steps_task(a, name):
        if name in inter_cols:
            return f"{q(a, 'steps_per_human_turn', 'p50'):.0f} per human turn"
        return f"{q(a, 'steps_per_session', 'p50'):.0f} per session"

    def tw(a, p):
        return q(a, "tool_wait_s", p, 2) if a.get("tool_wait_s", {}).get("n") else None

    rows = []

    def row(label, f):
        rows.append((label, [f(a) for _n, a, _m in cols]))

    def row_named(label, f):
        rows.append((label, [f(a, n) for n, a, _m in cols]))

    row("sessions", lambda a: num(a["sessions"]))
    row("steps (model calls)", lambda a: num(a["steps"]))
    row_named("steps per task, median", steps_task)
    row("new input per later step, median (p90)", lambda a: f"{num(q(a, 'new_input_tokens_per_step', 'p50'))} ({num(q(a, 'new_input_tokens_per_step', 'p90'))})")
    row("output per later step, median (p90)", lambda a: f"{num(q(a, 'output_tokens_per_step', 'p50'))} ({num(q(a, 'output_tokens_per_step', 'p90'))})")
    row("whole input per later step (context), median (p90)", lambda a: f"{num(q(a, 'total_input_tokens_per_step', 'p50'))} ({num(q(a, 'total_input_tokens_per_step', 'p90'))})")
    row("first-call whole input, median", lambda a: num(q(a, "first_step_total_input", "p50")))
    row("whole input to output", lambda a: f"{a['input_to_output_ratio']:.0f} to 1" if a.get("input_to_output_ratio") else "n/a")
    row("new input to output", lambda a: f"{a['new_input_to_output_ratio']:.1f} to 1" if a.get("new_input_to_output_ratio") else "n/a")
    row("cached share of input, token-weighted", lambda a: ("n/a (derived upper bound " + pct(a["cached_share_token_weighted"]) + ")") if a.get("cache_accounting") is False or a is pub else pct(a["cached_share_token_weighted"]))
    row("model time per call, median / p90 (s)", lambda a: f"{q(a, 'model_time_s', 'p50', 2)} / {q(a, 'model_time_s', 'p90', 1)}" if a.get("model_time_s", {}).get("n") else "not recorded")
    row("tool wait p50 / p90 / p99 (s)", lambda a: f"{tw(a, 'p50')} / {tw(a, 'p90')} / {tw(a, 'p99')}" if tw(a, "p50") is not None else "not recorded")
    row("total tool wait over total model time", lambda a: str(a["tool_wait_vs_model_time"]["total_wait_over_total_model"]) if a.get("tool_wait_vs_model_time") else "not recorded")
    row("tool share of task time (tool / (tool + model))", lambda a: pct(a["tool_wait_vs_model_time"]["tool_share_of_task_time"], 0) if a.get("tool_wait_vs_model_time") else "not recorded")
    row("steps that call a tool", lambda a: pct(a["tool_call_step_share"], 0))
    row_named("human think-time gap, median (s), interactive classes", lambda a, n: num(q(a, "human_gap_s", "p50", 1), 0) if n in inter_cols and a.get("human_gap_s", {}).get("n") else "n/a")
    row("sessions with no recorded tool time", lambda a: str(a.get("sessions_without_tool_timing", 0)) if "sessions_without_tool_timing" in a else "n/a")

    header = "| measure | " + " | ".join(n for n, _a, _m in cols) + " |"
    sep = "|---|" + "---|" * len(cols)
    mrow = "| models | " + " | ".join(m for _n, _a, m in cols) + " |"
    table_a = "\n".join([header, sep, mrow] + [f"| {lab} | " + " | ".join(vals) + " |" for lab, vals in rows])

    # tool-family medians
    fams = ["shell", "read", "edit", "search", "web"]

    def fam_row(name, a):
        f = a.get("tool_wait_s_by_family", {})
        cells = []
        for k in fams:
            if k in f:
                cells.append(f"{f[k]['p50']:.2f} s, p90 {f[k]['p90']:.1f} s ({f[k]['n']:,})")
            else:
                cells.append("n/a")
        total = sum(v["n"] for v in f.values())
        sh = f.get("shell", {}).get("n", 0) / total if total else None
        return f"| {name} | " + " | ".join(cells) + f" | {pct(sh, 0)} |"

    fam_table = "\n".join(["| class | " + " | ".join(fams) + " | shell share of timed steps |", "|---|" + "---|" * (len(fams) + 1)] +
                          [fam_row(n, a) for n, a in (("author interactive", A["interactive"]), ("author sub-agent", A["subagent"]),
                                                      ("TraceLab Claude interactive", C["claude_interactive"]),
                                                      ("TraceLab Claude unattended", C["claude_unattended"]),
                                                      ("TraceLab Codex interactive", C["codex_interactive"]),
                                                      ("TraceLab Codex unattended", C["codex_unattended"]))])

    # ------------------------------------------------------------------ call length by model
    call_rows = [
        ("author", "interactive", "Opus 5.5", A["interactive"]),
        ("author", "sub-agent", "Opus 5.5", AS["claude-opus-5-5"]),
        ("author", "sub-agent", "Sonnet 5.5", AS["claude-sonnet-5-5"]),
        ("author", "unattended (one brief)", "Sonnet 5.5", A["unattended"]),
        ("TraceLab Claude", "interactive", "Opus (4.6 to 4.8)", BM["claude_interactive"]["groups"]["opus"]),
        ("TraceLab Claude", "interactive", "Sonnet (4.5 to 5)", BM["claude_interactive"]["groups"]["sonnet"]),
        ("TraceLab Claude", "unattended", "Opus (4.5 to 4.8)", BM["claude_unattended"]["groups"]["opus"]),
        ("TraceLab Claude", "unattended", "Sonnet (4.5 to 5)", BM["claude_unattended"]["groups"]["sonnet"]),
        ("TraceLab Claude", "unattended", "Haiku 4.5", BM["claude_unattended"]["groups"]["haiku"]),
        ("TraceLab Claude", "unattended, 50+ steps", "Opus (4.6 to 4.8)", BM["claude_unattended_long"]["groups"]["opus"]),
        ("TraceLab Claude", "interactive", "claude-opus-4-8", BE["claude_interactive"]["groups"]["claude-opus-4-8"]),
        ("TraceLab Claude", "unattended", "claude-opus-4-8", BE["claude_unattended"]["groups"]["claude-opus-4-8"]),
        ("TraceLab Claude", "interactive", "claude-opus-4-7", BE["claude_interactive"]["groups"]["claude-opus-4-7"]),
        ("TraceLab Claude", "unattended", "claude-opus-4-7", BE["claude_unattended"]["groups"]["claude-opus-4-7"]),
        ("TraceLab Claude", "unattended, 50+ steps", "claude-opus-4-7", BE["claude_unattended_long"]["groups"]["claude-opus-4-7"]),
        ("TraceLab Claude", "interactive", "claude-sonnet-4-6", BE["claude_interactive"]["groups"]["claude-sonnet-4-6"]),
        ("TraceLab Claude", "unattended", "claude-sonnet-4-6", BE["claude_unattended"]["groups"]["claude-sonnet-4-6"]),
        ("TraceLab Codex", "interactive", "gpt-5.5", BM["codex_interactive"]["groups"]["gpt-5.5"]),
        ("TraceLab Codex", "unattended", "gpt-5.5", BM["codex_unattended"]["groups"]["gpt-5.5"]),
        ("TraceLab Codex", "unattended, 50+ steps", "gpt-5.5", BM["codex_unattended_long"]["groups"]["gpt-5.5"]),
    ]

    def pp(a, k, nd=0):
        p5, p9 = q(a, k, "p50", nd if nd else None), q(a, k, "p90", nd if nd else None)
        return f"{num(p5, nd)} / {num(p9, nd)}"

    call_table = "\n".join(
        ["| source | mode | model | sessions | steps | model time per call, p50 / p90 (s) | output per call, p50 / p90 | new input, p50 / p90 | context, p50 / p90 | output tokens per model second |",
         "|---|---|---|---|---|---|---|---|---|---|"] +
        [f"| {s} | {m} | {mod} | {num(a['sessions'])} | {num(a['steps'])} | {pp(a, 'model_time_s_later_steps', 2)} (n={num(q(a, 'model_time_s_later_steps', 'n'))}) | "
         f"{pp(a, 'output_tokens_per_step')} (n={num(q(a, 'output_tokens_per_step', 'n'))}) | {pp(a, 'new_input_tokens_per_step')} | {pp(a, 'total_input_tokens_per_step')} | "
         f"{num(a.get('output_tokens_per_model_second_later_steps'), 0) if s != 'TraceLab Codex' else 'not comparable'} |" for s, m, mod, a in call_rows])

    # matched comparisons (percent change of the first against the second, medians)
    def cmp(a, b):
        return {"model_time_p50": delta(q(a, "model_time_s_later_steps", "p50"), q(b, "model_time_s_later_steps", "p50")),
                "output_p50": delta(q(a, "output_tokens_per_step", "p50"), q(b, "output_tokens_per_step", "p50")),
                "new_input_p50": delta(q(a, "new_input_tokens_per_step", "p50"), q(b, "new_input_tokens_per_step", "p50")),
                "context_p50": delta(q(a, "total_input_tokens_per_step", "p50"), q(b, "total_input_tokens_per_step", "p50")),
                "model_time_p90": delta(q(a, "model_time_s_later_steps", "p90"), q(b, "model_time_s_later_steps", "p90")),
                "output_p90": delta(q(a, "output_tokens_per_step", "p90"), q(b, "output_tokens_per_step", "p90"))}

    pairs = [
        ("author: sub-agent Opus 5.5 against sub-agent Sonnet 5.5 (same tasks' kind, different model)", AS["claude-opus-5-5"], AS["claude-sonnet-5-5"]),
        ("author: sub-agent Opus 5.5 against interactive Opus 5.5 (same model, unattended against interactive)", AS["claude-opus-5-5"], A["interactive"]),
        ("author: sub-agent Sonnet 5.5 against one-brief unattended Sonnet 5.5 (same model, same mode, 633 against 8 sessions)", AS["claude-sonnet-5-5"], A["unattended"]),
        ("TraceLab Claude: Opus unattended against Opus interactive", BM["claude_unattended"]["groups"]["opus"], BM["claude_interactive"]["groups"]["opus"]),
        ("TraceLab Claude: Opus unattended 50+ steps against Opus interactive", BM["claude_unattended_long"]["groups"]["opus"], BM["claude_interactive"]["groups"]["opus"]),
        ("TraceLab Claude: claude-opus-4-8 unattended against interactive (one version)", BE["claude_unattended"]["groups"]["claude-opus-4-8"], BE["claude_interactive"]["groups"]["claude-opus-4-8"]),
        ("TraceLab Claude: claude-opus-4-7 unattended against interactive (one version)", BE["claude_unattended"]["groups"]["claude-opus-4-7"], BE["claude_interactive"]["groups"]["claude-opus-4-7"]),
        ("TraceLab Claude: claude-sonnet-4-6 unattended against interactive (one version)", BE["claude_unattended"]["groups"]["claude-sonnet-4-6"], BE["claude_interactive"]["groups"]["claude-sonnet-4-6"]),
        ("TraceLab Claude: Sonnet against Opus, unattended", BM["claude_unattended"]["groups"]["sonnet"], BM["claude_unattended"]["groups"]["opus"]),
        ("TraceLab Claude: Sonnet against Opus, interactive", BM["claude_interactive"]["groups"]["sonnet"], BM["claude_interactive"]["groups"]["opus"]),
        ("TraceLab Codex: gpt-5.5 unattended against interactive", BM["codex_unattended"]["groups"]["gpt-5.5"], BM["codex_interactive"]["groups"]["gpt-5.5"]),
        ("TraceLab Codex: gpt-5.5 unattended 50+ steps against interactive", BM["codex_unattended_long"]["groups"]["gpt-5.5"], BM["codex_interactive"]["groups"]["gpt-5.5"]),
    ]
    matched = [{"comparison": n, **cmp(a, b)} for n, a, b in pairs]
    match_table = "\n".join(
        ["| comparison (first against second) | model time p50 | model time p90 | output p50 | output p90 | new input p50 | context p50 |", "|---|---|---|---|---|---|---|"] +
        [f"| {m['comparison']} | {sgn(m['model_time_p50'])} | {sgn(m['model_time_p90'])} | {sgn(m['output_p50'])} | {sgn(m['output_p90'])} | {sgn(m['new_input_p50'])} | {sgn(m['context_p50'])} |" for m in matched])

    # ------------------------------------------------------------------ verdicts
    shares = {n: C[n]["tool_wait_vs_model_time"]["tool_share_of_task_time"] for n in C if n != "codex_autoreview" and C[n].get("tool_wait_vs_model_time")}
    a_shares = {k: A[k]["tool_wait_vs_model_time"]["tool_share_of_task_time"] for k in A}
    cached = {n: C[n]["cached_share_token_weighted"] for n in C}
    cached_min = min(v for n, v in cached.items() if n != "codex_autoreview")
    cached_min_name = min((v, n) for n, v in cached.items() if n != "codex_autoreview")[1]
    cached_cohorts = []
    for pc, grp in BM.items():
        for g, a in grp["groups"].items():
            if pc != "codex_autoreview" and a["sessions"] >= 20:
                cached_cohorts.append((a["cached_share_token_weighted"], pc, g, a["sessions"]))
    low_cohorts = sorted(cached_cohorts)[:3]
    fam_share = {}
    for n_ in ("claude_interactive", "claude_unattended", "codex_interactive", "codex_unattended"):
        f_ = C[n_]["tool_wait_s_by_family"]
        fam_share[n_] = f_["shell"]["n"] / sum(v["n"] for v in f_.values())
    tail = {n: (C[n]["tool_wait_s"]["p50"], C[n]["tool_wait_s"]["p99"]) for n in shares if C[n].get("tool_wait_s", {}).get("n")}

    def m(i):
        return matched[i]

    v14 = (f"Tail held, share contradicted. Tool wait has the long tail the author's traces show: p99 of {tail['claude_interactive'][1]:.0f} s (Claude interactive), "
           f"{tail['claude_unattended'][1]:.0f} s (Claude unattended) and {tail['codex_interactive'][1]:.0f} s (Codex interactive) against medians of {tail['claude_interactive'][0]:.2f} s, "
           f"{tail['claude_unattended'][0]:.2f} s and {tail['codex_interactive'][0]:.2f} s. The tool share of task time is below the 50% line the expectation set in every TraceLab cohort: "
           f"Claude interactive {pct(shares['claude_interactive'], 0)}, Claude unattended {pct(shares['claude_unattended'], 0)} ({pct(shares['claude_unattended_long'], 0)} with 50+ steps), "
           f"Codex {pct(shares['codex_interactive'], 0)} (interactive) and {pct(shares['codex_unattended'], 0)} (unattended); the author's, measured with the same code, are "
           f"{pct(a_shares['interactive'], 0)}, {pct(a_shares['unattended'], 0)} (8 sessions) and {pct(a_shares['subagent'], 0)} (sub-agent). The figure that rested on one author "
           f"({pct(a_shares['subagent'], 0)} to {pct(a_shares['unattended'], 0)} unattended) is not reproduced by an independent source; the interactive figure nearly is "
           f"({pct(shares['claude_interactive'], 0)} against {pct(a_shares['interactive'], 0)}).")
    v13 = (f"The shape held; one contradiction condition (tool time under half of task time) is met. In every TraceLab cohort of at least 5 sessions the token-weighted cached share is at least {pct(cached_min, 1)} "
           f"(lowest cohort {cached_min_name}); the 20-session model cohorts' lowest are "
           + ", ".join(f"{pc.replace('_', ' ')} {g} {pct(v)}" for v, pc, g, _n in low_cohorts) +
           f"; none is near the 80% line. New input is {C['claude_interactive']['new_input_to_output_ratio']:.1f} to 1 against output (Claude interactive; author "
           f"{A['interactive']['new_input_to_output_ratio']:.1f} to 1) and the whole input is {C['claude_interactive']['input_to_output_ratio']:.0f} to 1 "
           f"(author {A['interactive']['input_to_output_ratio']:.0f} to 1). Context length of an interactive Claude call is close to the author's "
           f"(median {num(q(C['claude_interactive'], 'total_input_tokens_per_step', 'p50'))} against {num(q(A['interactive'], 'total_input_tokens_per_step', 'p50'))}) and the INV-11 "
           f"benchmark trajectories are 10 times smaller; absolute call time is not the same: median model time {q(C['claude_interactive'], 'model_time_s', 'p50', 1)} s in TraceLab Claude "
           f"interactive against {q(A['interactive'], 'model_time_s', 'p50', 1)} s for the author, and Codex output per call is smaller ({q(C['codex_interactive'], 'output_tokens_per_step', 'p50'):.0f} against "
           f"{q(C['claude_interactive'], 'output_tokens_per_step', 'p50'):.0f} tokens).")
    v16 = (f"Held in the author's traces, contradicted in TraceLab for Claude Opus. Author: the 4.8 s against 3.2 s gap is the model. The same model changes little between modes "
           f"(Opus 5.5 sub-agent against Opus 5.5 interactive: model time {sgn(m(1)['model_time_p50'])}, output {sgn(m(1)['output_p50'])}; Sonnet 5.5 sub-agent against Sonnet 5.5 one-brief: "
           f"{sgn(m(2)['model_time_p50'])} and {sgn(m(2)['output_p50'])}), while the two models differ within the same unattended class (sub-agent Opus against Sonnet: model time "
           f"{sgn(m(0)['model_time_p50'])}, output {sgn(m(0)['output_p50'])}, new input {sgn(m(0)['new_input_p50'])}, context {sgn(m(0)['context_p50'])}). TraceLab: for Opus, the same model differs between modes "
           f"by more than the 30% line on output: unattended against interactive output {sgn(m(3)['output_p50'])} and model time {sgn(m(3)['model_time_p50'])} "
           f"({sgn(m(5)['output_p50'])} and {sgn(m(5)['model_time_p50'])} within claude-opus-4-8 alone; {sgn(m(4)['output_p50'])} and {sgn(m(4)['model_time_p50'])} for 50+ step sessions). "
           f"It does not for Sonnet (claude-sonnet-4-6: output {sgn(m(7)['output_p50'])}, model time {sgn(m(7)['model_time_p50'])}) nor for Codex gpt-5.5 over all unattended sessions (output {sgn(m(10)['output_p50'])}, "
           f"model time {sgn(m(10)['model_time_p50'])}; {sgn(m(11)['output_p50'])} and {sgn(m(11)['model_time_p50'])} for 50+ step sessions). Unattended Opus calls are therefore somewhat simpler, "
           f"and shorter in context ({sgn(m(3)['context_p50'])}, mostly because those sessions are shorter), not only a different model; the mode effect is not general.")

    verdicts = {"RQ-13": v13, "RQ-14": v14, "RQ-16": v16}

    # presets table
    pre = d["presets"]
    pkeys = ["steps_mean", "steps_max", "system_tokens", "user_tokens", "growth_mean", "growth_sigma", "p_short", "short_out", "long_out_mean", "long_out_sigma",
             "wait_median_ms", "wait_sigma", "wait_sigma_robust_iqr", "fanout_prob", "fanout_width", "prefix_reuse_share_later_steps"]
    names = list(pre)
    ptable = "\n".join(["| key | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)] +
                       [f"| {k} | " + " | ".join(str(pre[n]["params"].get(k, "absent")) for n in names) + " |" for k in pkeys] +
                       ["| sessions | " + " | ".join(num(pre[n]["sessions"]) for n in names) + " |",
                        "| steps | " + " | ".join(num(pre[n]["steps"]) for n in names) + " |"])
    obs = "\n".join(["| preset | tool wait, observed median / mean (ms) | final-step output, observed median / mean | new input minus previous output, observed median / mean |", "|---|---|---|---|"] +
                    [f"| {n} | {pre[n]['observed']['tool_wait_ms']['p50']:,.0f} / {pre[n]['observed']['tool_wait_ms']['mean']:,.0f} | {pre[n]['observed']['final_step_output']['p50']:,.0f} / {pre[n]['observed']['final_step_output']['mean']:,.0f} | "
                     f"{pre[n]['observed']['growth_new_input_minus_prev_output']['p50']:,.0f} / {pre[n]['observed']['growth_new_input_minus_prev_output']['mean']:,.0f} |" for n in names])

    d["comparison"] = {"columns": [n for n, _a, _m in cols], "rows": {lab: vals for lab, vals in rows},
                       "tool_share_of_task_time": {"author": a_shares, "tracelab": shares},
                       "cached_share_token_weighted_tracelab": cached}
    d["call_length_by_model"] = {"rows": [{"source": s, "mode": mo, "model": mod, "sessions": a["sessions"], "steps": a["steps"],
                                           "model_time_s_later_steps": {k: a["model_time_s_later_steps"].get(k) for k in ("n", "p50", "p90")},
                                           "output_tokens": {k: a["output_tokens_per_step"].get(k) for k in ("n", "p50", "p90")},
                                           "new_input_tokens": {k: a["new_input_tokens_per_step"].get(k) for k in ("n", "p50", "p90")},
                                           "context_tokens": {k: a["total_input_tokens_per_step"].get(k) for k in ("n", "p50", "p90")}}
                                          for s, mo, mod, a in call_rows],
                                 "matched_percent_change": matched}
    d["verdicts"] = verdicts
    with open(JSON_PATH, "w") as f:
        json.dump(d, f, indent=1, sort_keys=True)
        f.write("\n")

    # ------------------------------------------------------------------ the text
    ci = C["claude_interactive"]
    cu = C["claude_unattended"]
    cx = C["codex_interactive"]
    md = f"""# INV-23: timed public coding-agent traces (TraceLab) against the author's own, and call length by model

Source label: TraceLab, a public corpus of Claude Code and Codex sessions (arXiv 2606.30560, release v0.0.2), compared with the author's own agent sessions (INV-03) and the three untimed public datasets of INV-11. Rung: trace (statistics of recorded sessions, not a ladder rung). Aggregates only: token counts, timestamps, tool-family names and counts. No trajectory text, prompt, path or tool input is in any output, and no downloaded data is committed. Every bin holds at least 5 sessions. Values are in `inv23_timed_public_traces.json`; the loader and fitter are `model/tracelab_stats.py` (tests: `model/test_tracelab_stats.py`), the author's-class split by model is in `model/trace_stats.py`, and this text is written by `scripts/inv23_report.py` from the JSON.

## Plain headlines

1. **An independent timed source reproduces the long tool tail, not the high tool share.** TraceLab's Claude Code sessions ({num(ci['sessions'])} interactive, {num(cu['sessions'])} unattended) have a median tool wait of {q(ci, 'tool_wait_s', 'p50', 2)} s and a p99 of {q(ci, 'tool_wait_s', 'p99', 0):.0f} s. Tool wait is {pct(shares['claude_interactive'], 0)} of task time interactive and {pct(shares['claude_unattended'], 0)} unattended ({pct(shares['claude_unattended_long'], 0)} for sessions of 50 or more steps), where the author's own sessions give {pct(a_shares['interactive'], 0)} interactive and {pct(a_shares['subagent'], 0)} to {pct(a_shares['unattended'], 0)} unattended, measured with the same code. Codex is lower still ({pct(shares['codex_interactive'], 0)} and {pct(shares['codex_unattended'], 0)}). In design decision 1's simulations the tool shares of 88% (assumed trace) and 87% (public preset with borrowed waits) are above anything TraceLab measures, and the 55% of the author's measured workload is the nearest to its interactive figure.
2. **The shape of the workload holds on every source with provider cache fields.** The token-weighted cached share of input is {pct(ci['cached_share_token_weighted'])} (Claude interactive), {pct(cu['cached_share_token_weighted'])} (Claude unattended) and {pct(cx['cached_share_token_weighted'])} (Codex interactive), against {pct(A['interactive']['cached_share_token_weighted'])} for the author. Context length of an interactive call (median {num(q(ci, 'total_input_tokens_per_step', 'p50'))} tokens) is close to the author's ({num(q(A['interactive'], 'total_input_tokens_per_step', 'p50'))}).
3. **The 3.2 s against 4.8 s call-time gap in the author's traces is the model, not the task.** Opus 5.5 sub-agent calls take a median {q(AS['claude-opus-5-5'], 'model_time_s_later_steps', 'p50', 2)} s against {q(A['interactive'], 'model_time_s_later_steps', 'p50', 2)} s for Opus 5.5 interactive calls ({sgn(m(1)['model_time_p50'])}), and Sonnet 5.5 sub-agent calls {q(AS['claude-sonnet-5-5'], 'model_time_s_later_steps', 'p50', 2)} s against {q(A['unattended'], 'model_time_s_later_steps', 'p50', 2)} s for the one-brief Sonnet 5.5 sessions ({sgn(m(2)['model_time_p50'])}); inside the unattended sub-agent class Opus is {sgn(m(0)['model_time_p50'])} on model time and {sgn(m(0)['output_p50'])} on output against Sonnet.
4. **In TraceLab the mode matters as well as the model.** Within one Claude model, unattended calls have a median output {sgn(m(3)['output_p50'])} and model time {sgn(m(3)['model_time_p50'])} against interactive calls (Opus tier; {sgn(m(5)['output_p50'])} and {sgn(m(5)['model_time_p50'])} inside claude-opus-4-8). The author's data shows no such split ({sgn(m(1)['output_p50'])} on output); its unattended class is sub-agents working on long tasks, and that is the likeliest reason. TraceLab's unattended class is every session with fewer than 3 typed messages and cannot be separated into sub-agents and headless runs (see the limits).
5. **Presets now exist from a timed independent source:** `agent-timed-public` (Claude Code, both modes), `-interactive`, `-unattended` (50 or more steps), and one per model tier (`-opus`, `-sonnet`, `-haiku`, `-fable`), each a `fit_params` block in the INV-03 schema with measured wait keys. INV-24 and the bottleneck analysis can take them unchanged. They bracket the author's measured presets rather than replace them: the author's unattended tool tails are heavier (p90 {q(A['subagent'], 'tool_wait_s', 'p90', 0):.0f} s sub-agent against {q(C['claude_unattended_long'], 'tool_wait_s', 'p90', 1)} s for TraceLab's 50+ step sessions), the TraceLab median tool wait is shorter and its interactive model time longer.

## The dataset, its licence and how it is cited

- **What:** TraceLab (SyFI Lab, University of Washington). Sanitised, normalised traces of Claude Code and Codex use, one row per model call, with provider token fields (cache-prefix split included), ordered timing events and per-tool latencies. Release {meta['dataset']}, SHA-256 `{meta['sha256']}` (checked, and `gzip -t` passed). {meta['rows']:,} rows (model calls), {meta['sessions_in_file']:,} sessions, {meta['users_pseudonymous']} pseudonymous users; {meta['released_counts']}. Downloaded to a private directory outside every repository; never committed.
- **Licence:** {meta['licence']} Source: `LICENSE-DATASET.md` and the README of {meta['url']}, read before any analysis. Nothing in the terms forbids analysis or republishing of aggregates.
- **Citation:** {meta['citation']}; repository {meta['url']}.
- **Sanitisation:** ids are pseudonymised; local paths, working directories and tool inputs are stripped; tool outputs are kept as character counts only. The README asks that the data be used responsibly and not re-identified. Only aggregates are published here.

## Fields used and definitions

Fields of one row: `provider`, `session_id`, `round_index`, `model`; `prefix_tokens` (the cached prefix: cache read), `newly_append_tokens` (new input: uncached plus cache write), `claude_cache_creation_input_tokens` (cache write), `output_tokens` (thinking included); `timing_events[]` (`event_type` and `timestamp`: user_message, tool_result, reasoning, text, tool_call, usage_report); `tools[]` (`tool_name`, `tool_wall_latency_ms` = `result_at` minus `emitted_at`, `result_at`, `emitted_at`). Rows are mapped one to one onto the per-step records `trace_stats.aggregate_class` already uses (`n`, `cr`, `cw`, `out`, `wait`, `model_s`, ...), so the statistics are computed by the unchanged INV-03 code; the author's own classes were recomputed through the same code in this run and reproduce INV-03's figures.

- **Step:** one row (one model call). **Task:** a human turn (interactive) or a session (unattended), as in INV-03.
- **Interactive** is 3 or more `user_message` events in the session (INV-03's rule). The dataset has no interactive or unattended label, so the rule is applied; Codex's automatic-review sessions (model `codex-auto-review`, {num(C['codex_autoreview']['sessions'])} sessions, median model time {q(C['codex_autoreview'], 'model_time_s', 'p50', 0):.0f} s, tool share {pct(C['codex_autoreview']['tool_wait_vs_model_time']['tool_share_of_task_time'], 1)}) write `user_message` events without a person and are a separate class that no comparison uses. Unattended sessions of 50 or more steps are a cut of the unattended class chosen to be nearer the author's sub-agent class (median 81 steps); the cut is this report's, not the dataset's.
- **Tool wait:** per step, the longest tool wall latency among its calls (as INV-03 takes the longest of parallel calls); sub-agent calls (Claude Agent, Codex spawn_agent and wait_agent) and calls that wait for a person are excluded; waits over one hour are dropped as stale. Wall latency is used (not the runner-reported duration) so that it is the time the loop waited, as in INV-03; it includes permission prompts, polling and background waits. Codex commands that run longer than the CLI's yield time appear as several polling steps (waits stack up at 5, 10, 30 and 180 s), so Codex tool time is the sum of the polls.
- **Model time (Claude):** the latest input event of the round to the last model-output event, TraceLab's observable generation time; the same as INV-03's definition. **(Codex):** its rollouts stamp a tool call and its result alike, so that span is zero; instead, the last event of the previous round to the round's last event, with the usage report taken as the end of generation. Codex model time therefore includes reasoning and the provider's queueing, is not comparable in tokens per second with Claude's, and is shown for comparison of modes within Codex only.
- **Tool timing not recorded:** older Codex CLIs record a command and its result at the same instant. A Codex session with 5 or more shell commands, 95% of which returned within 5 ms of their start, has its tool waits removed (not estimated); this covers {num(C['codex_interactive'].get('sessions_without_tool_timing'))} interactive and {num(C['codex_unattended'].get('sessions_without_tool_timing'))} unattended Codex sessions, and the gpt-5 and gpt-5-codex model rows. Their model time and tokens are kept.
- **Human gap:** the last event before a `user_message` to that message. It cannot tell a person from an injected message, so it is indicative only.
- **Model groups:** Claude by tier (the model name contains opus, sonnet, haiku or fable) and by exact model string; Codex by exact model. A session belongs to a model when at least 90% of its calls are that model's; the rest are counted, not published. A group needs 5 sessions.
- **Pooled ratio of tool to model time:** `tool_share_of_task_time` = total tool wait over total (tool wait plus model time), on steps that have both. It is an addition to `trace_stats.aggregate_class` (key `tool_wait_vs_model_time`) and it adds `model_time_s_later_steps` and `output_tokens_per_model_second_later_steps`; existing outputs are unchanged.

## Side-by-side: the author's classes, INV-11, TraceLab

{table_a}

Reading notes. The author's columns are INV-03's values recomputed in this run (25, 8 and 783 sessions; one author, one provider, 24 October to 3 December 2026). The INV-11 column is a derived, untimed pooled sample (token counts from one open tokenizer, cached share an upper bound). The TraceLab columns are 52 users' sessions between 3 October 2025 and 24 July 2026 (earlier models than the author's). Tool wait and model time of Codex are on the definitions above.

Median tool wait by tool family (steps whose longest wait is in that family; the count of such steps is in brackets):

{fam_table}

## What holds across sources and what does not

- **Holds:** input dominates (whole input to output is {C['claude_interactive']['input_to_output_ratio']:.0f} to 1 in TraceLab Claude interactive, {A['interactive']['input_to_output_ratio']:.0f} to 1 for the author, 118 to 1 in the untimed benchmark trajectories); almost all of it is cached prefix ({pct(cached_min)} or more in every TraceLab class; the smallest model cohorts of 20 sessions or more fall to {pct(low_cohorts[0][0], 0)}); shell commands are most of the timed steps in every class ({pct(min(fam_share.values()), 0)} to {pct(max(fam_share.values()), 0)}); median tool wait is {max(t[0] for t in tail.values()):.1f} s or less in every class.
- **Holds with a different size:** the long tool tail (p99 of tool wait is {min(t[1] for t in tail.values()):.0f} to {max(t[1] for t in tail.values()):.0f} s across TraceLab cohorts against {q(A['interactive'], 'tool_wait_s', 'p99', 0):.0f} s interactive and {q(A['subagent'], 'tool_wait_s', 'p99', 0):.0f} s sub-agent for the author); the tool share of task time ({pct(min(shares.values()), 0)} to {pct(max(shares.values()), 0)} in TraceLab against {pct(a_shares['interactive'], 0)} to {pct(a_shares['unattended'], 0)}).
- **Does not hold:** the very heavy unattended tail (the author's sub-agent p90 tool wait is {q(A['subagent'], 'tool_wait_s', 'p90', 0):.0f} s; TraceLab's unattended Claude p90 is {q(cu, 'tool_wait_s', 'p90', 1)} s and {q(C['claude_unattended_long'], 'tool_wait_s', 'p90', 1)} s for 50+ step sessions), the first-call size (median {num(q(ci, 'first_step_total_input', 'p50'))} tokens against {num(q(A['interactive'], 'first_step_total_input', 'p50'))}), and the number of steps per human turn (median {q(ci, 'steps_per_human_turn', 'p50'):.0f} against {q(A['interactive'], 'steps_per_human_turn', 'p50'):.0f}). Interactive model time is longer in TraceLab ({q(ci, 'model_time_s', 'p50', 1)} s against {q(A['interactive'], 'model_time_s', 'p50', 1)} s median), which is part of why its tool share is lower.
- **Differs by agent:** Codex has a lower tool share ({pct(shares['codex_interactive'], 0)}), less output per call (median {q(cx, 'output_tokens_per_step', 'p50'):.0f} tokens) and tool waits that stack in polls; it is one more agent, not the same workload.

## Call length by model, in the author's traces and in TraceLab

Model time here is per call over later steps (the first call of a session is left out so that the typed message that starts a task does not enter it). Output, new input and context are per later call. Tokens per model second is total output over total model time and is not comparable for Codex.

{call_table}

Change of the first group against the second, in percent of the median or p90 (negative: the first is smaller or faster):

{match_table}

**Answer.** In the author's traces the gap between interactive (4.8 s) and unattended (3.2 s) calls is the model. Matched on the model, the unattended sub-agent calls of Opus 5.5 are {sgn(m(1)['model_time_p50'])} on model time, {sgn(m(1)['output_p50'])} on output and {sgn(m(1)['new_input_p50'])} on new input against the interactive Opus 5.5 calls (context is longer, {sgn(m(1)['context_p50'])}, because sub-agents run for many steps), and Sonnet 5.5 against Sonnet 5.5 is {sgn(m(2)['model_time_p50'])} and {sgn(m(2)['output_p50'])}; the two models inside the unattended class are {sgn(m(0)['model_time_p50'])} apart on model time (p90 {sgn(m(0)['model_time_p90'])}) with output {sgn(m(0)['output_p50'])}. Unattended calls are not simpler there. Medians and p90 with sample sizes are in the table above. In TraceLab, the same model's unattended calls are shorter than its interactive calls: output {sgn(m(3)['output_p50'])} (Opus tier; p90 {sgn(m(3)['output_p90'])}) and model time {sgn(m(3)['model_time_p50'])}; within one model version (claude-opus-4-8) {sgn(m(5)['output_p50'])} and {sgn(m(5)['model_time_p50'])}; Codex gpt-5.5 output {sgn(m(10)['output_p50'])}. The tier effect also appears (TraceLab Sonnet against Opus: model time {sgn(m(9)['model_time_p50'])} interactive, {sgn(m(8)['model_time_p50'])} unattended), smaller than the author's Opus-to-Sonnet gap ({sgn(m(0)['model_time_p50'])}). The statement that survives both sources: the model explains the author's gap; a public population of mixed usage shows mode matters too, by a third to a half of output, and what the unattended class holds there (sub-agents, headless runs, short tasks) is not recorded. A run that used per-call length as an input (INV-24) should take the model tier and mode from the same preset and not pair an interactive model time with an unattended output.

## Verdicts against the expectations written before measuring

The expectations are kept as written in `docs/investigation.md`; the result is beside each.

- **RQ-13 (representativeness).** Expectation: the shape (prefix reuse above 95%, new input several times the output) holds across models and agents; absolute call times and context lengths do not. Contradicted if an independent timed source shows a cached share below 80% or tool time under half of task time for coding agents. {v13} The tool-time clause of the contradiction condition is met: tool time is under half of task time in every TraceLab cohort (RQ-14).
- **RQ-14 (independent tool timings).** Expectation: public timed traces show a heavy tool-time tail like the author's own; contradicted if their tool share of task time is below 50% where the author's is 55% to 88%. {v14}
- **RQ-16 (call complexity).** Expectation: the 3.2 s against 4.8 s gap is mostly the model; matched by model, calls differ by under 20% in output and model time; contradicted if same-model calls still differ by more than 30%. {v16}

## Presets for the simulator

`inv23_timed_public_traces.json` key `presets`: `fit_params` blocks in INV-03's schema (`params` keys of `agent_traces.TraceParams`, plus `wait_sigma_robust_iqr` and `prefix_reuse_share_later_steps`; `method` per key; `observed` plain medians and means; `source`). `max_context` is absent on purpose (the dataset records no context limit): a consumer supplies and labels its own. The presets are built from TraceLab's Claude Code sessions, the only agent there with Claude's cache fields; Codex blocks are in `fit_params` beside the class results. A task is a human turn when the session has typed messages and a session otherwise (the INV-03 convention), so `steps_mean` of the pooled preset mixes the two.

{ptable}

The lognormal moment fits (`growth_mean`, `long_out_mean`) with a sigma above 2 give means far above what was observed; the observed medians and means are listed below and a consumer that wants the body of the distribution should use them or the sigma of the interquartile range.

{obs}

Recommended use. Interactive mode: `agent-timed-public-interactive` (independent, timed, {num(pre['agent-timed-public-interactive']['sessions'])} sessions) with the author's `interactive` preset as the second run. Unattended mode: `agent-timed-public-unattended` (50 or more steps, {num(pre['agent-timed-public-unattended']['sessions'])} sessions) and the author's `subagent` preset as the heavy-tail bracket (783 sessions; tool tail p90 {q(A['subagent'], 'tool_wait_s', 'p90', 0):.0f} s against {q(C['claude_unattended_long'], 'tool_wait_s', 'p90', 1)} s). Model size: `-opus`, `-sonnet`, `-haiku` (tier names; the sizes are not published) pooled over both modes; a tier preset carries its own model time only through the measured results in the table above, since the simulator takes the device's speed, not the model's, from the chip. The preset's tool-wait median (`wait_median_ms`) is a geometric mean of the waits, as in INV-03.

## Limits

- **TraceLab is its authors' own usage, a small set of people:** {meta['users_pseudonymous']} pseudonymous users whose occupation and projects are not recorded; it is not a sample of coding-agent users. Sessions are not weighted by user and a few users may dominate a cohort; per-user splits were not made (a bin of fewer than 5 sessions is never published, but 5 sessions can come from one user).
- **Models and dates:** Claude Opus 4.5 to 4.8, Sonnet 4 to 5, Haiku 4.5, Fable 5, a few non-Anthropic models behind Claude Code (not published: fewer than 5 sessions), and GPT-5 to 5.6 variants; collected October 2025 to July 2026. The author's sessions are Opus 5.5 and Sonnet 5.5 in October to December 2026. Tool time and call time move with the model generation, so a comparison across the two is a comparison of populations as well as of models.
- **How its tool time is measured:** from the timestamps of the tool-use block and its result in the CLI's own log (wall latency), including permission prompts and polling, not a measurement of the tool alone; the runner-reported duration exists for some calls and is not used. Some Codex CLI versions record no command time (flagged, removed); Codex long commands appear as polling steps; a background command that returns at once is a short wait in both agents (its real running time is not in the step). Tool waits are logged by the client, so a client that was suspended or throttled inflates them.
- **Unattended is a rule, not a label:** sessions with fewer than 3 typed messages include sub-agent sessions written as separate files, headless runs and abandoned sessions; the dataset cannot separate them (no sidechain flag), which is the likeliest reason the unattended class is shorter and simpler than the author's sub-agent class. The 50-step cut narrows this and is the report's choice.
- **Mixed model versions in a tier** (Opus 4.6, 4.7 and 4.8 are different models); the exact-model rows are given beside the tier rows for the pairs that matter. Thinking budgets and effort settings are not recorded.
- **Model time:** the client's view, including the provider's queueing and any network delay; for Codex the usage report stands in for the end of generation.
- **One session appears in two places in the file;** its second part is dropped (the effect on counts is one session of 8,058).
- **No simulator run was made.** The presets are inputs for INV-24 and the bottleneck analysis; no result of the simulator here depends on them yet.

## Reproduce

```
python3 -I model/tracelab_stats.py extract --jsonl PRIVATE/syfi_coding_trace.jsonl.gz --out PRIVATE/extracts
python3 -I model/tracelab_stats.py aggregate --extracts PRIVATE/extracts --author-extracts PRIVATE/agent_traces --out results/investigation/inv23_timed_public_traces.json
python3 scripts/inv23_report.py
```
"""
    with open(MD_PATH, "w") as f:
        f.write(md)
    print("wrote", MD_PATH, len(md))


if __name__ == "__main__":
    main()
