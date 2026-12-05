#!/usr/bin/env python3
"""INV-23: the INV-03 statistics computed on TraceLab, a public timed corpus of coding-agent traces (aggregates only).

TraceLab (UW SyFI; arXiv 2606.30560; https://github.com/uw-syfi/TraceLab; data licence CC BY 4.0, code Apache-2.0) publishes
sanitized Claude Code and Codex sessions, one row per model call, with provider token counts, event timestamps and tool latencies.
This module turns each session into the numbers-only record `trace_stats.extract_session` produces and hands the records to the
unchanged `trace_stats.aggregate_class` / `fit_params`.

    python3 -I model/tracelab_stats.py extract --jsonl FILE.jsonl.gz --out PRIVATE_DIR
    python3 -I model/tracelab_stats.py aggregate --extracts PRIVATE_DIR [--author-extracts PRIVATE_DIR2] --out results/investigation/inv23_timed_public_traces.json

Fields used (row of the JSONL, one model call):
  provider, session_id, round_index, model                       identity and order
  prefix_tokens                       cache read (the cached prefix of the input)         -> `cr`
  newly_append_tokens                 new input (uncached input plus cache write)         -> `n`
  claude_cache_creation_input_tokens  cache write (Claude only; null for Codex)           -> `cw`
  output_tokens                       output, thinking included                           -> `out`
  timing_events[]                     event_type (user_message, tool_result, reasoning, text, tool_call, usage_report) and timestamp
  tools[]                             tool_name, tool_call_id, tool_wall_latency_ms (result_at - emitted_at), tool_internal_latency_ms,
                                      result_at, emitted_at
No prompt text, tool input or path is in the dataset or in any output.

Definitions (same names as trace_stats; where TraceLab's data differs the choice is stated)
  tool wait   per step, the longest tool wall latency (result_at - emitted_at) among its calls, as INV-03 takes the longest of parallel
              calls. Sub-agent calls (Agent, Task; Codex spawn_agent, wait_agent, ...) and calls that wait for a person (questions, plan
              approval) are excluded. Waits over WAIT_CAP_S are dropped as stale. Wall latency, not the runner-reported duration, is
              used for both agents so that the figure is the time the agent loop waited, as in INV-03; Codex commands that carry
              their own runner duration are reported separately in the write-up.
  model time  Claude: the latest input event (user_message, tool_result) of the round to the last model-output event (reasoning, text,
              tool_call), TraceLab's "observable generation time". Codex rollouts stamp a tool call and its result alike, so that span
              is zero; there it is the last event of the previous round (any event or tool result) to the round's last event, with
              the usage report counted as the end of generation (INV-03's definition: last event before the call to the last event
              of the call).
  human gap   from the last event before a user_message to that message (think time, not tool wait).
  interactive 3 or more user_message events in the session (INV-03's rule); fewer is unattended. The dataset has no label for it and
              no sub-agent flag, so a session file written by a sub-agent counts as unattended.
"""
import argparse
import gzip
import json
import os
import sys
from collections import Counter, defaultdict
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import trace_stats as ts  # noqa: E402

MIN_SESSIONS = ts.MIN_SESSIONS
WAIT_CAP_S = ts.WAIT_CAP_S
UNTIMED_S = 0.005          # a Codex command that returns within 5 ms of its start...
UNTIMED_SHARE = 0.95       # ...in at least 95% of a session's commands means the CLI recorded no command time
AUTO_REVIEW_MODEL = "codex-auto-review"
INPUT_EVENTS = ("user_message", "tool_result")
OUTPUT_EVENTS = ("reasoning", "text", "tool_call")

CODEX_TOOL_FAMILY = {
    "exec_command": "shell", "write_stdin": "shell", "exec": "shell", "shell": "shell", "shell_command": "shell", "wait": "shell",
    "apply_patch": "edit", "update_plan": "meta", "view_image": "read",
    "spawn_agent": "agent", "wait_agent": "agent", "send_message": "agent", "close_agent": "agent", "list_agents": "agent",
    "resume_agent": "agent",
}


def tool_family(provider, name):
    """INV-03's family names for both agents. Codex tool names map through CODEX_TOOL_FAMILY; Claude names use trace_stats."""
    if provider == "codex":
        if name in CODEX_TOOL_FAMILY:
            return CODEX_TOOL_FAMILY[name]
        if isinstance(name, str) and name.startswith("custom_tool_"):
            return "other"
    return ts.tool_family(name)


def _ts(s):
    return ts.parse_ts(s) if isinstance(s, str) else None


def _tools(row):
    """[(family, wall seconds or None, result time or None, emitted time or None)] of one row."""
    out = []
    p = row.get("provider")
    for t in row.get("tools") or []:
        f = tool_family(p, t.get("tool_name"))
        ms = t.get("tool_wall_latency_ms")
        out.append((f, ms / 1000.0 if isinstance(ms, (int, float)) and ms >= 0 else None, _ts(t.get("result_at")), _ts(t.get("emitted_at"))))
    return out


def session_record(rows):
    """One session's rows (any order) -> a numbers-only record in trace_stats' format, or None if no usable step."""
    rows = sorted(rows, key=lambda r: r.get("round_index", 0))
    steps = []
    human_turns = 0
    human_gaps = []
    last_ts = None            # latest event or tool-result time of earlier rounds
    t0 = None
    prev_out = 0
    stale = 0
    first_ts = last_end = None
    for row in rows:
        provider = row.get("provider")
        ev = [(e.get("event_type"), _ts(e.get("timestamp"))) for e in row.get("timing_events") or []]
        tl = _tools(row)
        ins = [t for k, t in ev if k in INPUT_EVENTS and t is not None]
        outs = [t for k, t in ev if k in OUTPUT_EVENTS and t is not None]
        usage_ts = [t for k, t in ev if k == "usage_report" and t is not None]
        # human messages and think time
        turn_here = human_turns
        for k, t in ev:
            if k == "user_message" and t is not None:
                human_turns += 1
                if last_ts is not None:
                    human_gaps.append(max(0.0, t - last_ts))
                turn_here = human_turns
        # model time
        model_s = None
        if provider == "claude":
            if ins and outs:
                model_s = max(0.0, max(outs) - max(ins))
        else:
            end = max(outs + usage_ts) if (outs or usage_ts) else None
            if end is not None and last_ts is not None:
                model_s = max(0.0, end - last_ts)
        if model_s is not None and model_s > WAIT_CAP_S:
            model_s = None
        # tool wait
        waits = []
        agents = 0
        for f, w, _r, _e in tl:
            if f == "agent":
                agents += 1
            elif f != "human" and w is not None:
                if w > WAIT_CAP_S:
                    stale += 1
                else:
                    waits.append((w, f))
        wmax = max(waits, key=lambda x: x[0]) if waits else None
        cr = int(row.get("prefix_tokens") or 0)
        n = int(row.get("newly_append_tokens") or 0)
        cw = int(row.get("claude_cache_creation_input_tokens") or 0)
        out = int(row.get("output_tokens") or 0)
        all_t = [t for _k, t in ev if t is not None] + [x for _f, _w, r, e in tl for x in (r, e) if x is not None]
        if n + cr == 0:
            if all_t:
                last_ts = max([last_ts] + all_t) if last_ts is not None else max(all_t)
            continue
        first = min(all_t) if all_t else None
        if t0 is None:
            t0 = first
        steps.append({"n": n, "cr": cr, "cw": cw, "out": out, "tool": 1 if tl else 0, "nt": len(tl), "agents": agents,
                      "wait": round(wmax[0], 3) if wmax else None, "wfam": wmax[1] if wmax else None, "agent_wait": None,
                      "model_s": round(model_s, 3) if model_s is not None else None, "turn": turn_here, "prev_out": prev_out,
                      "t": round(first - t0, 2) if first is not None and t0 is not None else None, "model": row.get("model")})
        prev_out = out
        if all_t:
            first_ts = min(first_ts, first) if first_ts is not None else first
            last_end = max(last_end, max(all_t)) if last_end is not None else max(all_t)
            last_ts = max(last_ts, max(all_t)) if last_ts is not None else max(all_t)
    if not steps:
        return None
    timing_recorded = True
    if rows and rows[0].get("provider") == "codex":
        # older Codex CLIs stamp a command and its result alike: no tool time was recorded, only zeros
        shell = [w for row in rows for f, w, _r, _e in _tools(row) if f == "shell" and w is not None]
        if len(shell) >= 5 and sum(1 for w in shell if w <= UNTIMED_S) >= UNTIMED_SHARE * len(shell):
            timing_recorded = False
            for s_ in steps:
                s_["wait"], s_["wfam"] = None, None
    return {"steps": steps, "human_turns": human_turns, "timing_recorded": timing_recorded, "human_gaps": [round(g, 1) for g in human_gaps], "first_ts": first_ts,
            "last_ts": last_end, "entrypoint": None, "sidechain": False, "stale_waits": stale}


def classify(rec):
    """interactive: 3 or more typed messages (INV-03's rule); autoreview: Codex's automatic review sessions, which write
    user_message events but are not a person; unattended: the rest."""
    models = Counter(s.get("model") for s in rec["steps"])
    if models.get(AUTO_REVIEW_MODEL, 0) >= 0.9 * len(rec["steps"]):
        return "autoreview"
    return "interactive" if rec["human_turns"] >= 3 else "unattended"


def read_rows(path):
    op = gzip.open if str(path).endswith(".gz") else open
    with op(path, "rt") as f:
        for l in f:
            if l.strip():
                yield json.loads(l)


def extract(path, outdir):
    """Stream the JSONL once; one numbers-only record per session to outdir/<provider>_<class>.jsonl. Sessions are kept as the
    compact per-round rows (tokens, times, tool latencies) of one session at a time unless a session reappears later in the file."""
    os.makedirs(outdir, exist_ok=True)
    counts = Counter()
    outs = {}

    def emit(sid, provider, rows):
        rec = session_record(rows)
        if rec is None:
            counts["empty"] += 1
            return
        cls = classify(rec)
        rec.update({"class": cls, "provider": provider, "sid": ts.short_hash(sid)})
        key = "%s_%s" % (provider, cls)
        if key not in outs:
            outs[key] = open(os.path.join(outdir, key + ".jsonl"), "w")
        outs[key].write(json.dumps(rec, separators=(",", ":")) + "\n")
        counts[key] += 1

    cur_sid, cur_p, cur = None, None, []
    later = {}                   # sessions that were closed and then came back: merged at the end
    closed = set()
    for row in read_rows(path):
        sid = row["session_id"]
        if sid != cur_sid:
            if cur_sid is not None:
                if cur_sid in closed:
                    later.setdefault(cur_sid, (cur_p, []))[1].extend(cur)
                else:
                    emit(cur_sid, cur_p, cur)
                    closed.add(cur_sid)
            cur_sid, cur_p, cur = sid, row["provider"], []
        cur.append(_slim(row))
    if cur_sid is not None:
        if cur_sid in closed:
            later.setdefault(cur_sid, (cur_p, []))[1].extend(cur)
        else:
            emit(cur_sid, cur_p, cur)
    if later:
        counts["sessions_split_in_file"] = len(later)
    for f in outs.values():
        f.close()
    return counts


def _slim(row):
    """The fields session_record reads, nothing else (drops executables, command skeletons, ids)."""
    return {"provider": row["provider"], "round_index": row.get("round_index", 0), "model": row.get("model"),
            "prefix_tokens": row.get("prefix_tokens"), "newly_append_tokens": row.get("newly_append_tokens"),
            "claude_cache_creation_input_tokens": row.get("claude_cache_creation_input_tokens"),
            "output_tokens": row.get("output_tokens"),
            "timing_events": [{"event_type": e.get("event_type"), "timestamp": e.get("timestamp")} for e in row.get("timing_events") or []],
            "tools": [{"tool_name": t.get("tool_name"), "tool_wall_latency_ms": t.get("tool_wall_latency_ms"),
                       "result_at": t.get("result_at"), "emitted_at": t.get("emitted_at")} for t in row.get("tools") or []]}


# ---------------------------------------------------------------- aggregation

def group_label(provider, model):
    """Report group of a model: Claude by size tier, Codex by the exact model name."""
    if provider == "claude":
        fam = ts.model_family(model)
        return fam if fam in ("opus", "sonnet", "haiku", "fable") else "other"
    return model


def load_all(extract_dir):
    raw = {}
    for name in sorted(os.listdir(extract_dir)):
        if name.endswith(".jsonl"):
            raw[name[:-6]] = ts.load_extracts(os.path.join(extract_dir, name))
    return raw


LONG_STEPS = 50       # an unattended session of at least this many steps: the closest cut to the author's sub-agent class (median 81 steps)


def _publish(out, name, recs, label, min_purity, provider):
    """aggregate_class and fit_params of `recs` under `name`, plus the split by model group."""
    if len(recs) < MIN_SESSIONS:
        out["classes"][name] = {"sessions": len(recs), "note": "fewer than %d sessions: not published" % MIN_SESSIONS}
        return
    agg = ts.aggregate_class(recs)
    agg["label"] = label
    agg["sessions_without_tool_timing"] = sum(1 for r in recs if r.get("timing_recorded") is False)
    out["classes"][name] = agg
    out["fit_params"][name] = ts.fit_params(recs, agg)
    groups = ts.split_by_model(recs, key=lambda m: group_label(provider, m), min_purity=min_purity)
    res, unpub = {}, 0
    for g, rs in sorted(groups.items(), key=lambda kv: -len(kv[1])):
        if g is None or len(rs) < MIN_SESSIONS:
            unpub += len(rs)
            continue
        a = ts.aggregate_class(rs)
        a["label"] = "%s, model %s" % (label, g)
        a["sessions_without_tool_timing"] = sum(1 for r in rs if r.get("timing_recorded") is False)
        res[g] = a
        out["fit_params"]["%s_%s" % (name, g)] = ts.fit_params(rs, a)
    out["by_model"][name] = {"groups": res, "unpublished_sessions": unpub}
    if provider == "claude":
        # the exact model string (version), so that two versions of one tier are not pooled
        ex = ts.aggregate_by_model(recs, min_purity=min_purity)
        out["by_exact_model"][name] = ex


def aggregate_all(extract_dir, min_purity=0.9):
    raw = load_all(extract_dir)
    out = {"schema": "inv23_tracelab_stats_v1", "min_sessions_per_bin": MIN_SESSIONS, "min_model_purity": min_purity,
           "long_unattended_min_steps": LONG_STEPS, "classes": {}, "by_model": {}, "by_exact_model": {}, "fit_params": {}}
    for key, recs in raw.items():
        prov, cls = key.split("_", 1)
        _publish(out, key, recs, "TraceLab %s sessions, %s" % (prov, cls), min_purity, prov)
        if cls == "unattended":
            _publish(out, key + "_long", [r for r in recs if len(r["steps"]) >= LONG_STEPS],
                     "TraceLab %s sessions, unattended with %d or more steps" % (prov, LONG_STEPS), min_purity, prov)
    out["presets"] = build_presets(raw, min_purity)
    return out


# Presets for the simulator: `params` keys match agent_traces.TraceParams, as in inv03_trace_stats.json and inv11_public_traces.json.
PRESET_PREFIX = "agent-timed-public"


def _preset(recs, source):
    agg = ts.aggregate_class(recs)
    fp = ts.fit_params(recs, agg)
    fp["method"]["steps_mean"] += " (a task is a human turn when the session has typed messages, else the session)"
    fp["method"]["max_context"] = ("ABSENT on purpose: the dataset records no context limit; a consumer supplies its own value "
                                   "(a sweep, or the author's measured fit) and labels it")
    steps = [x for r in recs for x in r["steps"]]
    later = [x for r in recs for x in r["steps"][1:]]
    fp["observed"] = {
        "note": "plain medians and means of the same quantities: the lognormal moment fits in `params` (mean = exp(mu + sigma^2/2)) can far "
                "exceed these when sigma is above 2",
        "growth_new_input_minus_prev_output": ts.summarize([max(1, x["n"] - x["prev_out"]) for x in later], 1),
        "final_step_output": ts.summarize([x["out"] for x in steps if not x["tool"]], 1),
        "tool_wait_ms": ts.summarize([x["wait"] * 1000.0 for x in steps if x["wait"] is not None], 1)}
    fp["source"] = source
    fp["sessions"] = len(recs)
    fp["steps"] = agg["steps"]
    return fp


def build_presets(raw, min_purity=0.9):
    """Simulator presets from TraceLab's Claude Code sessions (the only agent with the timing and cache fields of INV-03):
    the pooled workload, one per usage mode and one per model tier. A preset needs MIN_SESSIONS sessions."""
    inter = raw.get("claude_interactive", [])
    unat = raw.get("claude_unattended", [])
    unat_long = [r for r in unat if len(r["steps"]) >= LONG_STEPS]
    sets = {PRESET_PREFIX: (inter + unat, "TraceLab v0.0.2, Claude Code sessions, interactive and unattended pooled"),
            PRESET_PREFIX + "-interactive": (inter, "TraceLab v0.0.2, Claude Code sessions with 3 or more typed messages"),
            PRESET_PREFIX + "-unattended": (unat_long, "TraceLab v0.0.2, Claude Code sessions with fewer than 3 typed messages and %d or more steps" % LONG_STEPS)}
    for tier, rs in ts.split_by_model(inter + unat, key=lambda m: group_label("claude", m), min_purity=min_purity).items():
        if tier in ("opus", "sonnet", "haiku", "fable"):
            sets["%s-%s" % (PRESET_PREFIX, tier)] = (rs, "TraceLab v0.0.2, Claude Code sessions run on one model tier (%s), interactive and unattended pooled" % tier)
    return {k: _preset(v, src) for k, (v, src) in sets.items() if len(v) >= MIN_SESSIONS}


def author_block(author_dir):
    """The author's own classes (INV-03 extracts, private) through the same code, with the sub-agent class split by model."""
    raw = {c: ts.load_extracts(os.path.join(author_dir, c + ".jsonl")) for c in ("interactive", "unattended", "subagent")}
    out = {"classes": {}, "fit_params": {}}
    for cls, recs in raw.items():
        agg = ts.aggregate_class(recs, raw["subagent"] if cls in ("interactive", "unattended") else None)
        out["classes"][cls] = agg
        out["fit_params"][cls] = ts.fit_params(recs, agg)
    out["subagent_by_model"] = ts.aggregate_by_model(raw["subagent"])
    return out


META = {
    "dataset": "TraceLab public coding-agent trace, release v0.0.2 (syfi_coding_trace.jsonl.gz, 100,939,722 bytes)",
    "sha256": "11ce51ec0a25e3d1d95b025bca2f7d1647e47571eb7cc968acd5fc64d4b4fb65",
    "url": "https://github.com/uw-syfi/TraceLab",
    "citation": "K. Zhu, M. Jacob, C. Ma, Y. Pan, S. Wang, A. Krishnamurthy, B. Kasikci, TraceLab: Characterizing Coding Agent Workloads for "
                "LLM Serving, arXiv:2606.30560, 2026 (SyFI Lab, University of Washington)",
    "licence": "data: Creative Commons Attribution 4.0 International (LICENSE-DATASET.md of the repository); code: Apache-2.0; the "
               "README asks that the data be used responsibly and not re-identified. Analysis and republishing of aggregates are permitted "
               "with attribution.",
    "rows": 665453, "sessions_in_file": 8058, "users_pseudonymous": 52,
    "released_counts": "claude 305,445 rounds in 5,319 sessions; codex 360,008 rounds in 2,739 sessions",
}


def _drop_hists(o):
    """Remove histogram keys (kept in the per-class entries) from nested per-model entries to keep the JSON small."""
    if isinstance(o, dict):
        return {k: _drop_hists(v) for k, v in o.items() if not k.endswith("_hist")}
    return o


def slim(res):
    for k in ("by_model", "by_exact_model"):
        res[k] = _drop_hists(res[k])
    if "author" in res:
        res["author"]["subagent_by_model"] = _drop_hists(res["author"]["subagent_by_model"])
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract")
    e.add_argument("--jsonl", required=True)
    e.add_argument("--out", required=True)
    a = sub.add_parser("aggregate")
    a.add_argument("--extracts", required=True)
    a.add_argument("--author-extracts", help="directory with the INV-03 extracts (interactive, unattended, subagent .jsonl), private")
    a.add_argument("--out", required=True)
    args = ap.parse_args()
    if args.cmd == "extract":
        print(dict(extract(args.jsonl, args.out)))
    else:
        res = aggregate_all(args.extracts)
        res["meta"] = META
        if args.author_extracts:
            res["author"] = author_block(args.author_extracts)
        slim(res)
        with open(args.out, "w") as f:
            json.dump(res, f, indent=1, sort_keys=True)
            f.write("\n")
        print({k: v.get("sessions") for k, v in res["classes"].items()})


if __name__ == "__main__":
    sys.exit(main())
