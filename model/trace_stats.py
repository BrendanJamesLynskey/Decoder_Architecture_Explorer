#!/usr/bin/env python3
"""Extract and fit agent-workload statistics from agent transcripts (INV-03).

    python3 model/trace_stats.py extract --transcripts DIR --out PRIVATE_DIR [--headless DIR] [--llm-traces DIR]
    python3 model/trace_stats.py aggregate --extracts PRIVATE_DIR --out results/investigation/inv03_trace_stats.json
    python3 model/trace_stats.py plot --stats results/investigation/inv03_trace_stats.json --outdir results/investigation

No path to any private material is built in: every input directory is an argument.

`extract` streams transcript files (JSONL, one event per line; assistant events carry `message.usage`, user events carry
`tool_result` blocks, every event carries a `timestamp`) and writes ONE numbers-only record per session to
PRIVATE_DIR/<class>.jsonl. A record holds token counts, timestamps relative to the session start, tool-family names,
and counts. It never holds message text, tool input or output, file paths, prompts or names. Session identifiers are
replaced by a short hash. PRIVATE_DIR must stay out of any public repository.

`aggregate` reads those records and writes only distributions: quantiles, histograms whose every bin holds at least
MIN_SESSIONS distinct sessions (bins are merged until it does), lognormal fits, and a `fit_params` block whose keys match
`agent_traces.TraceParams` so that a preset can point at it.

Definitions
  step           one model API call (all content blocks of one message id are one step).
  new input      input_tokens + cache_creation_input_tokens: tokens the provider had to compute in this call.
  cache read     cache_read_input_tokens: tokens whose KV the provider reused. Exact-prefix prompt caching with its own
                 time-to-live and minimum length, so this is a lower bound on what is reusable in principle.
  cached share   cache_read / (new input + cache read).
  tool wait      time from the assistant event carrying a tool_use block to its tool_result event; for parallel
                 calls in one step, the longest. Sub-agent calls (their runtime is sub-agent work) and calls that wait
                 for a person (questions, plan approval) are excluded from tool waits. Waits over WAIT_CAP_S are
                 counted as stale and dropped. Waits can include permission prompts: an upper bound for the tool itself.
  model time     time from the last event before the call to the last event of the call (includes thinking and
                 streaming; the provider's queueing is not separable).
  human gap      time between the last event and a real person's message (think time, not tool wait).
"""
import argparse
import hashlib
import json
import math
import os
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone

MIN_SESSIONS = 5          # a published bin must hold at least this many distinct sessions
WAIT_CAP_S = 3600.0       # a longer tool wait is treated as stale (resumed or abandoned run)
HUMAN_EXCLUDED_TOOLS = ("AskUserQuestion", "ExitPlanMode")
AGENT_TOOLS = ("Agent", "Task")


# ---------------------------------------------------------------- extraction

def parse_ts(s):
    try:
        return datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()
    except Exception:
        return None


def tool_family(name):
    if not isinstance(name, str):
        return "other"
    if name in AGENT_TOOLS:
        return "agent"
    if name.startswith("mcp__"):
        return "mcp"
    if name in ("Edit", "Write", "MultiEdit", "NotebookEdit"):
        return "edit"
    if name in ("Grep", "Glob", "ToolSearch"):
        return "search"
    if name in ("WebFetch", "WebSearch"):
        return "web"
    if name in ("Bash", "BashOutput", "KillShell", "Monitor", "TaskStop"):
        return "shell"
    if name == "Read":
        return "read"
    if name in HUMAN_EXCLUDED_TOOLS:
        return "human"
    if name in ("Skill", "TodoWrite"):
        return "meta"
    return "other"


def short_hash(text):
    return hashlib.sha1(text.encode()).hexdigest()[:10]


def _is_human_user(d):
    """A real person's message: not a tool result, not meta, not a system or peer turn."""
    if d.get("isMeta"):
        return False
    if d.get("turnOrigin") in ("task_notification", "peer"):
        return False
    if d.get("promptSource") == "system":
        return False
    c = d.get("message", {}).get("content")
    if isinstance(c, str):
        return True
    if isinstance(c, list):
        types = {b.get("type") for b in c if isinstance(b, dict)}
        return "tool_result" not in types and "text" in types
    return False


def extract_session(lines, seen_ids=None):
    """Turn the lines of one session file into a numbers-only record, or None if it holds no usable step.

    seen_ids: set of message ids already counted in other files (resumed sessions copy history); updated in place.
    """
    seen_ids = seen_ids if seen_ids is not None else set()
    msgs = {}                 # message id -> state
    order = []
    results = {}              # tool_use id -> result ts
    last_ts = None            # latest event timestamp seen
    last_user_ts = None
    human_turns = 0
    human_gaps = []
    human_after = []          # index (in msgs order) at which each human message arrived
    ent = None
    sidechain = False
    for l in lines:
        if '"assistant"' not in l and '"user"' not in l:
            continue
        try:
            d = json.loads(l)
        except Exception:
            continue
        t = d.get("type")
        if t not in ("assistant", "user"):
            continue
        ts = parse_ts(d.get("timestamp", "")) if d.get("timestamp") else None
        ent = ent or d.get("entrypoint")
        if d.get("isSidechain") or d.get("parent_tool_use_id"):
            sidechain = True
        m = d.get("message", {})
        if t == "assistant":
            mid = m.get("id") or d.get("uuid")
            if mid is None or mid in seen_ids or m.get("model") == "<synthetic>":
                continue
            u = m.get("usage") or {}
            st = msgs.get(mid)
            if st is None:
                st = {"first": ts, "trigger": last_user_ts if last_user_ts is not None else last_ts, "tools": [],
                      "text": False, "model": m.get("model"), "usage": None, "turn": human_turns}
                msgs[mid] = st
                order.append(mid)
            if ts is not None:
                st["last"] = ts
                last_ts = max(last_ts, ts) if last_ts is not None else ts
            if u and (st["usage"] is None or (u.get("output_tokens") or 0) >= (st["usage"].get("output_tokens") or 0)):
                st["usage"] = u
            for b in m.get("content") or []:
                if not isinstance(b, dict):
                    continue
                if b.get("type") == "tool_use":
                    st["tools"].append((b.get("id"), b.get("name"), ts))
                elif b.get("type") == "text":
                    st["text"] = True
        else:
            c = m.get("content")
            is_result = isinstance(c, list) and any(isinstance(b, dict) and b.get("type") == "tool_result" for b in c)
            if is_result:
                for b in c:
                    if isinstance(b, dict) and b.get("type") == "tool_result" and ts is not None:
                        results[b.get("tool_use_id")] = ts
                if ts is not None:
                    last_user_ts = ts
                    last_ts = max(last_ts, ts) if last_ts is not None else ts
            else:
                if _is_human_user(d) and ts is not None:
                    human_turns += 1
                    if last_ts is not None:
                        human_gaps.append(max(0.0, ts - last_ts))
                if ts is not None:
                    last_user_ts = ts
                    last_ts = max(last_ts, ts) if last_ts is not None else ts
    steps = []
    prev_out = 0
    t0 = None
    stale = 0
    for i, mid in enumerate(order):
        st = msgs[mid]
        u = st["usage"]
        if not u:
            continue
        inp = int(u.get("input_tokens") or 0)
        cw = int(u.get("cache_creation_input_tokens") or 0)
        cr = int(u.get("cache_read_input_tokens") or 0)
        out = int(u.get("output_tokens") or 0)
        if inp + cw + cr == 0:
            continue
        if t0 is None:
            t0 = st["first"]
        fams = [tool_family(n) for _i, n, _t in st["tools"]]
        agents = sum(1 for f in fams if f == "agent")
        waits, agent_waits = [], []
        for (tid, name, tts), f in zip(st["tools"], fams):
            rts = results.get(tid)
            if rts is None or tts is None:
                continue
            w = rts - tts
            if w < 0:
                continue
            if f == "agent":
                agent_waits.append(w)
            elif f != "human":
                if w > WAIT_CAP_S:
                    stale += 1
                else:
                    waits.append((w, f))
        model_s = None
        if st.get("trigger") is not None and st.get("last") is not None:
            model_s = max(0.0, st["last"] - st["trigger"])
            if model_s > WAIT_CAP_S:
                model_s = None
        wmax = max(waits, key=lambda x: x[0]) if waits else None
        steps.append({
            "n": inp + cw, "cr": cr, "cw": cw, "out": out, "tool": 1 if st["tools"] else 0,
            "nt": len(st["tools"]), "agents": agents,
            "wait": round(wmax[0], 3) if wmax else None, "wfam": wmax[1] if wmax else None,
            "agent_wait": round(max(agent_waits), 1) if agent_waits else None,
            "model_s": round(model_s, 3) if model_s is not None else None,
            "turn": st["turn"], "prev_out": prev_out,
            "t": round(st["first"] - t0, 2) if st["first"] is not None and t0 is not None else None,
            "model": st["model"],
        })
        prev_out = out
    if not steps:
        return None
    seen_ids.update(order)
    first_ts = min((msgs[m]["first"] for m in order if msgs[m]["first"] is not None), default=None)
    last_end = max((msgs[m].get("last") for m in order if msgs[m].get("last") is not None), default=None)
    return {"steps": steps, "human_turns": human_turns, "human_gaps": [round(g, 1) for g in human_gaps],
            "first_ts": first_ts, "last_ts": last_end, "entrypoint": ent, "sidechain": sidechain, "stale_waits": stale}


def classify(rec, is_subfile):
    if is_subfile:
        return "subagent"
    return "interactive" if rec["human_turns"] >= 3 else "unattended"


def _iter_files(root, sub):
    for dp, dn, fn in os.walk(root):
        dn.sort()
        in_sub = os.path.basename(dp) == "subagents"
        if in_sub != sub:
            continue
        for f in sorted(fn):
            if f.endswith(".jsonl"):
                yield os.path.join(dp, f)


def _parent_id(path):
    return os.path.basename(os.path.dirname(os.path.dirname(path)))


def extract_transcripts(root, outdir):
    """Main-session files and sub-agent files under root (a Claude Code projects directory)."""
    os.makedirs(outdir, exist_ok=True)
    seen = set()
    out = {c: open(os.path.join(outdir, c + ".jsonl"), "w") for c in ("interactive", "unattended", "subagent")}
    counts = Counter()
    mains = []
    for p in _iter_files(root, False):
        mains.append(p)
    # earliest-first so that a resumed copy of history is dropped from the later file
    def first_line_ts(p):
        try:
            with open(p) as f:
                for l in f:
                    if '"timestamp"' in l:
                        try:
                            return parse_ts(json.loads(l).get("timestamp", "")) or 0
                        except Exception:
                            pass
        except OSError:
            pass
        return 0
    mains.sort(key=first_line_ts)
    for p in mains:
        with open(p) as f:
            rec = extract_session(f, seen)
        if rec is None:
            counts["empty_main"] += 1
            continue
        sid = os.path.splitext(os.path.basename(p))[0]
        cls = classify(rec, False)
        rec.update({"class": cls, "sid": short_hash(sid)})
        out[cls].write(json.dumps(rec, separators=(",", ":")) + "\n")
        counts[cls] += 1
    for p in _iter_files(root, True):
        with open(p) as f:
            rec = extract_session(f, seen)
        if rec is None:
            counts["empty_sub"] += 1
            continue
        rec.update({"class": "subagent", "sid": short_hash(p), "parent": short_hash(_parent_id(p))})
        out["subagent"].write(json.dumps(rec, separators=(",", ":")) + "\n")
        counts["subagent"] += 1
    for f in out.values():
        f.close()
    return counts


def extract_headless(root, outdir):
    """Headless agent-harness stream files (one invocation per file) under root/*/claude_code/*.jsonl."""
    os.makedirs(outdir, exist_ok=True)
    n = 0
    with open(os.path.join(outdir, "eda_headless.jsonl"), "w") as o:
        for dp, dn, fn in os.walk(root):
            dn.sort()
            if os.path.basename(dp) != "claude_code":
                continue
            for f in sorted(fn):
                if not f.endswith(".jsonl"):
                    continue
                with open(os.path.join(dp, f)) as fh:
                    rec = extract_session(fh, set())
                if rec is None:
                    continue
                rec.update({"class": "eda_headless", "sid": short_hash(os.path.join(dp, f)),
                            "parent": short_hash(os.path.dirname(dp))})
                o.write(json.dumps(rec, separators=(",", ":")) + "\n")
                n += 1
    return n


def extract_llm_traces(root, outdir):
    """Per-call records of single-shot graph-node LLM calls (usage, latency, structured output flag), numbers only."""
    os.makedirs(outdir, exist_ok=True)
    n = 0
    with open(os.path.join(outdir, "langgraph_nodes.jsonl"), "w") as o:
        for dp, dn, fn in os.walk(root):
            dn.sort()
            for f in sorted(fn):
                if f != "llm_trace.jsonl":
                    continue
                steps, errs, t0 = [], 0, None
                with open(os.path.join(dp, f)) as fh:
                    for l in fh:
                        try:
                            d = json.loads(l)
                        except Exception:
                            continue
                        u = d.get("usage")
                        if not u:
                            errs += 1
                            continue
                        ts = parse_ts(d.get("ts", "")) if d.get("ts") else None
                        if t0 is None:
                            t0 = ts
                        steps.append({"n": int(u.get("input_tokens") or 0), "cr": 0, "cw": 0,
                                      "out": int(u.get("output_tokens") or 0),
                                      "reasoning": int(d.get("reasoning_tokens") or 0), "tool": 0,
                                      "structured": 1 if d.get("parsed") is not None else 0,
                                      "model_s": d.get("latency_s"), "wait": None, "agents": 0, "nt": 0,
                                      "t": round(ts - t0, 2) if ts is not None and t0 is not None else None,
                                      "turn": 0, "prev_out": 0, "wfam": None, "agent_wait": None, "model": None})
                        steps[-1]["ts_abs"] = ts
                if not steps:
                    continue
                firsts = [s.pop("ts_abs") for s in steps]
                rec = {"steps": steps, "human_turns": 0, "human_gaps": [], "first_ts": min(x for x in firsts if x),
                       "last_ts": max(x for x in firsts if x), "entrypoint": "graph", "sidechain": False,
                       "stale_waits": 0, "failed_calls": errs, "class": "langgraph_nodes", "sid": short_hash(dp)}
                o.write(json.dumps(rec, separators=(",", ":")) + "\n")
                n += 1
    return n


# ---------------------------------------------------------------- statistics

def quantile(sorted_vals, q):
    if not sorted_vals:
        return None
    k = (len(sorted_vals) - 1) * q
    lo, hi = int(math.floor(k)), int(math.ceil(k))
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (k - lo)


QS = (0.05, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99)


def summarize(vals, nd=3):
    """Quantiles, mean and count of a list of numbers."""
    v = sorted(x for x in vals if x is not None)
    if not v:
        return {"n": 0}
    r = {"n": len(v), "mean": round(sum(v) / len(v), nd)}
    for q in QS:
        r["p%d" % round(q * 100)] = round(quantile(v, q), nd)
    return r


def merge_bins(bins, min_sessions=MIN_SESSIONS):
    """bins: list of [lo, hi, steps, set(sessions)] in order. Merge until each holds >= min_sessions sessions."""
    out = []
    cur = None
    for b in bins:
        if cur is None:
            cur = [b[0], b[1], b[2], set(b[3])]
        else:
            cur[1] = b[1]
            cur[2] += b[2]
            cur[3] |= b[3]
        if len(cur[3]) >= min_sessions:
            out.append(cur)
            cur = None
    if cur is not None:
        if out:
            out[-1][1] = cur[1]
            out[-1][2] += cur[2]
            out[-1][3] |= cur[3]
        elif len(cur[3]) >= min_sessions:
            out.append(cur)
    return [{"lo": b[0], "hi": b[1], "count": b[2], "sessions": len(b[3])} for b in out]


def histogram(pairs, edges, min_sessions=MIN_SESSIONS):
    """pairs: (value, session_id). edges: ascending bin edges; bins are [e_i, e_i+1) plus an open top bin."""
    bins = [[edges[i], edges[i + 1] if i + 1 < len(edges) else None, 0, set()] for i in range(len(edges))]
    for v, s in pairs:
        if v is None:
            continue
        j = 0
        for i, e in enumerate(edges):
            if v >= e:
                j = i
        bins[j][2] += 1
        bins[j][3].add(s)
    return merge_bins(bins, min_sessions)


LOG_EDGES = [0, 1, 10, 30, 100, 300, 1000, 3000, 10000, 30000, 100000, 300000]
WAIT_EDGES = [0, 0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30, 100, 300, 1000]
SHARE_EDGES = [i / 10 for i in range(10)]
STEP_EDGES = [1, 2, 3, 5, 8, 13, 21, 34, 55, 89, 144, 233, 377]


def lognormal_fit(vals, floor=1e-3):
    """(median, sigma, mean-implied) of a lognormal from positive values; None when fewer than 20 values."""
    v = [math.log(max(x, floor)) for x in vals if x is not None]
    if len(v) < 20:
        return None
    mu = sum(v) / len(v)
    var = sum((x - mu) ** 2 for x in v) / (len(v) - 1)
    return {"median": math.exp(mu), "sigma": math.sqrt(var), "mean": math.exp(mu + var / 2), "n": len(v)}


def robust_sigma(vals, floor=1e-3):
    """Lognormal sigma from the interquartile range of log values: insensitive to a heavy tail."""
    v = sorted(math.log(max(x, floor)) for x in vals if x is not None)
    if len(v) < 20:
        return None
    return (quantile(v, 0.75) - quantile(v, 0.25)) / 1.349


def load_extracts(path):
    out = []
    with open(path) as f:
        for l in f:
            if l.strip():
                out.append(json.loads(l))
    return out


def _date(ts):
    return datetime.fromtimestamp(ts, timezone.utc).strftime("%Y-%m-%d")


def aggregate_class(recs, subagents=None):
    """Distributions for one workload class. recs: session records. subagents: sub-agent records (for fan-out)."""
    n_s = len(recs)
    steps_all, per_step = [], []
    for r in recs:
        for k, s in enumerate(r["steps"]):
            per_step.append((r["sid"], k, s))
            steps_all.append(s)
    res = {"sessions": n_s, "steps": len(steps_all)}
    firsts = [r["first_ts"] for r in recs if r["first_ts"]]
    lasts = [r["last_ts"] for r in recs if r["last_ts"]]
    if firsts:
        res["date_range"] = [_date(min(firsts)), _date(max(lasts))]
    models = Counter(s.get("model") for s in steps_all if s.get("model"))
    if models:
        tot = sum(models.values())
        res["model_share_of_steps"] = {m: round(c / tot, 3) for m, c in models.most_common()}
    # steps per task
    per_task = [len(r["steps"]) for r in recs]
    res["steps_per_session"] = summarize(per_task)
    res["session_wall_s"] = summarize([r["last_ts"] - r["first_ts"] for r in recs if r["first_ts"] and r["last_ts"]], 1)
    if not any(s["cr"] or s["cw"] for s in steps_all):
        res["cache_accounting"] = False   # the source records no cache fields: cached-share figures below are not meaningful
    res["steps_per_session_hist"] = histogram([(len(r["steps"]), r["sid"]) for r in recs], STEP_EDGES)
    turn_steps = []
    if any(r["human_turns"] for r in recs):
        for r in recs:
            c = Counter(s["turn"] for s in r["steps"])
            turn_steps += [v for v in c.values()]
        res["steps_per_human_turn"] = summarize(turn_steps)
        res["human_gap_s"] = summarize([g for r in recs for g in r["human_gaps"]])
    # tokens per step
    later = [(sid, s) for sid, k, s in per_step if k > 0]
    first = [(sid, s) for sid, k, s in per_step if k == 0]
    tot_in = lambda s: s["n"] + s["cr"]
    res["new_input_tokens_per_step"] = summarize([s["n"] for _sid, s in later], 1)
    res["new_input_tokens_per_step_hist"] = histogram([(s["n"], sid) for sid, s in later], LOG_EDGES)
    net = [max(0, s["n"] - s["prev_out"]) for _sid, s in later]
    res["net_tool_result_tokens_per_step"] = summarize(net, 1)
    res["cache_read_tokens_per_step"] = summarize([s["cr"] for _sid, s in later], 1)
    res["total_input_tokens_per_step"] = summarize([tot_in(s) for _sid, s in later], 1)
    res["output_tokens_per_step"] = summarize([s["out"] for _sid, s in later], 1)
    res["output_tokens_per_step_hist"] = histogram([(s["out"], sid) for sid, s in later], LOG_EDGES)
    res["output_tokens_tool_steps"] = summarize([s["out"] for _sid, s in later if s["tool"]], 1)
    res["output_tokens_final_steps"] = summarize([s["out"] for _sid, s in later if not s["tool"]], 1)
    res["first_step_total_input"] = summarize([tot_in(s) for _sid, s in first], 1)
    res["first_step_cache_read"] = summarize([s["cr"] for _sid, s in first], 1)
    res["first_step_cache_read_nonzero_share"] = round(sum(1 for _sid, s in first if s["cr"] > 0) / max(1, len(first)), 3)
    # prefix reuse
    shares = [(s["cr"] / tot_in(s), sid) for sid, s in later if tot_in(s) > 0]
    res["cached_share_per_step"] = summarize([v for v, _sid in shares], 4)
    res["cached_share_hist"] = histogram(shares, SHARE_EDGES)
    cr_sum = sum(s["cr"] for _sid, s in later)
    in_sum = sum(tot_in(s) for _sid, s in later)
    res["cached_share_token_weighted"] = round(cr_sum / in_sum, 4) if in_sum else None
    sess_share = []
    for r in recs:
        ss = r["steps"][1:]
        d = sum(tot_in(s) for s in ss)
        if d:
            sess_share.append(sum(s["cr"] for s in ss) / d)
    res["cached_share_per_session_token_weighted"] = summarize(sess_share, 4)
    misses = tot_later = 0
    for r in recs:
        for a, b in zip(r["steps"], r["steps"][1:]):
            tot_later += 1
            if b["cr"] < 0.5 * tot_in(a):
                misses += 1
    res["cache_miss_step_share"] = round(misses / tot_later, 4) if tot_later else None
    all_out = sum(s["out"] for s in steps_all)
    all_in = sum(tot_in(s) for s in steps_all)
    res["input_to_output_ratio"] = round(all_in / all_out, 1) if all_out else None
    res["new_input_to_output_ratio"] = round(sum(s["n"] for s in steps_all) / all_out, 2) if all_out else None
    # context growth by step index
    buckets = [(1, 1), (2, 5), (6, 20), (21, 50), (51, 10 ** 9)]
    ctx = {}
    for lo, hi in buckets:
        vals = [tot_in(s) for sid, k, s in per_step if lo <= k + 1 <= hi]
        sess = {sid for sid, k, s in per_step if lo <= k + 1 <= hi}
        key = "%d-%s" % (lo, hi if hi < 10 ** 9 else "end")
        if len(sess) >= MIN_SESSIONS:
            ctx[key] = summarize(vals, 0)
    res["total_input_by_step_index"] = ctx
    # tool use and waits
    res["tool_call_step_share"] = round(sum(s["tool"] for s in steps_all) / len(steps_all), 4)
    res["tool_calls_per_step_on_tool_steps"] = summarize([s["nt"] for s in steps_all if s["tool"]], 2)
    if any("structured" in s for s in steps_all):
        res["structured_output_share"] = round(sum(s.get("structured", 0) for s in steps_all) / len(steps_all), 4)
    waits = [s["wait"] for s in steps_all if s["wait"] is not None]
    res["tool_wait_s"] = summarize(waits)
    res["tool_wait_s_hist"] = histogram([(s["wait"], r["sid"]) for r in recs for s in r["steps"]
                                         if s["wait"] is not None], WAIT_EDGES)
    fam = defaultdict(list)
    fam_sess = defaultdict(set)
    for r in recs:
        for s in r["steps"]:
            if s["wait"] is not None:
                fam[s["wfam"]].append(s["wait"])
                fam_sess[s["wfam"]].add(r["sid"])
    res["tool_wait_s_by_family"] = {f: summarize(v) for f, v in sorted(fam.items())
                                    if len(fam_sess[f]) >= MIN_SESSIONS}
    res["tool_wait_stale_dropped"] = sum(r.get("stale_waits", 0) for r in recs)
    ms = [s["model_s"] for s in steps_all if s.get("model_s") is not None]
    res["model_time_s"] = summarize(ms)
    ml = [s for _sid, s in later if s.get("model_s")]
    res["model_time_s_later_steps"] = summarize([s["model_s"] for s in ml])
    res["output_tokens_per_model_second_later_steps"] = (round(sum(s["out"] for s in ml) / sum(s["model_s"] for s in ml), 1)
                                                         if ml else None)
    pair = [(s["wait"], s["model_s"]) for s in steps_all if s["wait"] is not None and s.get("model_s")]
    if pair:
        res["tool_wait_vs_model_time"] = {
            "steps_with_both": len(pair),
            "total_wait_over_total_model": round(sum(a for a, _b in pair) / max(1e-9, sum(b for _a, b in pair)), 3),
            "median_wait_over_median_model": round(
                quantile(sorted(a for a, _b in pair), 0.5) / max(1e-9, quantile(sorted(b for _a, b in pair), 0.5)), 3),
            "share_of_steps_wait_longer_than_model": round(sum(1 for a, b in pair if a > b) / len(pair), 3),
            "tool_share_of_task_time": round(sum(a for a, _b in pair) / max(1e-9, sum(a + b for a, b in pair)), 3)}
    # sub-agent fan-out spawned by this class
    spawn = [s["agents"] for s in steps_all if s["agents"]]
    res["agent_call_step_share"] = round(len(spawn) / len(steps_all), 5)
    res["agent_calls_in_one_step_when_spawning"] = summarize(spawn, 2)
    if subagents is not None:
        kids = Counter(x["parent"] for x in subagents if x.get("parent"))
        parent_ids = {r["sid"] for r in recs}
        per_parent = [kids.get(p, 0) for p in parent_ids]
        res["subagent_files_per_session"] = summarize(per_parent, 2)
        res["share_of_sessions_with_subagents"] = round(sum(1 for v in per_parent if v) / max(1, len(per_parent)), 3)
        res["subagent_files_per_session_hist"] = histogram([(kids.get(r["sid"], 0), r["sid"]) for r in recs],
                                                           [0, 1, 2, 4, 8, 16, 32])
    return res


def fit_params(recs, agg, subagents_agg=None):
    """Values keyed like agent_traces.TraceParams. Method per key in the returned `method` map."""
    steps_all = [s for r in recs for s in r["steps"]]
    later = [s for r in recs for s in r["steps"][1:]]
    first = [r["steps"][0] for r in recs]
    p, m = {}, {}
    per_task = [len(r["steps"]) for r in recs]
    if any(r["human_turns"] for r in recs):
        c = []
        for r in recs:
            c += list(Counter(s["turn"] for s in r["steps"]).values())
        per_task = c
        m["steps_mean"] = "mean steps per human turn"
    else:
        m["steps_mean"] = "mean steps per session"
    p["steps_mean"] = round(sum(per_task) / len(per_task), 1)
    p["steps_max"] = int(quantile(sorted(per_task), 0.99))
    m["steps_max"] = "99th percentile of the same"
    warm = [s["cr"] for s in first if s["cr"] > 0]
    shared = int(quantile(sorted(warm), 0.5)) if len(warm) >= MIN_SESSIONS else None
    p["system_tokens"] = shared if shared is not None else None
    p["tool_def_tokens"] = 0
    m["system_tokens"] = ("median first-step cache read where nonzero = system prompt + tool definitions together "
                          "(warm prefix shared across sessions); tool_def_tokens is folded into it")
    ftot = [s["n"] + s["cr"] for s in first]
    if shared is not None:
        p["user_tokens"] = max(1, int(quantile(sorted(ftot), 0.5)) - shared)
        m["user_tokens"] = "median first-step total input minus system_tokens (first user message, memory, reminders)"
    g = [max(1, s["n"] - s["prev_out"]) for s in later]
    f = lognormal_fit(g)
    if f:
        p["growth_mean"] = round(f["mean"], 1)
        p["growth_sigma"] = round(f["sigma"], 3)
        m["growth_mean"] = ("lognormal moment fit of new input per later step minus the previous step's output "
                            "(the generator adds the previous output to the context separately); sigma is from the log "
                            "values, so the mean is exp(mu + sigma^2/2)")
    p["p_short"] = round(sum(s["tool"] for s in steps_all) / len(steps_all), 3)
    m["p_short"] = "share of steps that issue a tool call (structured output)"
    tool_out = sorted(s["out"] for s in steps_all if s["tool"])
    if tool_out:
        p["short_out"] = [int(quantile(tool_out, 0.1)), int(quantile(tool_out, 0.9))]
        m["short_out"] = "10th to 90th percentile of output tokens on tool-call steps (includes thinking and any text)"
    fo = lognormal_fit([s["out"] for s in steps_all if not s["tool"]])
    if fo:
        p["long_out_mean"] = round(fo["mean"], 1)
        p["long_out_sigma"] = round(fo["sigma"], 3)
        m["long_out_mean"] = "lognormal fit of output tokens on steps without a tool call"
    w = [s["wait"] * 1000.0 for s in steps_all if s["wait"] is not None]
    fw = lognormal_fit(w, floor=1.0)
    if fw:
        p["wait_median_ms"] = round(fw["median"], 1)
        p["wait_sigma"] = round(fw["sigma"], 3)
        p["wait_sigma_robust_iqr"] = round(robust_sigma(w, floor=1.0), 3)
        m["wait_median_ms"] = "median of tool waits; sigma from the log values (heavy tail), robust_iqr from the interquartile range"
    spawn_steps = [s for s in steps_all if s["agents"]]
    p["fanout_prob"] = round(len(spawn_steps) / len(steps_all), 4)
    m["fanout_prob"] = "share of steps that call the sub-agent tool"
    if spawn_steps:
        p["fanout_width"] = round(sum(s["agents"] for s in spawn_steps) / len(spawn_steps), 2)
        m["fanout_width"] = "mean parallel sub-agent calls in a spawning step"
    if subagents_agg and subagents_agg.get("steps_per_session", {}).get("n"):
        p["fanout_steps"] = round(subagents_agg["steps_per_session"]["mean"], 1)
        m["fanout_steps"] = "mean steps per sub-agent session"
    p["prefix_reuse_share_later_steps"] = agg.get("cached_share_token_weighted")
    m["prefix_reuse_share_later_steps"] = "token-weighted cache read / total input on steps after the first (extra key, no generator parameter)"
    return {"params": p, "method": m}


def model_family(name):
    """Coarse model family of a model string: the size tier for Claude names (opus, sonnet, haiku, fable), else the string."""
    if not isinstance(name, str):
        return None
    low = name.lower()
    for fam in ("opus", "sonnet", "haiku", "fable"):
        if fam in low:
            return fam
    return name


def split_by_model(recs, key=lambda m: m, min_purity=0.9):
    """Group session records by the model that made at least `min_purity` of their steps, so that per-call statistics of one model
    are not mixed with another's. Sessions that no model reaches that share on are returned under the key None. `key` maps a model
    string to a group name (default: the model string; `model_family` gives the size tier)."""
    groups = defaultdict(list)
    for r in recs:
        c = Counter(key(s.get("model")) for s in r["steps"])
        top, n = c.most_common(1)[0]
        groups[top if top is not None and n >= min_purity * len(r["steps"]) else None].append(r)
    return dict(groups)


def aggregate_by_model(recs, key=lambda m: m, min_purity=0.9, min_sessions=MIN_SESSIONS):
    """aggregate_class for each model group of `recs` that holds at least `min_sessions` sessions; the rest are counted, not published."""
    out = {"groups": {}, "unpublished_sessions": 0}
    for g, rs in split_by_model(recs, key, min_purity).items():
        if g is None or len(rs) < min_sessions:
            out["unpublished_sessions"] += len(rs)
            continue
        out["groups"][g] = aggregate_class(rs)
    return out


def aggregate_all(extract_dir):
    classes = {}
    raw = {}
    for name in sorted(os.listdir(extract_dir)):
        if name.endswith(".jsonl"):
            raw[name[:-6]] = load_extracts(os.path.join(extract_dir, name))
    subs = raw.get("subagent")
    out = {"schema": "inv03_trace_stats_v1", "min_sessions_per_bin": MIN_SESSIONS, "classes": {}, "fit_params": {}}
    labels = {
        "interactive": "the author's own coding-agent sessions with a person in the loop (3 or more typed messages)",
        "unattended": "the author's own coding-agent sessions run from one brief (fewer than 3 typed messages)",
        "subagent": "sub-agent sessions spawned by the author's coding-agent sessions",
        "eda_headless": "the author's hardware-design agent: headless agent invocations, one per stage-agent call",
        "langgraph_nodes": "single-shot structured-output model calls of a hardware design-space graph agent",
    }
    for cls, recs in raw.items():
        if len(recs) < MIN_SESSIONS:
            out["classes"][cls] = {"sessions": len(recs), "note": "fewer than %d sessions: not published" % MIN_SESSIONS}
            continue
        agg = aggregate_class(recs, subs if cls in ("interactive", "unattended") else None)
        agg["label"] = labels.get(cls, cls)
        out["classes"][cls] = agg
        sub_agg = out["classes"].get("subagent")
        out["fit_params"][cls] = fit_params(recs, agg, sub_agg if cls in ("interactive", "unattended") else None)
    # optional split of the sub-agent class by model (INV-23): both models run unattended, so this separates model from task
    if "subagent" in raw and len(raw["subagent"]) >= MIN_SESSIONS:
        out["subagent_by_model"] = aggregate_by_model(raw["subagent"])
    return out


# ---------------------------------------------------------------- plots

def plot(stats_path, outdir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    st = json.load(open(stats_path))
    cl = {k: v for k, v in st["classes"].items() if v.get("steps")}
    names = list(cl)
    short = {"interactive": "interactive coding", "unattended": "unattended coding", "subagent": "sub-agent",
             "eda_headless": "hardware-design agent", "langgraph_nodes": "graph-agent nodes"}

    def bars(ax, key, title, xlabel, log=False):
        los = sorted({b["lo"] for n in names for b in (cl[n].get(key) or [])})
        for i, n in enumerate(names):
            h = cl[n].get(key) or []
            tot = sum(b["count"] for b in h)
            if not tot:
                continue
            xs = [los.index(b["lo"]) + (i - len(names) / 2) * 0.15 for b in h]
            ax.bar(xs, [b["count"] / tot for b in h], width=0.15, label=short.get(n, n))
        ax.set_xticks(range(len(los)))
        ax.set_xticklabels(["%g" % x for x in los], rotation=45, fontsize=7)
        ax.set_title(title, fontsize=9)
        ax.set_xlabel(xlabel + "; bins with fewer than %d sessions are merged into a neighbour" % MIN_SESSIONS, fontsize=7)
        ax.set_ylabel("share of steps", fontsize=8)

    fig, ax = plt.subplots(figsize=(7, 3.6))
    for n in names:
        h = cl[n].get("cached_share_hist")
        if not h:
            continue
        tot = sum(b["count"] for b in h)
        ax.plot([b["lo"] for b in h], [b["count"] / tot for b in h], marker="o", label=short.get(n, n))
    ax.set_xlabel("cached share of a step's input (bin lower edge)")
    ax.set_ylabel("share of steps")
    ax.set_title("Prefix reuse per step: cache read / total input (provider prefix cache, lower bound)", fontsize=9)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "inv03_cached_share.png"), dpi=130)
    plt.close(fig)

    fig, axs = plt.subplots(1, 2, figsize=(10, 3.6))
    bars(axs[0], "new_input_tokens_per_step_hist", "New input per step (tokens the provider computed)", "tokens (bin lower edge)")
    bars(axs[1], "output_tokens_per_step_hist", "Output per step", "tokens (bin lower edge)")
    axs[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "inv03_tokens_per_step.png"), dpi=130)
    plt.close(fig)

    fig, axs = plt.subplots(1, 2, figsize=(10, 3.6))
    bars(axs[0], "tool_wait_s_hist", "Tool wait per tool-calling step", "seconds (bin lower edge)")
    for i, n in enumerate(names):
        mt = cl[n].get("model_time_s", {})
        tw = cl[n].get("tool_wait_s", {})
        if mt.get("n") and tw.get("n"):
            axs[1].bar([i - 0.2, i + 0.2], [mt["p50"], tw["p50"]], width=0.4,
                       color=["#4c78a8", "#e45756"], label=("model time" if i == 0 else None))
    axs[1].set_xticks(range(len(names)))
    axs[1].set_xticklabels([short.get(n, n) for n in names], rotation=20, fontsize=7)
    axs[1].set_ylabel("median seconds per step (blue model, red tool wait)", fontsize=8)
    axs[1].set_yscale("log")
    axs[1].set_title("Median model time and median tool wait", fontsize=9)
    axs[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "inv03_tool_wait.png"), dpi=130)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 3.6))
    bars(ax, "steps_per_session_hist", "Steps per session", "steps (bin lower edge)")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "inv03_steps_per_session.png"), dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract")
    e.add_argument("--transcripts", help="directory of Claude Code project transcripts")
    e.add_argument("--headless", help="directory of agent run directories holding claude_code/*.jsonl streams")
    e.add_argument("--llm-traces", help="directory holding llm_trace.jsonl files")
    e.add_argument("--out", required=True)
    a = sub.add_parser("aggregate")
    a.add_argument("--extracts", required=True)
    a.add_argument("--out", required=True)
    p = sub.add_parser("plot")
    p.add_argument("--stats", required=True)
    p.add_argument("--outdir", required=True)
    args = ap.parse_args()
    if args.cmd == "extract":
        if args.transcripts:
            print(dict(extract_transcripts(args.transcripts, args.out)))
        if args.headless:
            print({"eda_headless": extract_headless(args.headless, args.out)})
        if args.llm_traces:
            print({"langgraph_nodes": extract_llm_traces(args.llm_traces, args.out)})
    elif args.cmd == "aggregate":
        res = aggregate_all(args.extracts)
        with open(args.out, "w") as f:
            json.dump(res, f, indent=1, sort_keys=True)
            f.write("\n")
        print({k: v.get("sessions") for k, v in res["classes"].items()})
    else:
        plot(args.stats, args.outdir)


if __name__ == "__main__":
    sys.exit(main())
