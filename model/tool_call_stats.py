#!/usr/bin/env python3
"""Measure tool calls in agent transcripts, as numbers only (INV-09, Task 1). Privacy rules as INV-03.

    python3 model/tool_call_stats.py extract --transcripts DIR --out PRIVATE_DIR [--headless DIR]
    python3 model/tool_call_stats.py aggregate --extracts PRIVATE_DIR --out results/investigation/inv09_tool_call_stats.json

No path to private material is built in: every input directory is an argument. `extract` streams the same transcript
files as `trace_stats.py` and writes ONE numbers-only record per session to PRIVATE_DIR/tools_<class>.jsonl. A record holds,
per step: counts, durations and character counts of each tool call split into classes (see below), and a coarse category
label (file read, edit, search, shell, web, sub-agent, other). It never holds message text, tool arguments, tool names,
file paths or tool output. `aggregate` writes only distributions (bins of at least MIN_SESSIONS sessions) and fitted
parameters.

Definitions (a "call" is one tool_use block; a "step" is one model API call, as in trace_stats.py)
  call tokens      ESTIMATED. The provider's `output_tokens` covers hidden thinking and cannot be split per block, and no
                   tokenizer for the provider is available. Each call's serialised JSON ({"name":..,"input":..}, compact
                   form) is counted in characters per class, and characters are converted to tokens with ONE factor,
                   rho, a least-squares slope fitted on the steps that hold exactly one tool_use block and no thinking or text
                   block, where `output_tokens` is the call and nothing the transcript shows besides (the intercept a is the
                   fixed tokens per step the characters do not explain: wrapper tokens and any hidden reasoning). A single factor treats punctuation and words alike, which
                   is an approximation (punctuation merges into fewer tokens per character): shares are character shares.
  scaffolding      punctuation (braces, brackets, quotes, colons, commas) and key names: fixed by the call's JSON schema
                   once the tool is chosen. `jumpable share` = (punctuation + keys) / all characters of the call.
  name             the tool-name characters: a choice among the tools, not fixed by a grammar.
  values           argument values: free text.
  result tokens    new input tokens of the next step minus the previous step's output, divided by the previous step's calls
                   (steps resumed by a person's message are excluded): the prefill appended on resume.
  duration         per call, tool_use event to its tool_result event; calls to sub-agents and calls that wait for a
                   person are kept apart or dropped; waits over WAIT_CAP_S dropped as stale. Includes permission prompts.
  window           first tool_use event of a step to the last event of the same message: the stretch in which a later call
                   is still being streamed after the first is complete (the time early dispatch could use). One timestamp
                   is stamped per content block, so for one call and no trailing text it is 0 by construction.
  error            tool_result with is_error true. retry = the next step of the session starts with a call in the same
                   category as an errored call.
"""
import argparse
import json
import math
import os
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import trace_stats as T  # noqa: E402

MIN_SESSIONS = T.MIN_SESSIONS
WAIT_CAP_S = T.WAIT_CAP_S

# coarse public categories (brief INV-09): file read, search, shell, web, sub-agent; plus edit and other
CATEGORY = {"read": "file_read", "search": "search", "shell": "shell", "web": "web", "agent": "sub_agent",
            "edit": "edit", "mcp": "other", "meta": "other", "other": "other", "human": "human"}
CATS = ("file_read", "edit", "search", "shell", "web", "sub_agent", "other")


def category(name):
    return CATEGORY[T.tool_family(name)]


# ---------------------------------------------------------------- character classes of a call's JSON

def json_classes(obj):
    """(punctuation, key characters, value characters) of the compact JSON of obj. Numbers only; obj is not kept."""
    p = k = v = 0

    def walk(o):
        nonlocal p, k, v
        if isinstance(o, dict):
            p += 2 + max(0, len(o) - 1) + len(o) * 3     # {} , and per key: two quotes and a colon
            for key, val in o.items():
                k += len(str(key))
                walk(val)
        elif isinstance(o, list):
            p += 2 + max(0, len(o) - 1)
            for x in o:
                walk(x)
        elif isinstance(o, str):
            p += 2
            v += len(json.dumps(o, ensure_ascii=False)) - 2
        else:
            v += len(json.dumps(o))

    walk(obj)
    return p, k, v


def call_chars(name, inp):
    """Character classes of one call serialised as {"name":NAME,"input":INPUT}: [punct, keys, name, values]."""
    p, k, v = json_classes(inp if isinstance(inp, (dict, list)) else {})
    # the wrapper: {"name":"..","input":..} = 2 braces, 1 comma, 2 keys of 3 punctuation each and 2 quotes round the name
    p += 2 + 1 + 6 + 2
    k += len("name") + len("input")
    return [p, k, len(name) if isinstance(name, str) else 0, v]


# ---------------------------------------------------------------- extraction

def extract_session(lines, seen_ids=None):
    seen_ids = seen_ids if seen_ids is not None else set()
    msgs, order, results = {}, [], {}
    last_ts = last_user_ts = None
    human_turns = 0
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
        ts = T.parse_ts(d.get("timestamp", "")) if d.get("timestamp") else None
        m = d.get("message", {})
        if t == "assistant":
            mid = m.get("id") or d.get("uuid")
            if mid is None or mid in seen_ids or m.get("model") == "<synthetic>":
                continue
            u = m.get("usage") or {}
            st = msgs.get(mid)
            if st is None:
                st = {"first": ts, "calls": [], "think": 0, "textc": 0, "usage": None, "turn": human_turns,
                      "first_tool_ts": None, "last": ts}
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
                bt = b.get("type")
                if bt == "tool_use":
                    if st["first_tool_ts"] is None:
                        st["first_tool_ts"] = ts
                    st["calls"].append((b.get("id"), b.get("name"), ts, call_chars(b.get("name"), b.get("input"))))
                elif bt == "thinking":
                    st["think"] += 1
                elif bt == "text":
                    st["textc"] += len(b.get("text") or "")
        else:
            c = m.get("content")
            is_result = isinstance(c, list) and any(isinstance(b, dict) and b.get("type") == "tool_result" for b in c)
            if is_result:
                for b in c:
                    if isinstance(b, dict) and b.get("type") == "tool_result" and ts is not None:
                        results[b.get("tool_use_id")] = (ts, bool(b.get("is_error")))
            elif T._is_human_user(d) and ts is not None:
                human_turns += 1
            if ts is not None:
                last_user_ts = ts
                last_ts = max(last_ts, ts) if last_ts is not None else ts
    steps, prev_out = [], 0
    for mid in order:
        st = msgs[mid]
        u = st["usage"]
        if not u:
            continue
        n = int(u.get("input_tokens") or 0) + int(u.get("cache_creation_input_tokens") or 0)
        cr = int(u.get("cache_read_input_tokens") or 0)
        out = int(u.get("output_tokens") or 0)
        if n + cr == 0:
            continue
        calls = []
        for tid, name, tts, ch in st["calls"]:
            cat = category(name)
            res = results.get(tid)
            dur = err = None
            if res is not None and tts is not None and res[0] - tts >= 0:
                dur = round(res[0] - tts, 3)
                err = 1 if res[1] else 0
                if dur > WAIT_CAP_S:
                    dur = None
            calls.append([cat, dur, err] + ch)
        win = None
        if st["first_tool_ts"] is not None and st["last"] is not None:
            win = round(max(0.0, st["last"] - st["first_tool_ts"]), 3)
        steps.append({"n": n, "out": out, "prev_out": prev_out, "turn": st["turn"], "calls": calls,
                      "think": st["think"], "textc": st["textc"], "win": win})
        prev_out = out
    if not steps:
        return None
    seen_ids.update(order)
    return {"steps": steps, "human_turns": human_turns,
            "first_ts": min((msgs[m]["first"] for m in order if msgs[m]["first"] is not None), default=None),
            "last_ts": max((msgs[m]["last"] for m in order if msgs[m]["last"] is not None), default=None)}


def extract_transcripts(root, outdir):
    os.makedirs(outdir, exist_ok=True)
    seen = set()
    out = {c: open(os.path.join(outdir, "tools_%s.jsonl" % c), "w") for c in ("interactive", "unattended", "subagent")}
    counts = Counter()
    mains = list(T._iter_files(root, False))

    def first_ts(p):
        try:
            with open(p) as f:
                for l in f:
                    if '"timestamp"' in l:
                        try:
                            return T.parse_ts(json.loads(l).get("timestamp", "")) or 0
                        except Exception:
                            pass
        except OSError:
            pass
        return 0
    mains.sort(key=first_ts)
    for p in mains:
        with open(p) as f:
            rec = extract_session(f, seen)
        if rec is None:
            continue
        cls = T.classify(rec, False)
        rec.update({"class": cls, "sid": T.short_hash(os.path.splitext(os.path.basename(p))[0])})
        out[cls].write(json.dumps(rec, separators=(",", ":")) + "\n")
        counts[cls] += 1
    for p in T._iter_files(root, True):
        with open(p) as f:
            rec = extract_session(f, seen)
        if rec is None:
            continue
        rec.update({"class": "subagent", "sid": T.short_hash(p)})
        out["subagent"].write(json.dumps(rec, separators=(",", ":")) + "\n")
        counts["subagent"] += 1
    for f in out.values():
        f.close()
    return counts


def extract_headless(root, outdir):
    os.makedirs(outdir, exist_ok=True)
    n = 0
    with open(os.path.join(outdir, "tools_eda_headless.jsonl"), "w") as o:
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
                rec.update({"class": "eda_headless", "sid": T.short_hash(os.path.join(dp, f))})
                o.write(json.dumps(rec, separators=(",", ":")) + "\n")
                n += 1
    return n


# ---------------------------------------------------------------- aggregation

def calibrate_rho(recs):
    """Least-squares fit out = a + b * chars over steps that hold exactly ONE tool_use block and no thinking or text block
    (so `output_tokens` is the call and nothing else the transcript shows). b = tokens per character of the call JSON;
    a = fixed tokens per step that the characters do not explain (wrapper tokens, and any reasoning the transcript hides).
    Returns (a, b, n_steps); (None, None, n) when fewer than 200 steps qualify."""
    n = sx = sy = sxx = sxy = 0
    for rec in recs:
        for s in rec["steps"]:
            if len(s["calls"]) == 1 and not s["think"] and not s["textc"] and s["out"] > 0:
                x = sum(s["calls"][0][3:7])
                n += 1
                sx += x
                sy += s["out"]
                sxx += x * x
                sxy += x * s["out"]
    if n < 200:
        return None, None, n
    b = (n * sxy - sx * sy) / (n * sxx - sx * sx)
    return (sy - b * sx) / n, b, n


def _fit(vals):
    f = T.lognormal_fit(vals)
    return None if f is None else {"median": round(f["median"], 4), "sigma": round(f["sigma"], 4),
                                   "mean": round(f["mean"], 4), "n": f["n"]}


def aggregate_class(recs, rho, a0, tokens=True):
    rho = rho if tokens else None
    sess = len(recs)
    steps = [(r["sid"], s, r) for r in recs for s in r["steps"]]
    tool_steps = [(sid, s) for sid, s, _ in steps if s["calls"]]
    ncalls = [len(s["calls"]) for _, s in tool_steps]
    out = {"sessions": sess, "steps": len(steps), "tool_steps": len(tool_steps)}
    if any(r["first_ts"] for r in recs):     # published datasets carry no timestamps (INV-11)
        out["date_range"] = [T._date(min(r["first_ts"] for r in recs if r["first_ts"])),
                             T._date(max(r["last_ts"] for r in recs if r["last_ts"]))]
    out["tool_step_share"] = round(len(tool_steps) / max(1, len(steps)), 4)
    out["calls"] = sum(ncalls)
    # calls per step, per task (sub-agent / unattended / headless: a session; interactive: also per human turn)
    out["calls_per_tool_step"] = {"mean": round(sum(ncalls) / max(1, len(ncalls)), 4),
                                  "share": {"1": 0.0, "2": 0.0, "3": 0.0, "4+": 0.0}}
    cnt = Counter(min(4, n) for n in ncalls)
    for k in (1, 2, 3, 4):
        out["calls_per_tool_step"]["share"]["4+" if k == 4 else str(k)] = round(cnt[k] / max(1, len(ncalls)), 4)
    big = [n for n in ncalls if n >= 4]
    out["calls_per_tool_step"]["mean_of_4plus"] = round(sum(big) / len(big), 3) if big else None
    out["parallel_step_share"] = round(sum(1 for n in ncalls if n >= 2) / max(1, len(ncalls)), 4)
    out["calls_per_task"] = T.summarize([sum(len(s["calls"]) for s in r["steps"]) for r in recs], 1)
    # excluding sub-agent spawns: parallel tool calls proper
    nonag = [sum(1 for c in s["calls"] if c[0] != "sub_agent") for _, s in tool_steps]
    out["parallel_step_share_excluding_sub_agent_calls"] = round(
        sum(1 for n in nonag if n >= 2) / max(1, sum(1 for n in nonag if n >= 1)), 4)
    if recs and recs[0]["class"] == "interactive":
        per_turn = defaultdict(int)
        for r in recs:
            for s in r["steps"]:
                per_turn[(r["sid"], s["turn"])] += len(s["calls"])
        out["calls_per_human_turn"] = T.summarize(list(per_turn.values()), 1)
    # call size: characters per class, tokens estimated
    tot = [0, 0, 0, 0]
    percall = defaultdict(lambda: [0, 0, 0, 0, 0])
    toks, tok_share_of_out = [], []
    for sid, s in tool_steps:
        ch_step = 0
        for c in s["calls"]:
            ch = c[3:7]
            ch_step += sum(ch)
            for i in range(4):
                tot[i] += ch[i]
                percall[c[0]][i] += ch[i]
            percall[c[0]][4] += 1
            if rho:
                toks.append(sum(ch) * rho)
        if rho and s["out"] > 0:
            tok_share_of_out.append(min(1.0, ch_step * rho / s["out"]))
    allc = sum(tot) or 1
    out["call_char_share"] = {"punctuation": round(tot[0] / allc, 4), "keys": round(tot[1] / allc, 4),
                              "name": round(tot[2] / allc, 4), "values": round(tot[3] / allc, 4)}
    out["jumpable_share_of_call"] = round((tot[0] + tot[1]) / allc, 4)
    ncall = sum(ncalls) or 1
    if rho:
        out["jumpable_share_of_call_upper_bound"] = round((ncall * a0 + rho * (tot[0] + tot[1])) / (ncall * a0 + rho * allc), 4)
        out["jumpable_tokens_per_call_estimated"] = round(rho * (tot[0] + tot[1]) / ncall, 2)
        out["jumpable_tokens_over_step_output_tokens"] = round(
            rho * (tot[0] + tot[1]) / (sum(s["out"] for _, s in tool_steps) or 1), 4)
    out["call_tokens_estimated"] = dict(T.summarize(toks, 1), rho_tokens_per_char=round(rho, 4) if rho else None)
    out["call_tokens_fit"] = _fit(toks)
    out["call_share_of_step_output_estimated"] = T.summarize(tok_share_of_out, 3)
    sum_out = sum(s["out"] for _, s in tool_steps) or 1
    out["call_tokens_over_step_output_tokens"] = round(sum(toks) / sum_out, 4) if rho else None
    out["by_category_char_share"] = {}
    for cat in CATS:
        a = percall.get(cat)
        if a and a[4] >= 30:
            t = sum(a[:4]) or 1
            out["by_category_char_share"][cat] = {
                "calls": a[4], "jumpable_share": round((a[0] + a[1]) / t, 4),
                "mean_tokens_estimated": round(t / a[4] * rho, 2) if rho else None}
    # result tokens (prefill appended on resume), per call
    res_all, res_cat = [], defaultdict(list)
    for r in recs:
        ss = r["steps"]
        for i in range(1, len(ss)):
            p, s = ss[i - 1], ss[i]
            if not p["calls"] or s["turn"] != p["turn"]:
                continue
            g = s["n"] - p["out"]
            if g <= 0:
                continue
            per = g / len(p["calls"])
            res_all.append((per, r["sid"]))
            if len(p["calls"]) == 1:
                res_cat[p["calls"][0][0]].append(g)
    out["result_tokens_per_call"] = T.summarize([v for v, _ in res_all], 1)
    out["result_tokens_fit"] = _fit([v for v, _ in res_all])
    out["result_tokens_by_category"] = {c: dict(T.summarize(v, 1), fit=_fit(v)) for c, v in res_cat.items() if len(v) >= 30}
    out["result_tokens_histogram"] = T.histogram(res_all, T.LOG_EDGES)
    # durations by category
    dur, dur_sess = defaultdict(list), defaultdict(set)
    for r in recs:
        for s in r["steps"]:
            for c in s["calls"]:
                if c[1] is not None and c[0] != "human":
                    dur[c[0]].append(c[1])
                    dur_sess[c[0]].add(r["sid"])
    out["duration_s_by_category"], total_calls = {}, sum(len(v) for k, v in dur.items() if k != "sub_agent")
    for cat in CATS:
        v = dur.get(cat)
        if v and len(dur_sess[cat]) >= MIN_SESSIONS:
            out["duration_s_by_category"][cat] = dict(T.summarize(v, 3), sessions=len(dur_sess[cat]), fit=_fit(v),
                                                      robust_sigma=round(T.robust_sigma(v) or 0, 3) or None,
                                                      call_share=round(len(v) / max(1, sum(len(x) for x in dur.values())), 4))
    out["duration_s_by_category_note"] = "sub_agent durations are sub-agent run times, kept apart from tool execution"
    out["duration_s_nonagent_all"] = T.summarize([x for k, v in dur.items() if k != "sub_agent" for x in v], 3)
    # sum vs max of a multi-call step: how much a serial executor would add, from the measured durations
    ratios = []
    for r in recs:
        for s in r["steps"]:
            d = [c[1] for c in s["calls"] if c[1] is not None and c[0] not in ("sub_agent", "human")]
            if len(d) >= 2 and max(d) > 0:
                ratios.append(sum(d) / max(d))
    out["serial_over_parallel_wait_ratio_multi_call_steps"] = dict(T.summarize(ratios, 3))
    # window
    w1 = [s["win"] for _, s in tool_steps if s["win"] is not None and len(s["calls"]) == 1]
    w2 = [s["win"] for _, s in tool_steps if s["win"] is not None and len(s["calls"]) >= 2]
    out["window_s"] = {"one_call": T.summarize(w1, 3), "two_or_more_calls": T.summarize(w2, 3)}
    # errors and retries
    err, calls_with_status, retry_hit, err_steps = Counter(), Counter(), 0, 0
    for r in recs:
        ss = r["steps"]
        for i, s in enumerate(ss):
            for c in s["calls"]:
                if c[2] is not None and c[0] != "human":
                    calls_with_status[c[0]] += 1
                    err[c[0]] += c[2]
            bad = {c[0] for c in s["calls"] if c[2]}
            if bad:
                err_steps += 1
                if i + 1 < len(ss) and ss[i + 1]["calls"] and ss[i + 1]["calls"][0][0] in bad:
                    retry_hit += 1
    tc = sum(calls_with_status.values()) or 1
    out["errors"] = {"error_share_of_calls": round(sum(err.values()) / tc, 4),
                     "by_category": {c: round(err[c] / calls_with_status[c], 4) for c in CATS if calls_with_status[c] >= 30},
                     "steps_with_an_error": err_steps,
                     "retry_share_of_error_steps": round(retry_hit / err_steps, 4) if err_steps else None}
    # step model time and tool-call decode
    return out


def fit_block(a):
    """The `tool_calls` fit parameters the simulator's ToolModel reads (keys documented in disagg_sim.toolcalls)."""
    cats = {}
    for c, d in a["duration_s_by_category"].items():
        if c == "sub_agent" or not d.get("fit"):
            continue
        cats[c] = {"call_share": d["call_share"], "median_s": d["fit"]["median"], "sigma": d["fit"]["sigma"],
                   "mean_s": d["fit"]["mean"]}
    s = sum(v["call_share"] for v in cats.values()) or 1.0
    for v in cats.values():
        v["call_share"] = round(v["call_share"] / s, 4)
    sh = a["calls_per_tool_step"]["share"]
    return {"p_tool_step": a["tool_step_share"],
            "calls_per_step": {"1": sh["1"], "2": sh["2"], "3": sh["3"], "4+": sh["4+"],
                               "mean_of_4plus": a["calls_per_tool_step"]["mean_of_4plus"]},
            "call_tokens": a["call_tokens_fit"], "call_char_share": a["call_char_share"],
            "jumpable_share": a["jumpable_share_of_call"],
            "jumpable_share_upper_bound": a.get("jumpable_share_of_call_upper_bound"), "result_tokens": a["result_tokens_fit"],
            "categories": cats, "error_share_of_calls": a["errors"]["error_share_of_calls"]}


def load(path):
    return [json.loads(l) for l in open(path) if l.strip()]


def aggregate_all(extract_dir):
    classes = {}
    allrecs = {}
    for cls in ("interactive", "unattended", "subagent", "eda_headless"):
        p = os.path.join(extract_dir, "tools_%s.jsonl" % cls)
        if os.path.exists(p):
            allrecs[cls] = load(p)
    pool = [r for rs in allrecs.values() for r in rs]
    a0, rho, n_cal = calibrate_rho(pool)
    res = {"method": {
        "source": "the author's own agent sessions (coding and hardware-design agents)",
        "rung": "R1: measured from the provider's transcripts; call tokens estimated from characters (see rho)",
        "rho_tokens_per_char": rho, "fixed_tokens_per_step": a0, "rho_calibration_steps": n_cal,
        "note": "call tokens = characters of the call JSON x rho, rho from a least-squares fit out = a + rho x chars over steps "
                "holding exactly one tool_use block and nothing else; a = fixed tokens per step the characters do not explain. "
                "Character shares are exact; token figures are estimates. eda_headless token figures are left out: its stream "
                "output_tokens are not final counts."},
        "classes": {}, "fit_params": {}}
    for cls, recs in allrecs.items():
        if len(recs) < MIN_SESSIONS:
            continue
        a = aggregate_class(recs, rho, a0, tokens=cls != "eda_headless")
        res["classes"][cls] = a
        res["fit_params"][cls] = {"tool_calls": fit_block(a)}
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract")
    e.add_argument("--transcripts")
    e.add_argument("--headless")
    e.add_argument("--out", required=True)
    a = sub.add_parser("aggregate")
    a.add_argument("--extracts", required=True)
    a.add_argument("--out", required=True)
    args = ap.parse_args()
    if args.cmd == "extract":
        if args.transcripts:
            print(dict(extract_transcripts(args.transcripts, args.out)))
        if args.headless:
            print({"eda_headless": extract_headless(args.headless, args.out)})
    else:
        res = aggregate_all(args.extracts)
        with open(args.out, "w") as f:
            json.dump(res, f, indent=1, sort_keys=True)
            f.write("\n")
        print({k: v["sessions"] for k, v in res["classes"].items()})


if __name__ == "__main__":
    sys.exit(main())
