#!/usr/bin/env python3
"""Closed-loop agent-session load generator for an OpenAI-compatible server (vLLM) (INV-04).

Sessions come from model/agent_traces.py, with parameters from the INV-03 fit (results/investigation/
inv03_trace_stats.json, key fit_params). Each session is a thread of steps: send the whole context (a shared system
prefix, then the history, then the step's new input), stream the reply, sleep for the tool wait, repeat. Concurrency
is the number of session threads working through a queue of sessions (closed loop).

Lengths are scaled down by one factor (all token counts of the fit: system, user, growth, outputs) so a typical
session fits the model's context; the factor is recorded. Tool waits are not scaled but are capped (heavy tail);
both are recorded. Standard library only (http.client, threads), no vLLM import.
"""
import http.client
import json
import math
import os
import random
import statistics
import sys
import threading
import time
from dataclasses import fields, replace
from urllib.parse import urlparse

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "model"))
import agent_traces  # noqa: E402  (read only; owned by another lane)

STATS = os.path.join(ROOT, "results", "investigation", "inv03_trace_stats.json")


def load_fit(cls="interactive", path=STATS):
    with open(path) as f:
        return json.load(f)["fit_params"][cls]["params"]


def scaled_params(fit, max_model_len, context_fraction=0.6, max_steps=None, max_output=None):
    """TraceParams from a fit, with token counts scaled by one factor s <= 1 so the expected end-of-session context
    (system + user + steps_mean x (growth + mean output)) is context_fraction of max_model_len.
    Returns (TraceParams, info) with info recording s and the original and scaled values."""
    names = {f.name for f in fields(agent_traces.TraceParams)}
    base = {k: (tuple(v) if isinstance(v, list) else v) for k, v in fit.items() if k in names}
    p = agent_traces.TraceParams(**{**agent_traces.TraceParams().__dict__, **base})
    mean_out = p.p_short * (sum(p.short_out) / 2) + (1 - p.p_short) * p.long_out_mean
    end_ctx = p.system_tokens + p.tool_def_tokens + p.user_tokens + p.steps_mean * (p.growth_mean + mean_out)
    s = min(1.0, context_fraction * max_model_len / end_ctx)

    def sc(x):
        return max(1, int(round(x * s)))
    q = replace(p, system_tokens=sc(p.system_tokens), tool_def_tokens=sc(p.tool_def_tokens) if p.tool_def_tokens else 0,
                user_tokens=sc(p.user_tokens), growth_mean=max(1.0, p.growth_mean * s),
                short_out=(sc(p.short_out[0]), max(sc(p.short_out[0]), sc(p.short_out[1]))),
                long_out_mean=max(1.0, p.long_out_mean * s), fanout_prob=0.0,
                max_context=max_model_len - 64)
    if max_steps:
        q = replace(q, steps_max=min(q.steps_max, max_steps), steps_mean=min(q.steps_mean, max_steps / 2.0))
    if max_output:
        q = replace(q, short_out=(min(q.short_out[0], max_output), min(q.short_out[1], max_output)),
                    long_out_mean=min(q.long_out_mean, max_output / 2.0))
    info = {"scale": round(s, 5), "context_fraction": context_fraction, "max_model_len": max_model_len,
            "fit": {k: (list(v) if isinstance(v, tuple) else v) for k, v in p.__dict__.items()},
            "scaled": {k: (list(v) if isinstance(v, tuple) else v) for k, v in q.__dict__.items()},
            "max_steps": max_steps, "max_output": max_output, "fan_out": "off (sub-agent tasks are not replayed)"}
    return q, info


def build_sessions(p, n, seed):
    tasks = [t for t in agent_traces.generate(p, n * 2 + 4, seed) if t["parent"] is None][:n]
    return tasks


def summarise_sessions(sessions, wait_cap_s):
    steps = [s for t in sessions for s in t["steps"]]
    if not steps:
        return {}
    later = [s for t in sessions for s in t["steps"][1:]]
    return {"sessions": len(sessions), "steps": len(steps), "steps_per_session": len(steps) / len(sessions),
            "system_tokens": sessions[0]["shared_prefix_tokens"],
            "first_input_tokens": statistics.mean(t["steps"][0]["new_input_tokens"] for t in sessions),
            "new_input_per_later_step": statistics.mean(s["new_input_tokens"] for s in later) if later else None,
            "output_per_step": statistics.mean(s["output_tokens"] for s in steps),
            "tool_wait_ms_mean_capped": statistics.mean(min(s["tool_wait_ms"], wait_cap_s * 1000) for s in steps),
            "structured_share": statistics.mean(1.0 if s["structured"] else 0.0 for s in steps)}


# --------------------------------------------------------------------------------------------- token source
# Prompt generator versions (recorded in env.json as "prompt_generator"; a results zip without the field is version 1):
#   1  legacy, the generator of the 4 Dec 2026 Colab L4 run: text from a 45-word list in four fixed line templates.
#   2  seeded lexicon of 3000 pseudo-words with a Zipf rank distribution, lines of prose, log, code and key-value kinds,
#      numbers and identifiers drawn from wide ranges; never doubles a text to reach a length (INV-04b, 4 Dec 2026).
PROMPT_GENERATOR_VERSION = 2
PROMPT_GENERATORS = (1, 2)
_WORDS = ("read file path config build test run error warning result status ok retry output line total value key "
          "name index list item count start end begin commit diff patch update check pass fail module function").split()
_FUNCTION_WORDS = ("the of and to in is for that with on as are was this by from or an be at not it if which when all "
                   "has have but can will no one more their there each than into then also only").split()
_SYLLABLES = [c + v for c in "bcdfghklmnprstvwz" for v in "aeiou"] + list("aeiou")
_LEXICON_SIZE = 3000


def _corpus(seed, n_words):
    """Version 1 text. Synthetic tool-output-like text: repeated keys, paths, counters. Not real agent output."""
    r = random.Random(seed)
    out = []
    while len(out) < n_words:
        k = r.randrange(4)
        if k == 0:
            out += ['{"file":', '"src/%s_%d.py",' % (r.choice(_WORDS), r.randrange(40)), '"lines":', str(r.randrange(900)) + "}"]
        elif k == 1:
            out += ["[%05d]" % r.randrange(99999), r.choice(_WORDS).upper() + ":", r.choice(_WORDS), r.choice(_WORDS)]
        elif k == 2:
            out += ["def", r.choice(_WORDS) + "_" + r.choice(_WORDS) + "(self,", "x):", "return", r.choice(_WORDS)]
        else:
            out += [r.choice(_WORDS) for _ in range(r.randrange(4, 12))]
    return " ".join(out[:n_words])


_LEXICON_CACHE = {}


def _lexicon():
    """The fixed pseudo-word list of version 2: function words first (the most frequent ranks), then words made of 1 to 4
    syllables. The same list for every prompt and every run, so the vocabulary is shared the way a language's is."""
    if "w" not in _LEXICON_CACHE:
        r = random.Random("lexicon-v2")
        words, seen = list(_FUNCTION_WORDS), set(_FUNCTION_WORDS)
        while len(words) < _LEXICON_SIZE:
            w = "".join(r.choice(_SYLLABLES) for _ in range(r.choice((1, 2, 2, 3, 3, 4))))
            if w not in seen:
                seen.add(w)
                words.append(w)
        cum, tot = [], 0.0
        for rank in range(1, len(words) + 1):
            tot += 1.0 / rank ** 1.0                 # Zipf-like rank weights
            cum.append(tot)
        _LEXICON_CACHE["w"], _LEXICON_CACHE["cum"] = words, cum
    return _LEXICON_CACHE["w"], _LEXICON_CACHE["cum"]


def _corpus_v2(seed, n_words):
    """Version 2 text: n_words whitespace-separated words of tool-output-like lines (prose, log, code, key-value) drawn from
    the seeded lexicon with a Zipf rank distribution. Not real agent output; its repeated-n-gram share is bounded by a test
    against real files (test_v2_prompts_are_no_more_repetitive_than_real_files)."""
    import bisect
    words, cum = _lexicon()
    r = random.Random(seed)

    def w():
        return words[min(bisect.bisect_left(cum, r.random() * cum[-1]), len(words) - 1)]

    pool = []                                        # names recur within one text, as identifiers do in code and logs

    def ident():
        if pool and r.random() < 0.6:
            return r.choice(pool)
        pool.append("_".join(w() for _ in range(r.randrange(1, 4))))
        return pool[-1]
    out = []
    while len(out) < n_words:
        k = r.randrange(4)
        if k == 0:
            out += [w() for _ in range(r.randrange(6, 16))]
        elif k == 1:
            out += ["[%02d:%02d:%02d]" % (r.randrange(24), r.randrange(60), r.randrange(60)), r.choice(("INFO", "WARN", "DEBUG", "ERROR")),
                    ident() + ":"] + [w() for _ in range(r.randrange(3, 9))]
        elif k == 2:
            out += ["def", ident() + "(" + ", ".join(w() for _ in range(r.randrange(0, 4))) + "):", "return", ident() + "(" + w() + ")"]
        else:
            out += [ident(), "=", str(r.randrange(10 ** r.randrange(1, 7))), "#", w(), w()]
    return " ".join(out[:n_words])


def repeated_ngram_share(ids, n=4):
    """Share of the n-gram positions of ids whose n-gram has already occurred earlier in ids: what an n-gram (prompt
    lookup) drafter can match. 0.0 for text with no repeats, near 1.0 for a text repeated end to end."""
    seen, rep, tot = set(), 0, 0
    for i in range(len(ids) - n + 1):
        g = tuple(ids[i:i + n])
        tot += 1
        if g in seen:
            rep += 1
        else:
            seen.add(g)
    return rep / tot if tot else 0.0


def output_stats(prompt_ids, out_ids, n=4):
    """Repetition of one output, as a prompt-lookup drafter sees it (INV-22b). Over the n-gram windows of `out_ids`:
    `self_share` is the share whose window occurred earlier in the same output (the model repeating itself), `context_share` the
    share whose window occurs in the prompt (the model echoing its context) and `lookup_share` the share that occurs in the prompt
    or earlier in the output (what a lookup over the whole context can match). Windows are positions, not distinct n-grams;
    None for an output shorter than n tokens."""
    k = len(out_ids) - n + 1
    if k <= 0:
        return {"windows": 0, "self_share": None, "context_share": None, "lookup_share": None}
    ctx = {tuple(prompt_ids[i:i + n]) for i in range(len(prompt_ids) - n + 1)}
    seen, s_, c_, l_ = set(), 0, 0, 0
    for i in range(k):
        g = tuple(out_ids[i:i + n])
        a, b = g in seen, g in ctx
        s_, c_, l_ = s_ + a, c_ + b, l_ + (a or b)
        seen.add(g)
    return {"windows": k, "self_share": s_ / k, "context_share": c_ / k, "lookup_share": l_ / k}


def output_repetition(records):
    """Run-level summary of the per-request `out_stats` (window-weighted), or None when no request carries them."""
    rs = [r for r in records if r.get("ok") and r.get("out_stats") and r["out_stats"]["windows"]]
    if not rs:
        return None
    w = sum(r["out_stats"]["windows"] for r in rs)
    wm = lambda key: sum(r["out_stats"][key] * r["out_stats"]["windows"] for r in rs) / w
    ok = [r for r in records if r.get("ok")]
    return {"requests": len(ok), "requests_with_windows": len(rs), "windows": w, "self_share": wm("self_share"),
            "context_share": wm("context_share"), "lookup_share": wm("lookup_share"),
            "requests_stopped_before_planned_length": sum(1 for r in ok if r["n_out"] < r["planned_out"]),
            "mean_output_tokens": statistics.mean(r["n_out"] for r in ok),
            "method": "4-token windows of each output: share seen earlier in the same output (self), in the prompt (context), either (lookup); "
                      "window-weighted over requests; outputs in runs/<run>_outputs.json"}


class TokenSource:
    """Token ids for prompts. With a tokenizer, ids of synthetic tool-output-like text (version 2 by default; version 1 is
    kept to reproduce the 4 Dec 2026 run, see PROMPT_GENERATOR_VERSION); without one (tests), seeded random ids."""

    def __init__(self, tokenizer=None, seed=0, vocab=30000, generator=PROMPT_GENERATOR_VERSION):
        if generator not in PROMPT_GENERATORS:
            raise ValueError("prompt generator must be one of %s, got %r" % (PROMPT_GENERATORS, generator))
        self.tok, self.vocab, self.generator = tokenizer, vocab, generator
        self.seed = seed
        self._cache = {}

    def ids(self, key, n):
        """n token ids determined by (key). Same key and n: same ids (the shared system prefix relies on it)."""
        if n <= 0:
            return []
        r = random.Random("%s/%s" % (self.seed, key))
        if self.tok is None:
            return [r.randrange(1000, self.vocab) for _ in range(n)]
        if self.generator == 1:                      # legacy: the whole text is generated at once (doubling kept as it was)
            text = _corpus(r.random(), max(64, n))
            ids = self.tok.encode(text, add_special_tokens=False)
            while len(ids) < n:
                ids = ids + ids
            return ids[:n]
        # Version 2: generate fresh text (a new seed per round) until there are n tokens; nothing is repeated to fill.
        ids, n_words = [], max(32, n // 2)
        while len(ids) < n:
            ids = ids + self.tok.encode(" " + _corpus_v2(r.random(), n_words), add_special_tokens=False)
        return ids[:n]


# --------------------------------------------------------------------------------------------- HTTP
class Client:
    def __init__(self, url, model, timeout=600):
        u = urlparse(url)
        self.host, self.port, self.model, self.timeout = u.hostname, u.port or 80, model, timeout
        self.structured_field = None       # set by probe or by the caller

    def get(self, path, timeout=10):
        c = http.client.HTTPConnection(self.host, self.port, timeout=timeout)
        c.request("GET", path)
        r = c.getresponse()
        body = r.read().decode("utf-8", "replace")
        c.close()
        return r.status, body

    def complete(self, prompt_ids, max_tokens, min_tokens=None, extra=None):
        """Stream one completion. Returns a dict: ok, t_send, t_first, t_last (monotonic), n_out, n_prompt,
        out_ids (token ids if the server returned them, else None), error."""
        # Fields: min_tokens, ignore_eos, return_tokens_as_token_ids ("token_id:N" strings with logprobs), structured_outputs
        # verified in the 0.34 docs. A token-id list as `prompt` and stream_options.include_usage: unverified in those docs
        # (standard OpenAI API; a failure shows as HTTP 400 in the run's errors).
        body = {"model": self.model, "prompt": prompt_ids, "max_tokens": max_tokens, "temperature": 0.0, "stream": True,
                "stream_options": {"include_usage": True}, "logprobs": 0, "return_tokens_as_token_ids": True}
        if min_tokens:
            body.update({"min_tokens": min_tokens, "ignore_eos": True})
        body.update(extra or {})
        res = {"ok": False, "t_send": time.monotonic(), "t_first": None, "t_last": None, "n_out": 0, "n_prompt": None,
               "out_ids": [], "error": None}
        try:
            c = http.client.HTTPConnection(self.host, self.port, timeout=self.timeout)
            c.request("POST", "/v1/completions", json.dumps(body), {"Content-Type": "application/json"})
            r = c.getresponse()
            if r.status != 200:
                res["error"] = "HTTP %d: %s" % (r.status, r.read(300).decode("utf-8", "replace"))
                c.close()
                return res
            n_chunks = 0
            while True:
                line = r.readline()
                if not line:
                    break
                line = line.strip()
                if not line.startswith(b"data:"):
                    continue
                data = line[5:].strip()
                if data == b"[DONE]":
                    break
                d = json.loads(data)
                if d.get("usage"):
                    res["n_out"] = d["usage"].get("completion_tokens", 0)
                    res["n_prompt"] = d["usage"].get("prompt_tokens")
                for ch in d.get("choices", []):
                    if ch.get("text") or (ch.get("logprobs") or {}).get("tokens"):
                        now = time.monotonic()
                        if res["t_first"] is None:
                            res["t_first"] = now
                        res["t_last"] = now
                        n_chunks += 1
                    toks = (ch.get("logprobs") or {}).get("tokens") or []
                    for t in toks:
                        if isinstance(t, str) and t.startswith("token_id:"):
                            res["out_ids"].append(int(t[9:]))
            c.close()
            if not res["n_out"]:
                res["n_out"] = len(res["out_ids"]) or n_chunks
            if len(res["out_ids"]) != res["n_out"]:
                res["out_ids"] = None
            res["ok"] = res["t_first"] is not None
            if not res["ok"]:
                res["error"] = "no tokens"
        except Exception as e:                      # connection reset, timeout, bad JSON: counted, not hidden
            res["error"] = "%s: %s" % (type(e).__name__, e)
        return res

    def probe_structured(self, schema, order):
        """Find which request field the server accepts for JSON-schema decoding. Returns the field or None."""
        from common import structured_body
        for f in order:
            r = self.complete([1000, 1001, 1002], 8, extra=structured_body(f, schema))
            if r["ok"]:
                self.structured_field = f
                return f
        return None


# --------------------------------------------------------------------------------------------- replay
def run_session(client, tok, task, sid, max_model_len, wait_cap_s, structured_on, schema, stop, max_steps=None,
                sleep=time.sleep, natural_stop=False, keep_stats=False):
    """Replay one session. Returns (records, info). Context growth uses the model's real output tokens when the
    server returns them, stand-in ids otherwise (history_mode records which). Defaults: every output is forced to its planned length
    (min_tokens with ignore_eos). natural_stop=True leaves the model free to stop earlier (max_tokens is still the planned length);
    keep_stats=True adds each request's output repetition shares (`out_stats`)."""
    from common import structured_body
    ctx = tok.ids("system", task["shared_prefix_tokens"])
    recs, history_mode = [], "server_tokens"
    steps = task["steps"][:max_steps] if max_steps else task["steps"]
    for k, st in enumerate(steps):
        if stop.is_set():
            break
        prompt = ctx + tok.ids("s%d-in%d" % (sid, k), st["new_input_tokens"])
        out_n = st["output_tokens"]
        if len(prompt) + out_n >= max_model_len:
            recs.append({"session": sid, "step": k, "truncated": True})
            break
        use_struct = structured_on and st["structured"]
        if use_struct:
            r = client.complete(prompt, out_n, extra=structured_body(client.structured_field, schema))
        else:
            r = client.complete(prompt, out_n, min_tokens=None if natural_stop else out_n)
        r.update({"session": sid, "step": k, "structured": bool(use_struct), "prompt_len": len(prompt),
                  "planned_out": out_n, "reuse_planned": st["prefix_reused_tokens"]})
        if keep_stats and r["ok"] and r["out_ids"]:
            r["out_stats"] = output_stats(prompt, r["out_ids"])
        recs.append(r)
        if not r["ok"]:
            break
        if r["out_ids"] is not None:
            ctx = prompt + r["out_ids"]
        else:
            history_mode = "stand_in_tokens"
            ctx = prompt + tok.ids("s%d-out%d" % (sid, k), r["n_out"])
        if st["tool_wait_ms"] > 0 and k < len(steps) - 1:
            sleep(min(st["tool_wait_ms"], wait_cap_s * 1000) / 1000.0)
    return recs, history_mode


def run_load(client, tok, sessions, concurrency, max_model_len, wait_cap_s, structured_on=False, schema=None,
             sid0=0, max_steps=None, deadline_s=None, natural_stop=False, keep_stats=False):
    """Closed loop: `concurrency` threads take sessions from a queue until it is empty (or deadline_s passes).
    Returns dict with t_start, t_end (monotonic), records, sessions_done, history_mode."""
    queue = list(enumerate(sessions, start=sid0))
    lock = threading.Lock()
    stop = threading.Event()
    recs, done, modes = [], [0], set()

    def worker():
        while not stop.is_set():
            with lock:
                if not queue:
                    return
                sid, task = queue.pop(0)
            try:
                rr, mode = run_session(client, tok, task, sid, max_model_len, wait_cap_s, structured_on, schema, stop,
                                       max_steps, natural_stop=natural_stop, keep_stats=keep_stats)
            except Exception as e:              # a dead worker thread used to vanish silently (Colab smoke, 4 Dec 2026)
                import traceback
                tb = traceback.format_exc()
                print("load generator: session %d raised %s: %s\n%s" % (sid, type(e).__name__, e, tb), flush=True)
                rr, mode = [{"session": sid, "step": -1, "ok": False,
                             "error": "worker exception %s: %s" % (type(e).__name__, e), "traceback": tb[-2000:]}], None
            with lock:
                recs.extend(rr)
                if mode is not None:
                    modes.add(mode)
                if rr and all(x.get("ok", False) or x.get("truncated") for x in rr):
                    done[0] += 1
    t0 = time.monotonic()
    threads = [threading.Thread(target=worker, daemon=True) for _ in range(concurrency)]
    for t in threads:
        t.start()
    while any(t.is_alive() for t in threads):
        if deadline_s and time.monotonic() - t0 > deadline_s:
            stop.set()
        time.sleep(0.05)
    t1 = time.monotonic()
    return {"t_start": t0, "t_end": t1, "records": recs, "sessions_done": done[0],
            "history_mode": sorted(modes)[0] if len(modes) == 1 else "mixed" if modes else None}


def pct(xs, q):
    if not xs:
        return None
    xs = sorted(xs)
    k = (len(xs) - 1) * q / 100.0
    lo, hi = int(math.floor(k)), int(math.ceil(k))
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def latency_summary(records):
    ok = [r for r in records if r.get("ok")]
    ttft = [r["t_first"] - r["t_send"] for r in ok]
    tpot = [(r["t_last"] - r["t_first"]) / (r["n_out"] - 1) for r in ok if r["n_out"] > 1 and r["t_last"] > r["t_first"]]
    per_user = [1.0 / x for x in tpot if x > 0]
    # Session (task) latency, INV-06: from a session's first request sent to its last token, tool waits included.
    by_session = {}
    for r in ok:
        by_session.setdefault(r.get("session"), []).append(r)
    sess = [max(x["t_last"] for x in rs) - min(x["t_send"] for x in rs) for k, rs in by_session.items() if k is not None]
    return {"requests_ok": len(ok), "requests_failed": sum(1 for r in records if r.get("ok") is False),
            "truncated_steps": sum(1 for r in records if r.get("truncated")),
            "output_tokens": sum(r["n_out"] for r in ok), "prompt_tokens": sum((r["n_prompt"] or r["prompt_len"]) for r in ok),
            "ttft_s": {"p50": pct(ttft, 50), "p95": pct(ttft, 95), "mean": statistics.mean(ttft) if ttft else None},
            "tpot_s": {"p50": pct(tpot, 50), "p95": pct(tpot, 95), "mean": statistics.mean(tpot) if tpot else None},
            "tokens_per_s_per_user_mean": statistics.mean(per_user) if per_user else None,
            "session_latency_s": {"p50": pct(sess, 50), "p95": pct(sess, 95), "mean": statistics.mean(sess) if sess else None,
                                  "n": len(sess)},
            "errors": sorted({r["error"][:120] for r in records if r.get("error")})[:5]}
