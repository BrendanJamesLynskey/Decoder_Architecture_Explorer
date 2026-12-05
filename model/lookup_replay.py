#!/usr/bin/env python3
"""INV-22c: prompt-lookup (n-gram) drafting replayed on recorded agent text, aggregates only.

The INV-11 public trajectory datasets hold real model-generated assistant turns with their full context. For each assistant turn
this module computes, on the token stream (one open tokenizer, as INV-11), the three repetition shares the GPU harness reports for
its outputs (`scripts/gpu_power/loadgen.output_stats`: self, context, lookup; 4-token windows) and replays an n-gram drafter of the
vLLM kind over the turn's recorded tokens to get the acceptance a lookup drafter would have had on that exact text.

    python3 -I model/lookup_replay.py run --datasets nebius_swe_agent=FILE,smith_tool=FILE,openhands=FILE --tokenizer tokenizer.json \
            --n 1500 --seed 0 --extracts DIR --out results/investigation/inv22c_replay.json

The drafter (`replay_turn`): at each decoding step the draft is the (up to) `gamma` tokens that followed the earlier occurrence of
the longest matching suffix of the context (n from `nmax` down to `nmin`), the occurrence being the MOST RECENT one ("recent") or
the EARLIEST one ("earliest"; a sensitivity, because the rule of the serving engine's version is not checked here). The draft is
accepted while it equals the recorded next tokens; the step emits the accepted tokens plus one. A step with no match is a plain
step of one token. The first token of a turn is a plain step (the prefill step). The drafter reads only tokens before the position
it drafts for. This is exact replay on recorded text, not a model: under the serving model's own sampling the text, and so the
acceptance, would differ. Chat-template and tool-definition tokens are not in the stream (they are not in the datasets' text).

Context of a turn = every message before it (system, user, tool results, earlier assistant turns, calls serialised as in INV-11).
Only numbers are written; downloaded files are parsed, never executed, and no text is kept.
"""
import argparse
import json
import os
import random
import re
import statistics
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import public_trace_stats as P  # noqa: E402

N_GRAM = 4                  # window of the repetition shares and of the repeated-n-gram share (loadgen.repeated_ngram_share)
GAMMA, NMIN, NMAX = 4, 2, 4  # scripts/gpu_power/common.server_cmd: num_speculative_tokens 4, prompt_lookup_min 2, prompt_lookup_max 4
LOOP_N = (4, 8, 16)         # a turn "loops" when one 4-gram occurs at least this many times in its output
FOLDS = 5
RULES = ("recent", "earliest")
FENCE = re.compile(r"```(?:[a-zA-Z]*)\n(.*?)\n?```", re.S)
KEYS = ("turns", "tokens", "windows", "self", "context", "lookup", "steps", "plain_steps", "draft_steps", "drafted", "accepted",
        "p0", "p1", "p2", "p3")


# ---------------------------------------------------------------- messages to token segments

def segments(kind, m):
    """[(segment kind, text)] of one normalised message: 'text' for prose, 'call' for a tool call. A message that is not an
    assistant turn is one 'ctx' segment."""
    if m["role"] != "assistant":
        return [("ctx", m["text"] or "")]
    text = m["text"] or ""
    if kind == "nebius_swe_agent":                       # the command is the last fenced block, inside the text
        spans = [x.span() for x in FENCE.finditer(text)]
        if spans:
            a, b = spans[-1]
            return [("text", text[:a]), ("call", text[a:b]), ("text", text[b:])]
        return [("text", text)]
    out = [("text", text)]
    for name, args in m["calls"]:
        out.append(("call", json.dumps({"name": name, "input": args}, ensure_ascii=False, separators=(",", ":"))))
    return out


# ---------------------------------------------------------------- the stream, its n-gram index and the drafter

class Stream:
    """Token stream of one trajectory with the indexes the replay needs. Tokens are appended as messages arrive."""

    def __init__(self):
        self.t = []                                  # token ids
        self.seen4 = set()                           # 4-grams fully inside the stream (for the context share)
        self.rep4 = 0                                # positions whose 4-gram occurred earlier in the stream
        self.pos4 = 0
        self.idx = {r: {n: {} for n in range(NMIN, NMAX + 1)} for r in RULES}   # gram -> end index (recent: latest, earliest: first)
        self.ip = {r: 0 for r in RULES}              # per rule: grams ending at index < ip are in that rule's idx

    def extend(self, ids):
        t = self.t
        for x in ids:
            t.append(x)
            if len(t) >= N_GRAM:
                g = tuple(t[-N_GRAM:])
                self.pos4 += 1
                if g in self.seen4:
                    self.rep4 += 1
                else:
                    self.seen4.add(g)

    def index_to(self, rule, upto):
        """Index, for `rule`, every gram ending before `upto` (each rule has its own position, so one rule's replay of a turn never
        leaves later tokens of that turn in another rule's index)."""
        t, ip, idx = self.t, self.ip[rule], self.idx[rule]
        while ip < upto:
            for n in range(NMIN, NMAX + 1):
                if ip - n + 1 >= 0:
                    g = tuple(t[ip - n + 1:ip + 1])
                    if rule == "recent":
                        idx[n][g] = ip
                    else:
                        idx[n].setdefault(g, ip)
            ip += 1
        self.ip[rule] = ip

    def propose(self, pos, rule, gamma=GAMMA):
        """Draft for the token at index `pos` (context t[:pos]): tokens after the earlier occurrence of the longest matching
        suffix, limited to tokens already generated. Empty when no suffix of NMIN..NMAX tokens occurred earlier."""
        self.index_to(rule, pos - 1)                       # grams ending at pos-2 or earlier: the suffix itself is never its own match
        t = self.t
        for n in range(NMAX, NMIN - 1, -1):
            if pos < n:
                continue
            e = self.idx[rule][n].get(tuple(t[pos - n:pos]))
            if e is not None:
                return t[e + 1:min(e + 1 + gamma, pos)]
        return []


def zero():
    return {k: 0 for k in KEYS}


def replay_turn(stream, a, owner, rule, ttype, cells):
    """Replay the drafter over the turn tokens stream.t[a:a+len(owner)] (already appended; drafting reads only t[:pos]). Every
    step is counted in the cell of the segment of the token it starts at; the prefill step (first token) is a plain step."""
    t, end = stream.t, a + len(owner)

    def cell(seg):
        return cells.setdefault((ttype, seg, rule), zero())
    c = cell(owner[0])
    c["steps"] += 1
    c["plain_steps"] += 1
    pos = a + 1
    while pos < end:
        d = stream.propose(pos, rule)
        c = cell(owner[pos - a])
        c["steps"] += 1
        if not d:
            c["plain_steps"] += 1
            pos += 1
            continue
        k = 0
        while k < len(d) and pos + k < end and d[k] == t[pos + k]:
            k += 1
        c["draft_steps"] += 1
        c["drafted"] += len(d)
        c["accepted"] += k
        for j in range(k):
            c["p%d" % j] += 1
        pos += min(k + 1, end - pos)


def max_repeat(ids):
    """Largest number of times one 4-gram occurs in ids (0 for fewer than 4 tokens)."""
    k = len(ids) - N_GRAM + 1
    return max(Counter(tuple(ids[i:i + N_GRAM]) for i in range(k)).values()) if k > 0 else 0


def replay_trajectory(kind, msgs, encode):
    """Numbers-only record of one conversation: accumulators per (turn type, segment, rule), the context repeated-4-gram share
    weighted by output tokens, and the loop counts per turn type. None when it holds no assistant turn with tokens."""
    stream = Stream()
    cells = {}
    share_x_tok = share_tok = 0.0
    loops = {}
    for m in msgs:
        segs = [(k, encode(x)) for k, x in segments(kind, m)]
        ids = [i for _, s in segs for i in s]
        if m["role"] != "assistant":
            stream.extend(ids)
            continue
        if not ids:
            continue
        ttype = "tool_call" if m["calls"] else "prose"
        owner = [k for k, s in segs for _ in s]
        share_x_tok += (stream.rep4 / stream.pos4 if stream.pos4 else 0.0) * len(ids)
        share_tok += len(ids)
        seen = set()
        for i in range(len(ids) - N_GRAM + 1):             # shares: windows belong to the segment of their first token
            g = tuple(ids[i:i + N_GRAM])
            sf, cx = g in seen, g in stream.seen4
            seen.add(g)
            c = cells.setdefault((ttype, owner[i], "recent"), zero())
            c["windows"] += 1
            c["self"] += sf
            c["context"] += cx
            c["lookup"] += (sf or cx)
        for k, s in segs:
            if s:
                cells.setdefault((ttype, k, "recent"), zero())["tokens"] += len(s)
        cells.setdefault((ttype, owner[0], "recent"), zero())["turns"] += 1
        a = len(stream.t)
        stream.extend(ids)
        for rule in RULES:
            replay_turn(stream, a, owner, rule, ttype, cells)
        lp = loops.setdefault(ttype, {"turns": 0, **{str(n): 0 for n in LOOP_N}})
        lp["turns"] += 1
        mr = max_repeat(ids)
        for n in LOOP_N:
            lp[str(n)] += 1 if mr >= n else 0
    if share_tok == 0:
        return None
    return {"cells": {"%s|%s|%s" % k: v for k, v in cells.items()}, "ctx_share_x_tokens": share_x_tok, "ctx_share_tokens": share_tok,
            "loops": loops}


# ---------------------------------------------------------------- extraction and aggregation

def extract(kind, path, n, seed, encode):
    """Replay a random sample of n trajectories (INV-11's draw: Random(seed).sample over row indices) from one parquet file."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    pf = pq.ParquetFile(path)
    total = pf.metadata.num_rows
    order = random.Random(seed).sample(range(total), min(n, total))
    pick = set(order)
    adapt = P.ADAPTERS[kind]
    recs = {}
    base = 0
    for batch in pf.iter_batches(batch_size=32, columns=P.COLUMNS[kind]):
        js = [j for j in range(batch.num_rows) if base + j in pick]
        if js:                                           # convert only the picked rows to Python
            for j, row in zip(js, batch.take(pa.array(js)).to_pylist()):
                r = replay_trajectory(kind, adapt(row), encode)
                if r is not None:
                    r["row"] = base + j
                    recs[base + j] = r
        base += batch.num_rows
    return [recs[i] for i in order if i in recs], {"file_rows": total, "sampled": len(pick), "usable": len(recs)}


def add(dst, src):
    for k in KEYS:
        dst[k] += src[k]


def summarise(c):
    """Shares from summed counts (rule-independent; kept in the 'recent' cells)."""
    w = c["windows"]
    out = {"turns": c["turns"], "tokens": c["tokens"], "windows": w,
           "self_share": c["self"] / w if w else None, "context_share": c["context"] / w if w else None,
           "lookup_share": c["lookup"] / w if w else None}
    return out


def acceptance(c):
    """vLLM's metrics: mean acceptance length is 1 + accepted per draft step (drafting steps only); tokens per step counts every
    forward step including the prefill step and plain steps; coverage = share of decode steps that had a draft."""
    ds = c["draft_steps"]
    dec = c["steps"] - 1 if c["steps"] else 0
    return {"draft_steps": ds, "plain_steps": c["plain_steps"], "steps": c["steps"], "drafted": c["drafted"], "accepted": c["accepted"],
            "mean_acceptance_length": (1.0 + c["accepted"] / ds) if ds else None,
            "draft_acceptance": (c["accepted"] / c["drafted"]) if c["drafted"] else None,
            "position_rates": [c["p%d" % j] / ds for j in range(GAMMA)] if ds else None,
            "tokens_per_step": (c["tokens"] / c["steps"]) if c["steps"] else None,
            "draft_coverage": (ds / (dec + 1)) if dec >= 0 and c["steps"] else None}


def combine(records, select):
    """Sum the cells of `records` that `select(turn type, segment, rule)` accepts, per rule -> {rule: counts}."""
    tot = {r: zero() for r in RULES}
    for rec in records:
        for key, cell in rec["cells"].items():
            tt, seg, rule = key.split("|")
            if select(tt, seg):
                add(tot[rule], cell)
    return tot


def block(records, select):
    tot = combine(records, select)
    base = dict(tot["recent"])
    tot["earliest"]["tokens"] = tot["recent"]["tokens"]        # token counts are rule-independent and kept on the 'recent' cells
    out = summarise(base)
    out["recent"] = acceptance(tot["recent"])
    out["earliest"] = acceptance(tot["earliest"])
    return out


def aggregate_dataset(records):
    """Aggregates of one dataset: all turns, per turn type, per segment, per fold, context share, loops."""
    res = {"trajectories": len(records)}
    res["all"] = block(records, lambda tt, seg: True)
    res["by_turn_type"] = {tt: block(records, lambda a, b, tt=tt: a == tt) for tt in ("tool_call", "prose")}
    res["by_segment"] = {sg: block(records, lambda a, b, sg=sg: b == sg) for sg in ("text", "call")}
    res["by_turn_type_and_segment"] = {"%s|%s" % (tt, sg): block(records, lambda a, b, tt=tt, sg=sg: a == tt and b == sg)
                                       for tt in ("tool_call", "prose") for sg in ("text", "call")}
    xs = sum(r["ctx_share_x_tokens"] for r in records)
    ts = sum(r["ctx_share_tokens"] for r in records)
    res["context_repeated_4gram_share_output_weighted"] = xs / ts if ts else None
    folds = []
    for f in range(FOLDS):
        sub = [r for k, r in enumerate(records) if k % FOLDS == f]
        b = block(sub, lambda tt, seg: True)
        w = sum(r["ctx_share_tokens"] for r in sub)
        folds.append({"fold": f, "trajectories": len(sub), "lookup_share": b["lookup_share"], "self_share": b["self_share"],
                      "context_share": b["context_share"], "mean_acceptance_length": b["recent"]["mean_acceptance_length"],
                      "tokens_per_step": b["recent"]["tokens_per_step"],
                      "context_repeated_4gram_share": sum(r["ctx_share_x_tokens"] for r in sub) / w if w else None})
    res["folds"] = folds
    res["fold_sd"] = {k: (statistics.stdev([x[k] for x in folds]) if len(folds) > 1 else None)
                      for k in ("lookup_share", "self_share", "context_share", "mean_acceptance_length", "tokens_per_step",
                                "context_repeated_4gram_share")}
    loops = {}
    for r in records:
        for tt, lp in r["loops"].items():
            d = loops.setdefault(tt, {"turns": 0, **{str(n): 0 for n in LOOP_N}})
            for k in d:
                d[k] += lp[k]
    tot = {"turns": sum(d["turns"] for d in loops.values()), **{str(n): sum(d[str(n)] for d in loops.values()) for n in LOOP_N}}
    res["loops"] = {"all": tot, **loops}
    return res


def pooled(records_by_dataset):
    """Pool the datasets: every trajectory counted once."""
    allrec = [r for recs in records_by_dataset.values() for r in recs]
    return aggregate_dataset(allrec)


def run(datasets, tokenizer, n, seed, extracts, out):
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(tokenizer)
    tok.no_truncation()

    def enc(text):
        return tok.encode(text, add_special_tokens=False).ids if text else []
    os.makedirs(extracts, exist_ok=True)
    by = {}
    infos = {}
    for kind, path in datasets.items():
        cache = os.path.join(extracts, "replay_%s_n%d_s%d.json" % (kind, n, seed))
        if os.path.exists(cache):
            d = json.load(open(cache))
            by[kind], infos[kind] = d["records"], d["info"]
            print("%s: %d trajectories from %s" % (kind, len(by[kind]), cache), flush=True)
            continue
        recs, info = extract(kind, path, n, seed, enc)
        json.dump({"records": recs, "info": info}, open(cache, "w"), separators=(",", ":"))
        by[kind], infos[kind] = recs, info
        print("%s: %d trajectories replayed" % (kind, len(recs)), flush=True)
    res = {"schema": "inv22c_replay_v1", "tokenizer": "Qwen2.5-Coder BPE (as INV-11)", "sample": {"n_per_dataset": n, "seed": seed,
           "method": "random.Random(seed).sample over row indices of the file INV-11 used (the same draw as INV-11), rows with no assistant tokens dropped"},
           "drafter": {"gamma": GAMMA, "nmin": NMIN, "nmax": NMAX, "window": N_GRAM, "rules": list(RULES), "main_rule": "recent"},
           "datasets": {}, "pooled": None}
    for kind in datasets:
        res["datasets"][kind] = dict(P.DATASETS[kind], file_info=infos[kind], **aggregate_dataset(by[kind]))
        res["datasets"][kind].pop("scaffold", None)
    res["pooled"] = pooled(by)
    with open(out, "w") as f:
        json.dump(res, f, indent=1)
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--datasets", required=True, help="kind=parquet,kind=parquet")
    r.add_argument("--tokenizer", required=True)
    r.add_argument("--n", type=int, default=1500)
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--extracts", required=True, help="private directory for the per-trajectory numbers")
    r.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    ds = dict(x.split("=", 1) for x in a.datasets.split(","))
    run(ds, a.tokenizer, a.n, a.seed, a.extracts, a.out)


if __name__ == "__main__":
    main()
