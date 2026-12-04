#!/usr/bin/env python3
"""INV-11: the INV-03 and INV-09 statistics computed on published agent trajectories (aggregates only).

The published datasets hold message text and tool calls but no provider usage fields and no timestamps. This module turns one
trajectory into the same numbers-only record the INV-03 / INV-09 extractors produce, then hands the records to the unchanged
`trace_stats.aggregate_class` / `fit_params` and `tool_call_stats.aggregate_class` / `fit_block`.

    python3 -I model/public_trace_stats.py extract --kind nebius_swe_agent --parquet FILE --tokenizer tokenizer.json \
            --n 1500 --seed 0 --out DIR
    python3 -I model/public_trace_stats.py aggregate --extracts DIR --out results/investigation/inv11_public_traces.json

What is measured and what is derived (the rung is `trace`, as for INV-03):
  * Token counts come from ONE open tokenizer (stated in the output); message text is counted, never kept.
  * A step is one assistant message. Its output tokens are the tokens of its text plus its tool-call arguments.
  * `n + cr` (whole input of step k) = tokens of every message before it. `cr` is the share an exact-prefix cache could serve:
    the whole input of step k-1 (this ignores chat-template tokens and any cache lifetime, so it is an UPPER BOUND on reuse; the
    owner's traces measure the provider's real cache read, a lower bound). The first step's `cr` is the system message, the part
    shared across tasks.
  * There are no timestamps: tool durations, waits and model time are absent and are not estimated.

The raw per-trajectory extracts are numbers only and go to a private directory given by --out. Input paths are arguments; the
code holds no private path. Downloaded data is untrusted: it is parsed as JSON and counted, never executed.
"""
import argparse
import json
import os
import random
import re
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import trace_stats as T  # noqa: E402
import tool_call_stats as C  # noqa: E402

MIN_SESSIONS = T.MIN_SESSIONS

SEARCH_WORDS = ("grep", "rg", "find", "ag", "ls", "tree", "locate", "search_dir", "search_file", "find_file")
READ_WORDS = ("cat", "head", "tail", "less", "more", "open", "goto", "scroll_up", "scroll_down", "view", "nl", "wc")
EDIT_WORDS = ("edit", "create", "str_replace", "insert", "undo_edit", "str_replace_editor_edit", "patch")


# ---------------------------------------------------------------- normalised messages

def _text_of(content):
    """Text of a message content that is a string or a list of {type, text} blocks."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(b.get("text") or "" for b in content if isinstance(b, dict))
    return ""


def _args(raw):
    """Arguments of a tool call: a dict, or a JSON string of one. A non-JSON string is kept as {'command': string}."""
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        try:
            v = json.loads(raw)
            return v if isinstance(v, dict) else {"value": v}
        except Exception:
            return {"command": raw}
    return {}


def command_category(name, args):
    """Coarse public category of a call. Shell tools are split by the first word of the command, so that a scaffold with one
    shell tool is comparable with the author's agent, where file read, search and edit are separate tools."""
    name = (name or "").lower()
    cmd = ""
    sub = ""
    if isinstance(args, dict):
        cmd = str(args.get("command") or args.get("cmd") or "")
        sub = cmd.strip().split(None, 1)[0] if cmd.strip() else ""
    if name in ("submit", "finish", "think", "task_tracker"):
        return "other"
    if "editor" in name:                                  # str_replace_editor / str_replace_based_edit_tool
        return "file_read" if sub == "view" else "edit"
    if name in ("bash", "execute_bash", "shell", "run", ""):
        first = sub.lower()
        if first == "sed" and re.match(r"sed\s+-n", cmd.strip()):
            return "file_read"
        if first in SEARCH_WORDS:
            return "search"
        if first in READ_WORDS:
            return "file_read"
        if first in EDIT_WORDS or first.startswith("sed"):
            return "edit"
        return "shell"
    first = name
    if first in SEARCH_WORDS:
        return "search"
    if first in READ_WORDS:
        return "file_read"
    if first in EDIT_WORDS:
        return "edit"
    return "shell"          # a scaffold whose commands are shell words (python, cd, pytest, git ...)


def adapt_nebius_swe_agent(row):
    """SWE-agent trajectories (roles system / user / ai): the call is the last fenced block of an `ai` message."""
    out = []
    for m in row.get("trajectory") or []:
        role = m.get("role")
        if role == "system":
            out.append({"role": "system", "text": m.get("system_prompt") or m.get("text") or "", "calls": []})
        elif role == "user":
            out.append({"role": "user", "text": m.get("text") or "", "calls": []})
        elif role == "ai":
            text = m.get("text") or ""
            blocks = re.findall(r"```(?:[a-zA-Z]*)\n(.*?)\n?```", text, flags=re.S)
            calls = []
            if blocks:
                cmd = blocks[-1].strip()
                word = cmd.split(None, 1)[0] if cmd else ""
                calls.append((word, {"command": cmd}))
            out.append({"role": "assistant", "text": text, "calls": calls})
    return out


def _fc_messages(msgs):
    out = []
    for m in msgs:
        role = m.get("role")
        if role == "assistant":
            calls = []
            for c in m.get("tool_calls") or []:
                f = c.get("function") or {}
                calls.append((f.get("name") or "", _args(f.get("arguments"))))
            out.append({"role": "assistant", "text": _text_of(m.get("content")), "calls": calls})
        elif role in ("system", "user", "tool"):
            out.append({"role": role if role != "tool" else "user", "text": _text_of(m.get("content")), "calls": []})
    return out


def adapt_smith_tool(row):
    """SWE-smith 'tool' split: `messages` is a JSON string of an OpenAI-style conversation with tool_calls."""
    msgs = row.get("messages")
    if isinstance(msgs, str):
        msgs = json.loads(msgs)
    return _fc_messages(msgs or [])


def adapt_openhands(row):
    """SWE-rebench OpenHands: `trajectory` is a list of OpenAI-style messages with tool_calls (arguments as strings)."""
    return _fc_messages(row.get("trajectory") or [])


COLUMNS = {"nebius_swe_agent": ["model_name", "target", "trajectory"], "smith_tool": ["messages", "model", "resolved"],
           "openhands": ["trajectory", "resolved"]}      # read only these: a row group can be large
DATASETS = {
    "nebius_swe_agent": {
        "label": "SWE-agent trajectories, open-weight Llama 3 models (shell-style commands in a fenced block)",
        "url": "https://huggingface.co/datasets/nebius/SWE-agent-trajectories", "licence": "CC-BY-4.0",
        "citation": "Nebius, SWE-agent-trajectories (Hugging Face dataset, 2024); 80,036 trajectories, 12 parquet shards",
        "file": "data/train-00000-of-00012.parquet", "scaffold": "SWE-agent, text commands, no function calling",
        "records": "message text, role, exit status, patch; no tokens, no timestamps"},
    "smith_tool": {
        "label": "SWE-agent with Claude 3.5 / 3.7 Sonnet, function-calling split (SWE-smith, synthetic bugs)",
        "url": "https://huggingface.co/datasets/SWE-bench/SWE-smith-trajectories", "licence": "MIT",
        "citation": "Yang et al., SWE-smith (arXiv 2504.21798); dataset SWE-bench/SWE-smith-trajectories, split `tool`, 24,100 trajectories",
        "file": "data/tool-00000-of-00008.parquet", "scaffold": "SWE-agent, function calling (bash, str_replace_editor, submit)",
        "records": "OpenAI-style messages with tool_calls; no tokens, no timestamps"},
    "openhands": {
        "label": "OpenHands v0.54.0 with Qwen3-Coder-480B-A35B-Instruct (SWE-rebench issues)",
        "url": "https://huggingface.co/datasets/nebius/SWE-rebench-openhands-trajectories", "licence": "CC-BY-4.0",
        "citation": "Trofimova et al., OpenHands Trajectories with Qwen3-Coder-480B-A35B-Instruct (Nebius blog, 2025); 67,074 trajectories",
        "file": "trajectories.parquet", "scaffold": "OpenHands, function calling (execute_bash, str_replace_editor, think, finish)",
        "records": "OpenAI-style messages with tool_calls; no tokens, no timestamps"},
}
ADAPTERS = {"nebius_swe_agent": adapt_nebius_swe_agent, "smith_tool": adapt_smith_tool, "openhands": adapt_openhands}


# ---------------------------------------------------------------- records

def build_records(msgs, count, sid, cls="public", model=None):
    """Numbers-only (INV-03 record, INV-09 record) for one conversation, or (None, None) when it has no assistant step.

    msgs: normalised messages. count: text -> token count (one tokenizer for every dataset)."""
    steps3, steps9 = [], []
    ctx = 0              # tokens of every message so far
    shared = 0           # tokens of the leading system message
    prev_ctx = 0         # whole input of the previous step
    prev_out = 0
    first = True
    for i, m in enumerate(msgs):
        if m["role"] != "assistant":
            t = count(m["text"]) if m["text"] else 0
            if i == 0 and m["role"] == "system":
                shared = t
            ctx += t
            continue
        calls_json = [json.dumps({"name": n, "input": a}, ensure_ascii=False, separators=(",", ":")) for n, a in m["calls"]]
        call_tok = sum(count(s) for s in calls_json)
        text_tok = count(m["text"]) if m["text"] else 0
        out = text_tok + call_tok
        total = ctx
        cr = shared if first else prev_ctx
        n = total - cr
        if total <= 0 or out <= 0:
            ctx += out
            continue
        nt = len(m["calls"])
        steps3.append({"n": n, "cr": cr, "cw": 0, "out": out, "tool": 1 if nt else 0, "nt": nt, "agents": 0,
                       "wait": None, "wfam": None, "agent_wait": None, "model_s": None, "turn": 0,
                       "prev_out": prev_out, "t": None, "model": model})
        calls = []
        for (name, args) in m["calls"]:
            calls.append([command_category(name, args), None, None]
                         + C.call_chars(name, args))
        steps9.append({"n": n, "out": out, "prev_out": prev_out, "turn": 0, "calls": calls, "think": 0,
                       "textc": len(m["text"] or ""), "win": None,
                       "call_tok": call_tok, "text_tok": text_tok})
        prev_ctx = total
        prev_out = out
        ctx += out
        first = False
    if not steps3:
        return None, None
    base = {"sid": sid, "class": cls, "human_turns": 0, "human_gaps": [], "first_ts": None, "last_ts": None,
            "entrypoint": None, "sidechain": False, "stale_waits": 0}
    return dict(base, steps=steps3), dict(base, steps=steps9)


def make_counter(tokenizer_path):
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(tokenizer_path)
    tok.no_truncation()

    def count(text):
        return len(tok.encode(text, add_special_tokens=False).ids) if text else 0
    return count


# ---------------------------------------------------------------- extraction

def extract_parquet(kind, path, count, n, seed, columns=None):
    """Sample n trajectories at random (seed) from one parquet file and return (records3, records9, info).

    Row groups are read one at a time; a row is picked when its global index is in a random sample drawn up front."""
    import pyarrow.parquet as pq
    pf = pq.ParquetFile(path)
    total = pf.metadata.num_rows
    pick = set(random.Random(seed).sample(range(total), min(n, total)))
    adapt = ADAPTERS[kind]
    recs3, recs9 = [], []
    resolved = Counter()
    models = Counter()
    base = 0
    for g in range(pf.metadata.num_row_groups):
        nrows = pf.metadata.row_group(g).num_rows
        idx = [i for i in range(base, base + nrows) if i in pick]
        if idx:
            tbl = pf.read_row_group(g, columns=columns)
            rows = tbl.take([i - base for i in idx]).to_pylist()
            for i, row in zip(idx, rows):
                msgs = adapt(row)
                model = row.get("model_name") or row.get("model") or "unknown"
                r3, r9 = build_records(msgs, count, "%s-%d" % (kind, i), model=model)
                if r3 is not None:
                    recs3.append(r3)
                    recs9.append(r9)
                    models[model] += 1
                    res = row.get("resolved", row.get("target"))
                    resolved[bool(res)] += 1
        base += nrows
    info = {"file_rows": total, "sampled": len(pick), "usable": len(recs3), "models": dict(models),
            "resolved_share": round(resolved[True] / max(1, sum(resolved.values())), 3)}
    return recs3, recs9, info


def write_jsonl(path, recs):
    with open(path, "w") as f:
        for r in recs:
            f.write(json.dumps(r, separators=(",", ":")) + "\n")


# ---------------------------------------------------------------- aggregation

def aggregate_dataset(recs3, recs9, rho):
    """The INV-03 and INV-09 aggregates of one set of records, using the unchanged aggregators."""
    agg3 = T.aggregate_class(recs3)
    fp3 = T.fit_params(recs3, agg3)
    agg9 = C.aggregate_class(recs9, rho, 0.0)
    return agg3, fp3, agg9, {"tool_calls": C.fit_block(agg9)}


def calibrate_rho_direct(recs9):
    """Tokens per character of the call JSON, measured directly: sum of call tokens / sum of call characters over steps that hold
    tool calls. Steps with text keep the call tokens apart (call_tok), so no regression is needed."""
    tok = ch = 0
    for r in recs9:
        for s in r["steps"]:
            if s["calls"]:
                tok += s["call_tok"]
                ch += sum(sum(c[3:7]) for c in s["calls"])
    return tok / ch if ch else None


def aggregate_all(extract_dir, datasets):
    """datasets: {name: meta}. Reads <extract_dir>/<name>_t3.jsonl and <name>_t9.jsonl."""
    res = {"schema": "inv11_public_traces_v1", "min_sessions_per_bin": MIN_SESSIONS, "datasets": {}, "classes": {},
           "fit_params": {}}
    for name in datasets:
        info = json.load(open(os.path.join(extract_dir, name + "_info.json")))
        res["datasets"][name] = dict(DATASETS[name], sample=info)
    pool3, pool9 = [], []
    for name, meta in datasets.items():
        r3 = T.load_extracts(os.path.join(extract_dir, name + "_t3.jsonl"))
        r9 = T.load_extracts(os.path.join(extract_dir, name + "_t9.jsonl"))
        pool3 += r3
        pool9 += r9
    rho_pool = calibrate_rho_direct(pool9)
    for name, meta in datasets.items():
        r3 = T.load_extracts(os.path.join(extract_dir, name + "_t3.jsonl"))
        r9 = T.load_extracts(os.path.join(extract_dir, name + "_t9.jsonl"))
        if len(r3) < MIN_SESSIONS:
            continue
        rho = calibrate_rho_direct(r9) or rho_pool
        a3, f3, a9, f9 = aggregate_dataset(r3, r9, rho)
        a3["label"] = DATASETS[name]["label"]
        a3["rho_tokens_per_char"] = round(rho, 4)
        res["classes"][name] = {"trace": a3, "tool_calls": a9}
        res["fit_params"][name] = dict(f3, **f9)
        res["fit_params"][name]["tool_calls"]["error_share_of_calls"] = None     # no tool results with a status: not measured
    # the pooled preset, sessions of the datasets weighted equally by taking the same number from each
    k = min(len([r for r in pool3 if r["sid"].startswith(n + "-")]) for n in datasets)
    p3, p9 = [], []
    for n in datasets:
        p3 += [r for r in pool3 if r["sid"].startswith(n + "-")][:k]
        p9 += [r for r in pool9 if r["sid"].startswith(n + "-")][:k]
    rho = calibrate_rho_direct(p9) or rho_pool
    a3, f3, a9, f9 = aggregate_dataset(p3, p9, rho)
    a3["label"] = "pooled, %d trajectories from each dataset (equal weight)" % k
    a3["rho_tokens_per_char"] = round(rho, 4)
    res["classes"]["agent_public"] = {"trace": a3, "tool_calls": a9}
    res["fit_params"]["agent_public"] = dict(f3, **f9)
    res["fit_params"]["agent_public"]["tool_calls"]["error_share_of_calls"] = None
    for key in ("wait_median_ms", "wait_sigma", "max_context", "tool_def_tokens"):
        res["fit_params"]["agent_public"]["method"][key] = (
            "ABSENT on purpose: the published trajectories carry no timestamps (wait keys) and no tool-schema or context-limit "
            "record; a consumer supplies its own value (a sweep, or the author's measured fit) and labels it" if key != "tool_def_tokens"
            else "folded into system_tokens, which here is the system message only (tool schemas of the function-calling datasets are not in the text)")
    res["pool_trajectories_per_dataset"] = k
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract")
    e.add_argument("--kind", required=True, choices=sorted(ADAPTERS))
    e.add_argument("--parquet", required=True)
    e.add_argument("--tokenizer", required=True)
    e.add_argument("--n", type=int, default=1500)
    e.add_argument("--seed", type=int, default=0)
    e.add_argument("--out", required=True)
    a = sub.add_parser("aggregate")
    a.add_argument("--extracts", required=True)
    a.add_argument("--datasets", default=",".join(DATASETS), help="comma-separated dataset names (keys of DATASETS)")
    a.add_argument("--out", required=True)
    args = ap.parse_args()
    if args.cmd == "extract":
        os.makedirs(args.out, exist_ok=True)
        count = make_counter(args.tokenizer)
        r3, r9, info = extract_parquet(args.kind, args.parquet, count, args.n, args.seed, COLUMNS[args.kind])
        write_jsonl(os.path.join(args.out, args.kind + "_t3.jsonl"), r3)
        write_jsonl(os.path.join(args.out, args.kind + "_t9.jsonl"), r9)
        with open(os.path.join(args.out, args.kind + "_info.json"), "w") as f:
            json.dump(info, f, indent=1)
        print(info)
    else:
        res = aggregate_all(args.extracts, {k: DATASETS[k] for k in args.datasets.split(",")})
        with open(args.out, "w") as f:
            json.dump(res, f, indent=1, sort_keys=True)
            f.write("\n")
        print({k: v["trace"]["sessions"] for k, v in res["classes"].items()})


if __name__ == "__main__":
    sys.exit(main())
