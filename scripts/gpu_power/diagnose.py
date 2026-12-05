#!/usr/bin/env python3
"""INV-04b diagnosis of a results zip: output and prompt tokens per task by configuration, the n-gram speculation acceptance
read from the vLLM server logs, and the repeated-4-gram share of the generated prompts.

    python3 scripts/gpu_power/diagnose.py RESULTS.zip [--tokenizer-json tokenizer.json] [--json OUT.json]

Tokens per task: completion (or prompt) tokens of all requests in the window over the sessions done, from each run's
`latency` block. Acceptance: the "Accepted: A tokens, Drafted: D tokens" counters of the server log's SpecDecoding lines,
summed over the whole log (warm-up and measured windows together; the log is the only source). Repeat share: each prompt
generator version (`loadgen.TokenSource`) on a tokenizer from tokenizer.json (a Hugging Face `tokenizers` file; the Qwen2.5
one is a stand-in for the gated Llama tokenizer), at the prompt lengths of the run (`workload_scaling.json`). Nothing is
estimated that the zip and the generator do not hold.
"""
import argparse
import json
import os
import re
import statistics
import sys
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import loadgen  # noqa: E402

SPEC_RE = re.compile(r"Accepted: (\d+) tokens, Drafted: (\d+) tokens")
LEN_RE = re.compile(r"Mean acceptance length: ([\d.]+)")


def acceptance(log_text):
    """(accepted, drafted, mean of the logged 'Mean acceptance length' values, number of lines) from a server log."""
    acc = dr = 0
    lens = []
    for line in log_text.splitlines():
        m = SPEC_RE.search(line)
        if m:
            acc += int(m.group(1))
            dr += int(m.group(2))
            n = LEN_RE.search(line)
            if n:
                lens.append(float(n.group(1)))
    return {"accepted": acc, "drafted": dr, "rate": acc / dr if dr else None,
            "mean_acceptance_length": statistics.mean(lens) if lens else None, "log_lines": len(lens)}


def tokens_per_task(runs):
    rows = []
    for r in sorted(runs, key=lambda r: (r["config"], r["concurrency"], r.get("repeat", 0))):
        lat, n = r["latency"], max(1, r["timing"]["sessions_done"])
        rows.append({"config": r["config"], "concurrency": r["concurrency"], "repeat": r.get("repeat", 0),
                     "sessions_done": n, "requests": lat["requests_ok"], "output_tokens_per_task": lat["output_tokens"] / n,
                     "prompt_tokens_per_task": lat["prompt_tokens"] / n, "output_tokens_per_request": lat["output_tokens"] / lat["requests_ok"],
                     "j_per_task": r["energy"]["j_per_task"],
                     "j_per_output_token": r["energy"]["idle_inclusive_j_per_output_token"]})
    return rows


def repeat_shares(tokenizer_json, scaling, keys=20):
    from tokenizers import Tokenizer
    tk = Tokenizer.from_file(tokenizer_json)

    class Tok:
        def encode(self, text, add_special_tokens=False):
            return tk.encode(text, add_special_tokens=False).ids
    sc = scaling["scaled"]
    lengths = {"system prompt": sc["system_tokens"], "first input": sc["system_tokens"] + sc["user_tokens"],
               "a later step's new input": int(round(scaling["summary"]["new_input_per_later_step"])) if scaling.get("summary") else 178}
    out = {}
    for g in loadgen.PROMPT_GENERATORS:
        ts = loadgen.TokenSource(Tok(), seed=0, generator=g)
        out["generator_%d" % g] = {}
        for label, n in lengths.items():
            v = [loadgen.repeated_ngram_share(ts.ids("k%d" % k, n)) for k in range(keys)]
            out["generator_%d" % g][label] = {"tokens": n, "mean": statistics.mean(v), "min": min(v), "max": max(v), "texts": keys}
        # the whole first-step prompt as the harness builds it: system prompt then the first input, one session
        ids = ts.ids("system", sc["system_tokens"]) + ts.ids("s0-in0", sc["user_tokens"])
        out["generator_%d" % g]["session first prompt"] = {"tokens": len(ids), "mean": loadgen.repeated_ngram_share(ids)}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("zip")
    ap.add_argument("--tokenizer-json")
    ap.add_argument("--json")
    a = ap.parse_args(argv)
    runs, logs, scaling = [], {}, None
    with zipfile.ZipFile(a.zip) as z:
        for n in sorted(z.namelist()):
            if n.startswith("runs/") and n.endswith(".json") and not n.endswith("_outputs.json"):
                runs.append(json.loads(z.read(n)))
            elif n.startswith("logs/") and n.endswith(".server.log"):
                logs[os.path.basename(n)[:-len(".server.log")]] = z.read(n).decode("utf-8", "replace")
            elif n == "workload_scaling.json":
                scaling = json.loads(z.read(n))
    if scaling and runs and "summary" not in scaling:
        scaling["summary"] = runs[0]["workload"].get("summary")
    res = {"source_zip": os.path.basename(a.zip), "tokens_per_task": tokens_per_task(runs),
           "speculative_acceptance": {c: acceptance(t) for c, t in logs.items() if "SpecDecoding" in t}}
    if a.tokenizer_json and scaling:
        res["repeated_4gram_share"] = repeat_shares(a.tokenizer_json, scaling)
    for r in res["tokens_per_task"]:
        print("%-16s c%-2d r%d out/task %7.1f prompt/task %9.1f J/task %6.1f J/out-token %.3f" % (
            r["config"], r["concurrency"], r["repeat"], r["output_tokens_per_task"], r["prompt_tokens_per_task"],
            r["j_per_task"], r["j_per_output_token"]))
    for c, v in res["speculative_acceptance"].items():
        print("%s: accepted %d of %d drafted tokens (%.1f%%), mean acceptance length %.2f over %d log lines" % (
            c, v["accepted"], v["drafted"], 100 * v["rate"], v["mean_acceptance_length"], v["log_lines"]))
    for g, d in res.get("repeated_4gram_share", {}).items():
        for k, v in d.items():
            print("%s %s (%d tokens): repeated 4-gram share %.3f" % (g, k, v["tokens"], v["mean"]))
    if a.json:
        json.dump(res, open(a.json, "w"), indent=1)
    return res


if __name__ == "__main__":
    main()
