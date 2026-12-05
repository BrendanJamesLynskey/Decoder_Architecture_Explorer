#!/usr/bin/env python3
"""Test for scripts/inv24_presets.py: the observed wait quantile draw, the stratified task order, and the generated trace files against their sources.

    python3 scripts/test_inv24_presets.py
"""
import json
import math
import os
import random
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import inv24_presets as m

RES = os.path.join(HERE, "..", "results", "investigation")


def main():
    # the quantile function has the observed mean by construction and passes through the knots
    o = {"mean": 12289.7, "p5": 11.0, "p25": 56.0, "p50": 155.0, "p75": 2159.0, "p90": 12851.0, "p95": 48581.2, "p99": 233412.4}
    kn = m.wait_knots(o)
    assert abs(m.mean_of(kn) - o["mean"]) < 1e-6 * o["mean"]
    assert kn[-1][1] > o["p99"] and kn[0][1] == o["p5"] / 4
    r = random.Random(3)
    xs = sorted(m.draw_wait(r, kn) for _ in range(40000))
    assert abs(xs[len(xs) // 2] / o["p50"] - 1) < 0.1 and abs(xs[int(0.9 * len(xs))] / o["p90"] - 1) < 0.1
    assert max(xs) <= kn[-1][1] + 1e-6 and min(xs) >= o["p5"] / 4 - 1e-6
    # the stratified order keeps every group together, renumbers ids, and makes prefixes balanced
    tasks = []
    for i in range(64):
        tasks.append({"task": 2 * i, "parent": None, "fork_step": None, "shared_prefix_tokens": 1, "steps": [{"tool_wait_ms": float(i + 1)}]})
        tasks.append({"task": 2 * i + 1, "parent": 2 * i, "fork_step": 0, "shared_prefix_tokens": 1, "steps": [{"tool_wait_ms": 0.0}]})
    out = m.balance_order(tasks)
    assert len(out) == 128 and [t["task"] for t in out] == list(range(128))
    for k in range(0, 128, 2):
        assert out[k]["parent"] is None and out[k + 1]["parent"] == out[k]["task"]
    first8 = [t["steps"][0]["tool_wait_ms"] for t in out if t["parent"] is None][:8]
    assert max(first8) - min(first8) > 40 and abs(sum(first8) / 8 - 32.5) < 8          # a spread over the whole range, near the mean
    assert sorted(t["steps"][0]["tool_wait_ms"] for t in out if t["parent"] is None) == [float(i + 1) for i in range(64)]
    # the generated files
    with tempfile.TemporaryDirectory() as d:
        sys.argv = ["inv24_presets.py", d]
        import io
        import contextlib
        with contextlib.redirect_stdout(io.StringIO()):
            m.main()
        meta = json.load(open(os.path.join(d, "inv24_presets.meta.json")))
        again = {}
        for f in meta:
            again[f] = open(os.path.join(d, f)).read()
        with contextlib.redirect_stdout(io.StringIO()):
            m.main()
        for f in meta:
            assert open(os.path.join(d, f)).read() == again[f], f"{f} is not deterministic"
        for f, v in meta.items():
            tk = [json.loads(line) for line in again[f].splitlines()]
            assert len(tk) == v["stats"]["tasks"] and sum(len(t["steps"]) for t in tk) == v["stats"]["steps"]
            assert max(s["new_input_tokens"] + s["prefix_reused_tokens"] + s["output_tokens"] for t in tk for s in t["steps"]) <= m.MAX_CONTEXT
            assert abs(v["stats"]["wait_mean_ms"] / v["stats"]["wait_target_mean_ms"] - 1) < 0.15
            assert all(t["steps"][-1]["tool_wait_ms"] == 0.0 for t in tk)
    print("test_inv24_presets: ok")


if __name__ == "__main__":
    main()
