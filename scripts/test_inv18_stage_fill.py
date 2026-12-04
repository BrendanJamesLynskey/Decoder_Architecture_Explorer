#!/usr/bin/env python3
"""Test for scripts/inv18_stage_fill.py: the recomputed ratios and break-evens tie to the inputs, and the committed JSON is the generated one.

    python3 scripts/test_inv18_stage_fill.py
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import inv17_value_of_latency as i17
import inv18_stage_fill as m

RES = os.path.join(HERE, "..", "results", "investigation")


def main():
    ld = lambda n: json.load(open(os.path.join(RES, n)))
    i15, runs = ld("inv15_speed_vs_capacity.json"), ld("inv18_stage_fill_runs.json")
    out = m.build(i15, runs)
    n = 0
    for size, blk in out["sizes"].items():
        assert len(blk["cells"]) == 3
        for r in blk["cells"]:
            c15 = m.find_cell(i15, size, r["t"], r["share"])
            assert r["cost_capacity"] == c15["designs"]["capacity"]["usd_per_task"]       # INV-15's capacity-first side, untouched
            mod = r["modelled"]
            assert abs(mod["ratio"] - mod["usd_per_task"] / r["cost_capacity"]) < 1e-12
            assert mod["sessions_per_chip"] > 0 and mod["usd_per_task"] > 0
            v = mod["v_star_light_latency"]
            if v is not None:                          # totals tie at v* (INV-17's formula)
                tc = i17.total(r["cost_capacity"], r["lat_capacity_s"], v)
                ts = i17.total(mod["usd_per_task"], mod["task_latency_p50_light_s"], v)
                assert abs(tc - ts) < 1e-9 * max(tc, 1)
            ok = [x for x in r["runs"] if x["meets_latency_target"]]
            assert ok and mod["k"] == max(ok, key=lambda x: x["sessions_per_chip"])["k"]
            n += 1
    assert n == 6
    assert json.loads(json.dumps(out)) == {k: v for k, v in ld("inv18_stage_fill.json").items() if k != "headlines"}, \
        "regenerate: python3 scripts/inv18_stage_fill.py"
    print("ok", n, "cells")


if __name__ == "__main__":
    main()
