#!/usr/bin/env python3
"""Test for scripts/inv21_coding_corner.py: the maths on synthetic numbers, then the generated JSON against its inputs.

    python3 scripts/test_inv21_coding_corner.py
"""
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import inv21_coding_corner as m

RES = os.path.join(HERE, "..", "results", "investigation")


def main():
    assert abs(m.gmean([1.0, 4.0]) - 2.0) < 1e-12 and m.gmean([]) is None and m.mean([None, 2.0]) == 2.0
    out = json.load(open(os.path.join(RES, "inv21_coding_corner.json")))
    raw20, raw21 = json.load(open(os.path.join(RES, "inv20_map_raw.json"))), json.load(open(os.path.join(RES, "inv21_raw.json")))
    again = m.build()
    assert again["columns"] == out["columns"] and again["shapes"] == out["shapes"] and again["ladder"] == out["ladder"], "the file differs from a fresh build"
    # the per-stage rows are the raw brackets, the capacity-first side is INV-20's own bracket of the same cell and seed
    cells = {(c["t"], c["share"]): c for c in raw20["sizes"]["70b"]["cells"]}
    assert len(out["stage_rows"]) == len(raw21["stages"]) == 24
    for r in out["stage_rows"]:
        raw = next(x for x in raw21["stages"] if (x["t"], x["share"], x["seed"]) == (r["t"], r["share"], r["seed"]))
        cap = cells[(r["t"], r["share"])]["seeds"][str(r["seed"])]["capacity"]["usd_per_task"]
        assert r["cost_capacity"] == cap and r["cost_stage"] == raw["usd_per_task"]
        assert abs(r["ratio_stage"] - raw["usd_per_task"] / cap) < 1e-12
        assert (raw["status"] == "bracketed") == r["closed_stage"]
        assert r["stage_busy"] < 1.0, "a stage above 100% busy"
    # the headline's claim
    allr = [r["ratio_stage"] for r in out["stage_rows"]] + [r["ratio_instance"] for r in out["stage_rows"]]
    assert out["any_cost_crossover"] is False and min(allr) > 1, "a bracket favours the speed-first design: reword the headline"
    for c in out["stage_cells"]:
        assert c["ratio_stage_min"] <= c["ratio_stage"] * (1 + 1e-9) <= c["ratio_stage_max"] * (1 + 2e-9)
    for r in out["ladder"]:
        assert abs(r["ratio"] - r["cost_speed"] / r["cost_capacity"]) < 1e-12
    for r in out["shapes"]:
        if r["ratio"]:
            assert abs(r["ratio"] - r["cost_speed"] / r["cost_capacity"]) < 1e-12
    text = open(os.path.join(RES, "inv21_coding_corner.md")).read().lower()
    assert not re.search(r"\b(we|our|us)\b", text), "first-person plural in the write-up"
    print("inv21 tests ok")


if __name__ == "__main__":
    main()
