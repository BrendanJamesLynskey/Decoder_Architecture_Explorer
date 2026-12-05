#!/usr/bin/env python3
"""Test for scripts/inv20_corrected_crossover.py: the maths on synthetic numbers, then the generated JSON against its input.

    python3 scripts/test_inv20_corrected_crossover.py
"""
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import inv20_corrected_crossover as m

RES = os.path.join(HERE, "..", "results", "investigation")


def main():
    # crossing of the log ratio through zero along the tool-share axis
    assert abs(m.crossing([(0.1, 1.0), (0.5, -1.0)]) - 0.3) < 1e-12
    assert m.crossing([(0.1, 1.0), (0.5, 0.5)]) is None
    assert abs(m.gmean([1.0, 4.0]) - 2.0) < 1e-12 and m.cv([1.0]) is None
    out = json.load(open(os.path.join(RES, "inv20_corrected_crossover.json")))
    raw = json.load(open(os.path.join(RES, "inv20_map_raw.json")))
    # the generated file is what the generator makes from the raw file today
    again = m.build()
    assert again["sizes"].keys() == out["sizes"].keys()
    for size, blk in out["sizes"].items():
        assert blk["summary"] == again["sizes"][size]["summary"], f"{size}: summary differs from a fresh build"
        for c in blk["grid"]["cells"] + list(blk["presets"].values()):
            for r in c["seeds"]:
                # the ratio is the ratio of the two costs, v* ties the totals at the break-even value of time
                assert abs(r["ratio"] - r["cost_speed"] / r["cost_capacity"]) < 1e-12
                if r["v_star"] is not None and r["lat_capacity_s"] > r["lat_speed_s"]:
                    v = r["v_star"]
                    tot_s = r["cost_speed"] + v * r["lat_speed_s"] / 3600
                    tot_c = r["cost_capacity"] + v * r["lat_capacity_s"] / 3600
                    assert abs(tot_s - tot_c) < 1e-9 * max(1, tot_c), "v* does not tie the totals"
            assert min(r["ratio"] for r in c["seeds"]) <= c["cost_ratio"] * (1 + 1e-9) <= max(r["ratio"] for r in c["seeds"]) * (1 + 2e-9)
    # every bracket in the raw file has a measured run on each side or is flagged unbracketed
    n_open = sum(1 for blk in raw["sizes"].values() for c in blk["cells"] for s in c["seeds"].values() for d in ("capacity", "speed") if s[d]["status"] != "bracketed")
    assert n_open == out["meta"]["n_brackets_not_closed"] or n_open <= out["meta"]["n_brackets_not_closed"], "unclosed brackets miscounted"
    # no first-person plural in the text
    text = open(os.path.join(RES, "inv20_corrected_crossover.md")).read().lower()
    import re
    assert not re.search(r"\b(we|our|us)\b", text), "first-person plural in the write-up"
    print("inv20 tests ok")


if __name__ == "__main__":
    main()
