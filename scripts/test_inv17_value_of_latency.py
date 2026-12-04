#!/usr/bin/env python3
"""Test for scripts/inv17_value_of_latency.py: the formula on synthetic numbers, then the tie property and the generated JSON on the real inputs.

    python3 scripts/test_inv17_value_of_latency.py
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import inv17_value_of_latency as m

RES = os.path.join(HERE, "..", "results", "investigation")


def main():
    # synthetic: speed costs $2 more and saves 36 s -> $200 an hour
    assert abs(m.vstar(3.0, 1.0, 64.0, 100.0) - 200.0) < 1e-9
    assert m.vstar(3.0, 1.0, 100.0, 100.0) is None and m.vstar(3.0, 1.0, 120.0, 100.0) is None
    row = {"t": 0, "share": 0, "cost_capacity": 1.0, "cost_speed": 3.0, "cost_speed_stage_fill": 3.0, "lat_capacity_s": 100.0, "lat_speed_s": 64.0}
    assert m.winner(row, 199.0) == "C" and m.winner(row, 201.0) == "S"
    assert abs(m.loaded(135980) - 135980 / 2080 / 0.70) < 1e-9
    ld = lambda n: json.load(open(os.path.join(RES, n)))
    i15, i13, i08 = ld("inv15_speed_vs_capacity.json"), ld("inv13_three_workloads.json"), ld("inv08_memory_hierarchy.json")
    out = m.build(i15, i13, i08)
    for size in ("70b", "8b"):
        blk = out["sizes"][size]
        assert len(blk["cells"]) == 36
        for r in blk["cells"]:
            v = r["v_star"]
            assert v is not None and v > 0  # INV-15: speed-first dearer and faster in every cell
            tc = m.total(r["cost_capacity"], r["lat_capacity_s"], v)
            ts = m.total(r["cost_speed"], r["lat_speed_s"], v)
            assert abs(tc - ts) < 1e-9 * max(tc, 1)  # totals tie at v*
            assert m.winner(r, v * 0.99) == "C" and m.winner(r, v * 1.01) == "S"
        assert blk["scenarios"]["a"][0]["speed_wins"] == 0  # INV-15: capacity-first cheaper in every cell
    # no hand-typed simulator numbers: the generated JSON matches the committed one
    on_disk = ld("inv17_value_of_latency.json")
    assert json.loads(json.dumps(out)) == on_disk, "regenerate: python3 scripts/inv17_value_of_latency.py"
    print("inv17 tests ok")


if __name__ == "__main__":
    main()
