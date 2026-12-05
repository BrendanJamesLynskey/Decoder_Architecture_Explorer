"""Tests of the INV-27b post-processing (no simulation): geometry and power rules follow the stated assumptions and the committed write-up is reproduced."""
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import inv27b_routing_and_power as m  # noqa: E402


def test_traces_between_lands():
    assert m.trk(0.8, 3, 3) == 2 and m.trk(0.8, 4, 4) == 1
    assert m.t_bga("hdi") == 4


def test_more_capacity_never_adds_layers():
    for o in m.options():
        n = [m.escape(o, k)["memory_layers"] for k in ("4/4", "3/3", "hdi")]
        assert n[0] >= n[1] >= n[2] >= 2


def test_stackup_arithmetic():
    s = m.stackup(5, 7)
    assert s["signal"] == 9 and s["ground"] == 6 and s["power"] == 8 and s["total"] == 23
    assert abs(s["thickness_mm"] - (9 * 0.118 + 6 * 0.135 + 8 * 0.170 + 0.05)) < 0.01
    assert m.power_layers(419, False) == math.ceil(419 * m.R_SQ * m.SQ_LAT / m.DROP_V)
    assert m.power_layers(419, True) == 3


def test_ring2_needs_wider_gaps():
    r = m.ring2()
    assert r[0]["layers"] > r[-1]["layers"] and r[0]["layers"] > 30


def test_deficit_charge_monotone():
    a = m.q_deficit(500.0, 1e-6, 1e-6, 5e8)
    b = m.q_deficit(500.0, 10e-6, 1e-6, 5e8)
    assert a > b > 0
    # a release (slew 15 times lower) needs more charge than the same wake
    assert m.q_deficit(500.0, 1e-7, 1e-6, 3e7) > m.q_deficit(500.0, 1e-7, 1e-6, 4.5e8)


def test_staged_time_meets_the_excursion():
    c = 10e-3
    t = m.staged_time(500.0, 1e-6, 4.5e7, c)
    assert m.q_deficit(500.0, t, 1e-6, 4.5e7) <= c * m.DYN_V * 1.001


def test_release_is_slower_than_rise_by_vin_over_v_minus_one():
    up, dn = m.slews("A", 9)
    assert abs(up / dn - (12 - 0.75) / 0.75) < 1e-9


def test_written_files_match_the_generator():
    res = m.build()
    committed = json.load(open(m.OUT_JSON))
    assert committed["routing"] == json.loads(json.dumps(res["routing"]))
    assert committed["power"] == json.loads(json.dumps(res["power"]))
    assert committed["gating"] == json.loads(json.dumps(res["gating"]))
    ids = [a["id"] for a in committed["assumptions"]]
    assert ids == [f"B{i}" for i in range(1, len(ids) + 1)]
