"""Tests of the INV-27 post-processing (no simulation): counts follow the stated geometry and the committed write-up is reproduced."""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import inv27_physical_feasibility as m  # noqa: E402


def test_per_side_and_ball_cap():
    assert m.per_side(55, 14.0) == 3 and m.per_side(70, 14.0) == 4 and m.per_side(45, 14.0) == 2
    assert m.ball_cap(70, 144) > m.ball_cap(55, 144) > m.ball_cap(45, 144) > 0


def test_packages_are_min_of_slots_and_balls():
    for r in m.package_rows():
        if r["ball_cap"] is not None and r["packages"]:
            assert r["packages"] == min(r["slots"], r["ball_cap"])


def test_design_table_follows_inv26_presets():
    o = json.load(open(os.path.join(m.RES, "inv26_memory_without_hbm.json")))
    rows = {(r["size"], r["workload"], r["design"]): r for r in o["rows"]}
    dt = {d["key"]: d for d in m.design_table(o["chips"], rows)}
    assert dt["hbm-4"]["board_limit_w"] == round(o["chips"]["hbm-4"]["tdp_w"])
    for d in dt.values():
        assert d["vrm_phases"] * m.STAGE_A * m.DERATE >= d["core_current_a"] - 1
        assert d["devices_per_air_rack"] * d["board_limit_w"] * m.OVERHEAD / 1000 <= m.RACK_AIR_KW + 1e-6


def test_written_files_match_the_generator():
    res = m.build()
    committed = json.load(open(m.OUT_JSON))
    assert committed["packages"] == json.loads(json.dumps(res["packages"]))
    assert committed["designs"] == json.loads(json.dumps(res["designs"]))
    assert len(committed["assumptions"]) == len(m.ASSUMPTIONS) == 22
