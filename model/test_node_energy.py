"""Tests for model/node_energy.py and the INV-05 table (scripts/inv05_node_table.py).

run: pytest model/test_node_energy.py
"""
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
import node_energy as ne  # noqa: E402
import inv05_node_table as tab  # noqa: E402

T = ne.NodeTable()


def test_deepscale_factors_match_tool():
    assert tab.DST[45] == 0.63 and tab.DST[7] == 0.11 and tab.DST[22] == 0.30
    assert tab.scale(0.3, 45) == pytest.approx(0.3 * 0.11 / 0.63)


def test_table_matches_generator():
    d = tab.build()
    with open(ne.TABLE) as f:
        on_disk = json.load(f)
    assert on_disk["rows"] == json.loads(json.dumps(d["rows"]))


def test_int8_mac_is_scaled_45nm_sum():
    assert T.pj("mac_int8", 7) == pytest.approx(round((0.2 + 0.1) * 0.11 / 0.63, 4))


def test_every_cell_has_source_and_method_or_reason():
    for r in T.d["rows"]:
        for n, c in r["cells"].items():
            if c["value"] is None:
                assert c["reason"]
            else:
                assert c["source"] and c["method"] != "none"
                assert c["low"] is None or c["low"] <= c["value"] + 1e-12
                assert c["high"] is None or c["high"] >= c["value"] - 1e-12
                for s in c["source"]:
                    assert s in T.d["sources"]


def test_no_scaling_beyond_7nm():
    for rid in ("mac_int8", "add_int8", "add_int32", "mac_bf16"):
        assert not T.covered(rid, 5) and not T.covered(rid, 3)
    with pytest.raises(ne.NodeNotCovered):
        T.pj("mac_int8", 5)


def test_energy_per_token_adds_terms():
    c = ne.TokenCounts(macs=1000, sram_large_read_bits=16000, dram_read_bits=100)
    r = ne.energy_per_token_pj(c, 7, T)
    exp = 1000 * T.pj("mac_int8", 7) + 16000 * T.pj("sram_large_read_bit", 7) + 100 * T.pj("hbm3_hbm3e_bit", 7)
    assert r["total"] == pytest.approx(exp)
    assert r["logic"] == pytest.approx(1000 * T.pj("mac_int8", 7))
    assert r["memory"] == pytest.approx(exp - r["logic"])
    lo = ne.energy_per_token_pj(c, 7, T, which="low")["total"]
    hi = ne.energy_per_token_pj(c, 7, T, which="high")["total"]
    assert lo <= r["total"] <= hi


def test_uncovered_node_raises_not_falls_back():
    with pytest.raises(ne.NodeNotCovered):
        ne.energy_per_token_pj(ne.TokenCounts(macs=1), 3, T)


def test_preset_roundtrip():
    p = ne.preset(T)
    assert p["nodes"]["7"]["mac_int8"]["value"] == T.pj("mac_int8", 7)
    assert p["nodes"]["5"]["mac_int8"] is None
    assert set(p["nodes"]) == {"7", "5", "3"}
