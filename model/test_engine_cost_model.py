"""Tests for model/engine_cost_model.py against the R2 formulae (results/agent_features_2026-12-02.md) and the probe.

run: pytest model/test_engine_cost_model.py
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import engine_cost_model as ecm  # noqa: E402

PROBE = os.path.join(ecm.ROOT, "results", "investigation", "inv01_probe_stages.json")
M = ecm.EngineModel()


def test_calibration_file_present():
    assert os.path.exists(ecm.CAL_PATH)
    assert M.cal.overhead


def test_full_token_formula():
    for p in (0, 1, 5, 64, 127):
        assert M.token_cycles(p, "full") == 119626 + 304 * p


def test_prefill_formula():
    for p in (0, 1, 5, 64, 127):
        assert M.token_cycles(p, "prefill") == 86096 + 304 * p


def test_masked_formula():
    for n in (1, 5, 9, 264, 266, 511, 512):
        for p in (0, 23, 127):
            assert M.token_cycles(p, "full", n) == 119626 + 304 * p - 64 * (512 - n)


def test_prefill_saving_constant():
    assert M.token_cycles(0, "full") - M.token_cycles(0, "prefill") == 33530


def test_topk_adds_21_to_51_cycles():
    for k in range(2, 9):
        d = M.token_cycles(10, "full", None, k) - M.token_cycles(10, "full")
        assert 21 <= d <= 51, (k, d)


def test_topk_with_small_mask_uses_allowed_count():
    assert M.token_cycles(3, "full", 3, 8) == M.token_cycles(3, "full", 3, 3)


def test_stage_sum_equals_total_and_groups_cover():
    st = M.stage_cycles(40, "full", 100, 4)
    assert sum(st.values()) == M.token_cycles(40, "full", 100, 4)
    assert {M.group(s) for s in st} <= {"embedding", "attention", "ffn", "final_ln", "lm_head", "sampler", "overhead"}


def test_probe_all_tokens_exact():
    data = json.load(open(PROBE))
    for run in data["runs"].values():
        for row in ecm.check(run["tokens"], M):
            assert row["err"] == 0 and row["max_stage_err"] == 0, row


def test_mac_lanes_reduce_cycles_and_energy():
    m4 = ecm.EngineModel(ecm.EngineConfig(mac_lanes=4))
    assert m4.token_cycles(10) < M.token_cycles(10) / 2
    assert m4.energy_active_j(m4.token_cycles(10)) < M.energy_active_j(M.token_cycles(10))


def test_energy_is_power_times_time():
    c = M.token_cycles(0)
    assert abs(M.energy_active_j(c) - 0.418 * c / 50e6) < 1e-12


def test_kv_bytes():
    assert M.kv_bytes(1) == 512        # 2 layers x (K and V) x 64 words x 2 bytes
