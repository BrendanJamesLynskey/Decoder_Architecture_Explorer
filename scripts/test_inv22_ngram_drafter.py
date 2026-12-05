#!/usr/bin/env python3
"""Tests of inv22_ngram_drafter.py: the committed JSON and write-up are the generated ones, the calibration ties to the L4 zip and to
the simulator's constants, the L4 check ties to the measured run, and the dated prediction was made with that model.

    python3 -m pytest scripts/test_inv22_ngram_drafter.py -q
"""
import json
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import inv22_ngram_drafter as m  # noqa: E402

RES = m.RES


@pytest.fixture(scope="module")
def raw():
    return json.load(open(m.RAW))


@pytest.fixture(scope="module")
def out(raw):
    return m.build(raw)


def test_committed_json_and_markdown_are_the_generated_ones(out):
    assert json.loads(json.dumps(out, sort_keys=True)) == json.load(open(m.OUT_JSON)), "regenerate: python3 scripts/inv22_ngram_drafter.py"
    assert m.render(out) == open(m.OUT_MD).read()


def test_calibration_ties_to_the_zip_and_to_the_simulator_constants(raw, out):
    p = m.pooled_position_rates(m.zip_log())
    assert p["accepted"] == 6541 and p["drafted"] == 10600 and round(p["verify_steps"]) == 2650     # the INV-04b diagnosis's counts
    assert abs(p["mean_acceptance_length_line_mean"] - 3.52) < 0.01
    assert all(0 < b <= a < 1 for a, b in zip(p["rates"], p["rates"][1:]))
    c = raw["calibration"]
    assert c["requests"] == 95 and c["output_tokens"] == 2051 + 5439                       # the run's requests_ok and output tokens
    assert c["per_concurrency"]["2"]["requests"] == 24 and c["per_concurrency"]["8"]["requests"] == 71
    assert out["calibration"]["constants_equal_inputs"]
    sim = os.path.join(m.ROOT, "..", "Disaggregated_Inference_Sim", "src")
    if os.path.isdir(sim):
        sys.path.insert(0, sim)
        try:
            from disagg_sim.speculative import LOOKUP_CALIBRATION
        except ImportError:
            pytest.skip("simulator without the lookup drafter next to the repository")
        assert abs(LOOKUP_CALIBRATION["share"] - c["share_output_token_weighted"]) < 5e-5
        assert all(abs(a - b) < 5e-5 for a, b in zip(LOOKUP_CALIBRATION["position_rates"], p["rates"]))


def test_l4_check_ties_to_the_committed_prediction_and_the_measured_run(out):
    committed = json.load(open(m.COMMITTED))
    deltas = {(r["concurrency"], r["config"]): r for r in json.load(open(os.path.join(RES, "inv04_gpu_vs_prediction.json")))["rows"]}
    for r in out["l4_check"]:
        c = r["concurrency"]
        assert r["baseline_equals_committed"]                                              # the simulator's baseline is unchanged
        head = next(x for x in committed["rows"] if x["gpu"] == "l4" and x["sweep_preset"] == "colab" and x["concurrency"] == c
                    and x["config"] == "spec_ngram" and x.get("alpha_assumption") == 0.5)
        assert abs(r["variants"]["head_alpha_0.5"]["j_per_task_pct"] - head["delta_pct"]["j_per_task"]) < 1e-6   # the committed prediction, reproduced
        assert abs(r["measured"]["j_per_task_pct"] - deltas[(c, "spec_ngram")]["j_per_task_measured_pct"]) < 1e-9
        assert r["sign_lookup"] == "agrees" and r["variants"]["lookup"]["j_per_task_pct"] < 0 < r["variants"]["head_alpha_0.5"]["j_per_task_pct"]
        assert abs(r["error_pp"]["j_per_task"] - (r["variants"]["lookup"]["j_per_task_pct"] - r["measured"]["j_per_task_pct"])) < 1e-12


def test_at_scale_tables(out):
    sc = out["scale"]
    assert len(sc["cells"]) == 12 and sc["curves"] == ["power", "linear"]
    for c in sc["cells"]:
        for cv in sc["curves"]:
            e = [c["lookup"][cv]["%g" % s]["energy_j_p50"] for s in sc["shares"]]
            assert all(a >= b - 1.5 for a, b in zip(e, e[1:]))               # more repeated text costs no more, to within the seed noise (points)
            assert e[0] > 0                                                   # nothing repeating costs energy
        # below the calibration share the linear curve accepts less than the power curve, so it saves no more
        for s in [x for x in sc["shares"] if x < 0.3658]:
            assert c["lookup"]["linear"]["%g" % s]["energy_j_p50"] >= c["lookup"]["power"]["%g" % s]["energy_j_p50"] - 1.5
        assert c["lookup"]["power"]["0"]["tokens_per_verify"] == 1.0


def test_prediction_file_is_dated_complete_and_ordered(out):
    d = json.load(open(m.PREDICTION))
    assert d["date"] == "2026-12-05" and d["committed_before_any_respec_run"] and len(d["rows"]) == 12      # 4 GPUs x 3 repeats
    for r in d["rows"]:
        lo, hi = r["pred_range_j_per_task_pct"]
        assert lo >= hi                                                      # linear (less acceptance) saves less than power
        a, b = r["pred_mean_acceptance_length_range"]
        assert 1.0 <= a <= b <= 5.0
        assert 0 < r["prompt_share_repeated_4gram"] < 0.5                    # version-2 prompts repeat much less than version 1 (0.37)
    assert d["earlier_predictions_untouched"] == ["inv06_gpu_predictions.json (committed 4 Dec 2026, simulator e963e96)"]
    assert json.load(open(m.COMMITTED))["simulator_commit"] == "e963e96"                                         # that file was not regenerated


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
