"""Tests of vs_prediction.py: the generated file agrees with the write-up's table and the committed predictions are untouched.
Run: python3 -m pytest scripts/gpu_power/test_vs_prediction.py -q"""
import json
import os
import subprocess
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import vs_prediction as vp  # noqa: E402

ROOT = vp.ROOT


@pytest.fixture(scope="module")
def data():
    return vp.build()


def row(d, cfg, conc):
    return next(r for r in d["rows"] if r["config"] == cfg and r["concurrency"] == conc)


def test_twelve_rows_and_summary(data):
    assert len(data["rows"]) == 12
    s = data["summary"]
    assert (s["sign_compared"], s["sign_agrees"]) == (9, 7)
    assert s["sign_differs"] == ["spec_ngram@2", "spec_ngram@8"]
    assert round(s["median_abs_error_pp_all_rows"], 1) == 17.0 and round(s["median_abs_error_pp_clean_rows"], 1) == 3.7


def test_rows_match_writeup_table(data):
    # (config, conc, predicted, measured, sign, output tokens against baseline, all to one decimal) from the write-up's table
    table = [("prefix_cache", 2, -18.5, -15.0, "agrees", 0.0), ("prefix_cache", 8, -26.9, -35.8, "agrees", 0.0),
             ("kv_fp8", 2, -2.3, 0.1, "not compared", 0.0), ("kv_fp8", 8, -3.4, -7.8, "agrees", 0.0),
             ("chunked_prefill", 2, 0.8, 2.6, "agrees", 0.0), ("chunked_prefill", 8, -0.7, -4.7, "agrees", 0.0),
             ("spec_ngram", 2, 6.6, -33.1, "differs", 0.0), ("spec_ngram", 8, 10.1, -25.1, "differs", 0.0),
             ("structured", 2, 0.0, -25.4, "not compared", -49.5), ("structured", 8, 0.0, -25.1, "not compared", -55.1),
             ("all_on", 2, -16.4, -56.7, "agrees", -41.6), ("all_on", 8, -24.7, -59.1, "agrees", -48.1)]
    for cfg, c, p, m, sg, o in table:
        r = row(data, cfg, c)
        assert round(r["j_per_task_predicted_pct"], 1) == pytest.approx(p, abs=1e-9) and round(r["j_per_task_measured_pct"], 1) == pytest.approx(m, abs=1e-9)
        assert r["sign"] == sg and round(r["output_tokens_per_task_vs_baseline_pct"], 1) == pytest.approx(o, abs=1e-9), (cfg, c)


def test_reading_flags(data):
    assert {r["config"]: r["reading"] for r in data["rows"]} == {"prefix_cache": "like for like", "kv_fp8": "like for like", "chunked_prefill": "like for like",
                                                              "spec_ngram": "different mechanism", "structured": "workload changed", "all_on": "contaminated"}
    assert all(r["rerun_pending"] == (r["config"] in ("spec_ngram", "structured")) for r in data["rows"])


def test_sign_rule():
    assert vp.sign_of(-2.3, 0.1) == "not compared" and vp.sign_of(0.0, -25.0) == "not compared"
    assert vp.sign_of(6.6, -33.1) == "differs" and vp.sign_of(-1.0, -0.6) == "agrees"


def test_committed_file_current_and_predictions_untouched():
    r = subprocess.run([sys.executable, os.path.join(HERE, "vs_prediction.py"), "--check"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    out = subprocess.run(["git", "diff", "--quiet", "origin/main", "--", vp.PRED], cwd=ROOT)
    assert out.returncode == 0, "inv06_gpu_predictions.json must not change"
