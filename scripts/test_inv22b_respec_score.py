#!/usr/bin/env python3
"""Tests of inv22b_respec_score.py: the committed JSON and write-up are the generated ones, every score is recomputed from the run's
zip and the committed prediction, and the prediction file is read, not written.

    python3 -m pytest scripts/test_inv22b_respec_score.py -q
"""
import json
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import inv22b_respec_score as m  # noqa: E402


@pytest.fixture(scope="module")
def committed():
    return json.load(open(m.OUT_JSON))


@pytest.fixture(scope="module")
def parts():
    pred = json.load(open(m.PREDICTION))
    runs, log, env = m.load_zip(m.ZIP)
    return pred, runs, log, env


def test_committed_json_and_markdown_are_the_generated_ones(committed):
    pytest.importorskip("tokenizers")
    tok = committed.get("prompt_share") and m.default_tokenizer()
    if not tok:
        pytest.skip("tokenizer.json of the stand-in not on this machine: the prompt-share part cannot be regenerated")
    o = m.build(m.ZIP, tok)
    assert json.loads(json.dumps(o, sort_keys=True)) == committed
    assert m.render(o) == open(m.OUT_MD).read()


def test_scores_recompute_from_the_zip_and_the_prediction(parts, committed):
    pred, runs, log, env = parts
    rows, mean, lines = m.score(runs, log, pred, [0, 1, 2])
    assert len(rows) == 3 and len(lines) == 19
    for r in rows:
        b, s = runs[("baseline", 8, r["repeat"])], runs[("spec_ngram", 8, r["repeat"])]
        assert r["metrics"]["j_per_task_pct"]["measured_pct"] == pytest.approx(100 * (s["energy"]["j_per_task"] / b["energy"]["j_per_task"] - 1))
        x = r["metrics"]["j_per_task_pct"]
        assert x["position"] == ("below" if x["measured_pct"] < x["predicted_low_pct"] else "above" if x["measured_pct"] > x["predicted_high_pct"] else "inside")
        assert (x["error_pp"] == 0.0) == (x["position"] == "inside")
    # the planner's first scoring: -26.1% J per task, -23.0% latency p50, +149% tokens/s/user, 19 lines averaging 3.69
    assert mean["metrics"]["j_per_task_pct"]["measured_pct"] == pytest.approx(-26.07, abs=0.01)
    assert mean["metrics"]["task_latency_p50_pct"]["measured_pct"] == pytest.approx(-23.03, abs=0.01)
    assert mean["metrics"]["tokens_per_s_per_user_pct"]["measured_pct"] == pytest.approx(149.1, abs=0.1)
    assert mean["acceptance"]["line_mean_acceptance_length"] == pytest.approx(3.69, abs=0.005)
    assert mean["acceptance"]["position"] == "above"


def test_repeats_are_cut_from_the_log_at_the_idle_gaps(parts):
    _, runs, log, _ = parts
    lines = m.log_lines(log)
    groups = m.split_repeats(lines, 3)
    assert groups and sum(len(g) for g in groups) == len(lines)
    assert m.split_repeats(lines, 5) is None                      # a cut that does not give one group per repeat is refused


def test_pooled_acceptance_arithmetic():
    lines = [{"t_s": 0, "mean_len": 3.0, "accepted": 100, "drafted": 200, "rates": [0.8, 0.6, 0.4, 0.2]},
             {"t_s": 10, "mean_len": 2.0, "accepted": 50, "drafted": 200, "rates": [0.4, 0.3, 0.2, 0.1]}]
    p = m.pool(lines)
    assert p["verify_steps"] == 100 and p["mean_acceptance_length"] == pytest.approx(2.5) and p["position_rates"][0] == pytest.approx(0.6)
    assert m.place(5.0, 1.0, 2.0) == ("above", 3.0) and m.place(0.0, 1.0, 2.0) == ("below", -1.0) and m.place(1.5, 1.0, 2.0) == ("inside", 0.0)


def test_implied_share_inverts_the_curve():
    th = [0.2, 0.5, 0.6, 0.7]
    s = m.implied_share(1.0 + sum(0.4 ** t for t in th), th)
    assert s == pytest.approx(0.4, abs=1e-6)
    assert m.implied_share(9.0, th) is None


def test_the_prediction_is_the_committed_one_and_untouched(parts):
    pred = parts[0]
    assert pred["committed_before_any_respec_run"] is True and pred["schema"] == "inv22_respec_prediction_v1"
    src = open(os.path.join(HERE, "inv22b_respec_score.py")).read()
    assert "open(PREDICTION, \"w\")" not in src and "PREDICTION, 'w'" not in src
