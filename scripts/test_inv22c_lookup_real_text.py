#!/usr/bin/env python3
"""Tests of inv22c_lookup_real_text.py: the committed JSON and write-up are the generated ones, the GPU figures are recomputed from the
run's zip, and no text of any trajectory or output is in the committed files.

    python3 -m pytest scripts/test_inv22c_lookup_real_text.py -q
"""
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import inv22c_lookup_real_text as m  # noqa: E402


def test_committed_json_and_markdown_are_the_generated_ones():
    o = m.build(m.ZIP, m.REPLAY, m.FORCED, m.CAL)
    assert json.loads(json.dumps(o, sort_keys=True)) == json.load(open(m.OUT_JSON))
    assert m.render(json.load(open(m.OUT_JSON))) == open(m.OUT_MD).read()


def test_gpu_figures_recomputed_from_the_zip():
    runs, outs, log, env = m.load_run(m.ZIP)
    assert len(runs) == 6 and len(outs) == 6 and env["gpu"]["name"] == "NVIDIA L4"
    o = json.load(open(m.OUT_JSON))["gpu"]
    n = sum(len(v["requests"]) for k, v in outs.items() if k[0] == "baseline")
    assert o["loops"]["baseline"]["requests"] == n == o["repetition"]["baseline"]["requests"]
    assert o["repetition"]["baseline"]["requests_stopped_before_planned_length"] == sum(
        1 for k, v in outs.items() if k[0] == "baseline" for r in v["requests"] if r["n_out"] < r["planned_out"])
    assert 3.0 < o["mean"]["acceptance"]["mean_acceptance_length"] < 4.5


def test_replay_numbers_are_consistent():
    r = json.load(open(m.OUT_JSON))["replay"]
    for d in list(r["datasets"].values()) + [r["pooled"]]:
        a = d["all"]
        assert a["lookup_share"] >= max(a["self_share"], a["context_share"]) and a["lookup_share"] <= a["self_share"] + a["context_share"] + 1e-9
        assert a["recent"]["mean_acceptance_length"] >= 1.0 and 1.0 <= a["recent"]["tokens_per_step"] <= a["recent"]["mean_acceptance_length"]
        assert abs(d["by_segment"]["call"]["tokens"] + d["by_segment"]["text"]["tokens"] - a["tokens"]) == 0
    assert sum(d["trajectories"] for d in r["datasets"].values()) == r["pooled"]["trajectories"]


def test_no_text_and_no_banned_wording_in_committed_files():
    md = open(m.OUT_MD).read()
    for banned in (r"\bwe\b", r"\bour\b", r"\bus\b", "AI coding assistant", "added later", "post hoc"):
        assert not re.search(banned, md, flags=re.I), banned
    js = open(m.OUT_JSON).read() + open(m.REPLAY).read()
    assert "/home/" not in js and "```" not in js
