"""Tests of the INV-26 post-processing (no simulation): the committed write-up is reproduced from the raw file and its figures follow it."""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import inv26_memory_without_hbm as m  # noqa: E402


def test_label_and_ratio_helpers():
    assert m.label("lp8-tp4") == "LPDDR5X, 8 channels, 4 chips per instance"
    assert m.label("lp8-tp8-fp8") == "LPDDR5X, 8 channels, 8 chips per instance, FP8 weights"
    assert m.label("hbm-4-fp8").endswith("FP8 weights") and m.label("ddr5-8") == "DDR5, 8 channels"
    assert m.ratio(2.0, 4.0) == 0.5 and m.ratio(None, 1.0) is None and m.fx(None) == "n/a"


def test_verdict_follows_the_rows():
    D, V, out = m.build()
    for c in V["cells"]:
        costs = [D.cost(c["size"], c["workload"], d) for d in D.nohbm_names(c["size"])]
        costs = [x for x in costs if x is not None]
        assert (min(costs) if costs else None) == c["usd_best_no_hbm"]
        if c["usd_best_no_hbm"] and c["usd_hbm_capacity_first"]:
            assert abs(c["no_hbm_over_hbm"] - c["usd_best_no_hbm"] / c["usd_hbm_capacity_first"]) < 1e-12
    assert V["beats_best_gpu_any"] == 0 and V["beats_best_gpu_70b"] == 0           # RQ-19: no cell beats the best GPU
    assert V["variant_cells_meeting_target_at_default_chips"]["70b"] == 0
    for r in out["rows"]:
        if r["status"] == "no-pass":
            assert (r.get("cost") or {}).get("usd_per_task") is None


def test_the_committed_files_are_reproduced():
    D, V, out = m.build()
    m.texts(D, V, out)
    text = m.md(D, V, out)
    assert open(m.OUT_MD).read() == text
    saved = json.load(open(m.OUT_JSON))
    assert saved["answer_md"] == out["answer_md"] and saved["verdict"]["contradicted"] == V["contradicted"]


def test_writeup_rules():
    text = open(m.OUT_MD).read()
    import re
    for w in ("we", "our", "us", "ours"):
        assert not re.search(r"\b%s\b" % w, text, re.I), w
    assert "post hoc" not in text.lower() and "added later" not in text.lower()
    for para in text.split("\n\n"):
        if not para.startswith(("|", "#", "- ", "![")):
            assert len(para.split()) <= 100, para[:60]          # a report paragraph (the 70-word rule belongs to the site text)
