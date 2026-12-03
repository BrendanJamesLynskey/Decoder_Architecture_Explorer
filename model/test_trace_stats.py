"""Unit tests for model/trace_stats.py on synthetic fixture lines only (run: pytest model/test_trace_stats.py)."""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import trace_stats as ts  # noqa: E402


import datetime as _dt  # noqa: E402


def _t(sec):
    return (_dt.datetime(2026, 1, 1) + _dt.timedelta(seconds=sec)).isoformat() + "Z"


def A(mid, sec, tools=(), inp=2, cw=0, cr=0, out=10, text=False, model="m1", side=False):
    content = [{"type": "tool_use", "id": t, "name": n, "input": {}} for t, n in tools]
    if text:
        content.append({"type": "text", "text": "x"})
    return json.dumps({"type": "assistant", "timestamp": _t(sec), "isSidechain": side,
                       "message": {"id": mid, "model": model, "content": content,
                                   "usage": {"input_tokens": inp, "cache_creation_input_tokens": cw,
                                             "cache_read_input_tokens": cr, "output_tokens": out}}})


def R(tid, sec):
    return json.dumps({"type": "user", "timestamp": _t(sec),
                       "message": {"content": [{"type": "tool_result", "tool_use_id": tid, "content": "x"}]}})


def H(sec):
    return json.dumps({"type": "user", "timestamp": _t(sec), "message": {"content": "hi"}})


def session():
    return [H(0), A("a", 2, [("t1", "Bash")], inp=3, cw=1000, cr=0, out=50),
            R("t1", 5.5),
            A("b", 7, [("t2", "Read"), ("t3", "Agent"), ("t4", "Agent")], inp=3, cw=200, cr=1000, out=30),
            R("t2", 7.2), R("t3", 40), R("t4", 41),
            A("c", 45, [], inp=2, cw=100, cr=1200, out=400, text=True)]


def test_steps_usage_and_tool_wait():
    r = ts.extract_session(session())
    s = r["steps"]
    assert len(s) == 3
    assert s[0]["n"] == 1003 and s[0]["cr"] == 0
    assert s[1]["n"] == 203 and s[1]["cr"] == 1000
    assert s[0]["wait"] == 3.5 and s[0]["wfam"] == "shell"
    assert s[1]["wait"] == 0.2 and s[1]["agents"] == 2          # the sub-agent calls are not a tool wait
    assert s[1]["agent_wait"] == 34.0
    assert s[2]["tool"] == 0 and s[2]["wait"] is None


def test_model_time_from_trigger():
    r = ts.extract_session(session())
    assert r["steps"][1]["model_s"] == 1.5                       # 7.0 - 5.5
    assert r["steps"][2]["model_s"] == 4.0                       # 45 - 41


def test_split_message_lines_count_once_and_take_final_usage():
    lines = [H(0), A("a", 1, [("t1", "Bash")], out=5), A("a", 1.2, [], out=77, text=True), R("t1", 2)]
    r = ts.extract_session(lines)
    assert len(r["steps"]) == 1 and r["steps"][0]["out"] == 77 and r["steps"][0]["nt"] == 1


def test_seen_ids_dedupes_resumed_history():
    seen = set()
    assert ts.extract_session(session(), seen) is not None
    assert ts.extract_session(session(), seen) is None


def test_human_gap_and_turns():
    lines = session() + [H(100)] + [A("d", 101, [], cr=1300, out=5)]
    r = ts.extract_session(lines)
    assert r["human_turns"] == 2 and r["human_gaps"][-1] == 55.0


def test_stale_wait_dropped_and_human_tool_excluded():
    lines = [H(0), A("a", 1, [("t1", "Bash"), ("t2", "AskUserQuestion")]), R("t1", 5000), R("t2", 9)]
    r = ts.extract_session(lines)
    assert r["steps"][0]["wait"] is None and r["stale_waits"] == 1


def test_no_text_in_record():
    r = json.dumps(ts.extract_session(session()))
    assert "hi" not in json.loads(r).get("steps")[0].values()
    assert '"x"' not in r and "input" not in [k for k in json.loads(r)["steps"][0]]


def test_quantile_and_summarize():
    assert ts.quantile([1, 2, 3, 4, 5], 0.5) == 3
    assert ts.summarize([1, 2, 3])["p50"] == 2
    assert ts.summarize([])["n"] == 0


def test_histogram_bins_hold_min_sessions():
    pairs = [(5, "s%d" % i) for i in range(6)] + [(50, "s0"), (50, "s1"), (500, "s2")]
    h = ts.histogram(pairs, [0, 10, 100, 1000], min_sessions=5)
    assert all(b["sessions"] >= 5 for b in h)
    assert sum(b["count"] for b in h) == 9


def test_lognormal_fit_recovers_parameters():
    import random
    r = random.Random(1)
    v = [r.lognormvariate(math.log(100), 0.7) for _ in range(20000)]
    f = ts.lognormal_fit(v)
    assert abs(f["median"] - 100) < 4 and abs(f["sigma"] - 0.7) < 0.02
    assert abs(ts.robust_sigma(v) - 0.7) < 0.03
    assert ts.lognormal_fit([1.0] * 5) is None


import math  # noqa: E402


def _recs(n=8):
    out = []
    for i in range(n):
        r = ts.extract_session(session())
        r.update({"sid": "s%d" % i, "class": "unattended"})
        out.append(r)
    return out


def test_aggregate_class_and_fit_params_keys():
    recs = _recs()
    agg = ts.aggregate_class(recs, [])
    assert agg["sessions"] == 8 and agg["steps"] == 24
    assert agg["tool_call_step_share"] == round(16 / 24, 4)
    assert agg["cached_share_token_weighted"] > 0.8
    fp = ts.fit_params(recs, agg, None)["params"]
    import agent_traces as at
    allowed = set(at.TraceParams.__dataclass_fields__) | {"wait_sigma_robust_iqr", "prefix_reuse_share_later_steps"}
    assert set(fp) <= allowed
    assert fp["p_short"] == round(16 / 24, 3) and fp["fanout_width"] == 2.0


def test_classify_and_family():
    r = ts.extract_session(session())
    assert ts.classify(r, True) == "subagent" and ts.classify(r, False) == "unattended"
    assert ts.tool_family("mcp__x__y") == "mcp" and ts.tool_family("Task") == "agent"


def test_extract_directory_roundtrip(tmp_path):
    root = tmp_path / "proj"
    (root / "sess1" / "subagents").mkdir(parents=True)
    (root / "sess1.jsonl").write_text("\n".join(session()) + "\n")
    sub = [A("z%d" % i, i + 1, [("u%d" % i, "Bash")], side=True) for i in range(3)]
    (root / "sess1" / "subagents" / "agent-1.jsonl").write_text("\n".join(sub) + "\n")
    out = tmp_path / "out"
    counts = ts.extract_transcripts(str(root), str(out))
    assert counts["unattended"] == 1 and counts["subagent"] == 1
    rec = json.loads((out / "subagent.jsonl").read_text())
    main = json.loads((out / "unattended.jsonl").read_text())
    assert rec["parent"] == main["sid"]
