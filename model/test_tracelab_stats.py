"""Tests of the INV-23 TraceLab loader on a tiny synthetic fixture (no downloaded data; run: pytest model/test_tracelab_stats.py)."""
import gzip
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tracelab_stats as T  # noqa: E402
import trace_stats as ts  # noqa: E402


def _z(sec):
    return "2026-01-01T00:%02d:%06.3fZ" % (int(sec // 60), sec % 60)


def ev(kind, sec, **kw):
    return dict(event_type=kind, timestamp=_z(sec), **kw)


def tool(name, emit, wall_s, ident="c"):
    return dict(tool_name=name, tool_call_id=ident, emitted_at=_z(emit), result_at=_z(emit + wall_s),
                tool_wall_latency_ms=int(wall_s * 1000), tool_internal_latency_ms=None)


def row(sid, i, events, tools=(), provider="claude", model="claude-opus-4-8", new=1000, prefix=0, cw=None, out=50):
    return dict(provider=provider, session_id=sid, round_index=i, model=model, newly_append_tokens=new, prefix_tokens=prefix,
                claude_cache_creation_input_tokens=cw, output_tokens=out, timing_events=list(events), tools=list(tools))


def claude_session(sid="s", n_user=1, model="claude-opus-4-8"):
    return [row(sid, 0, [ev("user_message", 0), ev("reasoning", 2), ev("tool_call", 3)], [tool("Bash", 3, 4.0)], model=model,
                new=1200, cw=1000),
            row(sid, 1, [ev("tool_result", 7), ev("reasoning", 8.5), ev("tool_call", 9)],
                [tool("Read", 9, 0.1), tool("Agent", 9, 30.0, "d")], model=model, new=300, prefix=1200, cw=250, out=80),
            row(sid, 2, [ev("tool_result", 39), ev("text", 43)], [], model=model, new=100, prefix=1500, cw=0, out=400)]


def test_claude_record_fields():
    r = T.session_record(claude_session())
    s = r["steps"]
    assert len(s) == 3 and s[0]["n"] == 1200 and s[0]["cw"] == 1000 and s[1]["cr"] == 1200 and s[1]["n"] == 300
    assert s[0]["wait"] == 4.0 and s[0]["wfam"] == "shell"
    assert s[1]["wait"] == 0.1 and s[1]["agents"] == 1           # the sub-agent call is not a tool wait
    assert s[0]["model_s"] == 3.0 and s[1]["model_s"] == 2.0 and s[2]["model_s"] == 4.0
    assert s[2]["tool"] == 0 and s[2]["wait"] is None
    assert r["human_turns"] == 1 and T.classify(r) == "unattended"


def test_human_gap_and_interactive_rule():
    rows = claude_session()
    for k, t in enumerate((100, 200)):
        rows.append(row("s", 3 + k, [ev("user_message", t), ev("text", t + 3)], new=50, prefix=1600, cw=0))
    r = T.session_record(rows)
    assert r["human_turns"] == 3 and T.classify(r) == "interactive"
    assert r["human_gaps"][0] == 57.0                              # 100 - 43
    assert [x["turn"] for x in r["steps"]] == [1, 1, 1, 2, 3]


def test_codex_model_time_uses_usage_report_and_untimed_flag():
    rows = []
    for i in range(6):
        t0 = 10.0 * i
        rows.append(row("c", i, [ev("tool_result", t0 + 1), ev("reasoning", t0 + 1), ev("tool_call", t0 + 1), ev("usage_report", t0 + 3)],
                        [tool("shell", t0 + 1, 0.0)], provider="codex", model="gpt-5-codex", new=500, prefix=1000, out=40))
    r = T.session_record(rows)
    assert r["timing_recorded"] is False and all(s["wait"] is None for s in r["steps"])
    assert r["steps"][0]["model_s"] is None and r["steps"][1]["model_s"] == 10.0   # usage report at 13 minus the last event of round 0 (3)


def test_codex_timed_and_autoreview():
    rows = [row("c", i, [ev("reasoning", 10 * i + 1), ev("usage_report", 10 * i + 2)], [tool("exec_command", 10 * i + 1, 3.0)],
                provider="codex", model="gpt-5.5") for i in range(6)]
    r = T.session_record(rows)
    assert r["timing_recorded"] is True and r["steps"][0]["wait"] == 3.0 and r["steps"][0]["wfam"] == "shell"
    rows = [row("a", i, [ev("user_message", i), ev("usage_report", i + 1)], provider="codex", model="codex-auto-review") for i in range(4)]
    assert T.classify(T.session_record(rows)) == "autoreview"


def test_tool_family_names():
    assert T.tool_family("codex", "write_stdin") == "shell" and T.tool_family("codex", "wait_agent") == "agent"
    assert T.tool_family("claude", "Read") == "read" and T.tool_family("claude", "AskUserQuestion") == "human"


def test_extract_and_aggregate_roundtrip(tmp_path):
    src = tmp_path / "t.jsonl.gz"
    with gzip.open(src, "wt") as f:
        for k in range(6):
            for r in claude_session("s%d" % k, model="claude-opus-4-8" if k < 3 else "claude-sonnet-5"):
                f.write(json.dumps(r) + "\n")
    out = tmp_path / "x"
    counts = T.extract(str(src), str(out))
    assert counts["claude_unattended"] == 6
    agg = T.aggregate_all(str(out))
    c = agg["classes"]["claude_unattended"]
    assert c["sessions"] == 6 and c["steps"] == 18
    assert set(agg["by_model"]["claude_unattended"]["groups"]) == set() or agg["by_model"]["claude_unattended"]["unpublished_sessions"] == 6  # 3 per tier < 5
    assert "agent-timed-public" in agg["presets"]
    assert "params" in agg["presets"]["agent-timed-public"] and "steps_mean" in agg["presets"]["agent-timed-public"]["params"]
    # nothing but numbers and tool families in the extract
    blob = (out / "claude_unattended.jsonl").read_text()
    assert "s0" not in blob and "Bash" not in blob


def test_split_by_model_in_trace_stats():
    def rec(sid, m):
        return T.session_record(claude_session(sid, model=m)) | {"sid": sid}
    recs = [rec("a%d" % i, "claude-opus-4-8") for i in range(5)] + [rec("b%d" % i, "claude-sonnet-5") for i in range(5)] + [rec("c", "x")]
    g = ts.aggregate_by_model(recs, key=ts.model_family)
    assert set(g["groups"]) == {"opus", "sonnet"} and g["unpublished_sessions"] == 1
    assert g["groups"]["opus"]["sessions"] == 5
