"""Tests of the INV-11 public-trajectory extractor on tiny synthetic fixtures (no downloaded data)."""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import public_trace_stats as P  # noqa: E402


def count(text):
    return len(text.split())          # a stand-in tokenizer: one token per word


def _smith_row(n_steps=3):
    msgs = [{"role": "system", "content": "sys prompt here"}, {"role": "user", "content": "fix the bug now"}]
    for i in range(n_steps):
        msgs.append({"role": "assistant", "content": "look at it",
                     "tool_calls": [{"function": {"name": "bash", "arguments": json.dumps({"command": "grep -rn foo ."})}}]})
        msgs.append({"role": "tool", "content": [{"type": "text", "text": "one two three four five"}]})
    msgs.append({"role": "assistant", "content": "done", "tool_calls": []})
    return {"messages": json.dumps(msgs), "model": "m", "resolved": True}


def test_adapt_and_build_smith():
    msgs = P.adapt_smith_tool(_smith_row())
    assert [m["role"] for m in msgs][:3] == ["system", "user", "assistant"]
    r3, r9 = P.build_records(msgs, count, "s0")
    assert len(r3["steps"]) == 4 and len(r9["steps"]) == 4
    s0, s1 = r3["steps"][0], r3["steps"][1]
    assert s0["cr"] == 3 and s0["n"] + s0["cr"] == 7   # system 3 words + user 4 words
    assert s1["cr"] == s0["n"] + s0["cr"]                                     # the previous whole input is the reusable prefix
    assert s1["n"] == s1["prev_out"] + 5                                      # previous output plus the 5-word tool result
    assert r3["steps"][3]["tool"] == 0 and r3["steps"][0]["tool"] == 1
    assert r9["steps"][0]["calls"][0][0] == "search"                          # grep is a search
    assert r3["steps"][0]["wait"] is None and r3["first_ts"] is None          # no timings are invented


def test_nebius_adapter_takes_last_fenced_block():
    row = {"trajectory": [
        {"role": "system", "system_prompt": "be good", "text": None},
        {"role": "user", "text": "issue text"},
        {"role": "ai", "text": "Let us open it.\n\n```\nopen a.py\n```"},
        {"role": "user", "text": "file contents"},
        {"role": "ai", "text": "no code here"}]}
    msgs = P.adapt_nebius_swe_agent(row)
    assert msgs[2]["calls"] == [("open", {"command": "open a.py"})] and msgs[4]["calls"] == []
    assert P.command_category("open", {"command": "open a.py"}) == "file_read"


def test_categories():
    cat = P.command_category
    assert cat("bash", {"command": "cat x.py"}) == "file_read"
    assert cat("bash", {"command": "sed -n 1,5p x"}) == "file_read"
    assert cat("bash", {"command": "python run.py"}) == "shell"
    assert cat("str_replace_editor", {"command": "view", "path": "a"}) == "file_read"
    assert cat("str_replace_editor", {"command": "str_replace"}) == "edit"
    assert cat("submit", {}) == "other"
    assert cat("python", {"command": "python a.py"}) == "shell"


def test_aggregate_runs_unchanged_aggregators(tmp_path):
    recs3, recs9 = [], []
    for i in range(8):
        r3, r9 = P.build_records(P.adapt_smith_tool(_smith_row(2 + i % 3)), count, "d-%d" % i, model="m")
        recs3.append(r3)
        recs9.append(r9)
    for name in ("nebius_swe_agent", "smith_tool"):
        (tmp_path / (name + "_info.json")).write_text("{}")
        P.write_jsonl(str(tmp_path / (name + "_t3.jsonl")), [dict(r, sid=name + "-" + r["sid"].split("-")[1]) for r in recs3])
        P.write_jsonl(str(tmp_path / (name + "_t9.jsonl")), [dict(r, sid=name + "-" + r["sid"].split("-")[1]) for r in recs9])
    res = P.aggregate_all(str(tmp_path), {"nebius_swe_agent": {}, "smith_tool": {}})
    tr = res["classes"]["nebius_swe_agent"]["trace"]
    assert tr["sessions"] == 8 and "date_range" not in tr
    assert res["classes"]["nebius_swe_agent"]["tool_calls"]["duration_s_by_category"] == {}      # no timings, none invented
    assert "agent_public" in res["fit_params"] and "wait_median_ms" not in res["fit_params"]["agent_public"]["params"]
    assert 0 < tr["cached_share_token_weighted"] <= 1
