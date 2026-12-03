"""Unit tests for model/agent_traces.py (run: pytest model/test_agent_traces.py)."""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import agent_traces as at  # noqa: E402


def test_deterministic_same_seed():
    p = at.PRESETS["tiny"]
    assert at.to_jsonl(at.generate(p, 30, 5)) == at.to_jsonl(at.generate(p, 30, 5))


def test_different_seed_differs():
    p = at.PRESETS["tiny"]
    assert at.to_jsonl(at.generate(p, 30, 5)) != at.to_jsonl(at.generate(p, 30, 6))


def test_jsonl_one_task_per_line_with_fields():
    text = at.to_jsonl(at.generate(at.PRESETS["tiny"], 10, 1))
    lines = text.splitlines()
    assert len(lines) >= 10
    for l in lines:
        t = json.loads(l)
        assert t["steps"]
        for s in t["steps"]:
            assert set(s) == {"new_input_tokens", "prefix_reused_tokens", "output_tokens", "tool_wait_ms", "structured"}


def test_tiny_fits_engine_context():
    for seed in range(20):
        for t in at.generate(at.PRESETS["tiny"], 20, seed):
            for s in t["steps"]:
                assert s["prefix_reused_tokens"] + s["new_input_tokens"] + s["output_tokens"] <= 128


def test_context_chains_and_last_wait_zero():
    for t in at.generate(at.PRESETS["tiny"], 20, 2):
        ctx = t["steps"][0]["prefix_reused_tokens"]
        for s in t["steps"]:
            assert s["prefix_reused_tokens"] == ctx
            ctx += s["new_input_tokens"] + s["output_tokens"]
        assert t["steps"][-1]["tool_wait_ms"] == 0.0


def test_first_step_reuses_shared_prefix():
    p = at.PRESETS["tiny"]
    for t in at.generate(p, 20, 3):
        if t["parent"] is None:
            assert t["steps"][0]["prefix_reused_tokens"] == p.system_tokens + p.tool_def_tokens


def test_fanout_children_share_parent_context():
    p = at.replace(at.PRESETS["tiny"], fanout_prob=1.0, fanout_width=3)
    tasks = at.generate(p, 10, 4)
    by = {t["task"]: t for t in tasks}
    kids = [t for t in tasks if t["parent"] is not None]
    assert kids
    for k in kids:
        par = by[k["parent"]]
        ctx = par["steps"][k["fork_step"]]
        assert k["shared_prefix_tokens"] == ctx["prefix_reused_tokens"] + ctx["new_input_tokens"] + ctx["output_tokens"]
        assert k["steps"][0]["prefix_reused_tokens"] == k["shared_prefix_tokens"]
    assert len({k["parent"] for k in kids}) >= 1


def test_no_fanout_when_probability_zero():
    p = at.replace(at.PRESETS["tiny"], fanout_prob=0.0)
    assert all(t["parent"] is None for t in at.generate(p, 20, 1))


def test_structured_share_follows_parameter():
    p = at.replace(at.PRESETS["tiny"], p_short=1.0)
    assert all(s["structured"] for t in at.generate(p, 20, 1) for s in t["steps"])
    p = at.replace(at.PRESETS["tiny"], p_short=0.0)
    assert not any(s["structured"] for t in at.generate(p, 20, 1) for s in t["steps"])


def test_realistic_is_thousands_of_tokens_and_input_heavy():
    st = at.stats(at.generate(at.PRESETS["realistic"], 20, 1))
    assert st["input_tokens_total"] / st["tasks"] > 10000
    assert st["input_to_output"] > 20


def test_steps_parameter_changes_length():
    a = at.replace(at.PRESETS["tiny"], steps_mean=1.0, fanout_prob=0)
    assert all(len(t["steps"]) == 1 for t in at.generate(a, 20, 1))
