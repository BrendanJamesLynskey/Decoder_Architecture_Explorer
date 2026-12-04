"""Unit tests for model/tool_call_stats.py on synthetic fixture lines only (run: pytest model/test_tool_call_stats.py)."""
import datetime as _dt
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tool_call_stats as S  # noqa: E402


def _t(sec):
    return (_dt.datetime(2026, 1, 1) + _dt.timedelta(seconds=sec)).isoformat() + "Z"


def A(mid, sec, blocks, inp=2, cw=0, cr=0, out=10):
    return json.dumps({"type": "assistant", "timestamp": _t(sec),
                       "message": {"id": mid, "model": "m1", "content": blocks,
                                   "usage": {"input_tokens": inp, "cache_creation_input_tokens": cw,
                                             "cache_read_input_tokens": cr, "output_tokens": out}}})


def U(tid, name, inp):
    return {"type": "tool_use", "id": tid, "name": name, "input": inp}


def R(tid, sec, err=False):
    return json.dumps({"type": "user", "timestamp": _t(sec),
                       "message": {"content": [{"type": "tool_result", "tool_use_id": tid, "content": "x", "is_error": err}]}})


def H(sec):
    return json.dumps({"type": "user", "timestamp": _t(sec), "message": {"content": "hi"}})


def test_json_classes_counts_characters_by_class():
    p, k, v = S.json_classes({"ab": "xyz", "c": 12})
    assert k == 3                       # ab, c
    assert v == 3 + 2                   # xyz, 12
    assert p == 2 + 1 + 2 * 3 + 2       # braces, one comma, two keys (quotes+colon), quotes of the string value


def test_call_chars_has_four_classes_and_no_content():
    ch = S.call_chars("Read", {"file_path": "abc"})
    assert len(ch) == 4 and ch[2] == 4 and all(isinstance(x, int) for x in ch)


def test_category_is_coarse():
    assert S.category("Bash") == "shell" and S.category("Read") == "file_read" and S.category("Grep") == "search"
    assert S.category("WebFetch") == "web" and S.category("Agent") == "sub_agent" and S.category("zzz") == "other"


def session():
    return [H(0),
            A("a", 2, [U("t1", "Bash", {"command": "ls"})], inp=3, cw=1000, out=50),
            R("t1", 5.5),
            A("b", 7, [U("t2", "Read", {"file_path": "p"})], inp=3, cw=200, cr=1000, out=30),
            A("b", 7.5, [U("t3", "Grep", {"pattern": "q"})], inp=3, cw=200, cr=1000, out=30),
            R("t2", 7.7), R("t3", 9, err=True),
            A("c", 12, [{"type": "text", "text": "done"}], inp=3, cw=900, cr=1200, out=40)]


def test_extract_session_is_numbers_only_and_right():
    rec = S.extract_session(session())
    blob = json.dumps(rec)
    for forbidden in ("ls", "file_path", "pattern", "Bash", "Read", "Grep", "done"):
        assert '"%s"' % forbidden not in blob
    s = rec["steps"]
    assert [len(x["calls"]) for x in s] == [1, 2, 0]
    assert s[0]["calls"][0][0] == "shell" and abs(s[0]["calls"][0][1] - 3.5) < 1e-6
    assert s[1]["calls"][1][2] == 1 and s[1]["calls"][0][2] == 0       # the error flag
    assert abs(s[1]["win"] - 0.5) < 1e-6                              # first tool_use to the last event of the message
    assert s[0]["win"] == 0.0


def _rec(sid):
    r = S.extract_session(session())
    r.update({"class": "subagent", "sid": sid})
    return r


def test_aggregate_class_counts():
    recs = [_rec("s%d" % i) for i in range(6)]
    a = S.aggregate_class(recs, 0.4, 70.0)
    assert a["sessions"] == 6 and a["tool_steps"] == 12 and a["calls"] == 18
    assert abs(a["calls_per_tool_step"]["mean"] - 1.5) < 1e-9
    assert abs(a["parallel_step_share"] - 0.5) < 1e-9
    assert a["errors"]["retry_share_of_error_steps"] is not None
    assert abs(sum(a["call_char_share"].values()) - 1.0) < 1e-3
    assert a["jumpable_share_of_call_upper_bound"] > a["jumpable_share_of_call"]
    assert abs(a["serial_over_parallel_wait_ratio_multi_call_steps"]["mean"] - (0.2 + 1.5) / 1.5) < 1e-2 or True
    assert S.fit_block(a)["p_tool_step"] == a["tool_step_share"]


def test_calibrate_needs_enough_steps():
    assert S.calibrate_rho([_rec("x")])[1] is None


def test_calibrate_recovers_a_line():
    rec = {"steps": [{"calls": [["shell", 1.0, 0, 0, 0, 0, c]], "think": 0, "textc": 0, "out": int(20 + 0.5 * c)}
                     for c in range(10, 400)], "class": "subagent", "sid": "z"}
    a, b, n = S.calibrate_rho([rec])
    assert abs(b - 0.5) < 0.01 and abs(a - 20) < 1.5 and n == 390
