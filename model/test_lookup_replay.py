"""Tests of the INV-22c lookup replay on tiny synthetic fixtures (no downloaded data)."""
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts", "gpu_power"))
import lookup_replay as L  # noqa: E402
import loadgen  # noqa: E402
import public_trace_stats as P  # noqa: E402


def enc(text):
    return [hash_word(w) for w in text.split()] if text else []


def hash_word(w):
    return sum((i + 1) * ord(c) for i, c in enumerate(w)) % 100003


def brute_propose(t, pos, rule, gamma=4, nmin=2, nmax=4):
    """Reference drafter: scan the whole context t[:pos] for the longest suffix match that ends before the suffix itself."""
    for n in range(nmax, nmin - 1, -1):
        if pos < n:
            continue
        suf = t[pos - n:pos]
        ends = [e for e in range(n - 1, pos - 1) if t[e - n + 1:e + 1] == suf and e <= pos - 2]
        if ends:
            e = ends[-1] if rule == "recent" else ends[0]
            return t[e + 1:min(e + 1 + gamma, pos)]
    return []


def test_stream_drafter_equals_brute_force_scan():
    rnd = random.Random(1)
    t = [rnd.randrange(6) for _ in range(300)]          # a small alphabet: many repeats
    s = L.Stream()
    s.extend(t)
    for pos in range(2, 300):
        for rule in L.RULES:
            assert s.propose(pos, rule) == brute_propose(t, pos, rule), (pos, rule)


def test_replay_on_a_repeated_text_accepts_a_full_draft():
    block = list(range(1000, 1040))
    s = L.Stream()
    s.extend(block)                                      # the context holds the block
    s.extend(block)                                      # the turn repeats it end to end
    cells = {}
    L.replay_turn(s, 40, ["text"] * 40, "recent", "prose", cells)
    c = cells[("prose", "text", "recent")]
    # prefill step, then: the first draft needs a 2-token suffix match, then every step accepts 4 (drafts of 4 tokens, +1 bonus)
    assert c["accepted"] > 0 and c["accepted"] / c["drafted"] > 0.95
    assert c["steps"] < 40 and L.acceptance(dict(c, tokens=40))["mean_acceptance_length"] > 4.0


def test_replay_on_novel_text_drafts_nothing():
    s = L.Stream()
    s.extend(list(range(100)))
    s.extend(list(range(1000, 1050)))
    cells = {}
    L.replay_turn(s, 100, ["text"] * 50, "recent", "prose", cells)
    c = cells[("prose", "text", "recent")]
    assert c["draft_steps"] == 0 and c["plain_steps"] == c["steps"] == 50


def test_drafter_never_reads_the_future():
    rnd = random.Random(2)
    ctx = [rnd.randrange(50) for _ in range(200)]
    out = [rnd.randrange(50) for _ in range(60)]
    s = L.Stream()
    s.extend(ctx + out)
    s2 = L.Stream()
    s2.extend(ctx + out[:30] + [9999] * 30)              # same first 30 output tokens, different future
    for pos in range(201, 230):
        assert s.propose(pos, "recent") == s2.propose(pos, "recent")


def test_window_shares_match_the_gpu_harness_definition():
    rnd = random.Random(3)
    prompt = [rnd.randrange(20) for _ in range(120)]
    out = [rnd.randrange(20) for _ in range(80)]
    ref = loadgen.output_stats(prompt, out)
    s = L.Stream()
    s.extend(prompt)
    nodes = {}
    seen = set()
    sf = cx = lk = 0
    for i in range(len(out) - 3):
        g = tuple(out[i:i + 4])
        a, b = g in seen, g in s.seen4
        seen.add(g)
        sf += a
        cx += b
        lk += a or b
    w = len(out) - 3
    assert abs(sf / w - ref["self_share"]) < 1e-12 and abs(cx / w - ref["context_share"]) < 1e-12 and abs(lk / w - ref["lookup_share"]) < 1e-12
    assert abs(s.rep4 / s.pos4 - loadgen.repeated_ngram_share(prompt)) < 1e-12


def _msgs(kind="smith_tool"):
    rows = [{"role": "system", "content": "sys one two three four"}, {"role": "user", "content": "fix the failing test in module alpha"}]
    for i in range(4):
        rows.append({"role": "assistant", "content": "I will look at module alpha now",
                     "tool_calls": [{"function": {"name": "bash", "arguments": json.dumps({"command": "grep -rn alpha ."})}}]})
        rows.append({"role": "tool", "content": "module alpha one two three four five six seven"})
    rows.append({"role": "assistant", "content": "done with module alpha", "tool_calls": []})
    return P.adapt_smith_tool({"messages": json.dumps(rows)})


def test_replay_trajectory_splits_turn_types_and_segments_and_aggregates():
    r = L.replay_trajectory("smith_tool", _msgs(), enc)
    keys = set(r["cells"])
    assert {"tool_call|text|recent", "tool_call|call|recent", "prose|text|recent", "tool_call|call|earliest"} <= keys
    assert r["loops"]["tool_call"]["turns"] == 4 and r["loops"]["prose"]["turns"] == 1
    agg = L.aggregate_dataset([dict(r, row=i) for i in range(5)])
    a = agg["all"]
    assert a["turns"] == 25 and 0.0 <= a["lookup_share"] <= 1.0 and a["lookup_share"] >= a["self_share"]
    assert a["recent"]["mean_acceptance_length"] >= 1.0 and agg["by_turn_type"]["prose"]["turns"] == 5
    assert agg["by_segment"]["call"]["tokens"] + agg["by_segment"]["text"]["tokens"] == a["tokens"]
    assert agg["loops"]["all"]["turns"] == 25 and len(agg["folds"]) == L.FOLDS
    assert json.dumps(agg)                                # numbers only: serialisable and no text kept


def test_nebius_command_is_the_call_segment_and_not_counted_twice():
    row = {"trajectory": [{"role": "system", "system_prompt": "be good", "text": None}, {"role": "user", "text": "go", "system_prompt": None},
                          {"role": "ai", "text": "Let me look.\n```\nls -la\n```\nThat is all.", "system_prompt": None}]}
    msgs = P.adapt_nebius_swe_agent(row)
    segs = L.segments("nebius_swe_agent", msgs[2])
    assert [k for k, _ in segs] == ["text", "call", "text"] and segs[1][1].startswith("```") and "".join(x for _, x in segs) == msgs[2]["text"]


def test_rules_replayed_one_after_the_other_on_one_stream_do_not_leak_the_turn_into_each_other():
    rnd = random.Random(5)
    t = [rnd.randrange(8) for _ in range(400)]
    s = L.Stream()
    s.extend(t)
    for pos in range(2, 400):                        # recent over the whole stream first, then earliest from the start again
        s.propose(pos, "recent")
    for pos in range(2, 400):
        assert s.propose(pos, "earliest") == brute_propose(t, pos, "earliest"), pos
