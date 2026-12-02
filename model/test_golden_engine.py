#!/usr/bin/env python3
"""Self-checks of model/golden_engine.py (no torch; runs in CI). Exit 0 if all pass.

    python3 model/test_golden_engine.py
"""
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from golden import GoldenDecoderLayer, to16  # noqa: E402
from golden_engine import (GoldenEngine, argmax_low, topk_low, xorshift32, sample_topk, lm_head,  # noqa: E402
                           VOCAB, MAX_SEQ_LEN, SEED_ZERO_SUBST)

FAILS = []


def check(name, cond):
    print("%-60s %s" % (name, "ok" if cond else "FAIL"))
    if not cond:
        FAILS.append(name)


def rand_engine(seed):
    r = random.Random(seed)
    q = lambda sd: to16(int(round(r.gauss(0, sd) * 256)))
    mat = lambda a, b, sd: [[q(sd) for _ in range(b)] for _ in range(a)]
    vec = lambda n, mu, sd: [to16(int(round(r.gauss(mu, sd) * 256))) for _ in range(n)]
    layers = [GoldenDecoderLayer(mat(64, 64, .15), mat(64, 64, .15), mat(64, 64, .15), mat(64, 64, .15),
                                 mat(64, 256, .15), mat(256, 64, .1), vec(256, 0, .1), vec(64, 0, .1),
                                 vec(64, 1, .1), vec(64, 0, .1), vec(64, 1, .1), vec(64, 0, .1)) for _ in range(2)]
    return GoldenEngine(mat(VOCAB, 64, .5), mat(MAX_SEQ_LEN, 64, .1), layers, vec(64, 1, .1), vec(64, 0, .1))


# Sampler primitives
check("argmax ties go to the lowest index", argmax_low([3, 7, 7, 1, 7]) == 1)
check("argmax of a single element", argmax_low([-5]) == 0)
check("top-k order: value descending, ties to the lower ID",
      topk_low([5, 9, 9, 2, 9, 8], 4) == [(1, 9), (2, 9), (4, 9), (5, 8)])
check("top-k with k = 1 equals argmax", topk_low([4, 6, 6, 1], 1) == [(1, 6)])
x, seen = 1, set()
for _ in range(1000):
    x = xorshift32(x); seen.add(x)
check("xorshift32 never reaches 0 and does not repeat in 1000 steps", 0 not in seen and len(seen) == 1000)
check("xorshift32 known value from state 1", xorshift32(1) == 270369)
counts = [0] * 4
st = 12345
for _ in range(4000):
    t, st, d = sample_topk([100, 0, -100, -300] + [-2000] * 10, 4, st)
    counts[t] += 1
check("top-k sampling: picks only top-k IDs", sum(counts) == 4000)
check("top-k sampling: the top logit is picked most often", counts[0] == max(counts))
lg = [to16(random.Random(3).randint(-3000, 3000)) for _ in range(VOCAB)]
t, st2, d = sample_topk(lg, 8, 99)
check("top-k sampling: r is below the probability total", 0 <= d["r"] < d["total"])
check("top-k sampling: chosen ID is one of the top 8", t in [v for v, _ in topk_low(lg, 8)])

# LM head saturation and width
f = [32767] * 64
check("LM head saturates (no wrap) for extreme inputs", lm_head(f, [[32767] * 64, [-32768] * 64]) == [32767, -32768])

# Engine behaviour
e = rand_engine(1)
a = e.generate([5, 17, 300], 10)
b = e.generate([5, 17, 300], 10)
check("greedy generation is deterministic", a == b and len(a) == 10)
p1 = e.generate([40, 41, 42, 43], 6)
p2 = e.generate([400, 2], 6)
e.reset()
for t in [40, 41, 42, 43]:
    n1 = e.step(t)
seq = [n1]
for _ in range(5):
    seq.append(e.step(seq[-1]))
e.reset()
for t in [400, 2]:
    n2 = e.step(t)
seq2 = [n2]
for _ in range(5):
    seq2.append(e.step(seq2[-1]))
check("REQ-FUN-4: back-to-back prompts equal each run alone", seq == p1 and seq2 == p2)
s1 = e.generate([9, 8, 7], 12, mode="topk", k=5, seed=77)
s2 = e.generate([9, 8, 7], 12, mode="topk", k=5, seed=77)
s3 = e.generate([9, 8, 7], 12, mode="topk", k=5, seed=78)
check("REQ-FUN-2: top-k is deterministic for a seed", s1 == s2)
check("REQ-FUN-2: a different seed changes the sample", s1 != s3)
e.reset(seed=0)
check("seed 0 is replaced by the non-zero constant", e.rng == SEED_ZERO_SUBST)
g1 = e.generate([9, 8, 7], 5, mode="topk", k=1, seed=5)
rng_after = e.rng
g2 = e.generate([9, 8, 7], 5)
check("k = 1 is greedy and does not advance the random state", g1 == g2 and rng_after == 5)
e.reset()
for p in range(MAX_SEQ_LEN):
    e.step(p % VOCAB)
    if p in (0, 1, 63, 126):
        check("REQ-FUN-3: not full after position %d" % p, not e.status["context_full"])
check("REQ-FUN-3: context full after position 127", e.status["context_full"] and e.status["pos"] == 128)
try:
    e.step(1)
    refused = False
except RuntimeError:
    refused = True
check("REQ-FUN-3: the 129th token is refused", refused)
e.reset()
check("reset clears context full and position", not e.status["context_full"] and e.status["pos"] == 0)

# REQ-FUN-5: token mask (constrained decoding)
check("mask: argmax over allowed IDs only", argmax_low([9, 3, 9, 5], [False, True, False, True]) == 3)
check("mask: top-k returns fewer than k when fewer are allowed",
      topk_low([1, 8, 3, 8, 2], 4, [True, False, True, True, False]) == [(3, 8), (2, 3), (0, 1)])
e.set_mask(None)
e.reset()
free = [e.step(t) for t in [11, 12, 13]]
allowed = [7, 100, 333, 511]
e.set_mask(allowed)
e.reset()
outs = [e.step(t) for t in [11, 12, 13]]
lg = e.last["logits"]
check("mask: greedy output is always an allowed ID", all(o in allowed for o in outs))
check("mask: greedy output is the best allowed logit", outs[-1] == max(allowed, key=lambda v: (lg[v], -v)))
e.reset(seed=3)
tk = [e.step(t, mode="topk", k=8) for t in [11, 12, 13, 14, 15]]
check("mask: top-k with k > allowed count samples only allowed IDs", all(o in allowed for o in tk))
e.set_mask([42])
e.reset(seed=3)
r0 = e.rng
check("mask: a single allowed ID always comes out", e.step(5, mode="topk", k=4) == 42 and e.step(6) == 42)
check("mask: top-k with one candidate still advances the random state", e.rng == xorshift32(r0))
e.set_mask([])
e.reset()
try:
    e.step(1)
    refused = False
except RuntimeError:
    refused = True
check("mask: an empty mask refuses the token and keeps the position", refused and e.status["pos"] == 0)
e.set_mask(None)
check("mask words: all ones after clearing the mask", e.mask_words() == [0xFFFFFFFF] * 16)
e.set_mask([0, 33, 511])
check("mask words: bit b of word w is token 32w + b",
      e.mask_words()[0] == 1 and e.mask_words()[1] == 2 and e.mask_words()[15] == 0x80000000)
e.set_mask(None)

# REQ-FUN-6: prefill mode
e.reset()
for t in [21, 22, 23]:
    e.step(t)
full = e.step(24)
full_logits = e.last["logits"]
e.reset()
for t in [21, 22, 23]:
    e.prefill(t)
fast = e.step(24)
check("prefill: same next token and logits as full steps", fast == full and e.last["logits"] == full_logits)
e.reset(seed=9)
e.prefill(3)
check("prefill: no logits, position advances, random state untouched",
      "logits" not in e.last and e.status["pos"] == 1 and e.rng == 9)
check("prefill: generate() with and without fast prefill agree (greedy)",
      e.generate([5, 6, 7, 8], 8) == e.generate([5, 6, 7, 8], 8, fast_prefill=False))

print("ENGINE_SELFTEST %s (%d failed)" % ("PASS" if not FAILS else "FAIL", len(FAILS)))
sys.exit(1 if FAILS else 0)
