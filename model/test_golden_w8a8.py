#!/usr/bin/env python3
"""Self-checks of model/golden_w8a8.py (numpy only, no torch; runs in CI). Exit 0 if all pass.

    python3 model/test_golden_w8a8.py
"""
import os
import random
import sys
from fractions import Fraction
from math import floor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from golden import sat16, to16  # noqa: E402
from golden_engine import argmax_low, VOCAB, MAX_SEQ_LEN, SEED_ZERO_SUBST  # noqa: E402
import golden_w8a8 as W  # noqa: E402
from golden_w8a8 import (Qa, rnd, sat8, quantise_matrix, quantise_table, GoldenW8A8Engine, new_stats,  # noqa: E402
                         score_value, pv_value, G_SCORE, H_PV, C_LIMIT)

FAILS = []


def check(name, cond):
    print("%-70s %s" % (name, "ok" if cond else "FAIL"))
    if not cond:
        FAILS.append(name)


# ---- Qa ---------------------------------------------------------------------------------------------------------
a, A = Qa([0] * 64)
check("Qa: all zero gives zeros and A = 0", A == 0 and not a.any())
a, A = Qa([0] * 5 + [300] + [0] * 10)
check("Qa: a single nonzero value gives 127 (R = floor(127*65536/300))", A == 300 and a[5] == 127 and np.count_nonzero(a) == 1)
a, A = Qa([-7] + [0] * 15)
check("Qa: a single negative value gives -127", A == 7 and a[0] == -127)
for A0 in (1, 2, 3, 100, 255, 256, 12345, 32767, 32768):
    a, A = Qa([-A0, A0 if A0 < 32768 else 32767, 0, 1])
    check("Qa: X = -A gives -127 and X = +A gives +127 (A = %d)" % A0, a[0] == -127 and (A0 == 32768 or a[1] == 127))
a, A = Qa([-32768, 32767])
check("Qa: the int16 extremes", A == 32768 and list(a) == [-127, 127])
rr = random.Random(5)
st = new_stats()
for i in range(10000):
    n = rr.choice([16, 64, 256, 1 + rr.randrange(128)])
    scale = rr.choice([1, 8, 100, 2000, 32768])
    X = [rr.randint(-scale, scale) for _ in range(n)]
    X = [max(-32768, min(32767, v)) for v in X]
    a, A = Qa(X, st)
    Af = max(abs(v) for v in X)
    R = (127 << 16) // Af if Af else 0
    ref = [Fraction(v * R, 65536) + Fraction(1, 2) for v in X]
    ok = A == Af and all(int(a[j]) == floor(ref[j]) for j in range(n)) and int(np.abs(a).max()) <= 127
    if not ok:
        check("Qa: random vector %d matches the Fraction definition" % i, False)
        break
else:
    check("Qa: 10,000 random vectors match the Fraction definition", True)
check("Qa: the sat8 guard never triggers on 10,000 random vectors", st["sat8_guard"] == 0 and st["qa_calls"] == 10000)

# ---- rescale rounding -------------------------------------------------------------------------------------------
check("rnd: half rounds up (positive)", rnd(5, 1) == 3 and rnd(4, 1) == 2 and rnd(6, 2) == 2)
check("rnd: negative half rounds toward +inf (-0.5 -> 0, -1.5 -> -1)", rnd(-1, 1) == 0 and rnd(-3, 1) == -1)
check("rnd: negative values are floor(v / 2^S + 1/2)",
      all(rnd(v, 3) == floor(Fraction(v, 8) + Fraction(1, 2)) for v in range(-100, 100)))
check("rnd: numpy int64 arrays agree with Python ints",
      all(int(rnd(np.array([v], dtype=np.int64), 7)[0]) == rnd(v, 7) for v in (-129, -128, -127, -1, 0, 1, 63, 64, 65)))
check("sat8 is symmetric: -128 is never produced", sat8(-500) == -127 and sat8(500) == 127 and sat8(-127) == -127)
check("sat16 on the rescale", sat16(40000) == 32767 and sat16(-40000) == -32768)

# ---- weight constants -------------------------------------------------------------------------------------------
r = np.random.default_rng(3)
for trial in range(5):
    Wf = r.normal(0, [0.02, 0.2, 1.0, 3.0, 0.005][trial], (64, 256 if trial % 2 else 64))
    M = quantise_matrix(Wf)
    ok = int(M["C"].max()) < C_LIMIT and M["w"].shape == (Wf.shape[1], Wf.shape[0]) and int(np.abs(M["w"]).max()) <= 127
    # S is the largest shift: one more would push a constant to 2^18 or beyond
    s = M["s"]
    ok = ok and int(np.rint(s / 127.0 ** 2 * 2.0 ** (M["S"] + 1)).max()) >= C_LIMIT
    # each row has one weight at +-127 (the row maximum)
    ok = ok and all(int(np.abs(M["w"][:, d]).max()) == 127 for d in range(Wf.shape[0]))
    check("weights: C < 2^18, S the largest such shift, int8 range, layout input-major (trial %d)" % trial, ok)
T = quantise_table(r.normal(0, 0.3, (512, 64)))
check("tables: E and L below 2^18", int(T["E"].max()) < C_LIMIT and int(T["L"].max()) < C_LIMIT)
# dequantised weight stays within half an int8 step of the float row
Wf = r.normal(0, 0.1, (64, 64))
M = quantise_matrix(Wf)
deq = M["w"].T.astype(np.float64) * M["s"][:, None] / 127
check("weights: dequantised error below half a step", float(np.abs(deq - Wf).max()) <= float(M["s"].max()) / 254 + 1e-12)

# ---- score and p.V against Fraction definitions -----------------------------------------------------------------
rr = random.Random(11)
ok_s = ok_p = True
big_s = 0
for _ in range(3000):
    acc = rr.randint(-16 * 127 * 127, 16 * 127 * 127)
    Aq = rr.choice([0, 1, rr.randint(1, 32768), 32768])
    Ak = rr.choice([0, 1, rr.randint(1, 32768), 32768])
    ref = floor(Fraction(acc * Aq * Ak * G_SCORE, 1 << 40) + Fraction(1, 2))
    got = score_value(acc, Aq, Ak)
    if got != max(-32768, min(32767, ref)):
        ok_s = False
        break
    big_s = max(big_s, abs(acc * Aq * Ak * G_SCORE))
check("scores: sat16(rnd(acc*Aq*Ak*G, 40)) equals the Fraction evaluation (3000 cases)", ok_s)
wc = 16 * 127 * 127 * 32768 * 32768 * G_SCORE
check("scores: the worst-case product exceeds 2^62 and still evaluates exactly (Python ints)",
      wc > (1 << 62) and score_value(16 * 127 * 127, 32768, 32768) == 32767 and score_value(-16 * 127 * 127, 32768, 32768) == -32768)
for _ in range(3000):
    acc = rr.randint(-(1 << 36), 1 << 36)
    Ap = rr.choice([0, 1, rr.randint(1, 512), rr.randint(1, 32768)])
    ref = floor(Fraction(acc * Ap * H_PV, 1 << 38) + Fraction(1, 2))
    if pv_value(acc, Ap) != max(-32768, min(32767, ref)):
        ok_p = False
        break
check("p.V: sat16(rnd(acc*Ap*H, 38)) equals the Fraction evaluation (3000 cases)", ok_p)
check("G and H are round(2^40/(127^2*1024)) and round(2^38/(127^2*256))",
      G_SCORE == round(2 ** 40 / (127 ** 2 * 1024)) and H_PV == round(2 ** 38 / (127 ** 2 * 256)) == 66572)

# whole attention in one layer vs a Fraction re-evaluation from the cached integers
M16 = lambda n, m, sd, rg: np.rint(rg.normal(0, sd, (n, m)) * 256).astype(np.int64)


def rand_ck(seed):
    rg = np.random.default_rng(seed)
    q8 = lambda v: np.clip(v, -32768, 32767).astype(np.int64).tolist()
    layers = []
    for _ in range(2):
        layers.append({
            "wq": quantise_matrix(rg.normal(0, .15, (64, 64))), "wk": quantise_matrix(rg.normal(0, .15, (64, 64))),
            "wv": quantise_matrix(rg.normal(0, .15, (64, 64))), "wo": quantise_matrix(rg.normal(0, .15, (64, 64))),
            "w1": quantise_matrix(rg.normal(0, .15, (256, 64))), "w2": quantise_matrix(rg.normal(0, .1, (64, 256))),
            "b1": q8(M16(1, 256, .1, rg)[0]), "b2": q8(M16(1, 64, .1, rg)[0]),
            "ln1_g": q8(256 + M16(1, 64, .1, rg)[0]), "ln1_b": q8(M16(1, 64, .1, rg)[0]),
            "ln2_g": q8(256 + M16(1, 64, .1, rg)[0]), "ln2_b": q8(M16(1, 64, .1, rg)[0])})
    return {"tok": quantise_table(rg.normal(0, .5, (VOCAB, 64))), "pos": quantise_table(rg.normal(0, .1, (MAX_SEQ_LEN, 64))),
            "layers": layers, "lnf_g": q8(256 + M16(1, 64, .1, rg)[0]), "lnf_b": q8(M16(1, 64, .1, rg)[0])}


ck = rand_ck(1)
e = GoldenW8A8Engine(ck)
L0 = e.layers[0]
e.reset()
for t in [3, 99, 255, 7, 400]:
    e.forward(t)
I = L0.last
pos = 4
okA = True
for h in range(4):
    sl = slice(16 * h, 16 * h + 16)
    qa_, Aq = Qa(I["q"], None)
    for t in range(pos + 1):
        acc = sum(int(qa_[16 * h + d]) * int(L0.ka[t][16 * h + d]) for d in range(16))
        ref = sat16(floor(Fraction(acc * Aq * L0.Ak[t][h] * G_SCORE, 1 << 40) + Fraction(1, 2)))
        okA = okA and ref == I["scores"][h][t]
check("layer: all cached-position scores equal the Fraction evaluation", okA)
okB = True
for h in range(4):
    pa, Ap = Qa(I["probs"][h], None)
    for dd in range(16):
        acc = sum(int(pa[t]) * L0.Av[t][h] * int(L0.va[t][16 * h + dd]) for t in range(pos + 1))
        ref = sat16(floor(Fraction(acc * Ap * H_PV, 1 << 38) + Fraction(1, 2)))
        okB = okB and ref == I["concat"][16 * h + dd]
check("layer: all p.V outputs equal the Fraction evaluation", okB)
check("layer: K and V cache entries are int8 and A is a 16-bit unsigned",
      int(np.abs(L0.ka).max()) <= 127 and int(np.abs(L0.va).max()) <= 127
      and all(0 <= x <= 32768 for r_ in L0.Ak + L0.Av for x in r_))

# ---- engine -----------------------------------------------------------------------------------------------------
e = GoldenW8A8Engine(ck)
a1 = e.generate([5, 17, 300], 10)
b1 = e.generate([5, 17, 300], 10)
check("engine: greedy generation is deterministic", a1 == b1 and len(a1) == 10)
e2 = GoldenW8A8Engine(rand_ck(1))
check("engine: two engines from the same image agree", e2.generate([5, 17, 300], 10) == a1)
s1 = e.generate([9, 8, 7], 12, mode="topk", k=5, seed=77)
s2 = e.generate([9, 8, 7], 12, mode="topk", k=5, seed=77)
s3 = e.generate([9, 8, 7], 12, mode="topk", k=5, seed=78)
check("engine: top-k is deterministic for a seed and changes with another seed", s1 == s2 and s1 != s3)
e.reset(seed=0)
check("engine: seed 0 is replaced by the non-zero constant", e.rng == SEED_ZERO_SUBST)
g1 = e.generate([9, 8, 7], 5, mode="topk", k=1, seed=5)
check("engine: k = 1 is greedy and leaves the random state", g1 == e.generate([9, 8, 7], 5) and e.rng == 5)
# back-to-back prompts
p1 = e.generate([40, 41, 42, 43], 6)
p2 = e.generate([400, 2], 6)
e.reset()
for t in [40, 41, 42, 43]:
    n1 = e.step(t)
seq = [n1] + [None] * 5
for i in range(1, 6):
    seq[i] = e.step(seq[i - 1])
check("engine: stepping by hand equals generate()", seq == p1)
# mask
e.set_mask(None)
e.reset()
free = [e.step(t) for t in [11, 12, 13]]
allowed = [7, 100, 333, 511]
e.set_mask(allowed)
e.reset()
outs = [e.step(t) for t in [11, 12, 13]]
lg = e.last["logits"]
check("mask: greedy output is the best allowed logit", all(o in allowed for o in outs) and
      outs[-1] == max(allowed, key=lambda v: (lg[v], -v)))
e.reset(seed=3)
tk = [e.step(t, mode="topk", k=8) for t in [11, 12, 13, 14, 15]]
check("mask: top-k samples only allowed IDs", all(o in allowed for o in tk))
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
# prefill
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
# context
e.reset()
for p in range(MAX_SEQ_LEN):
    e.step(p % VOCAB)
check("context full after position 127 and the 129th token is refused", e.status["context_full"] and e.status["pos"] == 128)
try:
    e.step(1)
    refused = False
except RuntimeError:
    refused = True
check("REQ-FUN-3: the 129th token is refused", refused)
e.reset()
check("reset clears context full and position", not e.status["context_full"] and e.status["pos"] == 0)
check("engine: the sat8 guard never triggered over all of the above", e.stats["sat8_guard"] == 0)
# LM head against a direct Python-int evaluation
e.reset()
e.forward(5)
f = e.last["lnf"]
a_, A_ = Qa(f, None)
ref = [sat16(rnd(sum(int(a_[j]) * int(ck["tok"]["t"][v][j]) for j in range(64)) * A_ * int(ck["tok"]["L"][v]), ck["tok"]["S_l"]))
       for v in range(VOCAB)]
check("LM head: numpy evaluation equals the Python-int evaluation", ref == e.last["logits"])
# embedding against a direct evaluation
ref = [sat16(rnd(int(ck["tok"]["t"][9][j]) * int(ck["tok"]["E"][9]) * 256, ck["tok"]["S_e"])) for j in range(64)]
check("embedding: table row equals the Python-int evaluation", ref == e.tok[9])

print("W8A8_SELFTEST %s (%d failed)" % ("PASS" if not FAILS else "FAIL", len(FAILS)))
sys.exit(1 if FAILS else 0)
