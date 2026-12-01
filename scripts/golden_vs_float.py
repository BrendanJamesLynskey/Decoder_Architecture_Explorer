#!/usr/bin/env python3
"""Float sanity check: model/golden.py (fixed behaviour) against a float64 reference of the same pre-norm layer.

Random weights from seed 1 (gaussian, sd 0.1, see make_realistic; the sd 0.1-0.5 weights of golden_vs_rtl.py drive
the proven LayerNorm out of its Q8.8 range, which would dominate the error).
Reference layer, all in real units (Q8.8 integers / 256):
    h  = LN1(x);  q,k,v = h Wq, h Wk, h Wv;  per head: softmax(q.k * 0.25) over positions 0..pos (true softmax);
    attn = concat(heads) Wo;  r1 = x + attn;  out = r1 + ReLU(LN2(r1) W1 + b1) W2 + b2
    LN: biased variance + eps, eps = 1/256 (the RTL's var + 1 in Q8.8), then gamma * . + beta.
The same comparison is made against the pre-fix golden model (git commit 11cbe7c, model/golden.py), loaded from git.

    python3 scripts/golden_vs_float.py [--positions 16] [--seed 1]

Prints max and mean absolute error in real units over all positions and all 64 outputs, before and after the fixes,
and the same split by position 0 / positions 1+.
"""
import argparse
import os
import subprocess
import sys
import types

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(ROOT, "model"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import golden as golden_new  # noqa: E402

OLD_COMMIT = "11cbe7c"
EPS = 1.0 / 256


def load_old_golden():
    src = subprocess.run(["git", "-C", ROOT, "show", OLD_COMMIT + ":model/golden.py"], check=True,
                         capture_output=True, text=True).stdout
    mod = types.ModuleType("golden_old")
    mod.__file__ = os.path.join(ROOT, "model", "golden.py")      # so its spec/layer_norm import path resolves
    exec(compile(src, "golden_old.py", "exec"), mod.__dict__)
    return mod


def ln(x, g, b):
    c = x - x.mean()
    return g * c / np.sqrt((c * c).mean() + EPS) + b


class FloatLayer:
    def __init__(self, layer):
        f = lambda m: np.array(m, dtype=np.float64) / 256.0
        self.Wq, self.Wk, self.Wv, self.Wo = f(layer.Wq), f(layer.Wk), f(layer.Wv), f(layer.Wo)
        self.W1, self.W2, self.b1, self.b2 = f(layer.W1), f(layer.W2), f(layer.b1), f(layer.b2)
        self.g1, self.be1, self.g2, self.be2 = f(layer.ln1_g), f(layer.ln1_b), f(layer.ln2_g), f(layer.ln2_b)
        self.K, self.V = [], []

    def step(self, emb):
        x = np.array(emb, dtype=np.float64) / 256.0
        h = ln(x, self.g1, self.be1)
        q, k, v = h @ self.Wq, h @ self.Wk, h @ self.Wv
        self.K.append(k)
        self.V.append(v)
        K, V = np.array(self.K), np.array(self.V)
        heads = []
        for hd in range(golden_new.N_HEADS):
            sl = slice(hd * golden_new.D_HEAD, (hd + 1) * golden_new.D_HEAD)
            s = (K[:, sl] @ q[sl]) * 0.25
            p = np.exp(s - s.max())
            p /= p.sum()
            heads.append(p @ V[:, sl])
        r1 = x + np.concatenate(heads) @ self.Wo
        h2 = ln(r1, self.g2, self.be2)
        return r1 + np.maximum(h2 @ self.W1 + self.b1, 0.0) @ self.W2 + self.b2


def make_realistic(seed, positions, sd_w=0.1, sd_tok=1.0):
    """Gaussian weights with sd 0.1 (about 1/sqrt(d_model)-scale, activations stay inside Q8.8 and the proven
    LayerNorm's range), gamma 1 +- 0.1, beta 0 +- 0.05, tokens sd 1.0. Deterministic from the seed."""
    import random
    rnd = random.Random(seed)
    q = lambda real: golden_new.to16(int(round(real * 256)))
    mat = lambda n, m, sd: [[q(rnd.gauss(0, sd)) for _ in range(m)] for _ in range(n)]
    layer = golden_new.GoldenDecoderLayer(
        mat(64, 64, sd_w), mat(64, 64, sd_w), mat(64, 64, sd_w), mat(64, 64, sd_w), mat(64, 256, sd_w),
        mat(256, 64, sd_w), mat(1, 256, sd_w)[0], mat(1, 64, sd_w)[0],
        [q(rnd.gauss(1, 0.1)) for _ in range(64)], [q(rnd.gauss(0, 0.05)) for _ in range(64)],
        [q(rnd.gauss(1, 0.1)) for _ in range(64)], [q(rnd.gauss(0, 0.05)) for _ in range(64)])
    tokens = [(p, [q(rnd.gauss(0, sd_tok)) for _ in range(64)]) for p in range(positions)]
    return layer, tokens


def run(mod, seed, positions):
    layer_new, tokens = make_realistic(seed, positions)
    g = mod.GoldenDecoderLayer.from_image(layer_new.to_image())
    fl = FloatLayer(layer_new)
    errs = []
    for p, emb in tokens:
        out = np.array(g.step(emb, p), dtype=np.float64) / 256.0
        errs.append(np.abs(out - fl.step(emb)))
    return np.array(errs), None


def report(name, errs):
    print("%-7s max abs err %.4f   mean abs err %.4f   | pos 0: max %.4f mean %.4f   | pos 1+: max %.4f mean %.4f" % (
        name, errs.max(), errs.mean(), errs[0].max(), errs[0].mean(), errs[1:].max(), errs[1:].mean()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--positions", type=int, default=16)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    old = load_old_golden()
    e_old, _ = run(old, a.seed, a.positions)
    e_new, _ = run(golden_new, a.seed, a.positions)
    print("seed %d, %d positions, 64 outputs each, real units (Q8.8/256)" % (a.seed, a.positions))
    report("before", e_old)
    report("after", e_new)
    print("FLOAT_ERR before_max=%.4f before_mean=%.4f after_max=%.4f after_mean=%.4f" % (
        e_old.max(), e_old.mean(), e_new.max(), e_new.mean()))
    return 0 if e_new.mean() < e_old.mean() else 1


if __name__ == "__main__":
    sys.exit(main())
