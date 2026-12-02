#!/usr/bin/env python3
"""Which Q8.8 arithmetic costs the accuracy? Replace one piece of the golden engine with an exact (float, rounded to
Q8.8) version and re-run the REQ-ACC-3 measure (scripts/engine_vs_float.py) on the same 2,048 held-out positions.

    .venv/bin/python scripts/arith_ablation.py exp recip softmax ln round all

Pieces: exp = exact exp in the softmax; recip = exact reciprocal; softmax = the whole softmax exact (probs still
Q8.8); ln = exact LayerNorm (all three); round = round-to-nearest instead of floor in the projections; all = every
one of these together. Writes results/arith_ablation.json. Analysis only: nothing here is the hardware.
"""
import json
import math
import os
import runpy
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(ROOT, "model"))
import golden  # noqa: E402
import golden_engine  # noqa: E402
from golden import to16, sat16  # noqa: E402

ORIG = {"approx_exp": golden.approx_exp, "compute_reciprocal": golden.compute_reciprocal,
        "softmax_unit": golden.softmax_unit, "layer_norm": golden.layer_norm, "_dot_cols": golden._dot_cols}


def exact_exp(x):
    return min(256, int(round(math.exp(x / 256.0) * 256)))


def exact_recip(s):
    return 0x7FFF if s <= 1 else min(0x7FFF, int(round(65536.0 / s)))


def exact_softmax(scores):
    m = max(scores)
    e = [math.exp((v - m) / 256.0) for v in scores]
    t = sum(e)
    return [int(round(256 * v / t)) for v in e], None, None, None


def exact_ln(x, g, b):
    n = len(x)
    xf = [v / 256.0 for v in x]
    mu = sum(xf) / n
    var = sum((v - mu) ** 2 for v in xf) / n
    r = 1.0 / math.sqrt(var + 1.0 / 256)
    return [sat16(int(round(((v - mu) * r * (gg / 256.0) + bb / 256.0) * 256))) for v, gg, bb in zip(xf, g, b)], None


def round_dot(x, W, ncols_out, n_in):
    out = []
    for d in range(ncols_out):
        acc = 0
        for j in range(n_in):
            acc += x[j] * W[j][d]
        out.append(sat16((acc + 128) >> 8))
    return out


PATCH = {"exp": {"approx_exp": exact_exp}, "recip": {"compute_reciprocal": exact_recip},
         "softmax": {"softmax_unit": exact_softmax}, "ln": {"layer_norm": exact_ln}, "round": {"_dot_cols": round_dot}}
PATCH["all"] = {k: v for p in ("softmax", "ln", "round") for k, v in PATCH[p].items()}


def apply(p):
    for k, v in ORIG.items():
        setattr(golden, k, v)
    golden_engine.layer_norm = ORIG["layer_norm"]
    for k, v in PATCH.get(p, {}).items():
        setattr(golden, k, v)
        if k == "layer_norm":
            golden_engine.layer_norm = v


def main():
    pieces = sys.argv[1:] or ["exp", "recip", "softmax", "ln", "round", "all"]
    evf = runpy.run_path(os.path.join(ROOT, "scripts", "engine_vs_float.py"), run_name="lib")
    os.environ["EVF_OUT_DIR"] = "build"
    out = {}
    path = os.path.join(ROOT, "results", "arith_ablation.json")
    if os.path.exists(path):
        out = json.load(open(path))
    for p in pieces:
        apply(p)
        sys.argv = ["engine_vs_float.py", "--positions", "2000"]
        evf["main"]()
        r = json.load(open(os.path.join(ROOT, "build", "engine_vs_float_float_s1.json")))
        out[p] = {k: r[k] for k in ("greedy_agreement", "ppl_float", "ppl_q88", "ppl_rise")}
        print("ABLATION %s %s" % (p, out[p]), flush=True)
        json.dump(out, open(path, "w"), indent=1)
    apply(None)


if __name__ == "__main__":
    main()
