#!/usr/bin/env python3
"""D9 evidence on the trained model: layer 0 in Q8.8 (golden model, fixed behaviour) against the float layer 0,
and against the pre-fix behaviour (scores and x - max wrapped to 16 bits instead of saturating).

    python3 scripts/d9_trained_check.py [--windows 8] [--ctx 128] [--seed 7]

For every head and position: does the float score exceed the Q8.8 range? Does the hardware's top-attended position
(argmax of probs) match the float one? Reports both behaviours. Writes results/d9_trained_check.json.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(ROOT, "model"))
import golden  # noqa: E402
from golden import to16, N_HEADS, D_HEAD  # noqa: E402
from trained_case import load_layer, window_tokens  # noqa: E402
from model import Config, Decoder  # noqa: E402

CKPT = os.path.join(ROOT, "model", "checkpoints", "float_s1.pt")
VAL = os.path.join(ROOT, "data", "val.bin")


def float_layer0(ids):
    ck = torch.load(CKPT, map_location="cpu")
    c = Config(**{k: v for k, v in ck["config"].items() if k in Config.__dataclass_fields__}) if "model" not in ck["config"] else Config()
    m = Decoder(c); m.load_state_dict(ck["model"]); m.eval()
    with torch.no_grad():
        x = torch.tensor(ids)[None]
        h = m.tok(x) + m.pos(torch.arange(len(ids)))
        b = m.blocks[0]; a = b.ln1(h); T = len(ids)
        q = b.attn.wq(a).view(1, T, N_HEADS, D_HEAD).transpose(1, 2)
        k = b.attn.wk(a).view(1, T, N_HEADS, D_HEAD).transpose(1, 2)
        s = (q @ k.transpose(-2, -1)) * 0.25
        s = s.masked_fill(~torch.tril(torch.ones(T, T, dtype=torch.bool)), float("-inf"))
        return s[0].numpy(), torch.softmax(s, -1)[0].numpy()


def run_hw(layer, toks, wrap):
    """Run the golden layer; with wrap=True, emulate the pre-fix 16-bit wrap of scores and x - max."""
    sat16, sub = golden.sat16, golden.sub_max_sat
    if wrap:
        golden.sat16 = lambda v: to16(v)
        golden.sub_max_sat = lambda x, m: to16(x - m)
    try:
        layer.clear_cache()
        out = []
        for p, e in toks:
            layer.step(e, p)
            out.append(([list(r) for r in layer.last["scores"]], [list(r) for r in layer.last["probs"]]))
        return out
    finally:
        golden.sat16, golden.sub_max_sat = sat16, sub


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--windows", type=int, default=8)
    ap.add_argument("--ctx", type=int, default=128)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    val = np.memmap(VAL, dtype=np.uint16, mode="r")
    starts = np.random.default_rng(a.seed).integers(0, len(val) - a.ctx, a.windows).tolist()
    layer = load_layer(CKPT, 0)
    tot = {"rows": 0, "rows_over_range": 0, "scores_over_range": 0,
           "argmax_match_sat": 0, "argmax_match_wrap": 0,
           "argmax_match_sat_over": 0, "argmax_match_wrap_over": 0,
           "maxabs_prob_err_sat": 0.0, "maxabs_prob_err_wrap": 0.0, "max_float_score": 0.0}
    for st in starts:
        ids = val[st:st + a.ctx].astype(np.int64).tolist()
        fs, fp = float_layer0(ids)
        toks = window_tokens(CKPT, VAL, st, a.ctx)
        hw = {w: run_hw(layer, toks, w) for w in (False, True)}
        for p in range(a.ctx):
            for h in range(N_HEADS):
                row = fs[h, p, :p + 1]
                over = bool(np.any(np.abs(row) >= 128.0))
                tot["rows"] += 1
                tot["rows_over_range"] += over
                tot["scores_over_range"] += int(np.sum(np.abs(row) >= 128.0))
                tot["max_float_score"] = max(tot["max_float_score"], float(np.max(np.abs(row))))
                fa = int(np.argmax(fp[h, p, :p + 1]))
                for w, key in ((False, "sat"), (True, "wrap")):
                    pr = np.array(hw[w][p][1][h]) / 256.0
                    m = int(np.argmax(pr)) == fa
                    tot["argmax_match_" + key] += m
                    if over:
                        tot["argmax_match_%s_over" % key] += m
                    tot["maxabs_prob_err_" + key] = max(tot["maxabs_prob_err_" + key],
                                                        float(np.max(np.abs(pr - fp[h, p, :p + 1]))))
        print("window %d done" % st, flush=True)
    tot["windows"] = starts
    tot["ctx"] = a.ctx
    print(json.dumps(tot, indent=1))
    json.dump(tot, open(os.path.join(ROOT, "results", "d9_trained_check.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
