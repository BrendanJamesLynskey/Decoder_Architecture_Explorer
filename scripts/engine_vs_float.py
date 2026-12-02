#!/usr/bin/env python3
"""Q8.8 golden engine (model/golden_engine.py) against the float model on held-out text: the REQ-ACC-3 measure.

    .venv/bin/python scripts/engine_vs_float.py [--ckpt model/checkpoints/float_s1.pt] [--positions 2000] [--seed 11]

--ref-ckpt sets the float reference (default: the same checkpoint). Teacher-forced: whole 128-token windows from data/val.bin (16 windows = 2,048 positions for the default). At every
position: does the Q8.8 greedy next token equal the float one? Perplexity of the true next token under the float
logits and under the Q8.8 logits (softmax in float64 over the Q8.8 logits / 256). REQ-ACC-3 asks for >= 95%
agreement and <= 10% perplexity rise. Writes results/engine_vs_float_<ckpt name>.json.
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(ROOT, "model"))
from golden_engine import GoldenEngine, argmax_low, MAX_SEQ_LEN  # noqa: E402
from model import Config, Decoder  # noqa: E402


def nll(logits, target):
    m = max(logits)
    lse = m + math.log(sum(math.exp(v - m) for v in logits))
    return lse - logits[target]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=os.path.join(ROOT, "model", "checkpoints", "float_s1.pt"))
    ap.add_argument("--positions", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--ref-ckpt", default=None, help="float reference (default: --ckpt itself). For a QAT checkpoint, "
                    "pass the original float model: REQ-ACC-3 compares against it")
    a = ap.parse_args()
    ck = torch.load(a.ref_ckpt or a.ckpt, map_location="cpu")
    m = Decoder(Config(**{k: v for k, v in ck["config"].items() if k in Config.__dataclass_fields__}))
    m.load_state_dict(ck["model"]); m.eval()
    eng = GoldenEngine.from_checkpoint(a.ckpt)
    val = np.memmap(os.path.join(ROOT, "data", "val.bin"), dtype=np.uint16, mode="r")
    n_win = -(-a.positions // MAX_SEQ_LEN)
    starts = np.random.default_rng(a.seed).integers(0, len(val) - MAX_SEQ_LEN - 1, n_win).tolist()
    agree = n = 0
    nll_f = nll_q = 0.0
    t0 = time.time()
    for w, st in enumerate(starts):
        ids = val[st:st + MAX_SEQ_LEN + 1].astype(np.int64)
        with torch.no_grad():
            out = m(torch.tensor(ids[None, :MAX_SEQ_LEN]))
            fl = (out[0] if isinstance(out, tuple) else out)[0].double().numpy()
        eng.reset()
        for p in range(MAX_SEQ_LEN):
            ql = eng.forward(int(ids[p]))
            agree += argmax_low(ql) == int(np.argmax(fl[p]))
            nll_f += nll(fl[p].tolist(), int(ids[p + 1]))
            nll_q += nll([v / 256.0 for v in ql], int(ids[p + 1]))
            n += 1
        print("window %d/%d: agreement %.4f  ppl float %.3f  q8.8 %.3f  (%.0f s)" % (
            w + 1, n_win, agree / n, math.exp(nll_f / n), math.exp(nll_q / n), time.time() - t0), flush=True)
    r = {"ckpt": os.path.relpath(a.ckpt, ROOT), "ref_ckpt": os.path.relpath(a.ref_ckpt or a.ckpt, ROOT), "positions": n, "windows": starts,
         "greedy_agreement": round(agree / n, 4), "ppl_float": round(math.exp(nll_f / n), 4),
         "ppl_q88": round(math.exp(nll_q / n), 4),
         "ppl_rise": round(math.exp(nll_q / n) / math.exp(nll_f / n) - 1, 4),
         "req_acc_3": {"agreement_min": 0.95, "ppl_rise_max": 0.10}}
    r["req_acc_3_pass"] = r["greedy_agreement"] >= 0.95 and r["ppl_rise"] <= 0.10
    print(json.dumps(r, indent=1))
    name = os.path.splitext(os.path.basename(a.ckpt))[0]
    json.dump(r, open(os.path.join(ROOT, os.environ.get("EVF_OUT_DIR", "results"), "engine_vs_float_%s.json" % name), "w"), indent=1)


if __name__ == "__main__":
    main()
