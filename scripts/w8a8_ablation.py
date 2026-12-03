#!/usr/bin/env python3
"""Where does the INT8 (W8A8) engine lose accuracy against the GPU sweep's w8a8? (simulation)

The sweep's w8a8 (results/precision_sweep/) kept softmax, LayerNorm, scores and the residual stream at full precision;
the engine (docs/w8a8_arithmetic.md) keeps them in Q8.8. This script runs the W8A8 emulation of model/qat_w8a8.py
(forward_w8a8_hw: same Qa, int8 rows and Q8.8 rounding points) and widens one Q8.8 stage at a time to full precision:

  res     residual stream, embeddings and layer outputs: no Q8.8 rounding or saturation
  ln      LayerNorm in float (no rounding of z, gain, bias or output)
  score   attention scores not rounded to Q8.8 and not clamped (D9)
  prob    probabilities not floored to Q8.8 (the Qa before p.V stays)
  head    p.V head outputs and logits not rounded
  wide    all of the above (should approach the sweep's w8a8)
  scaleK  residual stream carried K times larger, still Q8.8: embeddings, Wo and W2 outputs and the W2 bias multiplied
          by K offline (folded into the constants E and C); the LM head keeps the unscaled table (its own constants L).
          LayerNorm epsilon is scaled by K^2 with it (in LayerNorm v2 units 2^26 becomes 2^26 * K^2), so the float model is
          unchanged; only the Q8.8 resolution improves.
  fracN_ln8  as fracN, but each LayerNorm input rounded back to Q8.8 (LayerNorm v2 unchanged)
  fracN   residual stream, embeddings and layer outputs rounded to N fraction bits instead of 8 (range still +-128):
          how wide the residual path must be

Agreement is the greedy token of the variant against the float teacher, on random 128-token validation windows.
This is the PyTorch emulation, not the bit-exact golden model; the baseline row checks it against the golden figure.

  python3 scripts/w8a8_ablation.py --ckpt model/checkpoints/float_s1.pt --batches 32
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "model"))
from qat import ste, sat, rq, fq, ln_hw, load  # noqa: E402
from qat_w8a8 import qa_fake, wq_fake  # noqa: E402

SAT = [0]  # residual values at the Q8.8 limit, over the run
STAGES = ["res", "ln", "score", "prob", "head"]


def forward(m, idx, wide):
    c = m.c
    B, T = idx.shape
    I = lambda v: v
    K = ([int(w[5:]) for w in wide if w.startswith("scale")] or [1])[0]
    eps = c.ln_eps * (1 if "epsfixed" in wide else K * K)                             # LayerNorm epsilon scaled with the variance keeps the model exact
    fr = [int(w[4:].split("_")[0]) for w in wide if w.startswith("frac")]
    if fr:                                              # finer residual-stream rounding, same saturation
        R = lambda v: sat(ste(v, torch.round(v * 2 ** fr[0]) / 2 ** fr[0]))
    else:
        R = I if "res" in wide else rq                  # rounding of residual-stream quantities
    S = I if "res" in wide else sat
    lin = lambda x, w: R(qa_fake(x) @ wq_fake(w).T)
    ln = (lambda x, g, b: F.layer_norm(x, (c.d_model,), g, b, eps)) if "ln" in wide else (lambda x, g, b: ln_hw(x, g, b, eps))
    if any(w.endswith("_ln8") for w in wide):
        ln = lambda x, g, b: ln_hw(rq(x), g, b, c.ln_eps)
    tok, pos = wq_fake(m.tok.weight), wq_fake(m.pos.weight)
    x = S(R(K * tok[idx]) + R(K * pos[:T]))
    mask = torch.tril(torch.ones(T, T, dtype=torch.bool))
    for blk in m.blocks:
        a = ln(x, blk.ln1.weight, blk.ln1.bias)
        at = blk.attn
        q, k, v = lin(a, at.wq.weight), lin(a, at.wk.weight), lin(a, at.wv.weight)
        qh = qa_fake(q).view(B, T, c.n_heads, c.d_head).transpose(1, 2)
        kh = qa_fake(k.view(B, T, c.n_heads, c.d_head)).transpose(1, 2)
        vh = qa_fake(v.view(B, T, c.n_heads, c.d_head)).transpose(1, 2)
        s = (qh @ kh.transpose(-2, -1)) * 0.25
        s = s if "score" in wide else rq(s)
        s = s.masked_fill(~mask, float("-inf"))
        p = F.softmax(s, -1)
        p = p if "prob" in wide else fq(p)
        h = qa_fake(p) @ vh
        h = (h if "head" in wide else rq(h)).transpose(1, 2).reshape(B, T, c.d_model)
        x = S(x + lin(h, K * at.wo.weight))
        f = ln(x, blk.ln2.weight, blk.ln2.bias)
        hid = F.relu(S(lin(f, blk.w1.weight) + R(blk.w1.bias)))
        x = S(x + S(lin(hid, K * blk.w2.weight) + R(K * blk.w2.bias)))
        SAT[0] += (x.abs() >= 127.99).sum().item()
    f = ln(x, m.ln_f.weight, m.ln_f.bias)
    lg = qa_fake(f) @ tok.T
    return lg if "head" in wide else sat(rq(lg))


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--teacher", default="model/checkpoints/float_s1.pt")
    ap.add_argument("--val", default="data/val.bin")
    ap.add_argument("--batches", type=int, default=32)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--seed", type=int, default=4242)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", default=None)
    ap.add_argument("--only", default=None, help="comma-separated variant names to run (default: all)")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    teacher, _ = load(a.teacher)
    student, _ = load(a.ckpt)
    teacher.eval(), student.eval()
    c = student.c
    va = np.memmap(a.val, dtype=np.uint16, mode="r")
    r = np.random.default_rng(a.seed)
    xs = []
    for _ in range(a.batches):
        ix = r.integers(0, len(va) - c.ctx - 1, a.batch)
        xs.append(torch.from_numpy(np.stack([va[i:i + c.ctx] for i in ix]).astype(np.int64)))
    variants = [("baseline (engine arithmetic)", set())] + [(f"wide {s}", {s}) for s in STAGES] + [("wide all", set(STAGES))] + [(f"residual {f} fraction bits", {f"frac{f}"}) for f in (10, 12, 16)] + [("residual 10 fraction bits with LayerNorm input Q8.8", {"frac10_ln8"})] + [(f"residual scaled x{k}", {f"scale{k}"}) for k in (2, 4, 8)] + [("residual scaled x4 with epsilon 1/256", {"scale4", "epsfixed"})]
    if a.only:
        keep = a.only.split(",")
        variants = [v for v in variants if v[0] in keep]
    out = {"ckpt": a.ckpt, "teacher": a.teacher, "positions": a.batches * a.batch * c.ctx, "window_seed": a.seed,
           "method": "PyTorch emulation of the W8A8 engine (scripts/w8a8_ablation.py), simulation", "agreement": {}}
    for name, wide in variants:
        agree = tot = 0
        SAT[0] = 0
        for x in xs:
            agree += (teacher(x)[0].argmax(-1) == forward(student, x, wide).argmax(-1)).sum().item()
            tot += x.numel()
        out["agreement"][name] = round(agree / tot, 4)
        out.setdefault("residual_at_limit", {})[name] = SAT[0]
        print(f"{name:32s} {100 * agree / tot:6.2f}%  residual at the Q8.8 limit: {SAT[0]}", flush=True)
    path = a.out or f"results/w8a8_ablation_{os.path.basename(a.ckpt).removesuffix('.pt')}.json"
    json.dump(out, open(path, "w"), indent=1)
    print("wrote", path)


if __name__ == "__main__":
    main()
