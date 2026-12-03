"""Quantisation-aware fine-tuning for the INT8 (W8A8) engine (docs/w8a8_arithmetic.md), by distillation from the float model.

Same recipe and CLI as model/qat.py. The student's forward pass (forward_w8a8_hw) emulates model/golden_w8a8.py with float
operations and straight-through gradients; it is not bit-exact (the integer golden model is the measure):
- weights quantised per output row to int8 (scale = row max / 127) and dequantised, straight-through;
- every matrix-multiply input quantised per vector by Qa (the LayerNorm outputs, the concat, the FFN hidden vector, q
  per token, K and V per head and token, the probabilities per head and query row, the final LayerNorm output);
- the token table quantised per row (embedding and tied LM head);
- the Q8.8 parts as in qat.forward_hw: rounded and saturated residual stream, biases, LayerNorm (layer_norm_v2),
  floored probabilities, saturated scores. Matrix-multiply outputs are rounded (spec: rnd), not floored.
The saved checkpoint keeps float weights. Unlike qat.py they are NOT rounded to Q8.8 at save: model/golden_w8a8.py
quantises them (quantise_checkpoint).

Usage: .venv/bin/python model/qat_w8a8.py --teacher model/checkpoints/float_s1.pt --out model/checkpoints/w8a8_s1
       [--steps 3000] [--lr 3e-4] [--alpha 0.1] [--seed 1]
"""
import argparse
import hashlib
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qat import ste, sat, rq, fq, ln_hw, load, HI  # noqa: E402


def qa_fake(x):
    """Qa of the spec on the last dimension, dequantised, straight-through. x holds Q8.8 values as floats (value/256);
    A = max |x|, R = floor(127 * 2^16 / A) in integer units, a = clamp(floor(x * R / 2^16 + 1/2), -127, 127)."""
    with torch.no_grad():
        xi = x * 256
        A = xi.abs().amax(-1, keepdim=True)
        R = torch.floor(127 * 65536 / A.clamp(min=1.0))
        a = torch.clamp(torch.floor(xi * R / 65536 + 0.5), -127, 127)
        xq = a * A / 127 / 256
        xq = torch.where(A > 0, xq, torch.zeros_like(xq))
    return ste(x, xq)


def wq_fake(w):
    """int8 per output row (dim 0 of [out][in]), dequantised, straight-through."""
    with torch.no_grad():
        s = w.abs().amax(-1, keepdim=True)
        q = torch.clamp(torch.round(w * 127 / s.clamp(min=1e-12)), -127, 127) * s / 127
    return ste(w, q)


RES_FRAC = 8   # fraction bits of the residual stream, embeddings and layer outputs (8 = the engine as specified;
               # --res_frac 10 tests a wider residual path, results/w8a8_accuracy_2026-12-03.md)


RES_SCALE = 4   # --res_scale K (default 4, the engine as specified since DEC-10; 1 = before DEC-10): residual stream carried K times larger in Q8.8 (embeddings, Wo, W2 and the W2 bias times K,
                # folded offline into the constants; LM head unscaled; LayerNorm epsilon times K^2). Checkpoints stay unscaled.

EPS_FIXED = False  # --eps_fixed: keep LayerNorm epsilon at 1/256 under --res_scale (LayerNorm v2 unchanged)

LN_IN8 = False  # --ln_in8: each LayerNorm input rounded back to Q8.8 (keeps LayerNorm v2 as approved)


def ln_in(x, g, b, eps):
    return ln_hw(rq(x) if LN_IN8 else x, g, b, eps)


def rr(x):
    """Round a residual-stream quantity to RES_FRAC fraction bits (straight-through), then saturate to +-128."""
    return rq(x) if RES_FRAC == 8 else sat(ste(x, torch.round(x * 2 ** RES_FRAC) / 2 ** RES_FRAC))


def lin(x, w):
    """Qa on the input, int8 rows on the weights, output rounded to the residual format (Q8.8) and saturated."""
    return rr(qa_fake(x) @ wq_fake(w).T)


def forward_w8a8_hw(m, idx):
    c = m.c
    B, T = idx.shape
    tok = wq_fake(m.tok.weight)
    pos = wq_fake(m.pos.weight)
    K, eps = RES_SCALE, c.ln_eps * (1 if EPS_FIXED else RES_SCALE ** 2)
    x = sat(rr(K * tok[idx]) + rr(K * pos[:T]))
    mask = torch.tril(torch.ones(T, T, dtype=torch.bool, device=idx.device))
    for blk in m.blocks:
        a = ln_in(x, blk.ln1.weight, blk.ln1.bias, eps)
        at = blk.attn
        q = lin(a, at.wq.weight)
        k = lin(a, at.wk.weight)
        v = lin(a, at.wv.weight)
        qh = qa_fake(q).view(B, T, c.n_heads, c.d_head).transpose(1, 2)           # per token, over all 64 values
        kh = qa_fake(k.view(B, T, c.n_heads, c.d_head)).transpose(1, 2)           # per head and token
        vh = qa_fake(v.view(B, T, c.n_heads, c.d_head)).transpose(1, 2)
        s = rq((qh @ kh.transpose(-2, -1)) * 0.25)
        s = s.masked_fill(~mask, float("-inf"))
        p = fq(F.softmax(s, -1))
        pq = qa_fake(p)                                                           # per head and query row
        h = rq(pq @ vh).transpose(1, 2).reshape(B, T, c.d_model)
        x = sat(x + lin(h, K * at.wo.weight))
        f = ln_in(x, blk.ln2.weight, blk.ln2.bias, eps)
        hid = F.relu(sat(lin(f, blk.w1.weight) + rr(blk.w1.bias)))
        x = sat(x + sat(lin(hid, K * blk.w2.weight) + rr(K * blk.w2.bias)))
    f = ln_in(x, m.ln_f.weight, m.ln_f.bias, eps)
    return sat(rq(qa_fake(f) @ tok.T))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--train", default="data/train.bin")
    ap.add_argument("--val", default="data/val.bin")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--alpha", type=float, default=0.1, help="weight of the data cross-entropy")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--eval_every", type=int, default=250)
    ap.add_argument("--res_frac", type=int, default=8, help="residual-stream fraction bits (8 = engine as specified)")
    ap.add_argument("--res_scale", type=int, default=4, help="carry the residual stream K times larger (see RES_SCALE; 4 = engine as specified)")
    ap.add_argument("--eps_fixed", action="store_true", help="with --res_scale, keep LayerNorm epsilon at 1/256")
    ap.add_argument("--ln_in8", action="store_true", help="round each LayerNorm input to Q8.8")
    a = ap.parse_args()
    global RES_FRAC, LN_IN8, RES_SCALE, EPS_FIXED
    RES_FRAC, LN_IN8, RES_SCALE, EPS_FIXED = a.res_frac, a.ln_in8, a.res_scale, a.eps_fixed
    torch.manual_seed(a.seed)
    torch.set_num_threads(a.threads)
    teacher, ck = load(a.teacher)
    teacher.eval()
    student, _ = load(a.teacher)
    student.train()
    c = student.c
    tr = np.memmap(a.train, dtype=np.uint16, mode="r")
    va = np.memmap(a.val, dtype=np.uint16, mode="r")
    rng = np.random.default_rng(a.seed)

    def batch(data, r, n):
        ix = r.integers(0, len(data) - c.ctx - 1, n)
        x = np.stack([data[i:i + c.ctx] for i in ix]).astype(np.int64)
        y = np.stack([data[i + 1:i + 1 + c.ctx] for i in ix]).astype(np.int64)
        return torch.from_numpy(x), torch.from_numpy(y)

    @torch.no_grad()
    def evaluate(n=8):
        student.eval()
        r = np.random.default_rng(4242)
        agree = tot = 0
        ce_s = ce_t = 0.0
        for _ in range(n):
            x, y = batch(va, r, a.batch)
            lt = teacher(x)[0]
            ls = forward_w8a8_hw(student, x)
            agree += (lt.argmax(-1) == ls.argmax(-1)).sum().item()
            tot += y.numel()
            ce_t += F.cross_entropy(lt.reshape(-1, c.vocab), y.reshape(-1)).item()
            ce_s += F.cross_entropy(ls.reshape(-1, c.vocab), y.reshape(-1)).item()
        student.train()
        return agree / tot, math.exp(ce_t / n), math.exp(ce_s / n)

    opt = torch.optim.AdamW(student.parameters(), lr=a.lr, betas=(0.9, 0.95), weight_decay=0.0)
    log = {"config": vars(a), "teacher": a.teacher, "evals": []}
    e0 = evaluate()
    log["evals"].append({"step": 0, "agree_w8a8": round(e0[0], 4), "ppl_teacher": round(e0[1], 3), "ppl_student_w8a8": round(e0[2], 3)})
    print(json.dumps(log["evals"][-1]), flush=True)
    t0 = time.time()
    for s in range(a.steps):
        lr = a.lr * 0.5 * (1 + math.cos(math.pi * s / a.steps))
        for g in opt.param_groups:
            g["lr"] = lr
        x, y = batch(tr, rng, a.batch)
        with torch.no_grad():
            lt = teacher(x)[0]
        ls = forward_w8a8_hw(student, x)
        kd = F.kl_div(F.log_softmax(ls, -1), F.log_softmax(lt, -1), log_target=True, reduction="batchmean") / c.ctx
        ce = F.cross_entropy(ls.reshape(-1, c.vocab), y.reshape(-1))
        loss = kd + a.alpha * ce
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        opt.step()
        if (s + 1) % a.eval_every == 0 or s == a.steps - 1:
            ag, pt, ps = evaluate()
            e = {"step": s + 1, "kd": round(kd.item(), 4), "ce": round(ce.item(), 4), "agree_w8a8": round(ag, 4),
                 "ppl_teacher": round(pt, 3), "ppl_student_w8a8": round(ps, 3), "elapsed_s": round(time.time() - t0, 1)}
            log["evals"].append(e)
            print(json.dumps(e), flush=True)
    # float weights are kept as trained: model/golden_w8a8.py quantises them
    torch.save({"model": student.state_dict(), "config": ck["config"]}, a.out + ".pt")
    log["checkpoint_sha256"] = hashlib.sha256(open(a.out + ".pt", "rb").read()).hexdigest()
    json.dump(log, open(a.out + ".json", "w"), indent=1)
    print("saved", a.out + ".pt", log["checkpoint_sha256"][:16])


if __name__ == "__main__":
    main()
