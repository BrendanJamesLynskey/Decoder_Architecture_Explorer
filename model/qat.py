"""Quantisation-aware fine-tuning (REQ-MOD-2, second stage) by distillation from the float model.

The student starts from the float checkpoint. Its forward pass emulates the hardware arithmetic of the golden engine
(model/golden_engine.py) with fake quantisation and straight-through gradients:
- weights, biases, LayerNorm parameters and embeddings rounded to Q8.8;
- every projection output floored to Q8.8 (the RTL's `>>> 8`);
- attention scores floored and clamped to [-128, 128) (D9);
- probabilities floored to Q8.8; residual and bias adds saturated;
- LayerNorm as layer_norm_v2: the normalised value is rounded, then gamma * z rounded, then + beta.
Loss: KL(teacher || student) at temperature 1 (the REQ-ACC-3 target is agreement with the float model), plus a small
cross-entropy on the data. The saved checkpoint holds float weights that are exactly Q8.8 values (rounded at save),
so model/golden_engine.py loads it unchanged.

Usage: .venv/bin/python model/qat.py --teacher model/checkpoints/float_s1.pt --out model/checkpoints/qat_s1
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
from model import Config, Decoder  # noqa: E402

LSB = 1.0 / 256
HI = 32767 / 256


def ste(x, q):
    return x + (q - x).detach()


def sat(x):       # saturate; true clamp gradient (zero outside the range), so the teacher cannot push a value
    return torch.clamp(x, -128.0, HI)   # that the hardware clamps (the first run, with an identity gradient here, diverged)


def rq(x):        # round to Q8.8 (straight-through), then saturate
    return sat(ste(x, torch.round(x * 256) / 256))


def fq(x):        # floor to Q8.8 (arithmetic shift; straight-through), then saturate
    return sat(ste(x, torch.floor(x * 256) / 256))


def ln_hw(x, g, b, eps):
    mu = x.mean(-1, keepdim=True)
    var = ((x - mu) ** 2).mean(-1, keepdim=True)
    z = rq((x - mu) / torch.sqrt(var + eps))
    return sat(rq(rq(g) * z) + rq(b))


def forward_hw(m, idx):
    c = m.c
    B, T = idx.shape
    x = sat(rq(m.tok.weight)[idx] + rq(m.pos.weight)[:T])
    mask = torch.tril(torch.ones(T, T, dtype=torch.bool, device=idx.device))
    for blk in m.blocks:
        a = ln_hw(x, blk.ln1.weight, blk.ln1.bias, c.ln_eps)
        at = blk.attn
        q = fq(a @ rq(at.wq.weight).T).view(B, T, c.n_heads, c.d_head).transpose(1, 2)
        k = fq(a @ rq(at.wk.weight).T).view(B, T, c.n_heads, c.d_head).transpose(1, 2)
        v = fq(a @ rq(at.wv.weight).T).view(B, T, c.n_heads, c.d_head).transpose(1, 2)
        s = fq((q @ k.transpose(-2, -1)) * 0.25)
        s = s.masked_fill(~mask, float("-inf"))
        p = fq(F.softmax(s, -1))
        h = fq(p @ v).transpose(1, 2).reshape(B, T, c.d_model)
        x = sat(x + fq(h @ rq(at.wo.weight).T))
        f = ln_hw(x, blk.ln2.weight, blk.ln2.bias, c.ln_eps)
        hid = F.relu(sat(fq(f @ rq(blk.w1.weight).T) + rq(blk.w1.bias)))
        x = sat(x + sat(fq(hid @ rq(blk.w2.weight).T) + rq(blk.w2.bias)))
    f = ln_hw(x, m.ln_f.weight, m.ln_f.bias, c.ln_eps)
    return sat(fq(f @ rq(m.tok.weight).T))


def load(path):
    ck = torch.load(path, map_location="cpu")
    m = Decoder(Config(**{k: v for k, v in ck["config"].items() if k in Config.__dataclass_fields__}))
    m.load_state_dict(ck["model"])
    return m, ck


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
    a = ap.parse_args()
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
            ls = forward_hw(student, x)
            agree += (lt.argmax(-1) == ls.argmax(-1)).sum().item()
            tot += y.numel()
            ce_t += F.cross_entropy(lt.reshape(-1, c.vocab), y.reshape(-1)).item()
            ce_s += F.cross_entropy(ls.reshape(-1, c.vocab), y.reshape(-1)).item()
        student.train()
        return agree / tot, math.exp(ce_t / n), math.exp(ce_s / n)

    opt = torch.optim.AdamW(student.parameters(), lr=a.lr, betas=(0.9, 0.95), weight_decay=0.0)
    log = {"config": vars(a), "teacher": a.teacher, "evals": []}
    e0 = evaluate()
    log["evals"].append({"step": 0, "agree_fq": round(e0[0], 4), "ppl_teacher": round(e0[1], 3), "ppl_student_fq": round(e0[2], 3)})
    print(json.dumps(log["evals"][-1]), flush=True)
    t0 = time.time()
    for s in range(a.steps):
        lr = a.lr * 0.5 * (1 + math.cos(math.pi * s / a.steps))
        for g in opt.param_groups:
            g["lr"] = lr
        x, y = batch(tr, rng, a.batch)
        with torch.no_grad():
            lt = teacher(x)[0]
        ls = forward_hw(student, x)
        kd = F.kl_div(F.log_softmax(ls, -1), F.log_softmax(lt, -1), log_target=True, reduction="batchmean") / c.ctx
        ce = F.cross_entropy(ls.reshape(-1, c.vocab), y.reshape(-1))
        loss = kd + a.alpha * ce
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        opt.step()
        if (s + 1) % a.eval_every == 0 or s == a.steps - 1:
            ag, pt, ps = evaluate()
            e = {"step": s + 1, "kd": round(kd.item(), 4), "ce": round(ce.item(), 4), "agree_fq": round(ag, 4),
                 "ppl_teacher": round(pt, 3), "ppl_student_fq": round(ps, 3), "elapsed_s": round(time.time() - t0, 1)}
            log["evals"].append(e)
            print(json.dumps(e), flush=True)
    sd = {k: (torch.clamp(torch.round(v * 256) / 256, -128.0, HI) if v.is_floating_point() else v)
          for k, v in student.state_dict().items()}
    torch.save({"model": sd, "config": ck["config"]}, a.out + ".pt")
    log["checkpoint_sha256"] = hashlib.sha256(open(a.out + ".pt", "rb").read()).hexdigest()
    json.dump(log, open(a.out + ".json", "w"), indent=1)
    print("saved", a.out + ".pt", log["checkpoint_sha256"][:16])


if __name__ == "__main__":
    main()
