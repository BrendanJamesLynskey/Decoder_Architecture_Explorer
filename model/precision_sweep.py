#!/usr/bin/env python3
"""Precision sweep (REQ-ALG-1): number formats per kind of value, each fine-tuned with quantisation in the loop.

Every configuration starts from the float model (model/checkpoints/float_s1.pt), is evaluated as is (post-training
quantisation, PTQ), then fine-tuned by distillation from the float model exactly as model/qat.py does for Q8.8
(300 steps, lr 1e-4 cosine, batch 32, KL + 0.1 x cross-entropy), for three seeds. Quality is measured against the float
model on 32,768 held-out positions: greedy next-token agreement and the perplexity rise.

This is fake quantisation in PyTorch (straight-through rounding), not a bit-exact hardware model. Only q88_hw emulates
the hardware arithmetic (it is model/qat.py's forward_hw, the model behind the bit-exact golden engine); the others
quantise the stored and multiplied values and keep the non-linear steps (softmax, LayerNorm), accumulators and the
residual stream at full precision, which is what a hardware design would keep wide. Each run's result says so.

Formats (all symmetric, scale per row of a weight matrix, per token for activations, per head and token for K and V):
  intN      integer, absmax scale           mxfp8 / mxfp4  OCP MX: blocks of 32 along the dot product, shared
  intN g32  integer, a scale per 32 weights                power-of-two scale (E8M0), E4M3 or E2M1 elements
  fp8       E4M3 with an absmax scale

    python3 model/precision_sweep.py --out results/precision_sweep --device cuda            # whole sweep (resumes)
    python3 model/precision_sweep.py --out build/ps_smoke --steps 2 --eval-batches 1 --seeds 1   # smoke test (CPU)
    python3 model/precision_sweep.py --summarise results/precision_sweep                   # table only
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
import qat  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


# ---------------------------------------------------------------------------------------------------------------------
# Quantisers (straight-through: forward uses the quantised value, backward the identity)
# ---------------------------------------------------------------------------------------------------------------------
def ste(x, q):
    return x + (q - x).detach()


def q_int(x, bits, dim=-1, group=None):
    """Symmetric integer, absmax scale over `dim` (or over groups of `group` along the last dimension)."""
    qmax = 2 ** (bits - 1) - 1
    if group:
        sh = x.shape
        xg = x.reshape(*sh[:-1], sh[-1] // group, group)
        s = xg.detach().abs().amax(-1, keepdim=True).clamp_min(1e-8) / qmax
        q = (torch.clamp(torch.round(xg / s), -qmax - 1, qmax) * s).reshape(sh)
    else:
        s = x.detach().abs().amax(dim, keepdim=True).clamp_min(1e-8) / qmax
        q = torch.clamp(torch.round(x / s), -qmax - 1, qmax) * s
    return ste(x, q)


def minifloat(y, mbits, emin, emax, vmax):
    """Round to a sign-magnitude float with mbits mantissa bits, normal exponents emin..emax (subnormals below), and
    saturate at vmax. E4M3: (3, -6, 8, 448). E2M1: (1, 0, 2, 6)."""
    a = y.abs()
    e = torch.floor(torch.log2(a.clamp_min(1e-30))).clamp(emin, emax)
    step = torch.exp2(e - mbits)
    return torch.sign(y) * torch.clamp(torch.round(a / step) * step, max=vmax)


E4M3 = (3, -6, 8, 448.0)
E2M1 = (1, 0, 2, 6.0)


def q_fp8(x, dim=-1):
    """E4M3 with an absmax scale over `dim` (the largest value maps to 448)."""
    s = x.detach().abs().amax(dim, keepdim=True).clamp_min(1e-8) / E4M3[3]
    return ste(x, minifloat(x / s, *E4M3) * s)


def q_mx(x, elem, block=32):
    """OCP MX along the last dimension: per block of 32 a shared scale 2^(floor(log2(amax)) - emax_elem) (E8M0),
    elements in E4M3 or E2M1, saturating."""
    sh = x.shape
    xb = x.reshape(*sh[:-1], sh[-1] // block, block)
    amax = xb.detach().abs().amax(-1, keepdim=True).clamp_min(1e-30)
    s = torch.exp2(torch.floor(torch.log2(amax)) - elem[2])
    return ste(x, (minifloat(xb / s, *elem) * s).reshape(sh))


def quantiser(spec):
    """spec -> function(x, kind) where kind is 'w' (weight [out, in]), 'a' (activation [..., D]) or 'kv'
    (K or V [B, H, T, dh])."""
    if spec is None:
        return lambda x, kind: x
    k = spec["kind"]
    if k == "int":
        b, g = spec["bits"], spec.get("group")
        return lambda x, kind: q_int(x, b, -1, g if kind == "w" else None)
    if k == "fp8":
        return lambda x, kind: q_fp8(x, -1)
    if k == "mx":
        elem = E4M3 if spec["elem"] == "e4m3" else E2M1
        return lambda x, kind: q_mx(x, elem) if x.shape[-1] % 32 == 0 else q_fp8(x, -1)
    raise ValueError(spec)


# ---------------------------------------------------------------------------------------------------------------------
# Configurations
# ---------------------------------------------------------------------------------------------------------------------
I8 = {"kind": "int", "bits": 8}
I4 = {"kind": "int", "bits": 4}
I4G = {"kind": "int", "bits": 4, "group": 32}
FP8 = {"kind": "fp8"}
MX8 = {"kind": "mx", "elem": "e4m3"}
MX4 = {"kind": "mx", "elem": "e2m1"}

# name: (weights, activations, KV cache, description). None = full precision. "hw" = the Q8.8 hardware emulation.
CONFIGS = {
    "float":         (None, None, None, "Float reference (the teacher)"),
    "q88_hw":        ("hw", "hw", "hw", "Q8.8 everywhere, the built hardware (qat.forward_hw)"),
    "w8a8":          (I8, I8, I8, "INT8 weights (per row) and activations (per token); KV INT8"),
    "w8a8_kv4":      (I8, I8, I4, "As w8a8, KV cache INT4 (per head and token)"),
    "w4a8":          (I4, I8, I8, "INT4 weights (per row), INT8 activations and KV"),
    "w4g32a8":       (I4G, I8, I8, "INT4 weights with a scale per 32, INT8 activations and KV"),
    "w4g32a8_kv4":   (I4G, I8, I4, "As w4g32a8, KV cache INT4"),
    "fp8":           (FP8, FP8, FP8, "FP8 E4M3 weights (per row), activations (per token) and KV"),
    "mxfp8":         (MX8, MX8, MX8, "MXFP8 (E4M3, blocks of 32) weights, activations and KV"),
    "mxfp4w_mxfp8a": (MX4, MX8, MX8, "MXFP4 (E2M1) weights, MXFP8 activations and KV"),
    "mxfp4":         (MX4, MX4, MX4, "MXFP4 weights, activations and KV"),
}


def bits_per_value(spec, row_len):
    """Storage bits per value including scale overhead (16-bit scales for integer/fp8, 8-bit E8M0 for MX)."""
    if spec is None:
        return 32.0
    if spec == "hw":
        return 16.0
    k = spec["kind"]
    if k == "int":
        return spec["bits"] + 16.0 / (spec.get("group") or row_len)
    if k == "fp8":
        return 8 + 16.0 / row_len
    return (8 if spec["elem"] == "e4m3" else 4) + 8.0 / 32


def mult_type(w, a):
    if w is None:
        return "fp32 x fp32"
    if w == "hw":
        return "int16 x int16"
    name = lambda s: ("int%d" % s["bits"]) if s["kind"] == "int" else ("fp8" if s["kind"] == "fp8" else
                                                                         ("fp8" if s["elem"] == "e4m3" else "fp4"))
    return "%s x %s" % (name(w), name(a))


def proxies(cfg_name, model):
    w, a, kv, _ = CONFIGS[cfg_name]
    c = model.c
    n_w = sum(p.numel() for n, p in model.named_parameters() if p.dim() == 2)
    n_other = sum(p.numel() for n, p in model.named_parameters() if p.dim() != 2)
    wbits = bits_per_value(w, c.d_model) * n_w + (32 if w is None else 16) * n_other
    kvb = bits_per_value(kv, c.d_head) * 2 * c.n_layers * c.d_model / 8          # bytes per token, K and V
    macs = c.n_layers * (4 * c.d_model * c.d_model + 2 * c.d_model * c.d_ff) + c.vocab * c.d_model
    return {"weight_kbytes": round(wbits / 8 / 1024, 1), "weight_bits_per_matrix_value": round(bits_per_value(w, c.d_model), 3),
            "kv_bytes_per_token": round(kvb, 1), "kv_bytes_full_context": round(kvb * c.ctx),
            "macs_per_token_excl_attention": macs, "multiply": mult_type(w, a)}


# ---------------------------------------------------------------------------------------------------------------------
# Quantised forward pass
# ---------------------------------------------------------------------------------------------------------------------
def forward_q(m, idx, cfg_name):
    w_s, a_s, kv_s, _ = CONFIGS[cfg_name]
    if w_s == "hw":
        return qat.forward_hw(m, idx)
    if w_s is None and a_s is None:
        return m(idx)[0]
    qw, qa, qkv = quantiser(w_s), quantiser(a_s), quantiser(kv_s)
    c = m.c
    B, T = idx.shape
    W = lambda p: qw(p, "w")
    A = lambda x: qa(x, "a")
    tokw = W(m.tok.weight)
    x = tokw[idx] + W(m.pos.weight)[:T]
    mask = torch.tril(torch.ones(T, T, dtype=torch.bool, device=idx.device))
    for blk in m.blocks:
        at = blk.attn
        h_in = A(blk.ln1(x))
        q = A(h_in @ W(at.wq.weight).T).view(B, T, c.n_heads, c.d_head).transpose(1, 2)
        k = h_in @ W(at.wk.weight).T
        v = h_in @ W(at.wv.weight).T
        if kv_s is not None and kv_s["kind"] == "mx":     # MX blocks of 32 along d_model (two heads per block)
            k, v = qkv(k, "kv"), qkv(v, "kv")
        k = k.view(B, T, c.n_heads, c.d_head).transpose(1, 2)
        v = v.view(B, T, c.n_heads, c.d_head).transpose(1, 2)
        if kv_s is not None and kv_s["kind"] != "mx":     # integer and FP8: a scale per head and token
            k, v = qkv(k, "kv"), qkv(v, "kv")
        s = (q @ k.transpose(-2, -1)) * (c.d_head ** -0.5)
        p = F.softmax(s.masked_fill(~mask, float("-inf")), -1)
        y = (A(p) @ v).transpose(1, 2).reshape(B, T, c.d_model)
        x = x + A(y) @ W(at.wo.weight).T
        f = A(blk.ln2(x))
        hid = F.relu(f @ W(blk.w1.weight).T + blk.w1.bias)
        x = x + A(hid) @ W(blk.w2.weight).T + blk.w2.bias
    return A(m.ln_f(x)) @ tokw.T


# ---------------------------------------------------------------------------------------------------------------------
# Runs
# ---------------------------------------------------------------------------------------------------------------------
def load(path, device):
    m, ck = qat.load(path)
    return m.to(device), ck


def batch(data, r, n, ctx, device):
    ix = r.integers(0, len(data) - ctx - 1, n)
    x = np.stack([data[i:i + ctx] for i in ix]).astype(np.int64)
    y = np.stack([data[i + 1:i + 1 + ctx] for i in ix]).astype(np.int64)
    return torch.from_numpy(x).to(device), torch.from_numpy(y).to(device)


@torch.no_grad()
def evaluate(student, teacher, cfg, va, a, device):
    student.eval()
    r = np.random.default_rng(4242)
    agree = tot = 0
    ce_s = ce_t = 0.0
    for _ in range(a.eval_batches):
        x, y = batch(va, r, a.batch, student.c.ctx, device)
        lt = teacher(x)[0]
        ls = forward_q(student, x, cfg)
        agree += (lt.argmax(-1) == ls.argmax(-1)).sum().item()
        tot += y.numel()
        ce_t += F.cross_entropy(lt.reshape(-1, lt.size(-1)), y.reshape(-1)).item()
        ce_s += F.cross_entropy(ls.reshape(-1, ls.size(-1)), y.reshape(-1)).item()
    student.train()
    pt, ps = math.exp(ce_t / a.eval_batches), math.exp(ce_s / a.eval_batches)
    return {"agree": round(agree / tot, 4), "ppl_float": round(pt, 4), "ppl_q": round(ps, 4),
            "ppl_rise": round(ps / pt - 1, 4), "positions": tot}


def run_one(cfg, seed, a, tr, va, device):
    torch.manual_seed(seed)
    teacher, ck = load(a.teacher, device)
    teacher.eval()
    student, _ = load(a.teacher, device)
    student.train()
    rec = {"config": cfg, "seed": seed, "description": CONFIGS[cfg][3], "proxies": proxies(cfg, student),
           "method": "fake quantisation (PyTorch, straight-through)" + (
               "; hardware arithmetic emulation" if cfg == "q88_hw" else
               "; softmax, LayerNorm, accumulators and residual stream at full precision"),
           "recipe": {"steps": a.steps, "lr": a.lr, "batch": a.batch, "alpha": a.alpha, "schedule": "cosine",
                      "teacher": os.path.relpath(a.teacher, ROOT)},
           "device": str(device), "torch": torch.__version__}
    rec["ptq"] = evaluate(student, teacher, cfg, va, a, device)
    if cfg == "float" or a.steps == 0:
        rec["qat"] = rec["ptq"]
        return rec
    rng = np.random.default_rng(seed)
    opt = torch.optim.AdamW(student.parameters(), lr=a.lr, betas=(0.9, 0.95), weight_decay=0.0)
    t0 = time.time()
    for s in range(a.steps):
        lr = a.lr * 0.5 * (1 + math.cos(math.pi * s / a.steps))
        for g in opt.param_groups:
            g["lr"] = lr
        x, y = batch(tr, rng, a.batch, student.c.ctx, device)
        with torch.no_grad():
            lt = teacher(x)[0]
        ls = forward_q(student, x, cfg)
        kd = F.kl_div(F.log_softmax(ls, -1), F.log_softmax(lt, -1), log_target=True, reduction="batchmean") / student.c.ctx
        ce = F.cross_entropy(ls.reshape(-1, ls.size(-1)), y.reshape(-1))
        loss = kd + a.alpha * ce
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        opt.step()
    rec["train_seconds"] = round(time.time() - t0, 1)
    rec["qat"] = evaluate(student, teacher, cfg, va, a, device)
    return rec


def summarise(out):
    recs = [json.load(open(os.path.join(out, f))) for f in sorted(os.listdir(out))
            if f.startswith("run_") and f.endswith(".json")]
    rows = []
    for cfg in CONFIGS:
        rs = [r for r in recs if r["config"] == cfg]
        if not rs:
            continue
        st = lambda key, sub: (float(np.mean([r[sub][key] for r in rs])), float(np.std([r[sub][key] for r in rs])))
        rows.append({"config": cfg, "description": CONFIGS[cfg][3], "seeds": sorted(r["seed"] for r in rs),
                     "ptq_agree": st("agree", "ptq"), "qat_agree": st("agree", "qat"),
                     "ptq_ppl_rise": st("ppl_rise", "ptq"), "qat_ppl_rise": st("ppl_rise", "qat"),
                     "proxies": rs[0]["proxies"], "positions": rs[0]["qat"]["positions"]})
    json.dump(rows, open(os.path.join(out, "summary.json"), "w"), indent=1)
    pc = lambda v: "%.1f%% ± %.1f" % (100 * v[0], 100 * v[1])
    lines = ["| Config | What | Agreement PTQ | Agreement QAT | Perplexity rise QAT | Weights (KB) | KV bytes/token | Multiply |",
             "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        p = r["proxies"]
        lines.append("| %s | %s | %s | %s | %s | %s | %s | %s |" % (
            r["config"], r["description"], pc(r["ptq_agree"]), pc(r["qat_agree"]), pc(r["qat_ppl_rise"]),
            p["weight_kbytes"], p["kv_bytes_per_token"], p["multiply"]))
    open(os.path.join(out, "summary.md"), "w").write(
        "Precision sweep (REQ-ALG-1). Fake quantisation in PyTorch; mean ± standard deviation over seeds; agreement and "
        "perplexity rise against the float model on %d held-out positions. Generated by model/precision_sweep.py.\n\n"
        % rows[0]["positions"] + "\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "precision_sweep"))
    ap.add_argument("--teacher", default=os.path.join(ROOT, "model", "checkpoints", "float_s1.pt"))
    ap.add_argument("--train", default=os.path.join(ROOT, "data", "train.bin"))
    ap.add_argument("--val", default=os.path.join(ROOT, "data", "val.bin"))
    ap.add_argument("--configs", default=",".join(CONFIGS))
    ap.add_argument("--seeds", default="1,2,3")
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--alpha", type=float, default=0.1)
    ap.add_argument("--eval-batches", type=int, default=8, help="8 x 32 x 128 = 32,768 positions")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--summarise", metavar="DIR")
    a = ap.parse_args()
    if a.summarise:
        summarise(a.summarise)
        return
    torch.set_num_threads(a.threads)
    os.makedirs(a.out, exist_ok=True)
    device = torch.device(a.device)
    tr = np.memmap(a.train, dtype=np.uint16, mode="r")
    va = np.memmap(a.val, dtype=np.uint16, mode="r")
    teacher_sha = hashlib.sha256(open(a.teacher, "rb").read()).hexdigest()
    for cfg in a.configs.split(","):
        for seed in ([1] if cfg == "float" else [int(s) for s in a.seeds.split(",")]):
            path = os.path.join(a.out, "run_%s_s%d.json" % (cfg, seed))
            if os.path.exists(path):
                print("done already:", os.path.basename(path))
                continue
            t0 = time.time()
            rec = run_one(cfg, seed, a, tr, va, device)
            rec["teacher_sha256"] = teacher_sha
            json.dump(rec, open(path, "w"), indent=1)
            print("%-14s seed %d  PTQ %.4f  QAT %.4f  ppl rise %+.4f  (%.0f s)" % (
                cfg, seed, rec["ptq"]["agree"], rec["qat"]["agree"], rec["qat"]["ppl_rise"], time.time() - t0),
                flush=True)
    summarise(a.out)


if __name__ == "__main__":
    main()
