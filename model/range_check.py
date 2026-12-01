"""Activation-range check of a float checkpoint against Q8.8 limits (D7 and REQ-ACC-3 preparation).
Reports max |value| per tensor over validation windows, and max |x - mean| at each LayerNorm input (D7 limit ~11.3).
Usage: range_check.py <ckpt.pt> <val.bin> [n_windows]"""
import sys, json
import numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from model import Config, Decoder
ck = torch.load(sys.argv[1], map_location="cpu"); c = Config(**{k: v for k, v in ck["config"].items() if k in Config.__dataclass_fields__})
m = Decoder(c); m.load_state_dict(ck["model"]); m.eval()
va = np.memmap(sys.argv[2], dtype=np.uint16, mode="r"); n = int(sys.argv[3]) if len(sys.argv) > 3 else 256
r = np.random.default_rng(7); ix = r.integers(0, len(va) - c.ctx, n)
x = torch.from_numpy(np.stack([va[i:i + c.ctx] for i in ix]).astype(np.int64))
st = {}
def upd(k, t): st[k] = max(st.get(k, 0.0), float(t.abs().max()))
def ln_dev(k, t): upd("ln_in_dev_" + k, t - t.mean(-1, keepdim=True))
with torch.no_grad():
    h = m.tok(x) + m.pos(torch.arange(c.ctx)); upd("embed", h)
    for li, b in enumerate(m.blocks):
        ln_dev(f"L{li}.ln1", h); a_in = b.ln1(h); upd(f"L{li}.ln1_out", a_in)
        B, T, D = a_in.shape; hh, dh = c.n_heads, c.d_head
        q = b.attn.wq(a_in).view(B, T, hh, dh).transpose(1, 2); k = b.attn.wk(a_in).view(B, T, hh, dh).transpose(1, 2); v = b.attn.wv(a_in).view(B, T, hh, dh).transpose(1, 2)
        for nm, t in (("q", q), ("k", k), ("v", v)): upd(f"L{li}.{nm}", t)
        s = (q @ k.transpose(-2, -1)) * dh ** -0.5; s = s.masked_fill(~b.attn.mask[:T, :T], float("-inf")); upd(f"L{li}.score", s.masked_fill(torch.isinf(s), 0))
        att = b.attn.wo((F.softmax(s, -1) @ v).transpose(1, 2).reshape(B, T, D)); upd(f"L{li}.attn_out", att)
        h = h + att; upd(f"L{li}.resid1", h)
        ln_dev(f"L{li}.ln2", h); f_in = b.ln2(h); upd(f"L{li}.ln2_out", f_in)
        pre = b.w1(f_in); upd(f"L{li}.ffn_pre", pre); st[f"L{li}.relu_zero_frac"] = float((pre <= 0).float().mean())
        out = b.w2(F.relu(pre)); upd(f"L{li}.ffn_out", out); h = h + out; upd(f"L{li}.resid2", h)
    ln_dev("final", h); hf = m.ln_f(h); upd("lnf_out", hf); logits = hf @ m.tok.weight.T; upd("logits", logits)
w = {n_: float(p.detach().abs().max()) for n_, p in m.named_parameters()}
st = {k: round(v, 3) for k, v in st.items()}
print(json.dumps({"activations": st, "max_weight": round(max(w.values()), 3), "max_weight_tensor": max(w, key=w.get), "q88_limit": 127.996, "d7_ln_limit": 11.3}, indent=1))
