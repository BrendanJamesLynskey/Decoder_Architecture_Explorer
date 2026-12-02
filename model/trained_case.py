"""Q8.8 case built from the trained float checkpoint: one decoder layer's weights and the real token + position
embeddings of a validation window, as golden-model / RTL inputs (D9 evidence; REQ-ACC-3 preparation).

    from trained_case import load_layer, window_tokens
    layer = load_layer("model/checkpoints/float_s1.pt", li=0)     # GoldenDecoderLayer, weights rounded to Q8.8
    toks  = window_tokens("model/checkpoints/float_s1.pt", "data/val.bin", start, n)   # [(pos, emb)]

Rounding is to nearest with saturation to the int16 range. Torch Linear weights are [out][in]; the RTL layout is
W[in][out], so they are transposed.
"""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from golden import GoldenDecoderLayer  # noqa: E402


def q88(t):
    a = np.rint(np.asarray(t, dtype=np.float64) * 256.0)
    return np.clip(a, -32768, 32767).astype(np.int64).tolist()


def _state(ckpt):
    return torch.load(ckpt, map_location="cpu")["model"]


def load_layer(ckpt, li=0):
    s = _state(ckpt)
    p = "blocks.%d." % li
    T = lambda k: q88(s[p + k].T.numpy())          # [in][out]
    V = lambda k: q88(s[p + k].numpy())
    return GoldenDecoderLayer(T("attn.wq.weight"), T("attn.wk.weight"), T("attn.wv.weight"), T("attn.wo.weight"),
                              T("w1.weight"), T("w2.weight"), V("w1.bias"), V("w2.bias"),
                              V("ln1.weight"), V("ln1.bias"), V("ln2.weight"), V("ln2.bias"))


def window_tokens(ckpt, val_bin, start, n):
    s = _state(ckpt)
    ids = np.memmap(val_bin, dtype=np.uint16, mode="r")[start:start + n].astype(np.int64)
    emb = s["tok.weight"].numpy()[ids] + s["pos.weight"].numpy()[:n]
    return [(i, q88(emb[i])) for i in range(n)]
