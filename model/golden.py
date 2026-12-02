#!/usr/bin/env python3
"""Bit-exact golden model of the streaming transformer decoder layer (Q8.8), pure Python.

Mirrors rtl/decoder/transformer_decoder_top_stream.sv and everything below it: transformer_decoder_stream.sv,
multi_head_attention_stream.sv, feed_forward_stream.sv, softmax_unit.sv, layer_norm.sv, kv_cache_bram.sv.
LayerNorm and the package helpers are reused from the already-proven spec/layer_norm/ref_model.py.

Every truncation, wrap and saturation of the RTL is mirrored. This is the FIXED behaviour (defects D1-D6 of
docs/defect_log.md): the current K/V are in the cache before scoring, softmax covers positions 0..pos only, the PWL
exp has the intended precedence, FFN bias adds saturate, the score is scaled once, the reciprocal takes the full
sum, scores and x - max saturate (D9) and the score accumulator is 36 bits (D10). The pre-fix behaviour is in git (commit 11cbe7c). Details in model/GOLDEN_NOTES.md.

Weight layout is the RTL's: row-major, W[j][d] with j the INPUT index and d the OUTPUT index
(Wq, Wk, Wv, Wo: 64 x 64; W1: 64 x 256; W2: 256 x 64). All values are signed 16-bit Q8.8 integers.

    g = GoldenDecoderLayer(Wq, Wk, Wv, Wo, W1, W2, b1, b2, ln1_g, ln1_b, ln2_g, ln2_b)
    out = g.step(token_emb, pos)      # token_emb: 64 ints, returns 64 ints
    g.last                            # dict of intermediates of the last step
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "spec", "layer_norm"))
from ref_model import to16, to32, fp_mul, fp_sat_add, clz16, fp_inv_sqrt, layer_norm  # noqa: E402,F401

D_MODEL = 64
N_HEADS = 4
D_HEAD = 16
D_FF = 256
MAX_SEQ_LEN = 128
FRAC = 8
SCALE_FACTOR = 0x0040            # multi_head_attention_stream.sv:110, 0.25 in Q8.8

# softmax_unit.sv:108-144, entry k = round(2^14 / (0.5 + k/64)) in Q2.14
RECIP_LUT = [
    32768, 31775, 30840, 29959, 29127, 28340, 27594, 26887, 26214, 25575, 24966, 24385, 23831, 23302, 22795, 22310,
    21845, 21400, 20972, 20560, 20165, 19784, 19418, 19065, 18725, 18396, 18079, 17772, 17476, 17190, 16913, 16644,
]

# Weight-loading bus address map (transformer_decoder_top_stream.sv:331-342)
BASE = {"wq": 0x0000, "wk": 0x1000, "wv": 0x2000, "wo": 0x3000, "w1": 0x4000, "w2": 0x8000,
        "ln1g": 0xC000, "ln1b": 0xC040, "ln2g": 0xC080, "ln2b": 0xC0C0, "b1": 0xC100, "b2": 0xC200}
IMAGE_WORDS = 0xC240


def approx_exp(x: int) -> int:
    """softmax_unit.sv approx_exp. D3 fix: `a + ((x + b) >>> n)` as the comments describe."""
    if x >= 0:
        return 0x0100
    if x > -0x0100:
        return to16(0x0100 + x)
    if x > -0x0200:
        r = to16(0x0060 + (to16(x + 0x0100) >> 1))
        return r if r > 0 else 4
    if x > -0x0400:
        r = to16(0x0020 + (to16(x + 0x0200) >> 2))
        return r if r > 0 else 4
    return 4


def compute_reciprocal(s: int) -> int:
    """softmax_unit.sv compute_reciprocal. s is the full 32-bit exp_sum, saturated to 16 bits (D6; the sum is at
    most 128 * 256 so it never saturates). Returns a Q8.8 value (non-negative here)."""
    s = 0xFFFF if s > 0xFFFF else s
    if s <= 1:
        return 0x7FFF
    lz = clz16(s)
    s_norm = (s << lz) & 0xFFFF
    r0 = RECIP_LUT[(s_norm >> 10) & 0x1F]
    prod16 = ((s_norm * r0) >> 16) & 0xFFFF
    correction = (32768 - prod16) & 0xFFFF
    r1 = ((r0 * correction) >> 14) & 0xFFFF
    if lz > 14:
        result = 0x7FFF
    else:
        result = r1 >> ((14 - lz) & 0x1F)
    return 0x7FFF if result > 0x7FFF else result


def sat16(v: int) -> int:
    """Saturate to the signed 16-bit (Q8.8) range."""
    return 32767 if v > 32767 else (-32768 if v < -32768 else v)


def sub_max_sat(x: int, m: int) -> int:
    """softmax_unit.sv sub_max_sat (D9): x - max in 17 bits, clamped at -32768 (x <= m, so never above 0)."""
    return sat16(x - m)


def softmax_unit(scores):
    """softmax_unit.sv over valid_len = len(scores) slots (D2: masked slots are not in the vector at all and get
    probability 0). Returns (probs, exps, exp_sum, recip)."""
    mx = scores[0]
    for v in scores[1:]:
        if v > mx:
            mx = v
    exps = [approx_exp(sub_max_sat(v, mx)) for v in scores]   # D9: saturated, was to16 (wrap)
    exp_sum = to32(sum(exps))                    # 32-bit accumulate; max 128*256 so never wraps
    recip = compute_reciprocal(exp_sum)
    probs = [fp_mul(e, recip) if exp_sum != 0 else 0 for e in exps]
    return probs, exps, exp_sum, recip


def _dot_cols(x, W, ncols_out, n_in):
    """out[d] = to16(to32(sum_j x[j]*W[j][d]) >>> 8). Wrapping 32-bit accumulate is order independent (mod 2^32),
    so the RTL's j = 0..n_in-1 serial order need not be mirrored. W is a list of rows (input index first)."""
    out = []
    for d in range(ncols_out):
        acc = 0
        for j in range(n_in):
            acc += x[j] * W[j][d]
        out.append(to16(to32(acc) >> FRAC))
    return out


class GoldenDecoderLayer:
    def __init__(self, Wq, Wk, Wv, Wo, W1, W2, b1, b2, ln1_g, ln1_b, ln2_g, ln2_b):
        assert len(Wq) == len(Wk) == len(Wv) == len(Wo) == D_MODEL and all(len(r) == D_MODEL for r in Wq + Wk + Wv + Wo)
        assert len(W1) == D_MODEL and all(len(r) == D_FF for r in W1)
        assert len(W2) == D_FF and all(len(r) == D_MODEL for r in W2)
        assert len(b1) == D_FF and len(b2) == D_MODEL
        assert all(len(v) == D_MODEL for v in (ln1_g, ln1_b, ln2_g, ln2_b))
        self.Wq, self.Wk, self.Wv, self.Wo, self.W1, self.W2 = Wq, Wk, Wv, Wo, W1, W2
        self.b1, self.b2 = b1, b2
        self.ln1_g, self.ln1_b, self.ln2_g, self.ln2_b = ln1_g, ln1_b, ln2_g, ln2_b
        self.clear_cache()
        self.last = {}

    def clear_cache(self):
        """Zero both KV BRAMs (the RTL never clears them: there is no reset of the memory array)."""
        self.kmem = [[0] * D_MODEL for _ in range(MAX_SEQ_LEN)]
        self.vmem = [[0] * D_MODEL for _ in range(MAX_SEQ_LEN)]

    # ---- weight image in the RTL's bus layout -------------------------------------------------------------------
    @classmethod
    def from_image(cls, img):
        """img: list of IMAGE_WORDS signed ints indexed by weight-bus address."""
        def mat(base, rows, cols):
            return [[img[base + j * cols + d] for d in range(cols)] for j in range(rows)]
        def vec(base, n):
            return [img[base + i] for i in range(n)]
        return cls(mat(BASE["wq"], 64, 64), mat(BASE["wk"], 64, 64), mat(BASE["wv"], 64, 64), mat(BASE["wo"], 64, 64),
                   mat(BASE["w1"], 64, 256), mat(BASE["w2"], 256, 64), vec(BASE["b1"], 256), vec(BASE["b2"], 64),
                   vec(BASE["ln1g"], 64), vec(BASE["ln1b"], 64), vec(BASE["ln2g"], 64), vec(BASE["ln2b"], 64))

    def to_image(self):
        img = [0] * IMAGE_WORDS
        def put(base, rows):
            n = 0
            for r in rows:
                for v in r:
                    img[base + n] = v
                    n += 1
        put(BASE["wq"], self.Wq); put(BASE["wk"], self.Wk); put(BASE["wv"], self.Wv); put(BASE["wo"], self.Wo)
        put(BASE["w1"], self.W1); put(BASE["w2"], self.W2)
        put(BASE["b1"], [self.b1]); put(BASE["b2"], [self.b2])
        put(BASE["ln1g"], [self.ln1_g]); put(BASE["ln1b"], [self.ln1_b])
        put(BASE["ln2g"], [self.ln2_g]); put(BASE["ln2b"], [self.ln2_b])
        return img

    # ---- one token ----------------------------------------------------------------------------------------------
    def step(self, token_emb, pos):
        assert len(token_emb) == D_MODEL and 0 <= pos < MAX_SEQ_LEN
        x = [to16(v) for v in token_emb]
        I = {"token_emb": list(x), "pos": pos}

        # LayerNorm 1 (layer_norm.sv, proven model)
        ln1, _ = layer_norm(x, self.ln1_g, self.ln1_b)
        I["ln1"] = ln1

        # QKV projection (multi_head_attention_stream.sv:224-237)
        q = _dot_cols(ln1, self.Wq, D_MODEL, D_MODEL)
        k = _dot_cols(ln1, self.Wk, D_MODEL, D_MODEL)
        v = _dot_cols(ln1, self.Wv, D_MODEL, D_MODEL)
        I["q"], I["k"], I["v"] = q, k, v

        # KV write. D1 fix: the score loop waits for the write to finish, so the current K/V are read.
        self.kmem[pos] = list(k)
        self.vmem[pos] = list(v)

        # Scores (multi_head_attention_stream.sv). head_scores[h][t], t = 0..pos
        scores = [[0] * (pos + 1) for _ in range(N_HEADS)]
        sat_n = [0]                                       # D9 coverage: scores that hit the clamp
        for h in range(N_HEADS):
            for t in range(pos + 1):
                krow = self.kmem[t]
                acc = 0
                for dd in range(D_HEAD):
                    acc += q[h * D_HEAD + dd] * krow[h * D_HEAD + dd]
                # D5: one truncation, scale 0.25 = shift 2. D10: 36-bit accumulator (|acc| <= 2^34, never wraps).
                # D9: saturate to Q8.8 (was to16, a wrap).
                scores[h][t] = sat16(acc >> (FRAC + 2))
                if scores[h][t] != (acc >> (FRAC + 2)):
                    sat_n[0] += 1
        I["scores"] = scores
        I["score_sat"] = sat_n[0]
        I["submax_sat"] = sum(1 for h in range(N_HEADS) for v in scores[h] if v - max(scores[h]) < -32768)

        # Softmax over positions 0..pos only (D2); slots above pos are exactly 0
        probs = []
        sm_extra = []
        for h in range(N_HEADS):
            p, exps, esum, recip = softmax_unit(scores[h])
            probs.append(p)
            sm_extra.append({"exp_sum": esum, "recip": recip, "probs_full": p + [0] * (MAX_SEQ_LEN - pos - 1)})
        I["probs"] = probs
        I["softmax"] = sm_extra

        # Weighted sum, positions in ascending order (lines 320-325), then concat (identity order head*16+d)
        head_out = [[0] * D_HEAD for _ in range(N_HEADS)]
        for h in range(N_HEADS):
            for dd in range(D_HEAD):
                acc = 0
                for t in range(pos + 1):
                    acc += probs[h][t] * self.vmem[t][h * D_HEAD + dd]
                head_out[h][dd] = to16(to32(acc) >> FRAC)
        I["head_out"] = head_out
        concat = [head_out[h][dd] for h in range(N_HEADS) for dd in range(D_HEAD)]

        attn = _dot_cols(concat, self.Wo, D_MODEL, D_MODEL)
        I["attn_out"] = attn

        # Residual 1 (transformer_decoder_stream.sv:190): saturating
        res1 = [fp_sat_add(a, b) for a, b in zip(x, attn)]
        I["residual1"] = res1

        # LayerNorm 2
        ln2, _ = layer_norm(res1, self.ln2_g, self.ln2_b)
        I["ln2"] = ln2

        # FFN (feed_forward_stream.sv): D4 fix, the bias adds saturate
        pre = []
        for hcol in range(D_FF):
            acc = 0
            for j in range(D_MODEL):
                acc += ln2[j] * self.W1[j][hcol]
            pre.append(fp_sat_add(to16(to32(acc) >> FRAC), self.b1[hcol]))
        I["ffn_hidden_pre"] = pre
        hidden = [0 if v < 0 else v for v in pre]                 # ReLU on the sign bit
        I["ffn_hidden"] = hidden
        ffn = []
        for d in range(D_MODEL):
            acc = 0
            for j in range(D_FF):
                acc += hidden[j] * self.W2[j][d]
            ffn.append(fp_sat_add(to16(to32(acc) >> FRAC), self.b2[d]))
        I["ffn_out"] = ffn

        # Residual 2 (transformer_decoder_stream.sv:197): saturating
        final = [fp_sat_add(a, b) for a, b in zip(res1, ffn)]
        I["final"] = final
        self.last = I
        return final


if __name__ == "__main__":
    import random
    rnd = random.Random(1)
    r = lambda n, m: [[to16(int(rnd.gauss(0, 0.2) * 256)) for _ in range(m)] for _ in range(n)]
    g = GoldenDecoderLayer(r(64, 64), r(64, 64), r(64, 64), r(64, 64), r(64, 256), r(256, 64), r(1, 256)[0], r(1, 64)[0],
                           [256] * 64, [0] * 64, [256] * 64, [0] * 64)
    for p in range(3):
        print(p, g.step([to16(int(rnd.gauss(0, 1) * 256)) for _ in range(64)], p)[:8])
