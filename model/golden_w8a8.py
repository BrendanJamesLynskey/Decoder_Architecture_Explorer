#!/usr/bin/env python3
"""Bit-exact golden model of the INT8 (W8A8) token engine, Python integers (numpy int64 where the value provably fits).

The arithmetic is defined in docs/w8a8_arithmetic.md. Only the matrix multiplies differ from the Q8.8 engine
(model/golden.py, model/golden_engine.py); the residual stream, biases, LayerNorm (layer_norm_v2), softmax_unit, ReLU,
mask, argmax, top-k and sampler are imported from those files unchanged.

    ck  = quantise_checkpoint("model/checkpoints/float_s1.pt")     # needs torch (.venv)
    eng = GoldenW8A8Engine(ck)                                     # or GoldenW8A8Engine.from_checkpoint(path)
    eng.reset(seed=1)
    nxt = eng.step(token_id, mode="greedy")                        # same API as GoldenEngine
    eng.stats                                                      # saturation / guard counters (see STAT_KEYS)

Weight layout: int8 w[j][d], j the INPUT index (the Q8.8 image's layout); PyTorch's weight[out][in] is transposed.
Rounding of the offline float -> int8 / constant conversion is round-half-even (numpy rint); the spec says "round"
without a tie rule, and ties between float values do not matter for the bit-exact model, which starts from the int8
weights and the integer constants.

Overflow budget (why int64 is safe where it is used): linear acc < 2^22, A <= 2^15, C < 2^18 gives < 2^55; embedding
t * E * 256 < 2^33; LM head acc < 2^20, A <= 2^15, L < 2^18 gives < 2^53; p . V accumulator < 2^36. The score product
acc * A_q * A_k * G reaches about 2^65 and the p.V rescale acc * A_p * H about 2^67, so those two use Python ints.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from golden import (D_MODEL, D_HEAD, D_FF, N_HEADS, MAX_SEQ_LEN, sat16, softmax_unit, fp_sat_add,  # noqa: E402
                    layer_norm_v2)
from golden_engine import (GoldenEngine, VOCAB, N_LAYERS)  # noqa: E402

G_SCORE = 66572          # round(2^40 / (127^2 * 1024)): carries the 0.25 attention scale
H_PV = 66572             # round(2^38 / (127^2 * 256))
SHIFT_SCORE = 40
SHIFT_PV = 38
C_LIMIT = 1 << 18
STAT_KEYS = ("qa_calls", "qa_zero", "sat8_guard", "sat16_linear", "sat16_score", "sat16_pv", "sat16_emb",
             "sat16_logit")


def new_stats():
    return {k: 0 for k in STAT_KEYS}


def sat8(v):
    return 127 if v > 127 else (-127 if v < -127 else v)


def rnd(v, s):
    """Round half up: (v + 2^(s-1)) >> s, arithmetic (floor) shift. Works on Python ints and numpy int64 arrays."""
    return (v + (1 << (s - 1))) >> s


def Qa(X, stats=None):
    """Activation quantiser (spec section 1). X: a sequence of Q8.8 ints. Returns (a, A): a a numpy int64 vector in
    -127..127 and A = max |X| as a Python int. A = 0 gives all zeros and A = 0."""
    x = np.asarray(X, dtype=np.int64)
    A = int(np.abs(x).max()) if x.size else 0
    if stats is not None:
        stats["qa_calls"] += 1
    if A == 0:
        if stats is not None:
            stats["qa_zero"] += 1
        return np.zeros(x.shape, dtype=np.int64), 0
    R = (127 << 16) // A
    r = (x * R + (1 << 15)) >> 16
    if stats is not None:
        stats["sat8_guard"] += int(np.count_nonzero(np.abs(r) > 127))
    return np.clip(r, -127, 127), A


# ---------------------------------------------------------------------------------------------------------------
# Offline quantiser (float checkpoint -> integer image)
# ---------------------------------------------------------------------------------------------------------------
def _largest_shift(consts_fn, smax):
    """Largest S (1..62) for which every rint(consts_fn(S)) is below 2^18. consts_fn(S) returns float64 constants."""
    if smax == 0:
        return 1
    for S in range(62, 0, -1):
        if int(np.rint(consts_fn(S)).max()) < C_LIMIT:
            return S
    raise ValueError("no shift gives constants below 2^18")


def quantise_matrix(W):
    """W: float [out][in]. Returns {"w": int8 [in][out], "C": int64 [out], "S": int, "s": float64 [out]} (spec section 2)."""
    W = np.asarray(W, dtype=np.float64)
    s = np.abs(W).max(axis=1)                                   # per output row
    safe = np.where(s > 0, s, 1.0)
    w = np.clip(np.rint(W * 127.0 / safe[:, None]), -127, 127).astype(np.int8)
    S = _largest_shift(lambda S: s / (127.0 ** 2) * 2.0 ** S, float(s.max()))
    C = np.rint(s / (127.0 ** 2) * 2.0 ** S).astype(np.int64)
    assert int(C.max()) < C_LIMIT
    return {"w": np.ascontiguousarray(w.T), "C": C, "S": S, "s": s}


def quantise_table(T):
    """Token or position table T: float [rows][64]. Returns the int8 rows t, the per-row embedding constant E with
    its shift S_e (spec section 4) and the per-row LM-head constant L with its shift S_l (section 5)."""
    T = np.asarray(T, dtype=np.float64)
    s = np.abs(T).max(axis=1)
    safe = np.where(s > 0, s, 1.0)
    t = np.clip(np.rint(T * 127.0 / safe[:, None]), -127, 127).astype(np.int8)
    S_e = _largest_shift(lambda S: s / 127.0 * 2.0 ** S, float(s.max()))
    E = np.rint(s / 127.0 * 2.0 ** S_e).astype(np.int64)
    S_l = _largest_shift(lambda S: s / (127.0 ** 2) * 2.0 ** S, float(s.max()))
    L = np.rint(s / (127.0 ** 2) * 2.0 ** S_l).astype(np.int64)
    assert int(E.max()) < C_LIMIT and int(L.max()) < C_LIMIT
    return {"t": t, "E": E, "S_e": S_e, "L": L, "S_l": S_l, "s": s}


def quantise_checkpoint(ckpt_path, res_scale=4):
    """Build the W8A8 image from a float checkpoint. Biases and LayerNorm parameters are Q8.8 (trained_case.q88),
    exactly as the Q8.8 image path.

    res_scale K (a power of two; 4 = the engine as specified, DEC-10; 1 = the arithmetic before DEC-10) carries the
    residual stream K times larger: the embedding
    constants E, the Wo and W2 constants C and the W2 bias are scaled by K offline (the int8 values are unchanged), the
    LM-head constants L are not, and the LayerNorm epsilon becomes 2^(26 + 2 log2 K). Decided by the owner on 3 Dec 2026
    (DEC-10, docs/w8a8_arithmetic.md, results/w8a8_accuracy_2026-12-03.md)."""
    from trained_case import q88, _state
    s = _state(ckpt_path)
    f = lambda k: s[k].detach().double().numpy()
    K = res_scale
    assert K >= 1 and K & (K - 1) == 0, "res_scale must be a power of two"
    eps_shift = 26 + 2 * (K.bit_length() - 1)
    layers = []
    for li in range(N_LAYERS):
        p = "blocks.%d." % li
        layers.append({
            "wq": quantise_matrix(f(p + "attn.wq.weight")), "wk": quantise_matrix(f(p + "attn.wk.weight")),
            "wv": quantise_matrix(f(p + "attn.wv.weight")), "wo": quantise_matrix(K * f(p + "attn.wo.weight")),
            "w1": quantise_matrix(f(p + "w1.weight")), "w2": quantise_matrix(K * f(p + "w2.weight")),
            "b1": q88(f(p + "w1.bias")), "b2": q88(K * f(p + "w2.bias")), "eps_shift": eps_shift,
            "ln1_g": q88(f(p + "ln1.weight")), "ln1_b": q88(f(p + "ln1.bias")),
            "ln2_g": q88(f(p + "ln2.weight")), "ln2_b": q88(f(p + "ln2.bias"))})
    tok = quantise_table(K * f("tok.weight"))
    if K != 1:                                                  # the LM head keeps the unscaled table's constants
        head = quantise_table(f("tok.weight"))
        assert (head["t"] == tok["t"]).all()
        tok["L"], tok["S_l"] = head["L"], head["S_l"]
    return {"tok": tok, "pos": quantise_table(K * f("pos.weight")), "layers": layers,
            "lnf_g": q88(f("ln_f.weight")), "lnf_b": q88(f("ln_f.bias")), "eps_shift": eps_shift, "res_scale": K}


def storage_bytes(ck):
    """Weight storage of an image: int8 matrices and tables, 18 bits per C / E / L constant, one 5-bit..8-bit shift per
    matrix (counted as 1 byte), Q8.8 biases and LayerNorm parameters (2 bytes). Returns a dict of byte counts."""
    mat = 0
    const_bits = 0
    for L in ck["layers"]:
        for k in ("wq", "wk", "wv", "wo", "w1", "w2"):
            mat += L[k]["w"].size
            const_bits += 18 * len(L[k]["C"]) + 8
    tables = ck["tok"]["t"].size + ck["pos"]["t"].size
    const_bits += 18 * (len(ck["tok"]["E"]) + len(ck["pos"]["E"])) + 18 * len(ck["tok"]["L"]) + 3 * 8
    q = sum(len(L[k]) for L in ck["layers"] for k in ("b1", "b2", "ln1_g", "ln1_b", "ln2_g", "ln2_b"))
    q += len(ck["lnf_g"]) + len(ck["lnf_b"])
    return {"matrix_int8": mat, "table_int8": tables, "constants": (const_bits + 7) // 8, "q88_params": 2 * q,
            "total": mat + tables + (const_bits + 7) // 8 + 2 * q}


# ---------------------------------------------------------------------------------------------------------------
# Integer layers
# ---------------------------------------------------------------------------------------------------------------
def linear(a, A, M, stats):
    """Spec section 3: y[d] = sat16(rnd(acc[d] * A * C[d], S)); a int64 vector, M a quantised matrix (w int64 [in][out])."""
    acc = a @ M["w64"]                                           # exact, |acc| < 2^22
    y = rnd(acc * A * M["C"], M["S"])                            # < 2^55, fits int64
    stats["sat16_linear"] += int(np.count_nonzero((y > 32767) | (y < -32768)))
    return np.clip(y, -32768, 32767)


def _prep(M):
    M = dict(M)
    M["w64"] = M["w"].astype(np.int64)
    M["C"] = np.asarray(M["C"], dtype=np.int64)
    return M


def score_value(acc, Aq, Ak):
    """Spec section 6, scores: sat16(rnd(acc * A_q * A_k * G, 40)). Python ints (the product reaches 2^65)."""
    return sat16(rnd(int(acc) * Aq * Ak * G_SCORE, SHIFT_SCORE))


def pv_value(acc, Ap):
    """Spec section 6, p.V: sat16(rnd(acc * A_p * H, 38)). Python ints."""
    return sat16(rnd(int(acc) * Ap * H_PV, SHIFT_PV))


class GoldenW8A8Layer:
    def __init__(self, P, stats):
        self.P = {k: (_prep(v) if k in ("wq", "wk", "wv", "wo", "w1", "w2") else v) for k, v in P.items()}
        self.stats = stats
        self.clear_cache()
        self.last = {}

    def clear_cache(self):
        """KV cache: int8 values and one A per head and token."""
        self.ka = np.zeros((MAX_SEQ_LEN, D_MODEL), dtype=np.int64)
        self.va = np.zeros((MAX_SEQ_LEN, D_MODEL), dtype=np.int64)
        self.Ak = [[0] * N_HEADS for _ in range(MAX_SEQ_LEN)]
        self.Av = [[0] * N_HEADS for _ in range(MAX_SEQ_LEN)]

    def step(self, token_emb, pos):
        assert len(token_emb) == D_MODEL and 0 <= pos < MAX_SEQ_LEN
        P, st = self.P, self.stats
        x = [int(v) for v in token_emb]
        I = {"token_emb": list(x), "pos": pos}
        ln1, _ = layer_norm_v2(x, P["ln1_g"], P["ln1_b"], P.get("eps_shift", 26))
        I["ln1"] = ln1
        a, A = Qa(ln1, st)
        q = linear(a, A, P["wq"], st)
        k = linear(a, A, P["wk"], st)
        v = linear(a, A, P["wv"], st)
        I["q"], I["k"], I["v"] = q.tolist(), k.tolist(), v.tolist()
        qa, Aq = Qa(q, st)
        for h in range(N_HEADS):
            sl = slice(h * D_HEAD, (h + 1) * D_HEAD)
            kh, Ak = Qa(k[sl], st)
            vh, Av = Qa(v[sl], st)
            self.ka[pos, sl], self.Ak[pos][h] = kh, Ak
            self.va[pos, sl], self.Av[pos][h] = vh, Av

        n = pos + 1
        scores, probs = [], []
        for h in range(N_HEADS):
            sl = slice(h * D_HEAD, (h + 1) * D_HEAD)
            acc = self.ka[:n, sl] @ qa[sl]                       # |acc| <= 16 * 127^2
            sc = []
            for t in range(n):
                raw = rnd(int(acc[t]) * Aq * self.Ak[t][h] * G_SCORE, SHIFT_SCORE)
                if raw > 32767 or raw < -32768:
                    st["sat16_score"] += 1
                sc.append(sat16(raw))
            scores.append(sc)
            probs.append(softmax_unit(sc)[0])
        I["scores"], I["probs"] = scores, probs

        concat = []
        for h in range(N_HEADS):
            sl = slice(h * D_HEAD, (h + 1) * D_HEAD)
            pa, Ap = Qa(probs[h], st)
            wt = pa * np.array([self.Av[t][h] for t in range(n)], dtype=np.int64)    # |.| <= 127 * 2^15
            acc = wt @ self.va[:n, sl]                                              # |acc| < 2^36
            for dd in range(D_HEAD):
                raw = rnd(int(acc[dd]) * Ap * H_PV, SHIFT_PV)
                if raw > 32767 or raw < -32768:
                    st["sat16_pv"] += 1
                concat.append(sat16(raw))
        I["concat"] = concat

        ca, CA = Qa(concat, st)
        attn = linear(ca, CA, P["wo"], st).tolist()
        I["attn_out"] = attn
        res1 = [fp_sat_add(u, w) for u, w in zip(x, attn)]
        I["residual1"] = res1

        ln2, _ = layer_norm_v2(res1, P["ln2_g"], P["ln2_b"], P.get("eps_shift", 26))
        I["ln2"] = ln2
        a2, A2 = Qa(ln2, st)
        pre = [fp_sat_add(int(u), b) for u, b in zip(linear(a2, A2, P["w1"], st), P["b1"])]
        I["ffn_hidden_pre"] = pre
        hidden = [0 if u < 0 else u for u in pre]
        I["ffn_hidden"] = hidden
        ha, HA = Qa(hidden, st)
        ffn = [fp_sat_add(int(u), b) for u, b in zip(linear(ha, HA, P["w2"], st), P["b2"])]
        I["ffn_out"] = ffn
        final = [fp_sat_add(u, w) for u, w in zip(res1, ffn)]
        I["final"] = final
        self.last = I
        return final


def embed_rows(tab, S_e, stats):
    """Spec section 4 for every row of a table: sat16(rnd(t * E * 256, S_e)) as a numpy int64 [rows][64]."""
    raw = rnd(tab["t"].astype(np.int64) * tab["E"][:, None] * 256, S_e)
    stats["sat16_emb"] += int(np.count_nonzero((raw > 32767) | (raw < -32768)))
    return np.clip(raw, -32768, 32767)


class GoldenW8A8Engine(GoldenEngine):
    """Same API as GoldenEngine (reset, set_mask, mask_words, status, forward, prefill, step, generate)."""

    def __init__(self, ck):
        self.stats = new_stats()
        self.ck = ck
        self.tok_t = ck["tok"]["t"].astype(np.int64)
        self.tok_L = np.asarray(ck["tok"]["L"], dtype=np.int64)
        self.S_l = ck["tok"]["S_l"]
        # The embedding rows depend only on the tables, so they are evaluated once here (identical to per row).
        # sat16_emb counts saturations over the whole table, not over the tokens that are looked up.
        self.tok = embed_rows(ck["tok"], ck["tok"]["S_e"], self.stats).tolist()
        self.pos = embed_rows(ck["pos"], ck["pos"]["S_e"], self.stats).tolist()
        layers = [GoldenW8A8Layer(P, self.stats) for P in ck["layers"]]
        assert len(self.tok) == VOCAB and len(self.pos) == MAX_SEQ_LEN and len(layers) == N_LAYERS
        self.layers = layers
        self.lnf_g, self.lnf_b = ck["lnf_g"], ck["lnf_b"]
        self.reset()

    @classmethod
    def from_checkpoint(cls, ckpt, res_scale=4):
        return cls(quantise_checkpoint(ckpt, res_scale))

    def lm_head(self, f):
        """Spec section 5: logit[v] = sat16(rnd(acc[v] * A * L[v], S_l)), acc[v] = sum_j a[j] t[v][j]."""
        a, A = Qa(f, self.stats)
        acc = self.tok_t @ a
        raw = rnd(acc * A * self.tok_L, self.S_l)
        self.stats["sat16_logit"] += int(np.count_nonzero((raw > 32767) | (raw < -32768)))
        return np.clip(raw, -32768, 32767).tolist()

    def forward(self, token_id, prefill=False):
        """As GoldenEngine.forward, with the W8A8 layers and LM head."""
        if self.context_full:
            raise RuntimeError("context full: token refused (REQ-FUN-3)")
        assert 0 <= token_id < VOCAB
        p = self.p
        x = [fp_sat_add(a, b) for a, b in zip(self.tok[token_id], self.pos[p])]
        I = {"token": token_id, "pos": p, "embedding": list(x), "layers": []}
        for L in self.layers:
            x = L.step(x, p)
            I["layers"].append(list(x))
        if prefill:
            I["prefill"] = True
            self.last = I
            self.p += 1
            if self.p == MAX_SEQ_LEN:
                self.context_full = True
            return None
        f, _ = layer_norm_v2(x, self.lnf_g, self.lnf_b, self.ck.get("eps_shift", 26))
        I["lnf"] = f
        logits = self.lm_head(f)
        I["logits"] = logits
        self.last = I
        self.p += 1
        if self.p == MAX_SEQ_LEN:
            self.context_full = True
        return logits


if __name__ == "__main__":
    ck = os.path.join(os.path.dirname(os.path.abspath(__file__)), "checkpoints", "float_s1.pt")
    e = GoldenW8A8Engine.from_checkpoint(ck)
    print(e.generate([1, 2, 3], 8))
    print(e.stats)
