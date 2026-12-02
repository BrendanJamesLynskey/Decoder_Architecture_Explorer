#!/usr/bin/env python3
"""Bit-exact golden model of the whole token engine (REQ-FUN-1..4, REQ-ACC-1), Q8.8, pure Python.

Token ID and position in, next token ID out:

    embedding  e = sat(tok[id] + pos[p])                       (Q8.8, saturating add)
    layers     x = layer_L(...layer_0(e))                      (model/golden.py GoldenDecoderLayer, one KV cache each)
    final LN   f = layer_norm(x, lnf_g, lnf_b)                 (golden.layer_norm_v2, the D7/D11 exact-variance LayerNorm)
    LM head    logit[v] = sat16((sum_j f[j] * tok[v][j]) >> 8) (tied embedding; 40-bit accumulator, never wraps)
    sampler    greedy: argmax, ties to the lowest ID; top-k (k = 2..8): see sample_topk

Agent-oriented features (2 Dec 2026): a token mask for constrained decoding (set_mask, REQ-FUN-5) and a prefill mode
that skips the LM head for prompt tokens (prefill, REQ-FUN-6).

The RTL is rtl/decoder/token_engine.sv; this model is its specification. Arithmetic choices are proposals recorded in
model/ENGINE_NOTES.md; each one is made so the hardware is cheap and the result is exactly defined.

    eng = GoldenEngine.from_checkpoint("model/checkpoints/float_s1.pt")   # needs torch (.venv)
    eng.reset(seed=1)
    nxt = eng.step(token_id, mode="greedy")      # or mode="topk", k=4
    eng.status                                   # {"pos": .., "context_full": ..}
    eng.last                                     # intermediates of the last step (embedding, layer outputs, logits ...)
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from golden import (GoldenDecoderLayer, D_MODEL, MAX_SEQ_LEN, FRAC, sat16, softmax_unit,  # noqa: E402
                    fp_sat_add, layer_norm_v2 as layer_norm, to16)

VOCAB = 512
N_LAYERS = 2
TOPK_MAX = 8
SEED_ZERO_SUBST = 0x2545F491     # xorshift32 has a fixed point at 0; a zero seed register is replaced by this


def xorshift32(x):
    """One step of Marsaglia's xorshift32 (13, 17, 5). 32-bit state, never 0."""
    x ^= (x << 13) & 0xFFFFFFFF
    x ^= x >> 17
    x ^= (x << 5) & 0xFFFFFFFF
    return x & 0xFFFFFFFF


def lm_head(f, tok):
    """Tied LM head: logit[v] = sat16((f . tok[v]) >> 8). 64 products of two int16 fit in 37 bits."""
    out = []
    for v in range(len(tok)):
        row = tok[v]
        acc = 0
        for j in range(D_MODEL):
            acc += f[j] * row[j]
        out.append(sat16(acc >> FRAC))
    return out


def argmax_low(xs, allow=None):
    """Index of the largest value; ties go to the lowest index (a strict > scan from index 0).
    With a token mask (allow: list of bools, REQ-FUN-5), only allowed indices compete."""
    best = None
    for i in range(len(xs)):
        if allow is not None and not allow[i]:
            continue
        if best is None or xs[i] > xs[best]:
            best = i
    return best


def topk_low(logits, k, allow=None):
    """The k largest logits as [(id, logit)], ordered by logit descending, ties to the lower ID.
    Hardware: one pass over the vocabulary with a k-entry sorted insertion register (strict > keeps the earlier ID).
    With a token mask only allowed IDs enter; if fewer than k are allowed, fewer than k are returned."""
    sel = []
    for v, l in enumerate(logits):
        if allow is not None and not allow[v]:
            continue
        i = len(sel)
        while i > 0 and l > sel[i - 1][1]:
            i -= 1
        if i < k:
            sel.insert(i, (v, l))
            if len(sel) > k:
                sel.pop()
    return sel


def sample_topk(logits, k, state, allow=None):
    """Top-k sampling. Returns (token, new_state, detail).

    1. Take the top k (topk_low).
    2. Probabilities: the decoder's own softmax_unit over the k logits (PWL exp, reciprocal; Q8.8, each 0..256).
    3. Draw: state = xorshift32(state); r = ((state >> 16) * total) >> 16, where total = sum of the k probabilities,
       so 0 <= r < total.
    4. Pick the first candidate whose running sum of probabilities exceeds r.
    The state advances exactly once per top-k token (greedy steps leave it untouched), also when the mask leaves a
    single candidate."""
    sel = topk_low(logits, k, allow)
    probs, _, _, _ = softmax_unit([l for _, l in sel])
    total = sum(probs)
    state = xorshift32(state)
    r = ((state >> 16) * total) >> 16
    cum = 0
    pick = len(sel) - 1
    for i, p in enumerate(probs):
        cum += p
        if cum > r:
            pick = i
            break
    return sel[pick][0], state, {"topk": sel, "probs": probs, "total": total, "r": r}


class GoldenEngine:
    def __init__(self, tok, pos, layers, lnf_g, lnf_b):
        assert len(tok) == VOCAB and len(pos) == MAX_SEQ_LEN and len(layers) == N_LAYERS
        self.tok, self.pos, self.layers = tok, pos, layers
        self.lnf_g, self.lnf_b = lnf_g, lnf_b
        self.reset()

    @classmethod
    def from_checkpoint(cls, ckpt):
        from trained_case import load_layer, q88, _state
        s = _state(ckpt)
        return cls(q88(s["tok.weight"].numpy()), q88(s["pos.weight"].numpy()),
                   [load_layer(ckpt, li) for li in range(N_LAYERS)],
                   q88(s["ln_f.weight"].numpy()), q88(s["ln_f.bias"].numpy()))

    def reset(self, seed=None):
        """Sequence reset (REQ-FUN-4): position 0, KV caches cleared, context-full cleared. With a seed, also loads
        the seed register (REQ-FUN-2). Clearing the caches is the model's way of saying the old entries are never
        read; the RTL only has to guarantee that, not clear the memory."""
        self.p = 0
        self.context_full = False
        for L in self.layers:
            L.clear_cache()
        if not hasattr(self, "allow"):
            self.allow = [True] * VOCAB      # token mask (REQ-FUN-5); a sequence reset does not change it
        if seed is not None:
            self.rng = (seed & 0xFFFFFFFF) or SEED_ZERO_SUBST
        elif not hasattr(self, "rng"):
            self.rng = SEED_ZERO_SUBST
        self.last = {}

    def set_mask(self, allowed_ids=None):
        """Token mask (REQ-FUN-5): only these IDs can be sampled. None allows every token (the reset state).
        The mask stays until it is changed; a sequence reset leaves it alone."""
        if allowed_ids is None:
            self.allow = [True] * VOCAB
        else:
            ids = set(allowed_ids)
            self.allow = [v in ids for v in range(VOCAB)]

    def mask_words(self):
        """The mask as the RTL holds it: 16 words of 32 bits, bit b of word w = token 32w + b."""
        return [sum(1 << b for b in range(32) if self.allow[32 * w + b]) for w in range(VOCAB // 32)]

    @property
    def status(self):
        return {"pos": self.p, "context_full": self.context_full}

    def forward(self, token_id, prefill=False):
        """Run one token through the engine at the current position, return the 512 logits. Advances the position.
        prefill=True (REQ-FUN-6): the layers run and fill the KV caches, but the final LayerNorm and the LM head are
        skipped and None is returned (the RTL does not compute them either)."""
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
        f, _ = layer_norm(x, self.lnf_g, self.lnf_b)
        I["lnf"] = f
        logits = lm_head(f, self.tok)
        I["logits"] = logits
        self.last = I
        self.p += 1
        if self.p == MAX_SEQ_LEN:
            self.context_full = True
        return logits

    def prefill(self, token_id):
        """Prompt token whose prediction is not needed (REQ-FUN-6): fills the KV caches, returns nothing, leaves the
        random state alone. Costs the two layers only (no final LayerNorm, LM head or sampler)."""
        self.forward(token_id, prefill=True)

    def step(self, token_id, mode="greedy", k=1):
        """Token in, next token out. mode "greedy" or "topk" (k 1..8; k = 1 is greedy and does not draw).
        Only tokens allowed by the mask (set_mask) can come out. With an empty mask the token is refused before
        anything runs (RuntimeError; the RTL pulses refused and changes nothing)."""
        if not any(self.allow):
            raise RuntimeError("empty token mask: token refused (REQ-FUN-5)")
        logits = self.forward(token_id)
        al = None if all(self.allow) else self.allow
        if mode == "greedy" or k == 1:
            nxt = argmax_low(logits, al)
            self.last["sample"] = {"mode": "greedy"}
        else:
            assert mode == "topk" and 2 <= k <= TOPK_MAX
            nxt, self.rng, d = sample_topk(logits, k, self.rng, al)
            d["mode"] = "topk"
            self.last["sample"] = d
        self.last["next"] = nxt
        return nxt

    def generate(self, prompt, n_new, mode="greedy", k=1, seed=None, fast_prefill=True):
        """Prefill the prompt token by token (REQ-FUN-3), then generate n_new tokens. Stops at context full.
        fast_prefill: all prompt tokens but the last use prefill mode (REQ-FUN-6). The generated text is the same
        either way for greedy; for top-k it can differ, because full steps on prompt tokens also draw (and so
        advance the random state)."""
        self.reset(seed)
        out, nxt = [], None
        for i, t in enumerate(prompt):
            if fast_prefill and i < len(prompt) - 1:
                self.prefill(t)
            else:
                nxt = self.step(t, mode, k)
        for _ in range(n_new):
            out.append(nxt)
            if self.context_full:
                break
            nxt = self.step(nxt, mode, k)
        return out


if __name__ == "__main__":
    ck = os.path.join(os.path.dirname(os.path.abspath(__file__)), "checkpoints", "float_s1.pt")
    e = GoldenEngine.from_checkpoint(ck)
    print(e.generate([1, 2, 3], 8))
