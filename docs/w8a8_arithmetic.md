# INT8 engine arithmetic (W8A8): bit-exact definition

Status: draft, 2 Dec 2026. This follows the owner's approval of the RTL shortlist (DEC-09 in `docs/decisions.yaml`).
It defines the integer arithmetic of the INT8 variant of the token engine. The golden model
`model/golden_w8a8.py` implements it bit for bit, and the RTL must match that model.

## What changes, and what stays

Only the matrix multiplies change. Each multiplies 8-bit by 8-bit integers, with:
- a scale per output for weights;
- a scale per vector for activations;
- a scale per head and token for K and V.

Everything else stays exactly as in the Q8.8 engine (`model/golden.py`, `model/golden_engine.py`):
- the residual stream, biases and LayerNorm (`layer_norm_v2`) are Q8.8;
- the softmax, with saturated scores (D9);
- the ReLU and the sampler.

The scales come from the sweep's `w8a8` configuration (`results/precision_sweep/`): weights per output row,
activations per token, and K/V per head and token. The sweep's other choices are not hardware-ready and are
replaced:
- its float scales become integer amax values and fixed-point constants;
- the wide softmax and LayerNorm it assumed stay Q8.8.

## Notation

- `>>` is an arithmetic (floor) shift. `rnd(v, S) = (v + 2^(S-1)) >> S` rounds half up.
- `sat16` clamps to −32768..32767; `sat8` clamps to −127..127 (symmetric: −128 is never produced).
- Q8.8 values are int16 with 8 fraction bits.

## 1. Activation quantiser Qa (one per vector)

Input: a vector X of n Q8.8 values (n = 64, 16, 256, or pos+1 for the probabilities).
1. `A = max |X[j]|`, an unsigned integer up to 32768 (16 bits).
2. If A = 0, then every `a[j] = 0`, and A = 0 is carried forward, so all products are 0.
3. Otherwise `R = floor(127 · 2^16 / A)`, unsigned and at most 23 bits; there is one reciprocal per vector.
4. `a[j] = sat8(rnd(X[j] · R, 16))`.

Since |X[j]| ≤ A, the result is always within ±127. The sat8 is kept as a stated guard.

## 2. Weights (prepared offline, from the float checkpoint)

For each matrix and each output index d, with float weights W[d][j]:
- `s[d] = max_j |W[d][j]|`;
- `w[j][d] = clamp(round(W[d][j] · 127 / s[d]), −127, 127)`, int8, stored input-major like the Q8.8 image;
- `C[d] = round(s[d] / 127² · 2^S)`, unsigned, below 2^18. S is one shift per matrix: the largest S for which
  every C[d] of that matrix is below 2^18.

Storage: 8 bits per weight, plus 18 bits of C per output row and one S per matrix.

## 3. Linear layer (QKV, Wo, W1, W2)

For an input vector X with `(a, A) = Qa(X)`:
- `acc[d] = Σ_j a[j] · w[j][d]`, exact (|acc| < 2^22 for n ≤ 256);
- `y[d] = sat16(rnd(acc[d] · A · C[d], S))`, in Q8.8.

The bias adds (W1, W2) and the ReLU follow as in the Q8.8 engine: `fp_sat_add`, and ReLU on the sign bit.

## 4. Embeddings

The token and position tables are stored as int8 rows, each row v with its own scale:
- `E[v] = round(s_v / 127 · 2^S_e)`, below 2^18, with one S_e per table;
- `emb[j] = sat16(rnd(t[v][j] · E[v] · 256, S_e))`, in Q8.8.

The engine input is `x = sat_add16(emb_tok, emb_pos)`, the same add as the Q8.8 engine.

## 5. LM head (tied to the token table)

With `(a, A) = Qa(lnf)`:
- `acc[v] = Σ_j a[j] · t[v][j]`;
- `logit[v] = sat16(rnd(acc[v] · A · L[v], S_l))`, where `L[v] = round(s_v / 127² · 2^S_l)` is below 2^18.

The mask, argmax and top-k work exactly as in the Q8.8 engine.

## 6. Attention

**Q.** `q` is the Q8.8 output of the Wq layer. Quantise it over all 64 values: `(qa, A_q) = Qa(q)`.

**K and V.** These are quantised per head. For head h, `(ka[h], A_k[h]) = Qa(k[16h .. 16h+15])`, and the same for
V. The cache stores the int8 values plus one 16-bit A per head and token. Per layer and token that is 64 + 64 bytes
of values and 4 × 2 × 2 bytes of scales.

**Scores.** For head h and position t:
- `acc = Σ_dd qa[16h+dd] · ka[t][h][dd]`;
- `score = sat16(rnd(acc · A_q · A_k[t][h] · G, 40))`, where `G = 66572` = round(2^40 / (127² · 1024)).

G carries the attention scale of 0.25.

**Softmax.** Unchanged, on the Q8.8 scores: p[t] in Q8.8, positions 0..pos.

**Probabilities times V.** Per head, `(pa, A_p) = Qa(p[0..pos])`. Then:
- `acc[dd] = Σ_t pa[t] · A_v[t][h] · va[t][h][dd]`, exact;
- `head_out[dd] = sat16(rnd(acc · A_p · H, 38))`, where `H = 66572` = round(2^38 / (127² · 256)).

**Concat.** The four heads' outputs are concatenated, then go through the Wo layer (section 3).

## Hardware cost to measure (REQ-ALG-1 shortlist)

- A max-|x| reduction and one reciprocal (R) for each quantised vector. Per layer these are ln1, q, 4 × K, 4 × V,
  4 × p, concat, ln2 and hidden; the final LayerNorm output (lnf) adds one more.
- An 8 × 8 multiply-accumulate replaces each 16 × 16. Each output also needs one rescale (acc · A · C), and each
  term of p·V gets one extra multiply (pa · A_v).
- Memory: weights at 8 bits; KV cache at 288 bytes per token across both layers, against 512 for Q8.8.

## Open choices, fixed here and revisited only with evidence

- Weight scales use 18-bit constants because a DSP48E1 has an 18-bit port. If the measured accuracy shows a 16-bit
  constant is enough, that is a cheaper option.
- The reciprocal is a floor. The sat8 guard can never trigger, and a test checks that.

### Note, 3 Dec 2026 (from the golden-model implementation, `model/golden_w8a8.py`)

The spec was implementable as written. Points it left open, decided in the model:
- The float to int8 conversion (`round(W · 127 / s)`) and the constants (`round(s / 127² · 2^S)`) use round-half-even
  (numpy `rint`). The spec gives no tie rule. This is offline only; the bit-exact model starts from the int8 weights and
  the integer constants.
- "The largest S for which every C[d] is below 2^18" is evaluated after rounding (`rint(C) < 2^18`).
- The token table and the position table each have their own E and S_e; the LM head constants L and S_l exist for the
  token table only (the position table is not tied).
- K, V, q and the Wo / W1 / W2 / LM-head inputs use `Qa` on the vector exactly as listed; the three QKV matrices share
  one `Qa(ln1)` (one reciprocal for the three, as the cost list implies).
- The embedding rows are evaluated once at load time (`emb[j] = sat16(rnd(t · E · 256, S_e))` depends only on the
  table); the result is identical to evaluating it per token.
- Integer widths checked: linear acc · A · C < 2^55; the score product acc · A_q · A_k · G reaches about 2^64 and the
  p·V product acc · A_p · H about 2^67 (A_p is at most a few hundred in practice, but the model does not rely on it),
  so the RTL needs a 65-bit-or-wider path (or a split product) for those two.
- The score clamp (D9) fires on real text (a few scores per 128 positions); see `results/w8a8_accuracy_2026-12-03.md`.

### Decided, 3 Dec 2026: residual stream carried 4 times larger (DEC-10)

Measured in `results/w8a8_accuracy_2026-12-03.md`: with sections 1 to 6 alone, the engine equals Q8.8 in accuracy (95.57% after
fine-tuning), because the residual stream is small and its Q8.8 rounding is amplified by LayerNorm. The owner chose to carry it
4 times larger; no datapath changes:
- `quantise_checkpoint(ckpt, res_scale=4)` (now the default) multiplies the embedding constants E, the Wo and W2 constants C and
  the W2 bias by 4 before rounding; the int8 values and the LM-head constants L are unchanged;
- the LayerNorm epsilon is 2^30 in place of 2^26 in the INT8 engine (`layer_norm_v2(..., eps_shift=30)`; the LayerNorm block's
  `EPS_SHIFT` parameter, `spec/layer_norm/` v2.1). The Q8.8 engine keeps 2^26.

Bit-exact result: 96.30% after fine-tuning (3 seeds), 95.53% without. This overrides sections 4 and 5 (E and C) and the LayerNorm
epsilon above; `res_scale=1` reproduces the arithmetic before the decision.
