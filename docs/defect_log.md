# Defect log

Defects found by verification. Each entry: how it was found, its effect, the fix, and the evidence that the fix
works. An entry is closed only when the golden model and the RTL agree again after the fix, and the regression that
would have caught it is in CI.

The first six were found on 1 Dec 2026 while building the bit-exact golden model of the inherited decoder RTL
(vendored from LLM_Transformer_Decoder_RTL at ef89034). The golden model mirrored them so that it could be proven
bit-exact first: 67 tokens over 4 weight seeds, 0 mismatches in every intermediate (commit aa6add7), plus an
independent seed (0 mismatches). Details and line references: [model/GOLDEN_NOTES.md](../model/GOLDEN_NOTES.md).

| ID | Severity | Where | Defect | Effect | Planned fix | Status |
|---|---|---|---|---|---|---|
| D1 | Functional | multi_head_attention_stream.sv (S_WRITE_CACHE → S_SCORE_ADDR) | The score loop starts before the current token's K is written to the KV cache, so the current position scores against a stale K. | At position 0, head 0 uses the previous sequence's K[0], or an uninitialised value after power-up. | Forward the current k/v vector for t = seq_pos, or wait for the write to complete. | Fixed (commit 6ecc46b) |
| D2 | Functional | multi_head_attention_stream.sv:111,294; softmax_unit.sv | Future positions are masked with −8.0, not −∞, and softmax runs over all 128 slots. The PWL exp clamps very negative inputs to 0x0004 (0.0156), so every masked slot keeps weight. | Attention leaks to up to 127 future or stale slots. At position 0 the only valid weight is 0.33, not 1.0, so the output departs from standard causal attention. | Softmax over positions 0..seq_pos only; masked slots contribute exactly 0. This also cuts softmax cycles and energy at early positions. | Fixed (commit 6ecc46b) |
| D3 | Accuracy | softmax_unit.sv:93,96 | Operator precedence: `a + (x+b) >>> n` parses as `(a + x + b) >>> n`. | The two middle ramps of the PWL exp differ from their comments, and the curve is discontinuous at x = −1. | Parenthesise; re-fit the PWL segments against exp() and state the error bound. | Fixed (commit 6ecc46b) |
| D4 | Robustness | feed_forward_stream.sv:149,179 | FFN bias adds wrap rather than saturate. | Large pre-activations can flip sign. | Saturating add, as in the residual adds. | Fixed (commit 6ecc46b) |
| D5 | Accuracy | multi_head_attention_stream.sv:273 | Double truncation: the score is truncated to Q8.8, then scaled by 0.25 with fp_mul. | Up to 2 extra LSBs of score error. | Scale in the accumulator (shift by 8 + 2) before one truncation. | Fixed (commit 6ecc46b) |
| D6 | Cosmetic | softmax_unit.sv; multi_head_attention_stream.sv | exp_sum[15:0] used in the reciprocal (harmless, sum ≤ 32768); stale head_probs above seq_pos (never read). | None today. | Tidy alongside D2. | Fixed (commit 6ecc46b) |
| D7 | Range | layer_norm.sv (variance) | fp_mul(c, c) wraps when the centred value \|c\| exceeds about 11.3 (c² > 128 in Q8.8). | LayerNorm output is wrong for inputs with a large spread, such as a residual stream with outliers. Found by the float-sanity check with sd-0.5 weights. | Compute the variance with a wider product (32-bit c² accumulated before shifting), or prove the trained model's activations stay in range (QAT range check). Applies to the agent-built LayerNorm spec too. | Fixed with D11 (exact-variance LayerNorm; see the D8/D11 evidence below) |
| D8 | Accuracy | softmax_unit.sv (PWL exp) | The 4-segment PWL exp is coarse (max abs error 0.365 at x = −0.996; discontinuous at x = −1, 0.0039 vs 0.375). | Now the largest remaining source of error against float attention. | Re-fit segments (continuous, more breakpoints or a small LUT), then re-measure against the float model. | Fixed (exact exp ROM; see the D8/D11 evidence below) |
| D9 | Range | multi_head_attention_stream.sv (score), softmax_unit.sv (x − max) | Scores are truncated to 16 bits (wrap), not saturated; the trained baseline reaches 166 in layer 0 (Q8.8 limit 128). The x − max subtraction also wraps when the score spread exceeds 128. | The most confident attention scores wrap to large negative values, inverting attention where it matters most. Found by the activation-range check on the trained model (results/range_check_float_s1.json). | Saturate scores to the Q8.8 range and saturate x − max (exp of anything below −8 is ~0 anyway); train with the same clamp in quantisation-aware fine-tuning. | Fixed (see D9/D10 evidence below); quantisation-aware fine-tuning uses the same clamp (`model/qat.py`, `results/accuracy_2026-12-02.md`) |
| D10 | Range | multi_head_attention_stream.sv (score accumulator) | Found while fixing D9: the 32-bit score accumulator can wrap before the new saturation sees it (16 products of two int16 reach 2^34). | With large Q or K the saturation would clamp to the wrong sign. | 36-bit score accumulator. | Fixed (with D9) |
| D11 | Accuracy | layer_norm.sv (variance, inv_std); spec/layer_norm | Each centred value is squared with `fp_mul(c, c)`, truncated to Q8.8, so any \|c\| below 1/16 squares to 0. The variance is then itself only Q8.8 and goes through a 32-entry LUT inverse square root. The trained model's embeddings have a small spread (max LN-input deviation 0.51 at layer 0), so the variance is badly underestimated and the normalised output is too large. | The largest single loss of accuracy in the Q8.8 engine. Found by the arithmetic ablation of 2 Dec 2026 (`scripts/arith_ablation.py`, `scripts/ln_variants.py`). | Accumulate the full c × c products (36 bits); variance with 16 fractional bits; a more accurate inverse square root. This is the same remedy as D7 and fixes both. The agent-built LayerNorm spec pack needs the same change (v2) before FPGA Force builds it. | Fixed (see the D8/D11 evidence below); spec pack v2 written and approved by the owner on 2 Dec 2026 (`spec/layer_norm/`) |
| D12 | Interface | layer_norm.sv (valid) | `valid` stayed high for two clocks (set entering S_DONE, cleared only back in S_IDLE), while the interface promises a one-clock pulse. | No wrong results in the engine (its consumers wait for `valid && !start`), but a drop-in block built to the spec would behave differently. Found while measuring the latency for spec pack v2, 2 Dec 2026. | Clear `valid` in S_DONE. | Fixed: one-clock pulse; latency unchanged at 262 clocks (race-free bench); LN unit 10,000, layer 32 tokens, engine 24 tokens and 2,026 pack vectors bit-exact |

All twelve (D1 to D12) are fixed in this repository's engine RTL (streaming path; see rtl/decoder/PROVENANCE.md, Local changes) and
the golden model is updated to the fixed behaviour and re-proven bit-exact. D2 and D3 matter most for agreement with the float model
(REQ-ACC-3).

## Evidence (D1-D6, commit 6ecc46b)

- `GOLDEN_VS_RTL tokens=67 mismatches=0` (seeds 1-4, 16 positions each, seed 4 full-range with 3 restarts without reset)
- `GOLDEN_VS_RTL tokens=19 mismatches=0` (seed 5, `--zerokv 0`, X-initialised KV BRAM)
- Regression at seq_pos 0 (D1, D2), asserted on the RTL dump: softmax output exactly [0x0100, 0, ...] and head_out == V for every head; passes on seeds 1-5.
- `FLOAT_ERR before_max=1.1710 before_mean=0.1603 after_max=0.3358 after_mean=0.0645` (`scripts/golden_vs_float.py`, seed 1, real units, 16 positions)
- PWL exp over [-8, 0]: max abs error 0.3654, max rel error 45.6 (`scripts/pwl_exp_error.py`)
- `scripts/run_stream_sim.sh`: 4 PASSED, 0 FAILED. Cycles per token at seq_pos 0-4: 44865, 45001, 45137, 45273, 45409 before; 42900, 43052, 43204, 43356, 43508 after (slope 136 -> 152 per position; about 66 cycles added by the KV wait, about 2100 removed by softmax over valid slots only).

## D9 and D10 evidence (2 Dec 2026)

Fix (`multi_head_attention_stream.sv`, `softmax_unit.sv`, mirrored in `model/golden.py`):
- **Score saturation.** `head_scores = sat_score(score_acc >>> 10)` clamps to [−128, 127.996] instead of keeping the low 16 bits.
- **Accumulator width (D10).** The score accumulator is 36 bits.
- **Saturated `x − max`.** `x − max` is computed in 17 bits and clamped at −32768 (`sub_max_sat`). Only the low side can overflow, and the PWL exp of anything below −8 is already the floor, so the clamp changes no probability that was in range.

Evidence:
- **Bit-exact again.** `scripts/golden_vs_rtl.py` gives 0 mismatches on seeds 1-4 (67 tokens) and on seed 5 with
  X-initialised KV memory. Logs are in `results/d9_golden_vs_rtl.log`.
- **Real trained weights (new seed 0).** Layer 0 of `float_s1.pt` is rounded to Q8.8 and fed real token and position
  embeddings from a validation window: 32 tokens, 0 mismatches, 26 saturated scores.
- **Coverage of the saturation paths.** `golden_vs_rtl.py` now prints a count per seed. Seeds 3 and 4 hit both
  clamps (533 and 561 saturated scores; 244 and 268 saturated `x − max`).
- **Mutation check.** Three mutants, each reverting one part of the fix in the RTL (wrapping score, wrapping
  `x − max`, 32-bit accumulator), each failed seeds 3-4 with 32-35 of 35 tokens mismatching.
- **Effect on the trained model.** `scripts/d9_trained_check.py` runs 16 validation windows × 128 positions × 4
  heads (8,192 softmax rows) and compares layer 0 with the float model (`results/d9_trained_check.json`). The
  measure is whether the hardware's most-attended position matches the float one:

  | Behaviour | All rows | Rows with a float score beyond ±128 (118) |
  |---|---|---|
  | Pre-fix (wrap) | 5,908 (72.1%) | 0 |
  | Fixed (saturate) | 6,493 (79.3%) | 90 (76%) |

  The wrap hurts far more rows than the 118 out-of-range ones: the spread of Q8.8 scores in a row often exceeds 128,
  and a wrapped `x − max` turns the least-attended position into one with weight 1.

What remains: the other ~21% of disagreement is mostly D8, the coarse PWL exp. Every masked-in slot keeps at least
0.0156, so over 128 positions the floor alone sums to about 2 and flattens attention. Training with the same clamp
(quantisation-aware fine-tuning) is step 3 of the plan.

## Accuracy budget of the Q8.8 arithmetic (2 Dec 2026)

Measured with the new golden engine (`model/golden_engine.py`, whole token engine, trained `float_s1` rounded to
Q8.8) on 2,048 held-out positions, teacher-forced, against the float model (the REQ-ACC-3 measure:
`scripts/engine_vs_float.py`). Each row replaces one piece of the arithmetic with an exact version
(`scripts/arith_ablation.py`, `scripts/ln_variants.py`; JSON in `results/arith_ablation.json`).

| Arithmetic | Greedy agreement | Perplexity rise |
|---|---|---|
| Hardware as built (after D9) | 59.9% | +93.8% |
| Exact exp (D8) | 68.6% | +65.1% |
| Exact reciprocal | 59.8% | +93.6% |
| Exact softmax | 68.5% | +65.4% |
| Exact LayerNorm | 69.3% | +41.2% |
| LayerNorm with full-precision variance, LUT inverse sqrt (D11 part 1) | 65.1% | +51.3% |
| LayerNorm with full-precision variance and exact inverse sqrt (D11) | 68.6% | +40.8% |
| Round-to-nearest in the projections | 59.2% | +93.6% |
| Exact softmax + exact LayerNorm + rounding | 92.5% | +1.4% |
| Weights rounded to Q8.8, all else float (the floor for this format) | 93.3% | +0.6% |

REQ-ACC-3 asks for at least 95% and at most +10%. The weights are not the problem: rounding them to Q8.8 alone costs
0.6% perplexity. The loss is in two units, LayerNorm (D11) and the PWL exp (D8). With both made exact, the engine is
within 1% of the weights-only floor. So the order is: fix D11 and D8 in the RTL first, then run quantisation-aware
fine-tuning to close the last few points of agreement.

## D7, D8 and D11 fixes and evidence (2 Dec 2026)

Fixes (RTL and `model/golden.py` together):
- **D8: exact exp ROM.** `rtl/decoder/exp_lut.sv` is generated by `scripts/gen_exp_lut.py` from the same table as
  `golden.EXP_TABLE`. It gives `exp(d) = round(256 × exp(d/256))` for d = x − max in [−1597, 0] (1,598 entries of
  9 bits) and exactly 0 below. The PWL exp and its 0.0156 floor are gone from the datapath.
- **D7 and D11: LayerNorm rewritten (`layer_norm.sv`, `golden.layer_norm_v2`).**
  - **Centring.** The centred values are kept exact, `c' = 64x − Σx` (24 bits), and the variance accumulates the
    full squares (53 bits).
  - **Inverse square root.** `r = ⌊√(V + 2^26)⌋` comes from a bit-serial square root (27 cycles), then
    `inv = ⌊2^33 / r⌋` from a restoring divide (34 cycles).
  - **Output.** `z = sat16((c' × inv + 2^21) >> 22)` and `y = sat_add(sat16((γz + 128) >> 8), β)`.
  - **Latency.** 258 cycles per LayerNorm (was 196). The engine pays +122 cycles per token, about 0.3%.

Evidence:
- **Bit-exact.** `golden_vs_rtl.py` gives 0 mismatches on seeds 1-4 (67 tokens), seed 5 with X-initialised KV
  (19), and seed 0 on trained weights (32).
- **LayerNorm unit bench.** `scripts/ln_unit.py` with `tb/decoder/tb_layer_norm.sv`: 10,000 vectors, 0 mismatches.
  The directed vectors are: zero variance, all extremes, alternating ±full scale with extreme γ and β, a tiny
  spread (the D11 case), |c| > 11.3 (the D7 case), and a 1-LSB spread. The random vectors cover five profiles. It
  runs in CI.
- **Mutation check.** Four LayerNorm mutants (no rounding constant, missing eps, a square root one step short,
  centred values cut to 16 bits) fail 805 to 1,996 of 2,000 unit vectors. Restoring the PWL exp fails 5 of 6
  engine tokens.
- **Accuracy (REQ-ACC-3 measure, 2,048 held-out positions, before QAT).** Greedy agreement went from 59.9% to
  **93.2%**, and the perplexity rise from +93.8% to **+1.6%** (`results/engine_vs_float_float_s1.json`; the earlier
  figure is in `..._before_d8_d11.json`). The perplexity limit (at most +10%) is met. The agreement target (at
  least 95%) is not yet met: the engine now equals the floor set by Q8.8 weights alone (93.3%), so the remaining
  gap is in the weights. Quantisation-aware fine-tuning is the next step.
- **Area and timing.** Vivado 2025.2, out of context on xc7a100t at a 20 ns target: the same flow and tool as
  the 1 Dec baseline (`results/ooc_20.0ns_*`).

  | | 1 Dec baseline | After D7-D11 |
  |---|---|---|
  | LUT | 23,181 | 23,629 (+1.9%) |
  | FF | 46,820 | 48,607 (+3.8%; mostly the 24-bit centred values in each LayerNorm) |
  | BRAM | 32.5 | 32.5 |
  | DSP | 26 | 22 |
  | Fmax (estimate) | 30.5 MHz | 34.4 MHz |
  | Power (vectorless) | 0.306 W | 0.297 W |

  The critical path is now the LayerNorm normalise step: `centered → c' × inv → γ × z → y_out`, two multiplies in
  one cycle. (Later on 2 Dec this and two further paths were pipelined and the whole engine met 50 MHz; see
  `results/engine_ppa_2026-12-02.md`.) A D9-only run on Vivado
  2026.1 gave 21,055 LUT and 30.3 MHz, but a different tool version makes it not comparable, so it is not used.

Note: the agent-built LayerNorm spec pack (`spec/layer_norm`) moved to the `layer_norm_v2` arithmetic in v2 (approved
2 Dec 2026); v1 is archived in `spec/layer_norm/v1/`.
