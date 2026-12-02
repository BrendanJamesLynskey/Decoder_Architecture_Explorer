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
| D7 | Range | layer_norm.sv (variance) | fp_mul(c, c) wraps when the centred value \|c\| exceeds about 11.3 (c² > 128 in Q8.8). | LayerNorm output is wrong for inputs with a large spread, such as a residual stream with outliers. Found by the float-sanity check with sd-0.5 weights. | Compute the variance with a wider product (32-bit c² accumulated before shifting), or prove the trained model's activations stay in range (QAT range check). Applies to the agent-built LayerNorm spec too. | Open |
| D8 | Accuracy | softmax_unit.sv (PWL exp) | The 4-segment PWL exp is coarse (max abs error 0.365 at x = −0.996; discontinuous at x = −1, 0.0039 vs 0.375). | Now the largest remaining source of error against float attention. | Re-fit segments (continuous, more breakpoints or a small LUT), then re-measure against the float model. | Open |
| D9 | Range | multi_head_attention_stream.sv (score), softmax_unit.sv (x − max) | Scores are truncated to 16 bits (wrap), not saturated; the trained baseline reaches 166 in layer 0 (Q8.8 limit 128). The x − max subtraction also wraps when the score spread exceeds 128. | The most confident attention scores wrap to large negative values, inverting attention where it matters most. Found by the activation-range check on the trained model (results/range_check_float_s1.json). | Saturate scores to the Q8.8 range and saturate x − max (exp of anything below −8 is ~0 anyway); train with the same clamp in quantisation-aware fine-tuning. | Fixed (see D9/D10 evidence below; QAT with the clamp still to do) |
| D10 | Range | multi_head_attention_stream.sv (score accumulator) | Found while fixing D9: the 32-bit score accumulator can wrap before the new saturation sees it (16 products of two int16 reach 2^34). | With large Q or K the saturation would clamp to the wrong sign. | 36-bit score accumulator. | Fixed (with D9) |

All six are fixed in this repository's engine RTL (streaming path; see rtl/decoder/PROVENANCE.md, Local changes) and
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
