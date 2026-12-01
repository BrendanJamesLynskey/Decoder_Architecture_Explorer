# Golden model notes

`model/golden.py` is a bit-exact Python model of the streaming decoder layer
(`rtl/decoder/transformer_decoder_top_stream.sv` and everything below it). LayerNorm and the package helpers
(`to16`, `fp_mul`, `fp_sat_add`, `fp_inv_sqrt`) come from the already-proven `spec/layer_norm/ref_model.py`.
No RTL was changed. The oddities below are mirrored, not fixed.

## How to run

```
python3 scripts/golden_vs_rtl.py                               # seeds 1-4, 16 positions each (+3 restart tokens on seed 4)
python3 scripts/golden_vs_rtl.py --seeds 1,2,3 --positions 16 --jobs 3
python3 scripts/golden_vs_rtl.py --check-model-only            # golden only, no simulation
```

The script builds `tb/decoder/tb_golden_compare.sv` with iverilog, writes random weights and tokens as hex files
under `build/golden_compare/seed<N>/`, loads the weights over the weight bus (2 cycles per write, same address map
as `tb_transformer_decoder_stream.sv`), runs the tokens, and compares. It waits while the 1-minute load is above 6
and runs each sim under `systemd-run --user --scope -p MemoryMax=2G nice -n 10`. A simulation takes about 45k
cycles per token and a few seconds of wall time per token pair.

## What is compared

For every token, the RTL's internal registers (hierarchical reads at `valid`) are dumped and compared word for word
with `GoldenDecoderLayer.last`: `token_emb`, `ln1`, `q`, `k`, `v`, `scores` and `probs` (per head, positions
0..pos), `head_out`, `attn_out`, `residual1`, `ln2`, `ffn_hidden` (after ReLU), `ffn_out` and the final `out_emb`.
A token counts as a mismatch if any of these differs.

Seeds: 1 and 2 `real` (gaussian weights, sd 0.1 to 0.5 per tensor, tokens sd 0.3 to 1.5); 3 `mixed` (Wq, Wk, W1, b1
uniform over the full int16 range, so scores, softmax range and the FFN saturate and wrap); 4 `full` (every tensor
and every third token full range, LayerNorm parameters included), followed by a restart at positions 0, 1, 2
without reset (exercises oddity 1).

## Result

```
GOLDEN_VS_RTL tokens=67 mismatches=0
```
4 seeds, 16 positions each plus 3 restart tokens on seed 4; zero mismatches in the final output and in every
intermediate. Run on the commit that adds this file (see `git log -- model/GOLDEN_NOTES.md`).

## RTL oddities (mirrored in golden.py, RTL untouched)

1. **K cache read races the K cache write at position 0.** `multi_head_attention_stream.sv:245-255` raises
   `cache_wr_en` in `S_WRITE_CACHE`; `kv_cache_bram.sv:85-137` then writes the 64 elements one per cycle, starting
   a cycle later. The score loop starts at once (`S_SCORE_ADDR`, lines 257-269) and reads dimension d of head 0 at
   cycle d, one cycle before it is written (the BRAM is read-first, `bram_dp.sv` port B). At `seq_pos = 0` head 0
   therefore scores against the OLD content of K[0], not the new key. Heads 1 to 3 (and every position above 0)
   read after the write. The KV BRAMs have no reset and no init, so the first token of a fresh simulation reads X
   (the testbench zeroes them; with `--zerokv 0` the RTL output of token 0 differs from the model), and a second
   sequence started at position 0 without a memory clear uses the previous sequence's K[0]. Modelled with the
   persistent `kmem` and `k_old_row0`.
2. **The causal mask is -8.0, not minus infinity, and the softmax runs over all 128 slots.**
   `multi_head_attention_stream.sv:111,289-297` fills slots above `seq_pos` with `NEG_INF = -0x0800`; the
   unmasked slots are not excluded from the sum. Each masked slot contributes `approx_exp = 4` (0.0156) when the
   shifted value is below -4.0, so the sum carries `4 * (127 - pos)` of leakage: at position 0 the sum is 764 and
   the single valid probability is 85/256 = 0.33 instead of 1.0, and probabilities add up to less than 1 for
   every position. Worse, the fill value is not shifted relative to the real scores: if the maximum score is
   below about -4.0 the masked slots shift to above -4.0 and get weights up to 0x30. Masked probabilities are
   not read by the weighted sum (loop stops at `seq_pos`), so only the dilution reaches the output.
3. **PWL exponential ramps are not the ones in the comments.** `softmax_unit.sv:93,96`:
   `16'sh0060 + (x + 16'sh0100) >>> 1` parses as `(0x60 + x + 0x100) >>> 1` because `>>>` binds looser than `+`
   (same for the `>>> 2` segment). The result is 0x30 at x = -1.0 and falls to 0.5 at x = -1.376, while the
   segment above it ends at 0x01 (x = -0.996): the curve is discontinuous (0x01 to 0x30 at x = -1) and clamps to
   4 where the sum is not positive.
4. **Softmax reciprocal uses `exp_sum[15:0]`** (`softmax_unit.sv:288`). The sum is at most 128 * 256 = 32768 so
   nothing is lost in practice. `compute_reciprocal` returns 0x7FFF for sums of 0 or 1 and when `lz > 14`
   (unreachable here: the sum is at least 512).
5. **FFN bias adds wrap, they do not saturate.** `feed_forward_stream.sv:149` (hidden) and `:179` (output):
   `to_data(acc >>> 8) + b` is a 16-bit wrapping add. A positive overflow in the hidden layer becomes negative and
   ReLU zeroes it. The two residual adds do saturate (`transformer_decoder_stream.sv:190,197`).
6. **Scores are truncated twice.** `head_scores = fp_mul(to16(acc >>> 8), 0x0040)`
   (`multi_head_attention_stream.sv:273`): the 0.25 scale is applied to an already truncated Q8.8 value, so the
   two floors compound. The weighted sum and the projections each truncate once (`:329`, `:235-237`, `:365`).
7. **Attention probabilities for `t > seq_pos` are stale** in `head_probs` (not cleared between tokens) but are
   never read.

None of these makes the RTL disagree with itself, but items 1 and 2 are functional defects against a standard
causal attention: position 0 attends with a stale key, and probabilities are diluted by the masked slots.

## Non-obvious arithmetic details (all mirrored)

- Weights are row-major `W[j][d]`, `j` = input index, `d` = output index, address `j * cols + d`. The weight bus
  addresses are: Wq 0x0000, Wk 0x1000, Wv 0x2000, Wo 0x3000, W1 0x4000 (64 x 256), W2 0x8000 (256 x 64),
  LN1 gamma/beta 0xC000/0xC040, LN2 gamma/beta 0xC080/0xC0C0, b1 0xC100, b2 0xC200.
- Every dot product accumulates the 32-bit products in a 32-bit signed register and then does
  `to16(acc >>> 8)` (arithmetic shift, low 16 bits). A 16 x 16 signed product always fits in 32 bits; only the sum
  can wrap, and wrapping addition is order independent, so the RTL's serial order (j ascending; positions
  ascending in the weighted sum) does not change any result and is not reproduced loop for loop.
- Q/K/V, attention output, FFN projections: one truncation each (`>>> 8` floors toward minus infinity).
- Softmax: max over 128 signed scores; `shifted = score - max` wrapped to 16 bits; PWL exp (oddity 3); 32-bit sum;
  reciprocal by CLZ, 32-entry Q2.14 LUT, one Newton-Raphson step with 16-bit wraps (`correction`, `prod16`);
  `probs = fp_mul(exp, recip)` where `recip` is the raw `65536/sum` integer.
- LayerNorm: uses the proven model, including 16-bit wrap of `x - mean`, `var + 1`, and the `fp_inv_sqrt` edge cases.
- ReLU tests the sign bit of the 16-bit hidden value after the wrapping bias add.
- Residual 1 adds the token embedding (not the LayerNorm output) to the attention output; residual 2 adds
  `residual1` to the FFN output. LayerNorm 2 reads `residual1`.
- The current position's K and V are in the cache before scoring, so a token attends to itself (positions 0..pos).
- Q8.8 inputs outside 16 bits are wrapped by the golden `step()`.
