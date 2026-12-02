# Golden model notes

`model/golden.py` is a bit-exact Python model of the streaming decoder layer
(`rtl/decoder/transformer_decoder_top_stream.sv` and everything below it). LayerNorm and the package helpers
(`to16`, `fp_mul`, `fp_sat_add`, `fp_inv_sqrt`) come from the already-proven `spec/layer_norm/ref_model.py`.
It models the FIXED RTL (defects D1-D6 below; D7-D11 in `docs/defect_log.md`). LayerNorm is now
`golden.layer_norm_v2` (D7/D11) and the softmax exp is `golden.exp_lut` (D8). The original `spec/layer_norm`
model is still imported for the package helpers.

## How to run

```
python3 scripts/golden_vs_rtl.py                               # seeds 1-4, 16 positions each (+3 restart tokens on seed 4)
python3 scripts/golden_vs_rtl.py --seeds 1,2,3 --positions 16 --jobs 3
python3 scripts/golden_vs_rtl.py --seeds 5 --zerokv 0          # X-initialised KV BRAM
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
0..pos), `probsfull` (all 128 slots per head: slots above pos must be exactly 0), `head_out`, `attn_out`, `residual1`, `ln2`, `ffn_hidden` (after ReLU), `ffn_out` and the final `out_emb`.
A token counts as a mismatch if any of these differs.

Seeds: 1 and 2 `real` (gaussian weights, sd 0.1 to 0.5 per tensor, tokens sd 0.3 to 1.5); 3 `mixed` (Wq, Wk, W1, b1
uniform over the full int16 range, so scores, softmax range and the FFN saturate and wrap); 4 `full` (every tensor
and every third token full range, LayerNorm parameters included), followed by a restart at positions 0, 1, 2
without reset (a second sequence over stale KV memory).

## Result

After D9/D10 (2 Dec 2026): seeds 1-4 and seed 5 (`--zerokv 0`) are again 0 mismatches. A trained-weights case
(seed 0) has been added: run it with `.venv/bin/python scripts/golden_vs_rtl.py --seeds 0 --positions 32`; it
gives 32 tokens, 0 mismatches. The figures below are from the D1-D6 fix.

```
GOLDEN_VS_RTL tokens=67 mismatches=0     (seeds 1-4)
GOLDEN_VS_RTL tokens=19 mismatches=0     (seed 5, --zerokv 0)
```
Zero mismatches in the final output and in every intermediate, on the fixed RTL (commit 6ecc46b). The script also
asserts on the RTL dump, at every seq_pos 0 token, that each head's softmax output is exactly [0x0100, 0, 0, ...]
and that head_out equals that head's V (the regression that would have caught D1 and D2).

## Defects fixed (D1-D6, commit 6ecc46b)

The first version of this model mirrored six defects of the inherited RTL (see `docs/defect_log.md`; the pre-fix
model is at git commit 11cbe7c, with the file:line detail of each defect). All six are now fixed in the RTL and in
the model, and the two are bit-exact again.

1. **D1, stale K/V at the current position.** `multi_head_attention_stream.sv`: new state `S_WAIT_CACHE` after
   `S_WRITE_CACHE`; the score loop starts on the `wr_done` pulse of the KV cache (new input `cache_wr_done`,
   wired from `kv_cache_bram.wr_done` in `transformer_decoder_top_stream.sv` through `transformer_decoder_stream.sv`).
   Costs about 66 cycles per token. Works with X-initialised BRAM (`--zerokv 0`).
2. **D2, masking.** `softmax_unit.sv` has a new input `valid_len` (8 bits, 1..VEC_LEN, latched at start): max, exp,
   sum and normalise run over slots 0..valid_len-1 only; all other `probs` are cleared to exactly 0 at start. The
   attention passes `seq_pos + 1`. The -8.0 `NEG_INF` path is gone. Scores, softmax and the weighted sum now all
   run to `seq_pos`, so cycles scale with position (slope per position: 136 cycles before, 152 after).
3. **D3, PWL exp precedence.** `a + ((x + b) >>> n)` in both middle segments. Breakpoints and constants unchanged.
   Measured against exp(x) over x in [-8, 0] in Q8.8 steps (`scripts/pwl_exp_error.py`, 2049 points):
   **max absolute error 0.3654** (at x = -0.996: the segment [-1, 0) gives 1 + x = 0.0039 against exp = 0.369),
   **max relative error 45.6** (4558 %, at x = -8: the floor 0x0004 = 0.0156 against exp = 0.00034). Per segment:
   [-1, 0) abs 0.365; [-2, -1) abs 0.172; [-4, -2) abs 0.080; [-8, -4) abs 0.0153. The curve is still discontinuous
   at x = -1 (0.0039 below, 0.375 above) because the breakpoints and constants were kept as commented; re-fitting
   the segments is a separate step.
4. **D4, FFN bias adds** (`feed_forward_stream.sv`, hidden and output): `fp_sat_add`, as in the residual adds.
5. **D5, double truncation.** `head_scores = to_data(score_acc >>> (FRAC_BITS + 2))`: the 0.25 scale is a shift in
   the accumulator, one truncation. `SCALE_FACTOR` is no longer used.
6. **D6, tidy.** `compute_reciprocal` takes the full 32-bit `exp_sum` (saturated to 16 bits; the sum is at most
   128 * 256, so it never saturates). Stale `head_probs` above `seq_pos` no longer exist (cleared by D2).

Files changed: `rtl/decoder/multi_head_attention_stream.sv`, `softmax_unit.sv`, `feed_forward_stream.sv`,
`transformer_decoder_stream.sv` and `transformer_decoder_top_stream.sv` (the `cache_wr_done` wiring). The
non-streaming reference `multi_head_attention.sv` shares `softmax_unit.sv`: it only gained `.valid_len(8'd128)`
(it still softmaxes all 128 slots with its own masking, unfixed); `feed_forward.sv` is separate and untouched. Both
still compile.

Not changed and still true: items of the arithmetic list below, except that the max is over valid slots only, the
bias adds saturate, and the score is one truncation.

## Float sanity check

`python3 scripts/golden_vs_float.py` compares `golden.py` with a float64 reference of the same pre-norm layer (true
softmax over 0..pos, eps = 1/256 LayerNorm, scale 0.25, ReLU FFN with biases): seed 1, gaussian weights sd 0.1,
16 positions, 64 outputs each, real units.

```
before (11cbe7c)  max abs err 1.1710   mean abs err 0.1603
after             max abs err 0.3358   mean abs err 0.0645   (position 0: max 0.0174, mean 0.0058)
```

The remaining error at positions 1+ is mostly the coarse PWL exp (D3 above). Weights with sd 0.1-0.5 (the
`golden_vs_rtl.py` profiles) push the proven LayerNorm out of its Q8.8 range (`fp_mul(c, c)` wraps above |c| = 11.3),
so the float check uses sd 0.1.

## Non-obvious arithmetic details (all mirrored)

- Weights are row-major `W[j][d]`, `j` = input index, `d` = output index, address `j * cols + d`. The weight bus
  addresses are: Wq 0x0000, Wk 0x1000, Wv 0x2000, Wo 0x3000, W1 0x4000 (64 x 256), W2 0x8000 (256 x 64),
  LN1 gamma/beta 0xC000/0xC040, LN2 gamma/beta 0xC080/0xC0C0, b1 0xC100, b2 0xC200.
- Every dot product except the attention score accumulates the 32-bit products in a 32-bit signed register and
  then does `to16(acc >>> 8)` (arithmetic shift, low 16 bits). The score uses a 36-bit accumulator (D10) and
  `sat16(acc >>> 10)`, saturating to Q8.8 (D9). A 16 x 16 signed product always fits in 32 bits; only the sum
  can wrap, and wrapping addition is order independent, so the RTL's serial order (j ascending; positions
  ascending in the weighted sum) does not change any result and is not reproduced loop for loop.
- Q/K/V, attention output, FFN projections: one truncation each (`>>> 8` floors toward minus infinity).
- Softmax: max over the valid (0..pos) signed scores; `shifted = score - max` saturated at -32768 (D9; was a 16-bit wrap); PWL exp (D3 fixed form); 32-bit sum;
  reciprocal by CLZ, 32-entry Q2.14 LUT, one Newton-Raphson step with 16-bit wraps (`correction`, `prod16`);
  `probs = fp_mul(exp, recip)` where `recip` is the raw `65536/sum` integer.
- LayerNorm (D7/D11, 2 Dec 2026): `layer_norm_v2`, exact centring and variance, integer square root and division;
  see its docstring. (Before: the spec/layer_norm model, with Q8.8 squares and the LUT inverse square root.)
- Softmax exp (D8): `exp_lut`, the exact ROM; `approx_exp` is the old PWL kept for the record.
- ReLU tests the sign bit of the 16-bit hidden value after the saturating bias add.
- Residual 1 adds the token embedding (not the LayerNorm output) to the attention output; residual 2 adds
  `residual1` to the FFN output. LayerNorm 2 reads `residual1`.
- The current position's K and V are in the cache before scoring, so a token attends to itself (positions 0..pos).
- Q8.8 inputs outside 16 bits are wrapped by the golden `step()`.
