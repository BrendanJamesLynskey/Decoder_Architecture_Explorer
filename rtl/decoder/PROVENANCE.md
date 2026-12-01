Copied from github.com/BrendanJamesLynskey/LLM_Transformer_Decoder_RTL at ef89034c5510fa70d3eb51e47cd7b1d4bd4ee8b8 (MIT, same author) on 2026-12-01.

## Local changes

Changes made in this repository after vendoring (commit 6ecc46b, see docs/defect_log.md and model/GOLDEN_NOTES.md):

- D1: `multi_head_attention_stream.sv` waits for the KV-cache write to finish (`S_WAIT_CACHE`, new `cache_wr_done`
  input, wired through `transformer_decoder_stream.sv` and `transformer_decoder_top_stream.sv`) before scoring.
- D2: `softmax_unit.sv` gains a `valid_len` input and covers positions 0..seq_pos only (masked probabilities are 0);
  the -8.0 masking is removed from `multi_head_attention_stream.sv`. `multi_head_attention.sv` only ties
  `valid_len` to 128.
- D3: `softmax_unit.sv` PWL exp precedence parenthesised as `a + ((x + b) >>> n)`.
- D4: `feed_forward_stream.sv` bias adds use `fp_sat_add`.
- D5: `multi_head_attention_stream.sv` scales the score once, `to_data(score_acc >>> (FRAC_BITS + 2))`.
- D6: `softmax_unit.sv` reciprocal takes the full-width `exp_sum`; stale probabilities are cleared.
