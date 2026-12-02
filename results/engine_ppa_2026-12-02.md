# Token engine build, 2 Dec 2026

`rtl/decoder/token_engine.sv`: the whole model, token in and next token out, with one decoder core time-shared by
the two layers. Vivado 2025.2, out of context, xc7a100tcsg324-1, 20 ns target
(`scripts/synth_impl_ooc_top.tcl`; reports in `results/ooc_token_engine_20.0ns_*`).

| Resource | Used | Of xc7a100t | REQ-RES-1 limit (engine + BRV32P) |
|---|---|---|---|
| LUT | 31,723 | 50.0% | ≤ 80% |
| FF | 61,467 | 48.5% | none stated |
| Block RAM tiles | 84.5 | 62.6% | ≤ 85% |
| DSP | 32 | 13.3% | ≤ 50% |

| Figure | Value | How measured |
|---|---|---|
| Fmax (estimate) | 33.2 MHz (WNS −10.1 ns at 20 ns) | Post-route timing. The critical path is the LayerNorm normalise step (`centered → y_out`, two multiplies in one cycle) |
| Power | 0.394 W total on chip | Vectorless estimate (report_power, default activity); no switching activity yet |
| Cycles per token | 119,655 at position 0; about 158,000 at position 127 | Simulation, `scripts/engine_vs_rtl.py`. Counted from the start pulse to the valid pulse: embedding, 2 layers, final LayerNorm, LM head, sampler |

**The two-instance engine did not fit.** It had one `transformer_decoder_top_stream` per layer. Synthesis needed
about 104k FF (82%) and 58k LUT cells, and placement failed with "Design utilization is very high". Each attention
block holds the whole score and probability arrays (4 heads × 128 positions × 16 bits, twice) in registers. The
layers run one after the other anyway, so the engine now runs one core twice. Weights, LayerNorm parameters and the
KV cache are banked by layer (`N_LAYERS = 2`); it costs 2 cycles per token.

**Against the requirements:**
- **REQ-RES-1:** the engine alone is within all three limits. BRV32P still has to be added for the full build.
- **REQ-PERF-1 (50 MHz):** not met; 33.2 MHz. The LayerNorm normalise step needs one more register.
- **REQ-PERF-2 (≤ 100,000 cycles per token):** not met: 119,655 at position 0 and about 158,000 at position 127.
  The LM head does one MAC per cycle (512 × 64 = 32,768 cycles), and each layer costs about 43,000 cycles plus
  about 150 per position. The plan for the cycle budget:
  - Widen the LM head to 4 MACs per cycle, a 4-wide tok memory (about −24,600 cycles).
  - Parallelise the QKV and FFN projections.

## Bit-exactness of the engine RTL (REQ-ACC-1 progress)

`scripts/engine_vs_rtl.py` compares every token, field by field, against `model/golden_engine.py`: the embedding,
both layer outputs, the final LayerNorm, all 512 logits, and for top-k the candidates, their probabilities, the
draw and the total. Log: `results/engine_vs_rtl_2026-12-02.log`. 242 tokens, 0 mismatches:

| Case | Weights | Commands | Tokens | Mismatches |
|---|---|---|---|---|
| 1-3 | Random Q8.8 | Greedy and top-k with random k (36 top-k tokens), seed writes (including seed 0), sequence resets | 72 | 0 |
| 0 | qat_s1 (trained) | A real validation prompt, then mixed greedy/top-k | 40 | 0 |
| 4 | Random | Positions 0 to 127, the refused 129th token (REQ-FUN-3), a reset, then a top-k token at position 0 | 130 | 0 |

The single-layer regression on the shared core (`golden_vs_rtl.py` seeds 1-4) also passes: 67 tokens, 0
mismatches (`results/shared_core_golden_vs_rtl.log`). REQ-ACC-1 itself asks for 1,000 randomised prompts to
position 127; at about 10 s of simulation per token, that is a long run still to do.
