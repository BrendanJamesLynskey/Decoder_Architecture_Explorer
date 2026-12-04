# Token mask and prefill mode: cycle formulae after LN-272, 4 Dec 2026

The 2 Dec record ([`agent_features_2026-12-02.md`](agent_features_2026-12-02.md), kept as history) was measured with the
hand-written LayerNorm. Since LN-272 the engine uses the agent-built v2.3 LayerNorm (DEC-15; 247 clocks against 262) and the
top-k insertion is registered (INV-14). This record gives the figures for the engine as it is now. Data file:
`agent_features_2026-12-04.json`. Site copy: `docs/site_agent_features.md`.

## Method and rung

R2, RTL simulation (iverilog 12) of `rtl/decoder/token_engine.sv` with the block wired in, cycles counted from start accepted to
valid: `python3 scripts/engine_vs_rtl.py --cases 1,2,3 --tokens 40 --agent`, **120 tokens, 0 mismatches** against the golden
model (log: [`ln_acceptance/v23/wired_engine_vs_rtl_agent.log`](ln_acceptance/v23/wired_engine_vs_rtl_agent.log), reproduced on
4 Dec 2026 from a770a66). Two of the 120 are refused tokens (no cycle count). Of the other 118, the 78 that are not top-k
tokens equal the formulae below exactly (0 cycles of error); the 40 top-k tokens add their k-way softmax and draw on top
(21 to 51 cycles).

## Cycles

| Token | Cycles | Position 0 | Position 127 |
|---|---|---|---|
| Full | 119,626 + 304 p | 119,626 | 158,234 |
| Prefill | 86,096 + 304 p | 86,096 (−28.0%) | 124,704 (−21.2%) |
| Masked greedy, n allowed | 119,626 + 304 p − 64 (512 − n) | 87,178 for n = 5 (−27.1%) | |

| | 2 Dec | 4 Dec | Change |
|---|---|---|---|
| Full, constant | 119,701 | 119,626 | −75 |
| Prefill, constant | 86,156 | 86,096 | −60 |
| Masked, n = 5 at position 0 | 87,253 | 87,178 | −75 |
| Top-k token | 20 to 50 cycles | 21 to 51 cycles | +1 (the finishing logit is registered first) |

The change of 75 is 15 clocks saved in each of 5 LayerNorms; a prefill token skips the final LayerNorm and saves 4 × 15 = 60. The
per-position slope (304), the mask saving (64 per disallowed entry) and the prefill saving (33,530 cycles, was 33,545) follow.
The change is about 0.06% of a token, below the resolution of every comparison of the R3 model with the R4 simulation.

The masked formula follows from the full one: a masked row is skipped in 1 cycle instead of 65, so 64 cycles are saved per
disallowed entry. Derivation of the figure LN-272 gave: n = 5 at position 0 is 119,626 − 64 × 507 = 87,178.

## Hand checks against the log

| Token (case, token, position) | Formula | Log |
|---|---|---|
| Masked, 264 allowed, position 25 (case 3, token 36) | 119,626 + 7,600 − 64 × 248 = 111,354 | 111,354 |
| Prefill, position 26 (case 3, token 37) | 86,096 + 7,904 = 94,000 | 94,000 |
| Masked, 5 allowed, position 0 (case 3, token 10) | 119,626 − 64 × 507 = 87,178 | 87,178 |
| Full, position 1, no mask (case 1, token 1) | 119,626 + 304 = 119,930 | 119,930 |
| Prefill, position 4 (case 1, token 7) | 86,096 + 1,216 = 87,312 | 87,312 |
| Full, position 0, greedy (case 2, token 0) | 119,626 | 119,626 |

The R3 model (`model/engine_cost_model.py`, LayerNorm overhead refitted 73 to 58, top-k overhead 9 to 10) reproduces the formulae at every
position and mask size (0 cycles of error on fit, held-out and other-weights tokens; `results/investigation/inv01_model_check.json`).

## Area and timing

Unchanged here: see the 2 Dec record for the 2025.2 build with the hand-written block, and
[`vivado_2026_1/README.md`](vivado_2026_1/README.md) for the four Vivado 2026.1 builds of the engine (hand-written and agent
LayerNorm, two placements each).
