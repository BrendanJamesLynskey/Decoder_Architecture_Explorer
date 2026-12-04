# Token mask and prefill mode: results, 2 Dec 2026

Two features for agent workloads in `rtl/decoder/token_engine.sv`, specified in `model/golden_engine.py`
(REQ-FUN-5 token mask, REQ-FUN-6 prefill mode; added after the engine was built, see the change record in
`docs/specification.md`). Site copy: `docs/site_agent_features.md`. Data file: `agent_features_2026-12-02.json`.

## Bit-exact (simulation, iverilog 12)

`python3 scripts/engine_vs_rtl.py --cases 2,3 --tokens 40 --agent`: **80 tokens, 0 mismatches**
(`agent_features_engine_vs_rtl_2026-12-02.log`). The command lists mix greedy, top-k (k 1..8), seeds, resets,
22 prefill tokens and mask changes: masks of 5 and 9 tokens (top-k with k above the allowed count included),
masks of 264 and 266 tokens, an empty mask (refused, position unchanged), allow-all, and a reset with a mask in place.
Baseline without the features unchanged: `agent_features_baseline_case1_2026-12-02.log` (8 tokens, 0 mismatches,
119,701 cycles at position 0 as before). Golden model: 15 new self-checks (`model/test_golden_engine.py`, 39 in all).

## Cycles (simulation; start accepted to valid)

These formulae fit every logged greedy, prefill and masked greedy token exactly:

| Token | Cycles | Position 0 | Position 127 |
|---|---|---|---|
| Full | 119,701 + 304 p | 119,701 | 158,309 |
| Prefill | 86,156 + 304 p | 86,156 (−28.0%) | 124,764 (−21.2%) |
| Masked greedy, n allowed | 119,701 + 304 p − 64 (512 − n) | 87,253 for n = 5 (−27.1%) | |

**Update, 4 Dec 2026 (INV-14):** with the agent-built LayerNorm in the engine the constants fall by 75 for full and masked tokens and by 60 for prefill: full 119,626 + 304 p, prefill 86,096 + 304 p, masked 119,626 + 304 p − 64 (512 − n) (measured on the new RTL, 120 tokens, `results/ln_acceptance/v23/wired_engine_vs_rtl_agent.log`). The table above is the record of the hand-written block.

Top-k tokens add 21 to 51 cycles (k-way softmax and draw; 20 to 50 when first measured, +1 since 4 Dec 2026 when the top-k insertion was registered, LN-272, INV-14). The formulae in the table are unchanged: they cover greedy, prefill and masked greedy tokens. A masked token is under the 100,000-cycle REQ-PERF-2 limit
at position 0 when at most 204 tokens are allowed. That applies to constrained decoding only; REQ-PERF-2 itself is
still not met.

## Area and timing (Vivado 2025.2, out of context, post-route, xc7a100tcsg324-1, 20 ns)

| | Before (245c557) | After | Change |
|---|---|---|---|
| LUT | 28,539 (45.0%) | 29,352 (46.3%) | +813 |
| FF | 61,932 (48.8%) | 62,446 (49.2%) | +514 |
| Block RAM | 84.5 (62.6%) | 84.5 (62.6%) | 0 |
| DSP | 32 (13.3%) | 32 (13.3%) | 0 |
| WNS / WHS | +0.070 / +0.096 ns | +0.201 / +0.096 ns | meets 50 MHz |
| On-chip power, vectorless estimate | 0.416 W | 0.418 W | +0.002 W |

Reports: `ooc_token_engine_20.0ns_*` (now this build). The slack change is placement variation.

## Limits

- The mask is an input; nothing computes it from a grammar yet. Sent per token from the host over the 921,600-baud
  UART it would add about 0.7 ms (16 words) to a 2.4 ms token, so per-token masks belong on BRV32P or in the fabric.
- The 512-token TinyStories vocabulary makes a realistic JSON demonstration impossible; the demonstration is that
  every output lies in the allowed set.
- Prefill could also skip layer 1's attention output and FFN (only its K and V are kept); not done yet.
