# REQ-AGT-1 acceptance of FPGA Force's LayerNorm block at sub-spec v2.1 (3 Dec 2026)

FPGA Force's design agent changed its accepted block A3 (`../README.md`) to sub-specification v2.1: the parameters
`VEC_LEN` (only 64 legal) and `EPS_SHIFT` (26 for the Q8.8 engine, 30 for the INT8 engine, DEC-10), with elaboration
errors on illegal values. Clock gate and reset synchroniser are unchanged; FPGA Force reports a 27-line diff in 2 of the
4 files (brief 270, run 20261203-081402-d0b1). Acceptance is decided here, by this repository's own checks
(`docs/verification_plan.md` section 9), at both `EPS_SHIFT` values. SHA-256 of the files checked: `a3v21_rtl.sha256`;
the same four files are now `rtl/decoder/{layer_norm,ln_core,clk_gate,rst_sync}.sv`, unedited. The candidate's own
simulation stub was not used; the spec's BUFGCE model (`spec/layer_norm/sim_models/BUFGCE.v`) was.

| Acceptance item (spec.yaml v2.1) | EPS_SHIFT 26 | EPS_SHIFT 30 | Evidence |
|---|---|---|---|
| The spec's 2,026 vectors, bit-exact | 0 mismatches (`vectors.hex`) | 0 mismatches (`vectors_eps30.hex`) | `a3v21_spec_vectors_eps26.log`, `a3v21_spec_vectors_eps30.log` |
| This repository's 10,000 vectors (`scripts/ln_unit.py --v21`, seed 1), bit-exact | 0 mismatches | 0 mismatches | `a3v21_ln_unit_eps26.log`, `a3v21_ln_unit_eps30.log` |
| Latency ≤ 256 clocks | 247 clocks | 247 clocks | the same logs |
| 50 MHz post-route, xc7a100t, alone | WNS +10.553 ns, hold +0.037 ns | WNS +8.584 ns, hold +0.032 ns | `../../ln_power/candidate_a3_v21_eps*/ln_timing.rpt` |
| Budget: ≤ 2,500 LUT, ≤ 3,000 FF, ≤ 8 DSP, 0 BRAM | 1,167 LUT, 2,365 FF, 5 DSP, 0 BRAM, one BUFGCE | 1,168 LUT, 2,365 FF, 5 DSP, 0 BRAM, one BUFGCE | `../../ln_power/candidate_a3_v21_eps*/ln_util.rpt` |
| Power below the fallback (3.02 mW active, 2.87 mW idle), same flow (DEC-11) | 2.50 mW active, 2.34 mW idle | 2.52 mW active, 2.35 mW idle | `../../ln_power/README.md` |
| Engine benches with the block in place, as a literal drop-in (the engine's `#(.VEC_LEN(D_MODEL))` kept) | 0 mismatches: golden_vs_rtl seeds 1 to 4 (67 tokens) and seed 5 with an empty KV cache (19 tokens); engine_vs_rtl 6 tokens, and 12 tokens with the agent features | (the Q8.8 engine uses 26) | `a3v21_engine_benches.log` |

Method: unit benches in iverilog (`tb/decoder/tb_layer_norm.sv`, race-free, `-DCANDIDATE_V21 -DEPS_SHIFT=<n>`).
Timing, area and power: Vivado 2025.2, out-of-context post-route, 20 ns, scripts `scripts/ln_power/` with
`LN_GENERICS="EPS_SHIFT=<n>"`; power from xsim of the routed netlist, every design net annotated (7,807 of 7,807 at 26,
7,802 of 7,802 at 30). FPGA Force's own numbers (Vivado 2026.1) agree on area and power; its WNS differs (+9.493 /
+9.568 ns) because of the tool version. The engine benches ran in a scratch copy of this repository with the candidate
in place of the fallback, then again on this repository after wiring (the CI at 80dca3d).

## Result

The block passes every item at both values and is accepted (INV-10 in `docs/decisions.yaml`). It replaced the
hand-written block in the engine on 3 Dec 2026 (80dca3d).

**Later on 3 Dec 2026: back out of the engine.** On Vivado 2026.1, with the global buffer on `clk` modelled, the
engine with this block misses 50 MHz (WNS −0.125 ns): the block's outputs leave from its gated clock, which lags `clk`
by about 2 ns (INV-12). The hand-written block is back in the engine, and sub-specification v2.2 asks for the outputs
registered on `clk`, with the whole engine's timing added to acceptance (DEC-12). This block stays in
`rtl/decoder/agent_ln/`, tested in CI (`scripts/ln_unit.py --agent`). Provenance: `rtl/decoder/PROVENANCE.md`.
