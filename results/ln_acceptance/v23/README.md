# REQ-AGT-1 acceptance of FPGA Force's LayerNorm block at sub-spec v2.3 (4 Dec 2026)

FPGA Force's design agent rebuilt the block from sub-specification v2.3 (clock enables only, no clock primitive; its
brief 272, run 20261203-201956-0807, run 1, the agent alone, no hand edits; FPGA Force commit 8d6e9153, PR #401). The four
files are `rtl/decoder/agent_ln_v23/` (SHA-256 in `a3v23_rtl.sha256`; provenance in that folder). Acceptance is decided
here, by this repository's own checks (`docs/verification_plan.md` section 9) and the spec's acceptance items 1 to 6.

| Acceptance item (spec.yaml v2.3) | Result | Evidence |
|---|---|---|
| 1. This repository's 10,000 vectors (`scripts/ln_unit.py`, seed 1), bit-exact, EPS_SHIFT 26 and 30 | 0 mismatches at both; valid is one clock wide (checked after every vector) | `a3v23_ln_unit_eps26.log`, `a3v23_ln_unit_eps30.log` |
| Latency ≤ 256 clocks | 247 clocks (fallback 262) | the same logs, `fallback_ln_unit.log` |
| 2. 50 MHz post-route alone, xc7a100tcsg324-1, Vivado 2026.1 | WNS +10.605 ns, WHS +0.100 ns | `../../vivado_2026_1/ln272/ln_alone_v23_e26/ln_timing.rpt` |
| 3. Budget: ≤ 2,500 LUT, ≤ 3,000 FF, ≤ 8 DSP, 0 BRAM | 1,174 LUT, 2,365 FF, 5 DSP, 0 BRAM, 0 clock buffers | `ln_util.rpt` in the same folder |
| 4. Power below the fallback in the same flow, every net annotated (at least 90%) | 2.53 mW active, 2.36 mW idle (fallback 3.02 / 2.87 mW); coverage 100% (7,814 of 7,814 nets), confidence High | `ln_power_active.rpt`, `ln_power_idle.rpt` (same folder) |
| 5. The whole engine meets 50 MHz, setup and hold, in place of the fallback (Vivado 2026.1, out of context, `OOC_CLK_SRC=BUFGCTRL_X0Y16`) | Both placements meet: WNS +1.424 and +1.823 ns, WHS +0.015 and +0.012 ns, 0 failing endpoints | `../../vivado_2026_1/README.md`, section LN-272 |
| 6. No clock primitives or generated clocks: every flip-flop on `clk` | 0 BUFG, BUFH, BUFR, BUFIO, BUFMR, MMCM or PLL cells in the engine with the block, and 0 flip-flops with a clock pin off `clk` (60,429 checked); none in the block alone either. The RTL instantiates no primitive. `clk_gate.sv` keeps its name from v2 but is a flip-flop controller producing the clock enable and valid | `../../vivado_2026_1/ln272/b_alt/ooc_token_engine_20.0ns_clock_inspect.txt`, `ln_util.rpt` |
| Engine benches with the block wired in | 0 mismatches: `engine_vs_rtl.py --cases 1,2,3 --tokens 40 --agent` (120 tokens), the full-context run (130 tokens, to position 127 and the refused 129th token), the case-0 trained checkpoint (40 tokens), `golden_vs_rtl.py` seeds 1 to 4 (67 tokens) and seed 5 with an empty KV cache (19 tokens) | `wired_*.log` |

Method: unit benches in iverilog (`tb/decoder/tb_layer_norm.sv`, with a new check that `valid` is a single-clock pulse).
Power: `scripts/ln_power/` on 2026.1, active and idle SAIF from xsim of the routed netlist, names normalised by
`fix_saif.py`. Net inspection: `scripts/synth_impl_ooc_top.tcl` writes `*_clock_inspect.txt` (clock primitive cells, and
flip-flops whose clock pin is not on `clk`). The first two builds' inspection (`a_default`, `b_default`) compared net names
literally and counts the hierarchical alias `u_core/clk` as off `clk`; the script was corrected before `a_alt`, `b_alt` and
`*_explore`, which print 0. The a-builds contain one buffer the tool inserted on the hand-written block's reset
(`rst_n_0_BUFG_inst`), not a clock.

The engine had also failed its own timing at the time of FPGA Force's run (WNS −0.357 ns on the top-k path); that path
is fixed in this repository by the registered top-k insertion (INV-14), so the whole-engine item is met by both blocks.

## Result

Accepted (DEC-15). The block is the engine's LayerNorm from this commit. The hand-written block moved to
`rtl/decoder/fallback/layer_norm.sv` and is tested by `python3 scripts/ln_unit.py --fallback`. With it the engine takes
75 fewer cycles per full token (247 against 262 clocks in each of 5 LayerNorms): `results/agent_features_2026-12-02.md`.

## Logs

The `*.log` files in this folder were reproduced on 4 Dec 2026 from commit a770a66, by re-running the commands above in a
fresh clone (the executor's own logs were not committed, because `.gitignore` excludes `*.log`; these are force-added):
`a3v23_ln_unit_eps26.log` and `a3v23_ln_unit_eps30.log` (10,000 vectors, seed 1, 0 mismatches, 247 cycles),
`fallback_ln_unit.log`, `wired_engine_vs_rtl_agent.log` (`engine_vs_rtl.py --cases 1,2,3 --tokens 40 --agent`, 120 tokens,
0 mismatches) and `wired_golden_vs_rtl.log` (`golden_vs_rtl.py`, 67 tokens, 0 mismatches). Absolute paths are replaced by
`<repo>`.
