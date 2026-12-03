# Vivado 2026.1 re-run of the current builds (3 Dec 2026)

The repository's builds had used Vivado 2025.2, the version first on this PC's `PATH`; 2026.1 is installed and is the
current tool, so every current Vivado result was re-run on it. Same scripts and RTL, xc7a100tcsg324-1, out of context,
post-route, 20 ns. New in the method for the whole engine: `OOC_CLK_SRC=BUFGCTRL_X0Y16` sets `HD.CLK_SRC` on `clk`
(AMD UG905), so the out-of-context build models the global buffer that drives `clk` on the board. Without it `clk` is
one unbuffered net to about 53,000 loads, which is optimistic for any path between a buffered and an unbuffered clock.

## Whole engine (`scripts/synth_impl_ooc_top.tcl`)

| Build | WNS | WHS | Failing endpoints | LUT | FF | On-chip power (vectorless) | Folder |
|---|---|---|---|---|---|---|---|
| Hand-written LayerNorm, clock buffer modelled | **+0.067 ns** | +0.011 ns | 0 | 29,365 (46.3%) | 62,448 (49.2%) | 0.416 W | `engine_fallback_clksrc/` |
| Agent's LayerNorm (A3 v2.1), clock unbuffered | −0.001 ns | +0.019 ns | 6 | 26,777 | 60,414 | 0.422 W | `engine_agentln/` |
| Agent's LayerNorm (A3 v2.1), clock buffer modelled | −0.125 ns | +0.009 ns | 73 | 26,777 | 60,414 | 0.425 W | `engine_agentln_clksrc/` |

The engine as it stands (hand-written LayerNorm) meets 50 MHz on 2026.1 with the clock buffer modelled; the margin
is thin, +0.067 ns setup and +0.011 ns hold. Block RAM 84.5 tiles (62.6%) and DSP 32 (13.3%) in every build. The
worst path of the hand-written build is the top-k compare in `token_engine` (17 logic levels, skew −0.100 ns). With
the agent's block, the worst paths start at the block's `y_out` registers in its gated clock domain (skew −1.8 to
−2.1 ns): INV-12 and DEC-12 in `docs/decisions.yaml`. On 2025.2 the agent's build had given +0.310 ns, with the clock
unbuffered (`../ooc_token_engine_agentln_20.0ns_*`).

## LayerNorm alone (`scripts/ln_power/`, power from xsim of the routed netlist, every net annotated)

| Block | LUT / FF / DSP | WNS / WHS | Active | Idle | Folder |
|---|---|---|---|---|---|
| Hand-written | 2,032 / 3,050 / 5 | +5.088 / +0.157 ns | 3.02 mW | 2.87 mW | `ln_alone/fallback/` |
| Agent's A3 v2.1, EPS_SHIFT 26 | 1,167 / 2,365 / 5 | +9.493 / +0.037 ns | 2.50 mW | 2.34 mW | `ln_alone/agent_a3v21_e26/` |
| Agent's A3 v2.1, EPS_SHIFT 30 | 1,168 / 2,365 / 5 | +9.568 / +0.032 ns | 2.52 mW | 2.35 mW | `ln_alone/agent_a3v21_e30/` |

Area and power are the same as on 2025.2 (`../ln_power/README.md`), to 0.01 mW. The agent block's setup slack differs
(2025.2: +10.553 / +8.584 ns) and now equals FPGA Force's own 2026.1 figures.

## INT8 (W8A8) units (`scripts/synth_w8a8_units.tcl`)

`ooc_w8a8_20.0ns_summary.txt`: the same counts and slack as 2025.2 (`../w8a8_units_ooc_2026-12-03.md`): Qa 593 LUT,
1,636 FF, 1 DSP, 64.2 MHz; rescale 390 / 118 / 4, 71.8 MHz; score 309 / 105 / 5, 109.0 MHz; p.V 298 / 112 / 2,
125.6 MHz.
