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

## LayerNorm alone with `power_opt_design` (Vivado's own clock-enable gating)

Same flow as the table above, with `LN_POWER_OPT=1` in `scripts/ln_power/impl_power.tcl`, which runs
`power_opt_design` after `opt_design`. On 7-series this is the only clock gating Vivado chooses by itself: it adds
clock enables to flip-flops whose outputs are not used, and never inserts a gated clock buffer. Power from xsim of the
routed netlist, every design net annotated (9,831 of 9,831 and 7,808 of 7,808), in µW.

| Block | Flip-flops given an enable by the tool | LUT / FF / DSP | WNS / WHS | Active | Idle | Folder |
|---|---|---|---|---|---|---|
| Hand-written | 16 of 3,050 | 2,037 / 3,050 / 5 | +5.972 / +0.160 ns | 2.99 mW (was 3.02) | 2.84 mW (was 2.87) | `ln_alone_power_opt/fallback/` |
| Agent's A3 v2.1, EPS_SHIFT 26 | 2 of 2,365 | 1,167 / 2,365 / 5 | +10.410 / +0.065 ns | 2.50 mW (no change) | 2.33 mW (was 2.34) | `ln_alone_power_opt/agent_a3v21_e26/` |

Result: the tool's own gating saves 0.03 mW on the hand-written block and nothing measurable on the agent's, and
leaves the order unchanged (the agent's block is still about 0.5 mW lower). It costs no timing here. Almost all the
dynamic power is in the clock row (2.84 of 2.99 mW active for the hand-written block). Whether clock enables across
the whole block would reduce that clock share is not tested here: the tool gave enables to only 2 to 16 flip-flops.
Brief 271's clock-enables-only variant will show it. A stopped clock buffer is not credited by `report_power` at all
(FPGA Force, brief 266).
`power_opt_design.log` in each folder holds the tool's summary.

## INT8 (W8A8) units (`scripts/synth_w8a8_units.tcl`)

`ooc_w8a8_20.0ns_summary.txt`: the same counts and slack as 2025.2 (`../w8a8_units_ooc_2026-12-03.md`): Qa 593 LUT,
1,636 FF, 1 DSP, 64.2 MHz; rescale 390 / 118 / 4, 71.8 MHz; score 309 / 105 / 5, 109.0 MHz; p.V 298 / 112 / 2,
125.6 MHz.

## LN-272 (4 Dec 2026): the top-k fix, and the agent's v2.3 block in the whole engine

Same script (`scripts/synth_impl_ooc_top.tcl`), Vivado 2026.1, out of context, `OOC_CLK_SRC=BUFGCTRL_X0Y16`, 20 ns,
`xc7a100tcsg324-1`, 2 threads (peak 3.1 GB). The RTL is `token_engine.sv` with the top-k insertion registered (INV-14).
Two placements of each build: the tool's default, and a second one with `opt_design -directive ExploreWithRemap` and
`place_design -directive ExtraNetDelay_high` (`OOC_OPT_DIRECTIVE`, `OOC_PLACE_DIRECTIVE`). A placer directive alone gave a
bit-identical placement (`place_design -directive Explore` and `WLDrivenBlockPlacement` ended with the same placer
checksum as the default; the `*_explore` folders hold the first), so it is not counted as a second placement.

| Build | Placement | WNS | WHS | TNS / failing | LUT | FF | BRAM | DSP | Power (vectorless) | Worst path (setup) |
|---|---|---|---|---|---|---|---|---|---|---|
| (a) fixed engine, hand-written LayerNorm | default | **+1.602 ns** | +0.016 ns | 0 / 0 | 29,262 | 62,476 | 84.5 | 32 | 0.415 W | `u_ffn/inner_idx` to `acc_reg[23]`, 14 levels, skew −0.293 ns |
| (a) | alt | **+2.081 ns** | +0.023 ns | 0 / 0 | 29,233 | 62,476 | 84.5 | 32 | 0.414 W | the same endpoint, skew −0.125 ns |
| (b) fixed engine, agent's v2.3 block | default | **+1.424 ns** | +0.015 ns | 0 / 0 | 26,687 | 60,429 | 84.5 | 32 | 0.412 W | `u_ffn/inner_idx` to `acc_reg[22]`, 14 levels, skew −0.049 ns |
| (b) | alt | **+1.823 ns** | +0.012 ns | 0 / 0 | 26,637 | 60,429 | 84.5 | 32 | 0.411 W | `u_softmax/idx` to `exp_vals_reg[94]`, 19 levels, skew −0.127 ns |

Reference: the engine before the fix was +0.067 ns with the hand-written block (above) and −0.357 ns with the agent's v2.3
block (FPGA Force's run at 79d949c, 71 failing endpoints, worst path loop counter to top-k enable). The top-k compare is no
longer on any worst path; the next ones are the FFN accumulator and the softmax index, both with 1.4 ns or more of slack.
Folders: `ln272/{a_default,a_alt,b_default,b_alt}` (`*_explore`: the placer-directive-only runs, same result as default).
Each holds the timing summary, worst path, utilisation (flat and hierarchical), power, clock utilisation and the clock
inspection (`*_clock_inspect.txt`). The (b) builds contain 0 clock primitives. The (a) builds contain one tool-inserted
buffer on the hand-written block's reset. A fourth run, `place_design -directive WLDrivenBlockPlacement` for (b), was
bit-identical to the default and its folder was not kept.

Block alone, v2.3, EPS_SHIFT 26 (`ln272/ln_alone_v23_e26/`, the `scripts/ln_power/` flow): 1,174 LUT, 2,365 FF, 5 DSP,
0 BRAM, 0 clock buffers; WNS +10.605 ns, WHS +0.100 ns; **2.53 mW active, 2.36 mW idle** (clock row 2.37 mW), 100% of design
nets annotated (7,814 of 7,814). The fallback on the same flow: 3.02 / 2.87 mW (table above). Acceptance:
`../ln_acceptance/v23/README.md`.
