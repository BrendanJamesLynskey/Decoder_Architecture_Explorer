# LayerNorm on its own: area, timing and power (fallback 2 Dec 2026, re-measured 3 Dec 2026; candidate A3 and its v2.1 version 3 Dec 2026)

The hand-written fallback for REQ-AGT-1 (after D7, D11 and D12; `rtl/decoder/layer_norm.sv`)
built alone, and FPGA Force's candidate block A3 built by the same scripts (`candidate_a3/`, sub-spec v2), then its
v2.1 version at both epsilon values (`candidate_a3_v21_eps26/`, `candidate_a3_v21_eps30/`). The v2.1 version is in
`rtl/decoder/agent_ln/`, not in the engine (INV-12, DEC-12). Vivado 2026.1 gives the same area and power for all three
(`../vivado_2026_1/README.md`).
Vivado 2025.2, out-of-context post-route, xc7a100tcsg324-1, 20 ns. Scripts: `scripts/ln_power/` (run from
`build/ln_power`: `impl_power.tcl`, then `sim_netlist.sh`, then `power_saif.tcl`; a candidate sets `LN_FILES` and
`LN_OUT`).

| Figure | Fallback | Candidate A3 |
|---|---|---|
| LUT / FF / DSP / BRAM | 2,032 / 3,050 / 5 / 0 (`ln_util.rpt`) | 1,167 / 2,365 / 5 / 0, plus one BUFGCE (`candidate_a3/ln_util.rpt`) |
| Setup / hold slack at 20 ns | +5.088 / +0.157 ns (`ln_timing.rpt`) | +10.553 / +0.037 ns (`candidate_a3/ln_timing.rpt`) |
| Latency | 262 clocks | 247 clocks |

Latency is from the edge that samples start to the edge that raises valid, measured by `scripts/ln_unit.py` (race-free
bench, 10,000 vectors).

Power of the fallback, dynamic, 50 MHz (tool estimates; switching activity from xsim of the routed netlist, every
design net annotated: 9,823 of 9,823):

| Activity | Dynamic | Clock | Logic | Signals | DSP | Report |
|---|---|---|---|---|---|---|
| Active: one vector every 20,000 clocks (vectors 100..104) | 3.02 mW | 2.88 mW | 0.06 mW | 0.08 mW | 0.01 mW | `ln_power_active.rpt` |
| Idle: 10,000 clocks, no start | 2.87 mW | 2.87 mW | 0.00 mW | 0.00 mW | 0 | `ln_power_idle.rpt` |
| Vectorless | 18.78 mW | 3.11 mW | 5.67 mW | 7.67 mW | 2.34 mW | `ln_power_vectorless_uW.rpt` |

Power of candidate A3, same method (7,807 of 7,807 design nets annotated):

| Activity (candidate A3) | Dynamic | Clock | Logic | Signals | DSP | Report |
|---|---|---|---|---|---|---|
| Active | 2.50 mW | 2.34 mW | 0.06 mW | 0.07 mW | 0.03 mW | `candidate_a3/ln_power_active.rpt` |
| Idle | 2.34 mW | 2.34 mW | 0.00 mW | 0.00 mW | 0 | `candidate_a3/ln_power_idle.rpt` |
| Vectorless | 12.53 mW | 2.40 mW | 3.77 mW | 3.40 mW | 2.95 mW | `candidate_a3/ln_power_vectorless_uW.rpt` |

Power of A3 at sub-spec v2.1, the engine's block, same method (`LN_GENERICS="EPS_SHIFT=<n>"`; every design net
annotated: 7,807 of 7,807 at 26, 7,802 of 7,802 at 30):

| A3 v2.1 | LUT / FF / DSP | Setup / hold slack | Active | Idle | Reports |
|---|---|---|---|---|---|
| EPS_SHIFT 26 (Q8.8 engine) | 1,167 / 2,365 / 5 | +10.553 / +0.037 ns | 2.50 mW (clock 2.34) | 2.34 mW (clock 2.34) | `candidate_a3_v21_eps26/` |
| EPS_SHIFT 30 (INT8 engine) | 1,168 / 2,365 / 5 | +8.584 / +0.032 ns | 2.52 mW (clock 2.36) | 2.35 mW (clock 2.35) | `candidate_a3_v21_eps30/` |

At 26 the build and its power are the same as A3's. Both are below the fallback (3.02 / 2.87 mW), the criterion of
DEC-11.

**What this shows.** Almost all of the dynamic power is the clock: 2.88 of 3.02 mW for the fallback, 2.34 of 2.50 mW
for A3. Logic, signals and DSPs together draw about 0.15 mW at the engine's duty cycle. A3's clock figure is lower
because it has 685 fewer flip-flops, not because of its clock gate. A3 stops its clock with a BUFGCE while idle, but the
estimate still charges the full clock to the idle run. FPGA Force reported the same in a small demonstration:
`report_power` gives no credit for a BUFGCE held off, while an ordinary clock enable is credited. That demonstration
was not repeated here. Neither block meets the spec's targets (2 mW active, 0.2 mW idle), and the idle target cannot
be shown by this tool estimate for a BUFGCE-gated block at all; DEC-11 in `docs/decisions.yaml` puts the choice to the
owner.

**Correction, 3 Dec 2026.** The first measurement of the fallback (2 Dec) annotated only 83% of nets and gave 4.11 mW
active and 3.97 mW idle. The other 17% were nets whose names xsim writes with a doubled escape, such as
`\\FSM_sequential_state\[0\]_i_1_n_0\`, which `read_saif` does not match, so Vivado gave them its default toggle rate.
FPGA Force found the cause in its own evaluation. `scripts/ln_power/fix_saif.py` now rewrites those names (7,945 in
the fallback's files), and every design net is annotated. The unannotated nets had added about 1.1 mW. A still earlier
SAIF from RTL simulation matched only 46% of nets and gave 12 mW active; it is not used. Simulation nets with no
counterpart in the design are listed in `ln_saif_*_unmatched.txt`.
