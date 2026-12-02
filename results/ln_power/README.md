# Fallback LayerNorm on its own: area, timing and power, 2 Dec 2026

`rtl/decoder/layer_norm.sv` (the hand-written fallback for REQ-AGT-1, after D7, D11 and D12) built alone.
Vivado 2025.2, out-of-context post-route, xc7a100tcsg324-1, 20 ns. Scripts: `scripts/ln_power/` (run from
`build/ln_power`: `impl_power.tcl`, then `sim_netlist.sh`, then `power_saif.tcl`).

| Figure | Value |
|---|---|
| LUT / FF / DSP / BRAM | 2,032 / 3,050 / 5 / 0 (`ln_util.rpt`) |
| Setup / hold slack at 20 ns | +5.088 / +0.157 ns (`ln_timing.rpt`; alone, so better than inside the engine) |
| Latency | 262 clocks from the edge that samples start to the edge that raises valid (race-free bench) |

Power, dynamic, 50 MHz (tool estimates; switching activity from xsim of the routed netlist, 83% of nets matched;
the other 17% get Vivado's default toggle rate):

| Activity | Dynamic | Clock | Logic | Signals | DSP | Report |
|---|---|---|---|---|---|---|
| Active: one vector every 20,000 clocks (vectors 100..104) | 4.11 mW | 3.03 mW | 0.57 mW | 0.51 mW | 0.01 mW | `ln_power_active.rpt` |
| Idle: 10,000 clocks, no start | 3.97 mW | 2.96 mW | 0.47 mW | 0.54 mW | 0 | `ln_power_idle.rpt` |
| Vectorless | 18.78 mW | 3.11 mW | 5.67 mW | 7.67 mW | 2.34 mW | `ln_power_vectorless_uW.rpt` |

**What this shows.** About three quarters of the dynamic power is the clock reaching 3,050 flip-flops on every edge,
whether or not they are enabled. That alone is above the spec's targets (2 mW active, 0.2 mW idle). The ~1 mW of
logic and signal power is at the resolution of this method: idle shows as much as active, which points at the
unannotated 17% of nets (default toggle rate) rather than real activity. A first SAIF from RTL simulation matched
only 46% of nets and gave 12 mW active; it is not used.
