# Brief 271 candidates: this repository's unit bench (3 Dec 2026)

Two of the four clockings compared in INV-13 (`docs/decisions.yaml`), checked with this repository's hidden unit bench
(`scripts/ln_unit.py --rtl <dir> --v21 --eps-shift <n> --n 10000 --seed 1`, iverilog, the spec's BUFGCE model):

| Candidate | EPS_SHIFT 26 | EPS_SHIFT 30 | Latency | Logs |
|---|---|---|---|---|
| v2.2 as built by the design agent (BUFGCE, outputs on `clk`) | 0 mismatches in 10,000 | 0 mismatches in 10,000 | 247 clocks | `v22_ln_unit_eps26.log`, `v22_ln_unit_eps30.log` |
| Clock enables only (hand edit of the v2.2 block, not design-agent output) | 0 mismatches in 10,000 | 0 mismatches in 10,000 | 247 clocks | `varB_ln_unit_eps26.log`, `varB_ln_unit_eps30.log` |

Neither is accepted. The v2.2 block misses 50 MHz in the engine and draws more than the fallback (INV-13). The
enable-only block is not the design agent's output, so sub-specification v2.3 asks the agent for it (DEC-13). The
hand-written block stays in the engine.
