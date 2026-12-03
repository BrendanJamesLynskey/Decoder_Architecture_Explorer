# LayerNorm block: sub-specification v2.2 (REQ-AGT-1)

> **Status: v2.2, approved by the owner on 3 Dec 2026** (v2.1 and v2.2: 3 Dec 2026; v2: 2 Dec 2026). The v1 targets stand, so the agent's block has
> to beat the hand-written block on latency and flip-flops; clock gating with a BUFGCE is allowed. v2.1 adds two
> parameters (VEC_LEN, EPS_SHIFT), states readiness after reset, and judges power against the fallback in the same flow,
> with the absolute power targets moved to the board (DEC-10, DEC-11 in `docs/decisions.yaml`). v2.2 makes `y_out`
> and `valid` registers on the free-running `clk`, and adds the whole engine's timing to acceptance (DEC-12). v1 is archived in
> [v1/](v1/); it described arithmetic that defects D7 and D11 showed to be wrong (`docs/defect_log.md`).

Machine-readable version: [spec.yaml](spec.yaml) (the two agree). Bit-exact reference: [ref_model.py](ref_model.py).
Test vectors: [vectors.hex](vectors.hex), from [gen_vectors.py](gen_vectors.py).

## Purpose

LayerNorm runs before attention and before the feed-forward network in each decoder layer, and once more before the
LM head: five times per token. The block in [rtl/decoder/layer_norm.sv](../../rtl/decoder/layer_norm.sv) is the
hand-written fallback. It is exact and meets 50 MHz inside the engine, but it takes 262 clocks and 3,050 flip-flops.
This block must be a drop-in replacement that is faster and smaller, meets 50 MHz and draws almost no power when idle.

## Function (exact)

For a 64-element vector x, scale gamma and shift beta, all Q8.8 signed 16-bit. Every step is exact integer arithmetic;
`>>` is an arithmetic (floor) shift.

1. S = sum of x[i], exact (fits 22 bits signed).
2. c[i] = 64·x[i] − S, exact (24 bits signed). This is 2^14 × (x[i] − mean) without any rounding.
3. V = sum of c[i]², exact (53 bits unsigned). This is 2^34 × variance.
4. r = floor(sqrt(V + 2^E)), E = EPS_SHIFT. E = 26 is epsilon = 1/256 in these units (the Q8.8 engine); E = 30 is the
   INT8 engine, whose residual stream is carried 4 times larger (DEC-10). r ≥ 2^13 (27 bits) for either value.
5. inv = floor(2^33 / r) (at most 2^20, 21 bits).
6. z[i] = sat16((c[i]·inv + 2^21) >> 22): the normalised value in Q8.8, rounded half up.
7. y[i] = sat_add16(sat16((gamma[i]·z[i] + 128) >> 8), beta[i]).

sat16 clamps to −32768..32767; sat_add16 is a 16-bit saturating add. `ref_model.layer_norm` is the definition bit for
bit; it equals `model/golden.py` `layer_norm_v2`, the engine's specification.

**No design constraint on how the square root and division are done.** Any method is allowed if the result is
exactly the floor values above (the fallback uses a bit-serial square root and a restoring divide; a digit-by-digit
method with more bits per clock, a table-seeded Newton step with an exact correction, or a pipelined unit are all
allowed).

## Interface (unchanged)

| Port | Dir | Width | Meaning |
|---|---|---|---|
| clk | in | 1 | Clock, rising edge |
| rst_n | in | 1 | Asynchronous active-low reset |
| start | in | 1 | One-clock pulse; accepted only when idle, ignored while busy |
| x_in, gamma, beta | in | 64 × 16 | Q8.8 vectors, packed [63:0][15:0]; the caller holds them stable from start until valid, so the block may read them at any time in between |
| y_out | out | 64 × 16 | Result; holds from valid until the next valid |
| valid | out | 1 | One-clock pulse when y_out is complete |

**Parameters (v2.1):** `parameter int VEC_LEN = 64` (only 64 is legal; the engine instantiates the block with
`#(.VEC_LEN(D_MODEL))`) and `parameter int EPS_SHIFT = 26` (26 or 30, step 4). Test vectors for 30:
[vectors_eps30.hex](vectors_eps30.hex) (the inputs of vectors.hex, outputs from `ref_model.layer_norm(..., 30)`;
[gen_vectors_eps30.py](gen_vectors_eps30.py)).

**After reset (v2.1):** the block accepts `start` from the 10th rising edge of `clk` after `rst_n` goes high, and does
not raise `valid` before its first start. (A block may synchronise its reset release; this bounds how long it takes.)

**Latency:** at most 256 clocks, counted from the rising edge that samples start = 1 to the rising edge after which
valid = 1. The fallback takes 262 (measured with a bench that drives start on the falling edge).

**Throughput:** a new start may follow on the clock after valid.

## Targets

| Item | Target | Fallback block (measured) | Candidate A3 (measured 3 Dec 2026) |
|---|---|---|---|
| Clock | ≥ 50 MHz post-route on xc7a100tcsg324-1 (WNS ≥ 0 at 20 ns) | WNS +5.088 ns alone (about 66 MHz) | WNS +10.553 ns alone |
| Latency | ≤ 256 clocks | **262** | 247 |
| Resources | ≤ 2,500 LUT, ≤ 3,000 FF, ≤ 8 DSP48, 0 block RAM | 2,032 LUT, **3,050 FF**, 5 DSP, 0 BRAM | 1,167 LUT, 2,365 FF, 5 DSP, 0 BRAM |
| Power, active | Below the fallback in the same flow (v2.1); the board goal is ≤ 2 mW dynamic for this block: tool estimate with switching activity (SAIF), 50 MHz, one vector every 20,000 clocks (the engine's duty cycle) | **3.02 mW** (clock 2.88 mW) | **2.50 mW** (clock 2.34 mW) |
| Power, idle | Below the fallback in the same flow (v2.1); the board goal is ≤ 0.2 mW dynamic, with SAIF from 10,000 clocks with no start (compute only on events) | **2.87 mW** (clock 2.87 mW) | **2.34 mW** (clock 2.34 mW) |
| Also reported | The vectorless figure for the same netlist | 18.78 mW | 12.53 mW |

Bold: a missed target, or for power a missed board goal (the v2.1 acceptance compares against the fallback). Details and method: `results/ln_power/README.md`; acceptance of A3: `results/ln_acceptance/README.md`. The fallback's power figures were corrected on 3 Dec 2026, when every net was annotated (first figures 4.11 and 3.97 mW, from 83% of nets). The activity benches are in `scripts/ln_power/` (xsim SAIF; the active run uses vectors 100 to 104 of vectors.hex).

## Clock gating (decided by the owner, 2 Dec 2026)

The fallback's clock alone costs about 3 mW (the clock reaches all 3,050 flip-flops on every edge, enabled or not),
above both power targets. The owner chose to allow clock gating with a **BUFGCE**, the 7-series global clock buffer
with a clock enable, which is AMD's supported way to stop a clock. The power figures include the clock. Vivado's
estimate does not credit a BUFGCE held off (the acceptance of A3, 3 Dec 2026), so the saving from gating shows only
on the board; that is why v2.1 moves the absolute power goals to the board measurement (REQ-PWR-5).

- The block may instantiate **one BUFGCE** on `clk` and run its datapath from the gated output. No LUT-gated, divided
  or derived clocks.
- `start` arrives on the free-running `clk` and must be caught while the gated clock is stopped: the logic that
  samples it, and the BUFGCE enable, run from `clk`. The latency rule is unchanged (counted on `clk`).
- `valid` and `y_out` must be correct on `clk`: `valid` is a one-clock pulse in the `clk` domain, and `y_out` holds
  while the gated clock is stopped.
- **v2.2:** `y_out` and `valid` are driven directly by flip-flops clocked by the free-running `clk` (not the gated
  clock), with no logic between those flip-flops and the ports. Reason (INV-12): in a real design the BUFGCE sits behind
  the global buffer of `clk`, so the gated clock arrives about 2 ns later than `clk`. A path from a gated-clock register
  into the engine loses that time, and with A3 v2.1 in the engine the engine missed 50 MHz on Vivado 2026.1 (worst
  slack −0.125 ns from `y_out` into the top-k sampler). The registers may take a clock enable; they count in the
  budget and the latency.
- Simulation: [sim_models/BUFGCE.v](sim_models/BUFGCE.v) is a behavioural model for iverilog (this repository's
  benches); xsim and Vivado use the UNISIM primitive.
- The block's power is reported with its BUFGCE included (same flow, `scripts/ln_power/`).

## Acceptance (decided in this repository)

1. All 2,026 vectors in vectors.hex (EPS_SHIFT 26) and vectors_eps30.hex (EPS_SHIFT 30) are bit-exact.
2. The 10,000 vectors of `scripts/ln_unit.py` (seed 1) are bit-exact at both EPS_SHIFT values (hidden from the agent:
   run by this repository).
3. Latency, throughput, clock and resources meet their targets; active and idle power are below the fallback's,
   measured in the same flow (`scripts/ln_power/`, every net annotated).
4. In place of the fallback, the engine still passes `scripts/golden_vs_rtl.py` and `scripts/engine_vs_rtl.py`.
5. **v2.2:** in place of the fallback, the whole engine meets 50 MHz, setup and hold: Vivado 2026.1, out of context
   with the global buffer on `clk` modelled (`OOC_CLK_SRC=BUFGCTRL_X0Y16 ... scripts/synth_impl_ooc_top.tcl`).

If the agent's block misses a target, the fallback stays in the engine and REQ-AGT-1 is reported as not met, with the
agent's figures.

## Traps worth knowing

- S and c[i] are exact: nothing is shifted or truncated before squaring (v1 wrapped x − mean to 16 bits: D7).
- V needs 53 bits; squaring 16-bit centred values loses the small variances of real activations (D11).
- The square root and the division are floors, not rounded; the only rounding is the + 2^21 in step 6 and + 128 in
  step 7, both before an arithmetic (floor) shift, so negative values round half up as well.
- z saturates before the gamma multiply, and the gamma product saturates before the beta add.
- All-equal inputs give c = 0, so z = 0 and y = beta (saturated), whatever gamma is.
- valid is a single-clock pulse (the fallback held it for two clocks until 2 Dec 2026: D12).
