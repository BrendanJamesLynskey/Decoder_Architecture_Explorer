# LayerNorm block: sub-specification (REQ-AGT-1)

> **Superseded (2 Dec 2026).** This pack describes the v1 LayerNorm arithmetic. Defects D7 and D11 (see
> `docs/defect_log.md`) replaced it in `rtl/decoder/layer_norm.sv` with the exact-variance version, modelled by
> `model/golden.py` `layer_norm_v2`. The pack needs a v2 (spec, YAML, reference and vectors) before FPGA Force
> builds from it; `gen_vectors.py` now reads the new RTL, so its vectors no longer match `ref_model.py`.

Written and approved by a person on 1 Dec 2026, before implementation. Machine-readable version:
[spec.yaml](spec.yaml) (the two agree). Bit-exact reference: [ref_model.py](ref_model.py). Test vectors:
[vectors.hex](vectors.hex), from [gen_vectors.py](gen_vectors.py).

## Purpose

LayerNorm runs before attention and before the feed-forward network in each decoder layer, and once more before the
LM head. The existing block ([rtl/decoder/layer_norm.sv](../../rtl/decoder/layer_norm.sv)) is correct, but it limits
the engine to 30.5 MHz: the reciprocal square root (a lookup table plus one Newton-Raphson step) runs in a single
clock, 25 logic levels including 4 DSP48s. This block must be a drop-in replacement that meets 50 MHz and draws
almost no power when idle.

## Function (exact)

For a 64-element vector x, scale gamma and shift beta, all Q8.8 signed 16-bit:

1. mean = (sum of x, 32-bit) arithmetic-shifted right by 6, truncated to 16 bits.
2. c[i] = x[i] − mean, wrapped to 16 bits.
3. var = (sum of fp_mul(c[i], c[i]), 32-bit) shifted right by 6, truncated to 16 bits.
4. inv_std = fp_inv_sqrt(var + 1), with the 16-bit wrap on the addition.
5. y[i] = saturating add of fp_mul(gamma[i], fp_mul(c[i], inv_std)) and beta[i].

fp_mul(a, b) is the 32-bit signed product shifted right by 8 and truncated to 16 bits. fp_inv_sqrt is defined bit
for bit by `ref_model.fp_inv_sqrt`.

**Design constraint (labelled, not derived):** use the same 32-entry Q2.14 lookup table and one Newton-Raphson step,
so the result is bit-exact. Pipelining the calculation across clocks is allowed and expected.

## Interface (unchanged from the existing block)

| Port | Dir | Width | Meaning |
|---|---|---|---|
| clk | in | 1 | Clock, rising edge |
| rst_n | in | 1 | Asynchronous active-low reset |
| start | in | 1 | One-clock pulse; accepted only when idle |
| x_in, gamma, beta | in | 64 × 16 | Q8.8 vectors, held stable from start until valid |
| y_out | out | 64 × 16 | Result; holds from valid until the next valid |
| valid | out | 1 | One-clock pulse when y_out is complete |

**Latency:** at most 256 clocks, from the edge that samples start to the edge with valid high. The existing block
takes 196.

**Throughput:** a new start may follow on the clock after valid.

## Targets

| Item | Target |
|---|---|
| Clock | ≥ 50 MHz post-route on xc7a100tcsg324-1 (WNS ≥ 0 at 20 ns) |
| Resources | ≤ 2,500 LUT, ≤ 3,000 FF, ≤ 8 DSP48, 0 block RAM |
| Power, active | ≤ 2 mW dynamic for this block. Measured as a tool estimate with switching activity (SAIF), 50 MHz, one vector every 20,000 clocks (the engine's duty cycle) |
| Power, idle | ≤ 0.2 mW dynamic, with SAIF from 10,000 clocks with no start (compute only on events) |
| Also reported | The vectorless figure for the same netlist. The existing block is about 20 mW vectorless |

## Acceptance (decided in the LLM Token Engine repository)

1. All 2,020 vectors in vectors.hex are bit-exact.
2. 10,000 further random vectors are bit-exact against ref_model.py.
3. Latency, throughput, clock, resources and both power targets are met.
4. The block passes the engine's block-chain tests (LayerNorm → attention → residual, LayerNorm → FFN → residual)
   in place of the existing one.

**Traps worth knowing:** x − mean wraps to 16 bits before squaring; the rsqrt input is var + 1; the Newton-Raphson
intermediate keeps 15 bits; inputs are not latched.
