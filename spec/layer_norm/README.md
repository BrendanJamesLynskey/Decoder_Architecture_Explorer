# spec/layer_norm: sub-specification pack for the LayerNorm block (REQ-AGT-1), v2.3

> **v2.3, approved by the owner on 3 Dec 2026 (DEC-13):** clock enables only, no clock-buffer gating; power figures
> print their annotation coverage (at least 90%). v2.1 and v2.2 (3 Dec) added parameters, power against the fallback,
> outputs on `clk` and the whole engine's timing. See [spec.md](spec.md).

> **v2, approved by the owner on 2 Dec 2026.** Exact-variance arithmetic (after defects D7 and D11), the same
> targets as v1 (the agent's block must beat the hand-written fallback on latency and flip-flops), and BUFGCE clock
> gating allowed so that the power targets, which include the clock, can be met.
> The v1 pack is archived in [v1/](v1/) and must not be used to build a block.

| File | Contents |
|---|---|
| [spec.md](spec.md) | The specification in plain words, with the fallback block's measured figures |
| [spec.yaml](spec.yaml) | The same, machine-readable (FPGA Force arith spec schema) |
| [ref_model.py](ref_model.py) | Bit-exact Python reference, self-contained; `python3 ref_model.py vectors.hex` checks a vector file |
| [gen_vectors.py](gen_vectors.py) | Regenerates vectors.hex from the fallback RTL (iverilog) and checks ref_model.py against it |
| vectors.hex | 2,026 vectors: x gamma beta y, 64 words each, hex |
| [sim_models/BUFGCE.v](sim_models/BUFGCE.v) | Behavioural BUFGCE for iverilog benches (glitch-free: enable latched while the clock is low) |
| [v1/](v1/) | The superseded v1 pack (kept for history; `model/golden.py` still loads its package helpers) |

Checks, 2 Dec 2026: 2,026 vectors from `rtl/decoder/layer_norm.sv`, 0 mismatches against ref_model.py;
ref_model.py equals `model/golden.py` `layer_norm_v2` on the 10,000 hidden vectors of `scripts/ln_unit.py`;
fallback latency 262 clocks. Power and area of the fallback: `results/ln_power/`.
