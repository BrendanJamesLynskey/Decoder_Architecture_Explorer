# spec/layer_norm: sub-specification pack for the pipelined LayerNorm (REQ-AGT-1)

> **Superseded (2 Dec 2026).** This pack describes the v1 LayerNorm arithmetic. Defects D7 and D11 (see
> `docs/defect_log.md`) replaced it in `rtl/decoder/layer_norm.sv` with the exact-variance version, modelled by
> `model/golden.py` `layer_norm_v2`. The pack needs a v2 (spec, YAML, reference and vectors) before FPGA Force
> builds from it; `gen_vectors.py` now reads the new RTL, so its vectors no longer match `ref_model.py`.

| File | Contents |
|---|---|
| spec.md | The specification in plain words |
| spec.yaml | The same, machine-readable (FPGA Force arith spec schema) |
| ref_model.py | Bit-exact Python reference; `python3 ref_model.py vectors.hex` checks a vector file |
| gen_vectors.py | Regenerates vectors.hex from the existing RTL (iverilog) and checks ref_model.py against it |
| vectors.hex | 2,020 vectors: x gamma beta y, 64 words each, hex |

Check, 1 Dec 2026: 2,020 vectors from rtl/decoder/layer_norm.sv, 0 mismatches against ref_model.py; existing block
latency 196 clocks.
