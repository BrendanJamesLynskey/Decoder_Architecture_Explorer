# REQ-AGT-1 acceptance of FPGA Force's LayerNorm block, candidate A3 (3 Dec 2026)

> **Later on 3 Dec 2026:** the owner's decision DEC-11 accepted A3, and its v2.1 version passed acceptance at both
> `EPS_SHIFT` values and replaced the fallback in the engine: `v21/README.md` (INV-10).

FPGA Force's design agent built the LayerNorm block from this repository's sub-specification (`spec/layer_norm/`, v2) in
several runs. FPGA Force handed over run A3 as its best passing block. Acceptance is decided here, by this repository's
own checks (`docs/verification_plan.md` section 9). The candidate's RTL stays with FPGA Force; the SHA-256 hashes of
the files checked are in `a3_rtl.sha256`. The candidate's own simulation stub was not used; the
spec's BUFGCE model was.

| Acceptance item (spec.yaml) | Result | Evidence |
|---|---|---|
| The spec's 2,026 vectors, bit-exact | 0 mismatches | `a3_spec_vectors.log` |
| This repository's 10,000 vectors (`scripts/ln_unit.py`, seed 1), bit-exact | 0 mismatches | `a3_ln_unit.log` |
| Latency ≤ 256 clocks, throughput one vector per ≤ 256 clocks | 247 clocks (fallback 262 on the same bench) | `a3_ln_unit.log`, `fallback_ln_unit.log` |
| 50 MHz post-route, xc7a100t, alone | WNS +10.553 ns, hold +0.037 ns | `../ln_power/candidate_a3/ln_timing.rpt` |
| Budget: ≤ 2,500 LUT, ≤ 3,000 FF, ≤ 8 DSP, 0 BRAM | 1,167 LUT, 2,365 FF, 5 DSP, 0 BRAM, one BUFGCE | `../ln_power/candidate_a3/ln_util.rpt` |
| Power, active ≤ 2 mW | **Not met: 2.50 mW** (fallback 3.02 mW) | `../ln_power/README.md` |
| Power, idle ≤ 0.2 mW | **Not met: 2.34 mW** (fallback 2.87 mW) | `../ln_power/README.md` |
| Engine benches with the block in place of the fallback | 0 mismatches: golden_vs_rtl seeds 1 to 4 (67 tokens) and seed 5 with an empty KV cache (19 tokens); engine_vs_rtl 6 tokens, and 12 tokens with the agent features | `a3_engine_benches.log` |

The engine benches ran in a scratch copy of this repository, with the candidate in place of `rtl/decoder/layer_norm.sv`.
The `#(.VEC_LEN(...))` overrides were removed from its three instances there, because the candidate has no `VEC_LEN`
parameter (see below). Everything else was the same as the CI regression.

## Result

A3 passes every item except the two power targets. It is faster than the fallback (247 against 262 clocks), smaller
(1,167 against 2,032 LUTs, 2,365 against 3,050 flip-flops), and draws less power (2.50 against 3.02 mW active, 2.34
against 2.87 mW idle). It is not adopted yet. Under the spec as approved, missing a power target means the block is
not accepted. The owner decides whether the power targets change (DEC-11 in `docs/decisions.yaml`).

## What the acceptance run found in this repository

- **The unit bench had a race** (reported by FPGA Force). `tb/decoder/tb_layer_norm.sv` drove start on the rising
  edge that samples it, and sent the first start straight after reset release. The fallback happened to tolerate both;
  4 of FPGA Force's 6 candidate blocks did not, although all their values were right. The bench now drives and reads
  on the falling edge and waits 10 clocks after reset. The fallback still passes with 262 clocks, as before.
- **The spec says nothing about readiness after reset.** A block that needs a few clocks after reset release (A3
  synchronises its reset) meets the spec as written. A clarification is proposed in DEC-11.
- **"Drop-in" was looser than intended.** The spec lists `VEC_LEN` as a parameter fixed at 64, and the engine
  instantiates the block with `#(.VEC_LEN(D_MODEL))`. A3 has no parameter, so it is not a literal drop-in. A one-line
  parameter, or removing the overrides, fixes it either way. The spec should say which; this is also in DEC-11.
- **The power figures of the fallback were overstated.** See the correction in `../ln_power/README.md` (4.11 to 3.02 mW
  active, 3.97 to 2.87 mW idle).
