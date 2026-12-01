# LLM Token Engine on an FPGA

A complete tiny decoder-only language model running in FPGA fabric: **token ID in, token ID out**. The embedding
lookup, decoder layers with KV cache, LM head and sampler all run on the chip. A soft RISC-V core sequences it, and a
host-side OpenAI-style API lets an agent call it. Target board: Nexys A7-100T (Artix-7 XC7A100T).

> **Status: work in progress.** The first step characterises the existing decoder block on the target part
> (resources, Fmax, cycles per token, estimated power). No board results yet.

## Measured results

First characterisation of one decoder layer on the target part: see [results/quickwin_2026-12-01.md](results/quickwin_2026-12-01.md). Each figure will name its start and end events, what lies on the path and how it was measured.

## Specification and verification

To be written before the build: requirements with an evidence table, a bit-exact golden model, a randomised token
soak against the golden model, and accuracy of the Q8.8 model against floating point.

## Layout

| Path | Contents |
|------|----------|
| `rtl/decoder/` | Decoder block RTL (pre-norm, KV cache, systolic array, PWL softmax, LayerNorm), Q8.8; see `PROVENANCE.md` |
| `tb/decoder/` | Streaming-decoder testbench, with a cycles-per-token counter |
| `scripts/run_stream_sim.sh` | iverilog run of the streaming testbench; prints cycles per token |
| `scripts/synth_impl_ooc.tcl` | Vivado out-of-context synthesis, place and route on xc7a100tcsg324-1 |
| `scripts/verify_behavioral.py` | Bit-accurate Python model of the decoder arithmetic |
| `results/` | Reports and logs |
| `docs/specification.md` | Requirements, acceptance criteria, verification methods and rationale (approved 1 Dec 2026) |
| `spec/layer_norm/` | Sub-specification pack for the agent-built pipelined LayerNorm (spec, YAML, bit-exact reference, vectors) |
| `docs/site_plan.md` | Plan for the project website: main page, one sub-page per variant, links to the explainer sites |
| `docs/verification_plan.md` | How each requirement is checked: golden model, levels, block chains, coverage, formal, mutation, CI, power method |

## Origin

The decoder RTL comes from [LLM_Transformer_Decoder_RTL](https://github.com/BrendanJamesLynskey/LLM_Transformer_Decoder_RTL)
(same author, MIT). This repository extends it into a full model on a board.

## License

MIT. See `LICENSE`.
