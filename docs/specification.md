# Decoder Architecture Explorer specification: requirements, verification and status

> **Specified and approved before implementation, 1 Dec 2026.** The targets proposed in the draft were
> accepted as written. A target that proves infeasible is revised only through the change record at the end of this
> document, which keeps the original target, the new one, the reason and the evidence. A failed result is never
> relabelled as a pass. Requirements marked *(SHOULD, stretch)* or *(SHOULD, later)* are stretch goals; all others are
> core requirements. Requirements marked *(provisional)* are proposed and wait for the owner's confirmation before
> work starts on them.

This project explores autoregressive LLM transformer decoder architectures in hardware. The popular options
(attention variants, position schemes, normalisation, FFN types, softmax methods, number formats, decoding) are
each implemented as RTL. Each is verified against a bit-exact model and tested on an FPGA board, and the resulting
performance, power and area (PPA) build a trade-off space.

**The backbone** is the LLM Token Engine: a small decoder-only model running entirely in the fabric of an Artix-7
XC7A100T (Nexys A7-100T).
- **The engine:** a token ID goes in and the next token ID comes out. Embedding lookup, decoder layers, KV cache,
  LM head and sampler are all on chip.
- **Around it:** a soft RISC-V core (BRV32P) sequences the engine. An OpenAI-style API on the host lets an agent
  call it.
- **Its role:** it is the baseline every variant is measured against and the integration target variants plug into.

Blocks too large for the Nexys A7 are tested on an AWS F2 FPGA instance.

**How the work is divided.** The human work is specification, verification and validation. People write and
approve the requirements and the verification plan in this document, and review the evidence against each requirement
(verification: does the work meet its specification). They also validate: that the requirements serve the goals,
including any requirement an agent drafts, checked before each round of building; and that the checks themselves are
the right ones, so that a passing test, proof or measurement counts only if it covers what the engine is for. The
process is iterative, not a waterfall: specify, build, verify and validate in short rounds, and each round's evidence
sharpens the requirements and the checks for the next. Agents write RTL, benches and scripts under those requirements,
and one block (REQ-AGT-1) is produced by an FPGA design agent from its own sub-specification. The traceability table
records which check, run by what, backs each requirement.

**Primary goals, in order:**
1. Correct, measured token-in/token-out inference on the board (the backbone).
2. A like-for-like PPA comparison of decoder architecture options, each verified and tested on hardware.
3. **Low energy per token**, with idle power near the device floor.
4. Verification strong enough that every published number is reproducible from this repository.

**Status words:**
- **Met:** a measurement, proof or CI job in this repository backs it.
- **Partly met:** met in part, or checked to a bound; the gap is stated.
- **Not met:** the design does not meet it today.
- **Pending:** specified, not built or not run.

**Verification methods** (the M column): **T** test, **A** analysis, **I** inspection, **D** demonstration.

**Every power or energy figure states its method:**
- *vectorless tool estimate*, or
- *tool estimate with switching activity* (SAIF from a token-generation simulation), or
- *board measurement*.

It also states the clock, number of layers and positions. Estimates are always labelled as estimates.

## Architecture catalogue

| ID | Requirement | Acceptance criterion | M | Status |
|---|---|---|---|---|
| REQ-ARCH-1 | The catalogue of decoder options is implemented in RTL as tier-B components. At least 8 meet REQ-ARCH-2 to REQ-ARCH-4 (core); all of them is the stretch goal. Tier-B list: MHA (baseline), MQA, GQA, multi-head latent attention, sliding-window attention; learned positions (baseline), RoPE; LayerNorm (agent-built), RMSNorm; ReLU FFN (baseline), SwiGLU; PWL softmax (baseline), online/streaming softmax; precision variants Q8.8, INT8 with scales, INT4 weights, INT8/INT4 KV cache; greedy/top-k sampler (baseline). Innovative architectures, tier B: multi-head latent attention with decoupled RoPE; mixture of experts with shared and fine-grained routed experts and a top-k router; multi-token prediction heads with self-speculative decoding; sparse attention with an indexer and top-k token selection. Tier A (GPU quality + modelled cost only, REQ-ALG-1): linear attention and gated-DeltaNet hybrids, Mamba/SSM blocks, looped or recursive blocks, encoder-only prefill, ALiBi, GELU, FP8/MX, draft-model speculative decoding; any of these may be promoted to tier B. At this model size, quality differences between architectures are small; cost trends are the primary evidence and quality is reported with its seed spread. | A catalogue table in the repo lists each component's tier and its evidence for REQ-ARCH-2..4; at least 8 rows complete. | I | Pending |
| REQ-ARCH-2 | Each tier-B component has a bit-exact Python model, a unit bench and functional coverage. | Directed cases plus at least 10,000 random vectors bit-exact; coverage report; in CI. | T | Pending |
| REQ-ARCH-3 | Each tier-B component is tested on an FPGA board through the on-board harness (REQ-VER-5), at its design clock. Components too large for the Nexys A7 are tested on an AWS F2 instance. | Zero mismatches on its golden-vector set on the board; log with the bitstream or AFI identifier. | T | Pending |
| REQ-ARCH-4 | Each tier-B component has PPA figures from the same flow: Vivado out-of-context post-route LUT, FF, BRAM and DSP; Fmax; energy per operation from switching activity at a stated clock and duty cycle; the vectorless figure alongside. | A PPA table row per component, read by the site from a data file. | A | Pending |
| REQ-ARCH-5 | *(SHOULD, stretch)* Interface-compatible variants swap into the token engine, and engine-level cycles and energy per token are reported for each swap. | Engine-level REQ-ACC-1 run (with that variant's golden model) and REQ-PWR-1 figure per swapped variant. | T | Pending |
| REQ-ARCH-6 | *(SHOULD)* Components or full engines too large for the Nexys A7 are built and tested on AWS F2 (VU47P with HBM). That includes larger model configurations, such as an open ~15M-parameter model with weights in HBM. | AFI build record, on-instance harness log with zero mismatches, and cycle counts. | T | Pending |

## Model

| ID | Requirement | Acceptance criterion | M | Status |
|---|---|---|---|---|
| REQ-MOD-1 | The model is a pre-norm decoder-only transformer. Dimensions: 2 layers, d_model 64, 4 heads of 16, FFN 256 with ReLU, context 128, vocabulary 512 (byte-pair encoding), tied input/output embedding. | The trained model's configuration file and the RTL package parameters match these values. | I | Pending |
| REQ-MOD-2 | The model is trained on TinyStories, then fine-tuned with quantisation in the loop for Q8.8 weights and activations. | The training script and the float and Q8.8 checkpoints are in the repo with their hashes; one command reproduces training from a fixed seed. | I | Pending |
| REQ-MOD-3 | Weights live in block RAM and load at run time; they are not synthesised as constants. | Loading a second, different weight set without rebuilding changes the outputs to that set's golden outputs (REQ-ACC-1 run on both sets). | T | Pending |

## Function: token in, token out

| ID | Requirement | Acceptance criterion | M | Status |
|---|---|---|---|---|
| REQ-FUN-1 | Given a token ID and a position, the engine returns the next token ID. Embedding, every layer, the KV cache, the LM head and the sampler all run in the fabric. | The integration bench drives only token IDs and reads only token IDs and status; no embedding or logits cross the interface. | T | Pending |
| REQ-FUN-2 | The sampler supports greedy (argmax) and top-k (k from 1 to 8) with an on-chip pseudo-random source. A seed register makes it deterministic. | For 1,000 random (prompt, k, seed) cases, the sampled tokens equal the golden model's. | T | Pending |
| REQ-FUN-3 | A prompt is processed token by token (prefill), filling the KV cache, then generation continues. Positions 0 to 127 are supported. At 128 the engine raises a context-full status and accepts no further tokens. | Bench covers positions 0, 1, 63, 126, 127 and the attempted 128th token; status and refusal checked. | T | Pending |
| REQ-FUN-4 | A sequence reset clears the position counter so a new prompt starts at position 0. Old KV entries are never read by the new sequence. | Two different prompts run back to back give the same tokens as each run alone. | T | Pending |
| REQ-FUN-5 | *(added 2 Dec 2026, after the engine was built)* A token mask constrains decoding: a 512-bit allow register (all tokens allowed after reset) limits greedy and top-k to allowed tokens; with fewer than k allowed, top-k samples among those. Rows of the LM head for masked tokens are skipped. A token request with an empty mask is refused with no state change. | Random bench with tight masks (1 to 12 tokens, often fewer than k), half-full masks, an empty mask and allow-all, mixed with greedy, top-k, prefill, seeds and resets: every output, logit of an allowed token, top-k candidate, probability and draw equals the golden model's; the empty mask is refused. | T | Met in simulation (80 tokens, 0 mismatches, `results/agent_features_engine_vs_rtl_2026-12-02.log`; in CI) |
| REQ-FUN-6 | *(added 2 Dec 2026, after the engine was built)* A prefill mode runs a prompt token through the embedding and both layers (filling the KV caches) and skips the final LayerNorm, LM head and sampler. The random state is untouched. | Same bench: the embedding and both layer outputs of every prefill token, and every later token, equal the golden model's; the golden model shows prefill gives the same next token and logits as full steps. | T | Met in simulation (same run, 2 Dec: 86,156 cycles at position 0 against 119,701 for a full token; 4 Dec with the agent-built LayerNorm: 86,096 against 119,626, R2 simulation, `results/agent_features_2026-12-04.md`) |
| REQ-FUN-7 | *(SHOULD, stretch, provisional)* A sequence can be parked and resumed. Its KV caches, position and random state are saved to memory outside the engine over the register interface, another sequence runs, and the saved state is restored so the first sequence continues where it stopped. This models an agent session waiting for a tool result while the engine serves another. | Bench: sequence A runs to position p (p = 1, 63, 127), is parked; sequence B runs; A is restored and continues. Every later token and logit of A equals the golden model's uninterrupted run. Cycles and energy (tool estimate with switching activity) per park and per restore are reported against re-running prefill for the same p tokens. | T | Pending |
| REQ-FUN-8 | *(SHOULD, stretch, provisional)* A shared prompt prefix is reused. A saved snapshot of the KV caches after a common prefix (for example a system prompt and tool definitions) starts several sequences without processing the prefix again, and a later turn of a sequence appends only its new tokens to the retained caches. | Bench: at least 3 sequences started from one prefix snapshot, each with a different continuation, and a 3-turn sequence that appends each turn: every token and logit equals the golden model's run over the full text. Time to first generated token with the snapshot is reported against full prefill, for prefixes of 16, 64 and 120 tokens. | T | Pending |

## Accuracy and bit-exactness

| ID | Requirement | Acceptance criterion | M | Status |
|---|---|---|---|---|
| REQ-ACC-1 | The RTL is bit-exact to the Python Q8.8 golden model. | In simulation, 1,000 randomised prompts run to position 127. Every sampled token and every final-layer logit equals the golden model's (zero mismatches). | T | Pending |
| REQ-ACC-2 | The board is bit-exact to the golden model. | Board soak of at least 10,000 prompts with zero token mismatches; log and bitstream hash in `doc/board_evidence/`. | T | Pending |
| REQ-ACC-3 | Q8.8 quantisation keeps the float model's behaviour. | On 2,000 held-out TinyStories positions: Q8.8 greedy next token equals the float model's at least 95% of the time , and perplexity rises by at most 10% . | A | Met in the golden engine, small margin (qat_s1: 95.7% agreement, +0.2% perplexity on 8,192 held-out positions, 2 Dec; results/accuracy_2026-12-02.md) |

## Performance

| ID | Requirement | Acceptance criterion | M | Status |
|---|---|---|---|---|
| REQ-PERF-1 | The engine with BRV32P closes timing at 50 MHz on xc7a100tcsg324-1. | Post-route worst negative slack ≥ 0 at 20 ns, full board build. | T | Pending: whole engine alone meets 50 MHz out of context (WNS +0.070 ns, 2 Dec; +0.201 ns with the token mask and prefill mode); full board build with BRV32P still to do |
| REQ-PERF-2 | Single-sequence decode costs at most 100,000 cycles per token . This covers both layers, LM head and sampler, from token-in accepted to token-out valid. | Hardware cycle counter, positions 0 and 127, reported separately; at 50 MHz this is ≥ 500 tokens/s. | T | Not met (whole engine: 119,626 cycles at position 0, about 158,000 at 127, simulation, 4 Dec with the agent-built LayerNorm, 119,701 before; LM head 32,768 of them) |
| REQ-PERF-3 | *(SHOULD, stretch)* Four sequences decode concurrently, sharing the engine, each with its own KV cache. | Aggregate tokens/s ≥ 3× single-sequence , and per-sequence time per token ≤ 1.5× single-sequence . | T | Pending |
| REQ-PERF-4 | Hardware counters give cycles per stage (embedding, each layer's attention and FFN, LM head, sampler), readable over the register interface. | Counter totals equal the end-to-end cycle count in the bench to within 0 cycles. | T | Pending |

## Power and energy

| ID | Requirement | Acceptance criterion | M | Status |
|---|---|---|---|---|
| REQ-PWR-1 | Energy per token is reported as on-chip power × time per token, at a stated clock. On-chip power comes from Vivado with switching activity (SAIF) from a token-generation simulation of the routed design. | Report and SAIF for 128-token generation at 50 MHz are in the repo; the figure is labelled "tool estimate with switching activity". | A | Pending (vectorless only: 0.306 W, one layer, 1 Dec) |
| REQ-PWR-2 | Energy per token is at most 0.40 mJ , 2 layers at 50 MHz, averaged over positions 0 to 127. | REQ-PWR-1 figure ≤ 0.40 mJ/token. | A | Pending |
| REQ-PWR-3 | Compute only on events: idle units draw no dynamic power. With no token in flight, the engine's dynamic power is at most 10% of its dynamic power while decoding . | SAIF of a 10,000-cycle idle window vs a decoding window, same routed design. | A | Pending |
| REQ-PWR-4 | Each low-power technique is measured as an A/B change in energy per token, and kept only if REQ-ACC-1 still passes. Techniques: block-RAM enables only on reads, clock enables on idle units, clock gating with a BUFGCE (no LUT-gated clocks; owner, 2 Dec 2026), DSP48 pipeline registers, skipping FFN multiplies for zero ReLU outputs. | A table of energy per token, LUT, FF and Fmax with and without each technique, from REQ-PWR-1 runs. | A | Pending |
| REQ-PWR-5 | *(SHOULD, later)* Whole-board energy per token is measured above idle with a USB power meter. | Decoding vs idle energy-counter readings over at least 60 minutes each, divided by tokens generated; method and meter named. | D | Pending (no meter yet) |
| REQ-PWR-6 | Every power or energy figure states its method, clock, layers and position range. | Inspection of README, site and results files; the site build fails on an unlabelled power number. | I | Pending |
| REQ-PWR-7 | *(SHOULD, stretch)* The engine is also estimated as an ASIC on open process kits: sky130 (130 nm) and ASAP7 (7 nm, predictive). Logic area, timing and energy per token come from Yosys and OpenSTA with switching activity from the token simulations. Weight and KV memories are modelled as SRAM macros (OpenRAM on sky130, fake-RAM on ASAP7). Logic and memory energy are reported separately. | Reports per kit and corner in the repo; every figure labelled "tool estimate, <kit>, <corner>, with switching activity", post-synthesis. | A | Pending |
| REQ-PWR-8 | *(SHOULD, stretch, provisional)* Energy and time are reported per agent task as well as per token. A scripted multi-turn task (at least 5 turns, with tool results and idle gaps of stated lengths) runs on the engine, and its total energy and elapsed time are split into prefill, decode, idle and park/restore. | Report in the repo: the task script, per-phase cycles from the hardware counters, and energy per phase as a tool estimate with switching activity at 50 MHz (board measurement once REQ-PWR-5 is available); the idle share of the task's energy is stated. | A | Pending |

## Resources and build

| ID | Requirement | Acceptance criterion | M | Status |
|---|---|---|---|---|
| REQ-RES-1 | Engine plus BRV32P fit the XC7A100T with margin. | Full build: LUT ≤ 80%, block RAM ≤ 85%, DSP ≤ 50% . | T | Pending (engine alone, out of context, 2 Dec: 46.3% LUT, 62.6% BRAM, 13.3% DSP, 49.2% FF with the token mask and prefill mode; BRV32P still to add) |
| REQ-RES-2 | Builds are reproducible from scripts with pinned tool versions. | One script runs synthesis, implementation and reports from a clean clone; Vivado version and part recorded in each report. | I | Partly met (out-of-context script, 1 Dec) |

## Interfaces

| ID | Requirement | Acceptance criterion | M | Status |
|---|---|---|---|---|
| REQ-IF-1 | The engine sits behind a register-map wrapper on BRV32P's extension bus (`x_slot`, `x_addr[7:0]`, `x_rd`, `x_wr`, `x_wdata[31:0]`, `x_rdata[31:0]`). Registers: control/status, token in/out, position, seed, k, weight-load window, counters. | Register map section in this document; a cocotb bench of the wrapper covers every register and every status bit. | T | Pending |
| REQ-IF-2 | Weights load over the BRV32P loader's framed UART protocol (0xC3 frames, CRC-16) at 921,600 baud. The full model loads in at most 10 s. | Timed load of the full weight set on the board. | T | Pending |
| REQ-IF-3 | Loaded weights are checked. | A CRC-32 over each weight memory, read through the register map, equals the host's CRC of the file. | T | Pending |
| REQ-IF-4 | Every output's latency is stated from a named input event. | Interface table lists, per output, the triggering input event and the cycle count or bound. | I | Pending |

## API and agents

| ID | Requirement | Acceptance criterion | M | Status |
|---|---|---|---|---|
| REQ-API-1 | A host shim serves an OpenAI-compatible `/v1/completions` endpoint backed by the board. Inputs: prompt, `max_tokens`, `top_k`, `seed`. Outputs: text, token usage and per-token hardware cycle counts. | API tests against the board and against the golden model give identical text for the same seed. | T | Pending |
| REQ-API-2 | An agent loop drives the board through REQ-API-1 for a scripted multi-step task. | Recorded trace (requests, responses, cycles, wall time) in the repo; replay reproduces it. | D | Pending |

## Verification and the agentic flow

| ID | Requirement | Acceptance criterion | M | Status |
|---|---|---|---|---|
| REQ-VER-1 | The verification plan is written and approved before the RTL it covers. Each block has a unit bench against the golden model. The integration bench runs randomised constrained prompts. | Coverage report: all positions 0-127, every k value, context-full, reset mid-sequence, back-to-back tokens. | T | Pending |
| REQ-VER-2 | Formal properties hold on the control logic. KV-cache addresses stay in bound; sampler output < 512; the token handshake follows its protocol; no weight-memory write during inference. | Properties proved, unbounded or to a stated depth, with the tool and depth recorded. | A | Pending |
| REQ-VER-3 | The regression catches injected faults. | At least 20 RTL mutants , each detected by the regression. | T | Pending |
| REQ-VER-4 | Lint, unit and integration regressions run in CI on every push. | GitHub Actions job green at the commit each result quotes. | T | Pending |
| REQ-VER-5 | A synthesisable on-board test harness (the same approach as BRV32P's in-FPGA test harness) runs any single block (LayerNorm, attention, FFN, LM head, sampler, KV cache) against golden vectors stored in block RAM. It runs at the design clock and reports pass/fail, mismatches and cycles over UART. | Every block passes its golden-vector set on the board, with log and bitstream hash in `doc/board_evidence/`. | T | Pending |
| REQ-VER-6 | The same harness runs chains of blocks (for example LayerNorm → attention → residual, or a full layer → LM head → sampler) to check the interfaces and interactions between them. | Each listed chain passes its golden-vector set on the board; the chain list is part of the verification plan. | T | Pending |
| REQ-VER-7 | Contingency: if the full model cannot fit or close timing (REQ-RES-1, REQ-PERF-1), verification on the board continues through REQ-VER-5 and REQ-VER-6. The full model is then demonstrated in simulation only, and that is stated plainly. | Decision recorded in this document with the failing build's numbers. | I | Pending (not triggered) |
| REQ-ALG-1 | *(SHOULD, stretch)* Model-level optimisations are explored on a GPU before any hardware is built. These are: the precision of each kind of value (weights, activations, KV cache, attention scores and softmax, accumulators; Q8.8, INT8 with scales, INT4 weights, FP8 and MX formats); attention variants (multi-query and grouped-query, sliding window, a linear-attention variant, position schemes); and FFN width and ReLU sparsity. | A sweep report: each variant's quality (perplexity, next-token agreement with the float model, several seeds) against hardware proxies (bits stored, KV-cache bytes, multiplies per token). The variants feed the REQ-DSE-1 models, and a shortlist of 1 to 3 is approved by the owner before RTL is built. Notebook, configurations and results are in the repo. | A | In progress: precision part done (11 configurations × 3 seeds, PTQ and QAT, T4 GPU, 2 Dec 2026; `results/precision_sweep/`); shortlist approved by the owner 2 Dec 2026 (INT8 with scales as next baseline, 4-bit KV option; 4-bit weights after a 3,000-step GPU fine-tune; FP8/MX not built: `docs/decisions.yaml` DEC-09); attention and FFN variants not started |
| REQ-HWSW-1 | *(SHOULD)* Hybrid hardware/software implementations are explored. For at least 3 components (candidates: sampler argmax/top-k over 512 logits, MoE router top-k, sparse-attention indexer top-k, softmax normalisation, LayerNorm rsqrt, multi-token-prediction accept logic, a whole layer in software), at least 3 partitions are compared: plain software on BRV32P; software with BRV32P's DSP extension; a custom instruction (a verified component wrapped as a BRV32P function unit); and a fabric accelerator on the register bus. | Per component and partition: cycles per call, energy per call (switching-activity estimate), area, and the break-even problem size. Inputs are measured, and the comparison uses the FPGA Force HW/SW partitioning cost model with every input sourced. Engine-level effect on tokens/s and energy per token by Amdahl's law. A recommended partition for each component, with the reason. | A | Pending |
| REQ-SCALE-1 | *(SHOULD, stretch)* Scalability is measured for tier-B components. Each is a parameterised generator, and PPA is measured at at least 3 sizes (d_model 64 to 512, context 128 to 4k, multiply-array 4×4 to 16×16 as applicable). Area, Fmax, energy per operation and memory bandwidth per token are fitted against size, with the limiting structure named (routing, block-RAM ports, fan-out, wide reductions). Per-token cost against context length is compared across attention architectures. The fitted trends are projected to realistic model sizes and to rack level with the owner's inference simulators. At least one large point is measured on AWS F2 to check the fit. | Scaling table and fitted trends per component; context-length comparison; a projection report with every projected number labelled as a projection and its inputs sourced; the F2 check point with its error against the fit. | A | Pending |
| REQ-DSE-1 | *(SHOULD, stretch)* A design-space exploration maps the engine's trade-off between performance (tokens/s), energy per token and area. Knobs: multiply-array size, number format, clock, concurrency, low-power techniques, FPGA vs ASIC target. It uses the owner's hardware design-space agent, extended with a token-engine family. | A report with an interactive 3D plot (area × tokens/s × energy per token) and its three 2D projections, Pareto front marked. Each point is labelled "built and measured" (Vivado or Yosys/OpenSTA with switching activity) or "model estimate" with its calibration. The cost model is fitted to at least 12 built configurations; the shipped configuration is shown relative to the front. | A | Pending |
| REQ-AGT-1 | The pipelined LayerNorm is produced by an FPGA design agent from its own sub-specification (`spec/layer_norm/`). It is accepted only if it passes this repository's bit-exact unit bench, meets 50 MHz, and draws less power than the fallback in the same flow (the absolute power goals are for the board, REQ-PWR-5). A hand-written version is kept as the fallback. | Agent run record, the block's reports, and this repo's unit-bench log at the accepted commit. | D | Met (4 Dec 2026, INV-14, DEC-15): FPGA Force's v2.3 block (run 1, no hand edits) is the engine's LayerNorm; bit-exact on 10,000 vectors at EPS_SHIFT 26 and 30, 247 clocks, 2.53 / 2.36 mW against the fallback's 3.02 / 2.87 mW (every net annotated), no clock primitive, and the whole engine meets 50 MHz in two placements (+1.424 and +1.823 ns); `results/ln_acceptance/v23/README.md`. Earlier history: v2.1 (INV-10), v2.2 and the clocking comparison (INV-12, INV-13, DEC-12, DEC-13) |

## Change record

| Date | ID | Original | Revised | Reason and evidence |
|---|---|---|---|---|
| 3 Dec 2026 | REQ-INV-1 to REQ-INV-12 | — (new) | Added as provisional requirements: an investigation into optimising a system for agentic workloads, measured on a ladder of evidence (R1 board, R2 RTL simulation, R3 calibrated engine cost model, R4 system simulation), in [docs/investigation.md](investigation.md) | Owner decision DEC-14: the engine becomes the measuring instrument and the investigation the product. Research questions RQ-1 to RQ-12 cover the levers; every extrapolated figure prints its calibration error. Provisional until the owner confirms; the existing requirements are unchanged and are the platform the questions run on. |
| 3 Dec 2026 | REQ-AGT-1 (sub-spec v2.3) | One BUFGCE allowed; power compared with every net annotated | No clock buffers or other clock primitives: clock enables only; each power figure prints its annotation coverage, at least 90% | Owner decision DEC-13 on the engineer's recommendation: of four clockings compared in the whole engine (INV-13), the BUFGCE block missed 50 MHz and drew more than the fallback, a BUFHCE left zero margin, and clock enables met timing with the most margin and drew less than the fallback. |
| 3 Dec 2026 | REQ-FUN-7 | — (new) | Added as a provisional stretch requirement: park and resume a sequence | Owner asked to cover the needs of agentic inference: sessions pause while tools run, contexts grow and share long prefixes, and the cost that matters is per task. Provisional until the owner confirms. Constrained decoding (REQ-FUN-5), prefill (REQ-FUN-6), idle power (REQ-PWR-3), concurrency (REQ-PERF-3) and speculative decoding (REQ-ARCH-1) already cover the other needs. |
| 3 Dec 2026 | REQ-FUN-8 | — (new) | Added as a provisional stretch requirement: reuse a shared prompt prefix | Owner asked to cover the needs of agentic inference: sessions pause while tools run, contexts grow and share long prefixes, and the cost that matters is per task. Provisional until the owner confirms. Constrained decoding (REQ-FUN-5), prefill (REQ-FUN-6), idle power (REQ-PWR-3), concurrency (REQ-PERF-3) and speculative decoding (REQ-ARCH-1) already cover the other needs. |
| 3 Dec 2026 | REQ-PWR-8 | — (new) | Added as a provisional stretch requirement: energy and time per agent task | Owner asked to cover the needs of agentic inference: sessions pause while tools run, contexts grow and share long prefixes, and the cost that matters is per task. Provisional until the owner confirms. Constrained decoding (REQ-FUN-5), prefill (REQ-FUN-6), idle power (REQ-PWR-3), concurrency (REQ-PERF-3) and speculative decoding (REQ-ARCH-1) already cover the other needs. |
| 3 Dec 2026 | REQ-AGT-1 (sub-spec v2.2) | Outputs from any clock; acceptance judged the block alone | `y_out` and `valid` driven by flip-flops on the free-running `clk`; acceptance adds the whole engine at 50 MHz (Vivado 2026.1, clock buffer modelled) | Owner decision DEC-12 on the engineer's recommendation: with A3 v2.1 the engine missed 50 MHz because the gated clock lags `clk` (INV-12). |
| 3 Dec 2026 | REQ-AGT-1 (and sub-spec v2.1) | Accepted only if it meets its power budget (≤ 2 mW active, ≤ 0.2 mW idle, tool estimate) | Power below the fallback, active and idle, in the same flow; the absolute goals move to the board measurement (REQ-PWR-5). Sub-spec v2.1 adds VEC_LEN and EPS_SHIFT parameters and readiness 10 clocks after reset | Owner decision DEC-11 on the engineer's recommendation: Vivado's estimate does not credit a BUFGCE held off, so the idle goal cannot be shown in that flow (`results/ln_acceptance/README.md`). EPS_SHIFT follows DEC-10. |
| 3 Dec 2026 | REQ-PWR-5 | Whole-board energy per token | Also checks the LayerNorm block's goals (2 mW active, 0.2 mW idle), where clock gating can show | DEC-11. |
| 2 Dec 2026 | REQ-SCALE-1 | Rack-level projection "with the owner's inference simulators" | Clarified: the rack-level tiers use the owner's Hardware System Design Explorer, fed with the projected per-device figures; the site presents the tiers in order, with the boundary between measured and projected marked | Owner direction (site plan 7a). No change to the acceptance criterion. |
| 2 Dec 2026 | REQ-AGT-1 (sub-spec) | spec/layer_norm v1 (old arithmetic) | v2: exact-variance arithmetic (D7, D11), the same targets (owner chose to keep them: the agent must beat the fallback on latency and flip-flops); BUFGCE clock gating allowed (owner, 2 Dec) because the fallback's clock alone is about 3 mW, above both power targets | Defects D7 and D11; fallback measured in `results/ln_power/`. |
| 2 Dec 2026 | REQ-PWR-4 | Techniques included clock enables, with "no gated clocks on 7-series" | Adds BUFGCE clock gating; LUT-gated clocks still excluded | The LayerNorm measurement showed the clock is about three quarters of the block's dynamic power (`results/ln_power/README.md`); BUFGCE is AMD's supported clock gate. Owner decision. |
| 2 Dec 2026 | REQ-FUN-5 | — (new) | Added: token mask for constrained decoding | Owner approved agent-oriented features after the engine was built (labelled as added later). Agents need outputs that follow a format, such as a tool call; a mask makes every generated token a valid one, and skipped LM-head rows make it cheaper. |
| 2 Dec 2026 | REQ-FUN-6 | — (new) | Added: prefill mode | Same approval. Agent steps read long tool results and write short replies; prompt tokens do not need the LM head. |
| 1 Dec 2026 | REQ-PWR-7 | — (new) | Added as a stretch requirement | Owner asked for estimates on other technologies using public PDKs; reuses the design-space agent's sky130 flow. |
| 1 Dec 2026 | REQ-DSE-1 | — (new) | Added as a stretch requirement | Owner proposed a performance/power/area trade-space report with a 3D plot, using and extending the design-space agent. |
| 1 Dec 2026 | REQ-ALG-1 | — (new) | Added as a stretch requirement | Owner asked to explore reduced precision per variable type and alternative attention mechanisms, tested on a GPU (Colab) first. |
| 1 Dec 2026 | Purpose; REQ-ARCH-1..6 | Purpose: one token engine | Purpose: exploration of autoregressive transformer decoder architectures, with the token engine as backbone; architecture catalogue added (core: at least 8 tier-B components) | Owner direction: implement the popular options in RTL, verify, test each component on hardware, build the PPA trade-space; AWS F2 for larger blocks. |
| 1 Dec 2026 | REQ-ARCH-1 | Catalogue as added above | Adds innovative architectures: latent attention with decoupled RoPE, shared-plus-routed MoE (promoted to tier B), multi-token prediction with self-speculative decoding, indexer-based sparse attention (tier B); linear/DeltaNet hybrids, SSM, looped blocks, encoder-only prefill (tier A). Core stays at least 8 components. | Owner asked to explore innovative architectures such as DeepSeek's. |
| 1 Dec 2026 | REQ-HWSW-1 | — (new) | Added as a SHOULD requirement | Owner asked to explore hybrid hardware/software implementations. |
| 1 Dec 2026 | REQ-SCALE-1 | — (new) | Added as a stretch requirement | Owner asked how well each structure scales to larger models with higher performance requirements. |

## Traceability

To be filled as checks land: ID | check | result | evidence (path) | Board (board evidence path or —).

## Rationale

### REQ-ARCH-1: a catalogue, not a single design

Comparing decoder options is only fair when each is built and measured the same way. Implementing the popular
options as interchangeable components turns opinions about architectures into a PPA table. The core commitment is
eight complete components; the full list is a stretch, so the project stands on what is finished.

### REQ-ARCH-2: bit-exact models and benches per component

Every component gets the same oracle-based verification as the engine, so no number in the comparison comes from a
less-checked block.

### REQ-ARCH-3: every component on a real board

Board tests catch build, clocking and memory faults that simulation cannot. The block harness makes this cheap per
component, and AWS F2 covers blocks the Nexys A7 cannot hold.

### REQ-ARCH-4: one PPA flow for all

A trade-off space needs comparable points: same part, same tools, same clock definition, and power from the same
switching-activity method.

### REQ-ARCH-5: variants inside the engine

Component PPA shows local cost. Swapping a variant into the engine shows its effect on what matters end to end:
cycles and energy per token.

### REQ-ARCH-6: larger blocks and models on AWS F2

Some options (latent attention at realistic sizes, larger models) exceed the Artix-7. F2's larger device and HBM
extend the exploration without changing the method.

### REQ-MOD-1: a model small enough to live on chip

Two layers at d_model 64 hold about 98k layer weights plus a 32k tied embedding. At 16 bits that is about 260 KiB, which
fits in block RAM beside BRV32P (one layer used 32.5 of 135 tiles on 1 Dec). Keeping everything on chip makes the
whole decode loop hardware-only, which is the point of the demonstration. A larger model would need the board's
DDR2, at least a week more work. Text quality will be modest at this size, so REQ-ACC-3 measures fidelity to the
float model, not prose quality.

### REQ-MOD-2: trained, not random, weights

Random weights prove the datapath but not that the arithmetic preserves a real model's behaviour. TinyStories is
the standard small-model corpus; quantisation-aware fine-tuning closes most of the gap a straight Q8.8 cast would
leave.

### REQ-MOD-3: weights loaded, not hard-wired

Loadable weights keep one bitstream valid for any model of the same shape. That is the general-purpose engine case.
Hard-wiring weights as constants is a separate experiment that can be compared later.

### REQ-FUN-1: the whole loop on chip

If embeddings or logits cross to a host, the host sits in every token's critical path. Token IDs alone on the
interface prove there is no hidden host step.

### REQ-FUN-2: sampling in hardware, deterministic by seed

Top-k sampling keeps generation varied. The seed register makes every run reproducible, so the board can be
compared token for token with the golden model.

### REQ-FUN-3: prefill and a hard context limit

Prefill writes the KV cache the same way decode does, so one datapath serves both. A defined refusal at position 128
is easier to verify than wrap-around, and the bench can prove it.

### REQ-FUN-4: sequence reset

Agents issue many short, independent calls. Stale cache entries leaking into a new sequence would be a silent
correctness bug, and back-to-back equivalence catches it.

### REQ-FUN-5: a token mask for constrained decoding

An agent's output is often parsed by a program: a tool call in JSON, an enumerated choice, a number. One wrong token
breaks the parse and costs a retry, so the tokens that matter are the valid ones. A grammar engine on the host or on
BRV32P knows which tokens may come next; the mask lets the hardware enforce that, so every generated token is valid.
Skipping the masked rows of the LM head is free (one cycle per masked row instead of 65), so a tight mask also makes
the token faster. An empty mask has no valid answer, so it is refused rather than returning an arbitrary token.

### REQ-FUN-6: prefill without the LM head

The prediction for a prompt token is thrown away unless it is the last one. Skipping the final LayerNorm, the
32,768-multiply LM head and the sampler for those tokens leaves only the work that fills the KV caches. Agent steps
are prefill-heavy (a tool result can be hundreds of tokens; the reply is often a few), so this shortens the wait for
the first generated token.

### REQ-FUN-7: park and resume

An agent step often ends in a tool call, and the session then waits for milliseconds to minutes. Holding its KV
cache in the engine blocks other work; dropping it means processing the whole context again on return. Parking the
state outside the engine and restoring it is the alternative, and its cost in cycles and energy against re-running
prefill says when parking pays.

### REQ-FUN-8: prefix reuse

Agent prompts repeat: the same system prompt and tool definitions start every session, and each turn resends the
conversation so far. Processing only the new tokens turns most of a long prompt into a copy. The bench proves the
reused state gives exactly the tokens a full run gives, and the timing shows the saving in time to first token.

### REQ-ACC-1: bit-exact in simulation

A bit-exact golden model turns "looks right" into a pass/fail check on every token and logit. It is the oracle every
other test relies on.

### REQ-ACC-2: bit-exact on the board

Simulation cannot catch build, clocking or loading faults. A long randomised soak on the board, with the bitstream
hash recorded, does. This follows BRV32P's board-soak method.

### REQ-ACC-3: quantisation fidelity

Bit-exactness proves the hardware matches the Q8.8 model. This requirement proves the Q8.8 model still matches the
float one, a disclosure readers expect.

### REQ-PERF-1: 50 MHz

BRV32P ships at 50 MHz, so one clock domain avoids a crossing. The 1 Dec build reached 30.5 MHz because the
LayerNorm reciprocal square root runs in a single cycle (25 logic levels). Pipelining it is REQ-AGT-1.

### REQ-PERF-2: cycles per token

One layer took 44,865 cycles at position 0 on 1 Dec. Two layers plus a 512-way LM head would exceed 120,000 cycles
as built, so 100,000 requires real improvement in the matrix-vector path. Cycles are the clock-independent figure;
tokens/s follows from the clock.

### REQ-PERF-3: concurrency

At batch 1 the 16-PE array does about 1.1 multiply-accumulates per cycle (about 7% busy), because decode is
matrix-vector work. Sharing each weight fetch across four sequences is how inference hardware raises throughput at
concurrency. This is the measured version of that argument.

### REQ-PERF-4: per-stage counters

Per-stage counters show where cycles and therefore energy go. Matching their sum to the end-to-end count proves
nothing is missed.

### REQ-PWR-1: energy per token with real activity

A vectorless estimate assumes generic toggle rates and can be far off. Activity from a real token-generation
simulation is the strongest figure available without a board meter. Multiplying by time per token gives the metric
that matters for inference: joules per token at a stated clock.

### REQ-PWR-2: an energy budget

The 1 Dec vectorless figure implies about 0.55 mJ per token for two layers at 50 MHz. The budget asks for about a
quarter less, which the techniques in REQ-PWR-4 must earn. The number is set before the design so the result is a
pass or fail, not a description.

### REQ-PWR-3: compute only on events

Power should track useful tokens. Idle logic that keeps toggling, such as free-running memory reads or unused
pipeline stages, wastes energy between calls, and agent workloads have many idle gaps.

### REQ-PWR-4: measured techniques

Each lever is shown as a measured change, so the write-up says what each technique bought and at what cost in area
or clock. Clock enables rather than gated clocks follow the 7-series guidance.

### REQ-PWR-5: a board reading later

A whole-board meter reading complements the tool estimate. The estimate covers only the FPGA core; the meter
includes regulators and USB chips. Both are reported, clearly separated.

### REQ-PWR-6: labelled power numbers

Power figures are easy to misread. Stating the method, clock and conditions every time keeps estimates from being
taken for measurements.

### REQ-PWR-7: the same RTL as an ASIC estimate

Inference hardware is usually prototyped on an FPGA and then built as an ASIC. Running the same RTL through an open
standard-cell flow shows what the design would cost as a chip: multipliers become standard cells and memories become
SRAM macros, and the energy split moves accordingly. It reuses the open-PDK flow of the hardware design-space agent
project and adds switching activity from real token simulations. It is a stretch goal because it is an estimate on a
second toolchain and not needed for the FPGA result.

### REQ-PWR-8: energy per task

An agent task is many short calls separated by waits, so energy per token alone hides where the energy goes: idle
gaps, repeated prefill and parked sessions all count. Reporting a whole scripted task, split by phase, shows which
of the other requirements (REQ-PWR-3, REQ-FUN-6 to REQ-FUN-8) matters most for that kind of work.

### REQ-RES-1: fit with margin

Margin keeps place and route stable at 50 MHz and leaves room for the concurrency stretch.

### REQ-RES-2: reproducible builds

Every published number must be reproducible from a clean clone with the stated tools.

### REQ-IF-1: a register map on the existing bus

BRV32P's extension bus already carries the STFT peripheral, so the engine follows the same pattern. The Arm/RISC-V
work wires the core side.

### REQ-IF-2: weight loading

The existing framed UART loader is proven by a 431,759-program soak. About 260 KiB at 921,600 baud takes about 3 s,
so 10 s leaves margin for framing and retries.

### REQ-IF-3: weight integrity

A wrong weight gives plausible but wrong text, which is the hardest failure to spot. A CRC read-back rules it out
before any accuracy test.

### REQ-IF-4: latency from named events

A latency number means nothing without its start and end events, so the interface table names them.

### REQ-API-1: a standard API

An OpenAI-compatible endpoint lets any agent framework call the board unchanged. Returning hardware cycles with each
token ties API latency to measured hardware time.

### REQ-API-2: an agent in the loop

Agent workloads are many short calls with idle gaps between them. Driving the board from a real agent loop shows the
engine in its intended use and exercises REQ-FUN-4 and REQ-PWR-3.

### REQ-VER-1: plan first, golden model as oracle

Writing the plan before the RTL keeps the tests independent of the implementation's assumptions.

### REQ-VER-2: formal properties

Randomised tests sample; properties cover every input up to their depth. Control logic (addresses, handshakes,
bounds) is where formal pays best.

### REQ-VER-3: mutation testing

Mutation testing checks that the tests can fail: a regression that misses injected bugs proves little.

### REQ-VER-4: continuous integration

Every quoted result names a commit whose CI run is green.

### REQ-VER-5: blocks verified on the board, one at a time

Simulation proves the RTL; the board proves the build, the clocking and the memories at speed. A harness that
tests one block against stored golden vectors brings each block onto the board early, long before the whole model
is integrated. It is also the way to check a block that will not fit beside everything else.

### REQ-VER-6: chains of blocks, to test the interfaces

Most integration bugs sit between blocks: handshakes, fixed-point scaling and ordering. Running short chains on the
board isolates an interface fault to one boundary, which a full-model mismatch cannot do.

### REQ-VER-7: a stated fallback if the whole model does not fit

The 1 Dec numbers suggest two layers fit, but that is not yet proven with BRV32P alongside. Stating the fallback in
advance means a size or timing failure changes what is demonstrated, not whether the work is verified.

### REQ-ALG-1: optimise the model before the hardware

Precision and attention choices are mainly questions of model quality, answered by training and evaluating many
variants. A GPU does that far faster, and hardware only needs the winners. Per-tensor precision matters because
weights, activations and the KV cache tolerate different formats, and the KV cache dominates memory for long agent
contexts. Attention variants such as grouped-query or linear attention change the KV-cache cost itself. Running
the sweep first, then the design-space models, then building only a shortlist, mirrors how inference hardware is
co-designed with its models.

### REQ-HWSW-1: where the hardware/software line should sit

Not everything belongs in fabric. Control-heavy, low-arithmetic steps (selecting the top-k of 512 logits, routing a
token to experts, accepting speculative tokens) may cost less area and energy as software, or as a single custom
instruction, than as a dedicated accelerator. Dense matrix-vector work clearly belongs in hardware. Measuring each
candidate in several partitions turns that intuition into numbers: cycles, energy, area and the problem size where
one choice overtakes another. It reuses the FPGA Force partitioning model and custom-instruction generator, and
BRV32P's DSP extension. It is a SHOULD because it depends on BRV32P integration.

### REQ-SCALE-1: does it scale

A structure that is efficient at d_model 64 can fail at 1,024: wide reductions lengthen the critical path, memory
ports run out, and routing congests. Measuring each component at several sizes and fitting the trend shows which
choices scale and where they break. Per-token cost against context length separates attention architectures most
clearly. Projecting the fitted trends with the existing inference and rack simulators connects a small FPGA
measurement to the sizes real systems run, and one measured large point on AWS F2 keeps the projection honest.

### REQ-DSE-1: the trade-off space, not just one point

One measured design shows what was built; a mapped trade-off space shows why it was built that way. The design-space
agent already goes from analytical models to calibrated, built points with provenance on every number, and lets an
agent choose where to explore while code produces every figure. A 3D view gives the overall shape and the 2D
projections give readable numbers. It is a stretch goal because it needs many extra builds.

### REQ-AGT-1: an agent-built block

LayerNorm is the block holding back the clock, and it has a crisp specification and a bit-exact oracle. That makes
it a fair test of an agent. The human writes the sub-specification and owns acceptance; the agent writes RTL and
tests. The hand-written fallback keeps the schedule independent of the agent's result.
