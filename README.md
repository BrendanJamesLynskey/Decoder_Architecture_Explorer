# Inference Architecture Lab

**Optimising hardware for agentic inference.** Which levers make agentic inference faster and cheaper, and by how much?
Each is measured on a ladder: an FPGA board, cycle-exact RTL simulation, a calibrated engine model and a system
simulator, each rung checked against the one below.

**Viewpoint.** The investigation is written from the position of a new entrant to the agentic inference market (a start-up) choosing the architecture of its first chip before tape-out. The simulated chip designs (speed-first, capacity-first, the generic chip family, the illustrative SRAM chip) are that entrant's options, in simulation and not products; the GPUs (H100, B200, L4) are the incumbent it has to beat.

Site: https://inference-architecture-lab.vercel.app (explains each lever with a model-driven animation, a calculator
and its evidence by rung). Investigation write-up: [docs/investigation.md](docs/investigation.md); first results:
[results/investigation/README.md](results/investigation/README.md).

An agent runs a chain of model calls separated by tool waits. Most of each call's input is a prefix already seen, much
of a session's life is spent waiting, and most outputs are structured tool calls. Each trait points at a lever: prefix
reuse, keeping or swapping the KV cache over a wait, constrained decoding, idle power, and more (the lever list is
[docs/levers.yaml](docs/levers.yaml)). Results are comparisons and trends, reported per call and per task, and every
extrapolation prints its calibration error.

## The evidence ladder

| Rung | What | Checked against | State (4 Dec 2026) |
|---|---|---|---|
| R1 Board | The engine on the Nexys A7-100T, driven by a scripted agent loop | The golden model; R2 cycles, which must match exactly | Not yet run |
| R2 RTL simulation | The same RTL in simulation; area, timing and power from Vivado | The golden model; R1 | Cycles per stage measured; energy from a vectorless estimate only |
| R3 Engine model | `model/engine_cost_model.py`, an analytical model fitted to R2 | R2 on held-out tokens | Reproduces every R2 cycle formula exactly; 0 cycles of error on 117 held-out tokens at the built size |
| R4 System simulation | Disaggregated_Inference_Sim with agent sessions, at real model sizes | R3 at overlapping points; published serving numbers | First lever sweeps done (INV-02, [`results/investigation/inv02_system_levers.md`](results/investigation/inv02_system_levers.md)); one seed; agrees with R3 on structure, not size |

## The instrument: the LLM Token Engine

The engine is the measuring instrument, not the subject: a small decoder-only language model running entirely in FPGA
fabric.
- Token ID in, token ID out: embedding, decoder layers with KV cache, LM head and sampler all run on the chip.
- A token mask for constrained decoding and a prefill mode that skips the LM head on prompt tokens.
- A soft RISC-V core sequences it; a host-side OpenAI-style API lets an agent call it.

Its origin is an exploration of autoregressive LLM decoder architectures in hardware (attention variants, position
schemes, normalisation, FFN types, softmax methods, number formats and decoding), each implemented as RTL, verified
against a bit-exact model and tested on an FPGA board. That catalogue continues as the instrument's own roadmap.

Target boards: Nexys A7-100T (Artix-7 XC7A100T); AWS F2 for larger models.

> **Status: work in progress.** The specification and verification plan are approved. The whole token engine is
> built, bit-exact against the golden model in simulation and meets 50 MHz out of context. No board results yet.

## Measured results

All in simulation or out-of-context Vivado builds so far; no board results yet.

- **Whole engine bit-exact and meets 50 MHz out of context** on xc7a100t (46.3% LUT, 62.6% block RAM, 13.3% DSP):
  [results/engine_ppa_2026-12-02.md](results/engine_ppa_2026-12-02.md).
- **Q8.8 accuracy (REQ-ACC-3) met in the golden engine** after defect fixes and QAT, with a small margin:
  [results/accuracy_2026-12-02.md](results/accuracy_2026-12-02.md).
- **Built for agents:** a token mask for constrained decoding and a prefill mode (prompt tokens 28% cheaper at
  position 0; a 5-token mask makes a generated token 27% cheaper), bit-exact on 120 tokens (4 Dec figures
  with the agent-built LayerNorm: [results/agent_features_2026-12-04.md](results/agent_features_2026-12-04.md); the 2 Dec
  record, 80 tokens, is kept: [results/agent_features_2026-12-02.md](results/agent_features_2026-12-02.md)).
- **Number formats:** INT8 with a scale per row (weights) and per token (activations) scores 96.9% agreement after
  fine-tuning against 95.4% for Q8.8, with half the weight memory (GPU sweep of 11 formats, 3 seeds):
  [results/precision_sweep/README.md](results/precision_sweep/README.md).
- **Not met yet:** cycles per token (REQ-PERF-2: 119,626 to 158,234 against 100,000; 119,701 to 158,309 before the agent-built LayerNorm, INV-14).
- **Investigation into agentic workloads (INV-01):** an agent-trace generator, an engine cost model that reproduces the
  simulated cycle formulae exactly (0 cycles error on 117 held-out tokens) and the cost of tiny agent tasks with each lever
  on and off, in simulation and in the model only: [results/investigation/README.md](results/investigation/README.md).
- First characterisation of one decoder layer: [results/quickwin_2026-12-01.md](results/quickwin_2026-12-01.md).

Each figure names its start and end events, what lies on the path and how it was measured.

## Specification, verification and validation

The human work is specification, verification and validation. People write and approve the requirements and the
verification plan (`docs/specification.md`, `docs/verification_plan.md`) and review the evidence against each
requirement: verification asks whether the work meets its specification. Validation asks whether the specification
and the checks serve the goals: requirements an agent drafts are checked against the goals before each round of building, and a
passing test, proof or measurement counts only if it covers what the engine is for. Agents write RTL, benches and
scripts under those requirements. The work goes round in short loops (specify, build, verify, validate), and
each round's evidence sharpens the requirements and the checks for the next. The evidence: a requirement-to-evidence table, a bit-exact golden model, a
randomised token soak against it, and accuracy of the Q8.8 model against floating point.

## Layout

| Path | Contents |
|------|----------|
| `rtl/decoder/` | Decoder block RTL (pre-norm, KV cache, systolic array, PWL softmax, LayerNorm), Q8.8; see `PROVENANCE.md` |
| `rtl/decoder/agent_ln_v23/` | FPGA Force's agent-built LayerNorm at sub-spec v2.3 (clock enables only): **the engine's LayerNorm** (REQ-AGT-1 met: INV-14, DEC-15); unedited, tested in CI (`scripts/ln_unit.py`); see `../PROVENANCE.md` |
| `rtl/decoder/fallback/layer_norm.sv` | The hand-written LayerNorm (D7/D11, REQ-PERF-1), kept as the fallback; `scripts/ln_unit.py --fallback` |
| `rtl/decoder/agent_ln/` | FPGA Force's earlier LayerNorm, A3 at sub-spec v2.1 (BUFGCE): accepted alone (INV-10), not in the engine because the engine then misses 50 MHz (INV-12, DEC-12); unedited, tested in CI (`scripts/ln_unit.py --agent`); see `../PROVENANCE.md` |
| `spec/layer_norm/vectors_eps30.hex`, `gen_vectors_eps30.py` | LayerNorm v2.1 test vectors at EPS_SHIFT 30 (INT8 engine, DEC-10) |
| `tb/decoder/` | Streaming-decoder testbench, with a cycles-per-token counter |
| `scripts/run_stream_sim.sh` | iverilog run of the streaming testbench; prints cycles per token |
| `scripts/synth_impl_ooc.tcl` | Vivado out-of-context synthesis, place and route on xc7a100tcsg324-1 |
| `scripts/verify_behavioral.py` | Bit-accurate Python model of the decoder arithmetic |
| `model/golden.py`, `model/GOLDEN_NOTES.md` | Bit-exact golden model of the streaming decoder layer, and the defects fixed in the RTL (D1-D6, D9, D10) |
| `scripts/golden_vs_rtl.py`, `tb/decoder/tb_golden_compare.sv` | Comparison of the golden model against the RTL in iverilog, intermediates included: random weights (seeds 1-5, run in CI by `.github/workflows/regression.yml`) and the trained layer 0 (seed 0) |
| `scripts/golden_vs_float.py`, `scripts/pwl_exp_error.py` | Float64 sanity check of the golden model (before and after the fixes), and the PWL exp error bound |
| `model/trained_case.py`, `scripts/d9_trained_check.py` | Trained layer weights and real embeddings in Q8.8; D9 check of attention against the float model ([results/d9_trained_check.json](results/d9_trained_check.json)) |
| `model/golden_engine.py`, `model/ENGINE_NOTES.md`, `model/test_golden_engine.py` | Bit-exact golden model of the whole token engine (embedding, 2 layers, final LayerNorm, LM head, greedy/top-k sampler with seeded xorshift32, token mask, prefill mode), its arithmetic choices, and self-tests (in CI) |
| `scripts/engine_vs_float.py`, `scripts/arith_ablation.py`, `scripts/ln_variants.py` | REQ-ACC-3 measure (Q8.8 engine vs float on held-out text) and the accuracy budget per arithmetic unit |
| `docs/w8a8_arithmetic.md`, `model/golden_w8a8.py`, `model/test_golden_w8a8.py` | Bit-exact definition and golden model of the INT8 (W8A8) engine variant: int8 weights with an 18-bit constant per row, int8 activations with a scale per vector, int8 KV cache with a scale per head and token; Q8.8 LayerNorm, softmax and residual unchanged |
| `model/qat_w8a8.py`, `scripts/engine_vs_float_w8a8.py`, [`results/w8a8_accuracy_2026-12-03.md`](results/w8a8_accuracy_2026-12-03.md) | Fine-tuning that emulates the W8A8 integer arithmetic, and REQ-ACC-3 for the integer engine (simulation) |
| `scripts/w8a8_ablation.py`, `results/w8a8_ablation_*.json` | Which Q8.8 stage costs the INT8 engine accuracy (one widened at a time), residual fraction bits, and the residual-scale proposal (DEC-10); PyTorch emulation |
| `scripts/ln_unit.py`, `tb/decoder/tb_layer_norm.sv` | LayerNorm unit bench: 10,000 directed and random vectors against `layer_norm_v2` (in CI); race-free (falling-edge drive, 10 clocks after reset); tests the engine's block (the agent's v2.3) by default; `--fallback` the hand-written one, `--agent` the v2.1 block, `--rtl DIR` a candidate |
| `rtl/decoder/w8a8_qa.sv`, `w8a8_rescale.sv`, `w8a8_wide_rescale.sv`, `scripts/w8a8_units.py`, `tb/decoder/tb_w8a8_qa.sv`, `tb/decoder/tb_w8a8_rescale.sv` | INT8 (W8A8) units (Qa, linear rescale, score and p.V rescale) with iverilog benches, bit-exact against `model/golden_w8a8.py` (50,000 vectors, 0 mismatches) |
| `scripts/synth_w8a8_units.tcl`, [`results/w8a8_units_ooc_2026-12-03.md`](results/w8a8_units_ooc_2026-12-03.md) | Out-of-context place and route of the four INT8 units on xc7a100t at 50 MHz: all meet timing (Qa 593 LUTs, 1 DSP; rescales 298 to 390 LUTs, 2 to 5 DSPs) |
| `scripts/gen_exp_lut.py`, `rtl/decoder/exp_lut.sv` | Generator and generated exact exp ROM for the softmax (D8) |
| `rtl/decoder/token_engine.sv` | The whole engine: embedding, 2 layers, final LayerNorm, LM head, greedy/top-k sampler (token in, next token out); token mask for constrained decoding and prefill mode for agents |
| `scripts/engine_vs_rtl.py`, `tb/decoder/tb_engine_compare.sv` | Engine RTL vs golden engine, bit for bit: every intermediate, all 512 logits, top-k candidates and draw; `--agent` adds token masks and prefill tokens (short runs in CI) |
| `model/qat.py` | Quantisation-aware fine-tuning by distillation from the float model, emulating the hardware arithmetic |
| `results/` | Reports and logs |
| `tools/deploy_site.sh` | Owner-run production deploy of `site/public` to https://inference-architecture-lab.vercel.app (checks the site first) |
| [`docs/landing_entry.md`](docs/landing_entry.md) | Card text for the portfolio on brendanlynskey.com (title, lead, short line, links, conditions) |
| `docs/specification.md` | Requirements, acceptance criteria, verification methods and rationale (approved 1 Dec 2026) |
| `site/` | The Inference Architecture Lab website (home, method and glossary, one page per lever, approaches in the field, the instrument, decisions): `site/build.py` builds `site/public/` from the documents, results and the R3 model; `python3 site/build.py --check` fails on stale output, a figure not in the sources, a broken link or a missing evidence path or a name on the leak guard's deny-list (hashes in `site/denylist_sha.txt`); `site/check.js` tests every page in a browser and checks the animations and calculators against the Python model; see [site/README.md](site/README.md) |
| [`docs/levers.yaml`](docs/levers.yaml) | The levers of the investigation: status per rung, phases, toolset, evidence and reading; the site's lever table and lever pages are generated from it |
| [`spec/layer_norm/`](spec/layer_norm/) | Sub-specification pack v2.2 for the agent-built LayerNorm (spec, YAML, bit-exact reference, vectors at both EPS_SHIFT values); v1 archived in `spec/layer_norm/v1/` |
| `scripts/ln_power/` | LayerNorm alone: out-of-context build, switching activity from the routed netlist (xsim; `fix_saif.py` rewrites doubly escaped net names so every net is annotated), power reports; `LN_FILES`/`LN_OUT` build a candidate, `LN_GENERICS` sets parameters (e.g. `EPS_SHIFT=30`) |
| [`results/ln_power/README.md`](results/ln_power/README.md) | Fallback LayerNorm and candidate A3 alone: area, timing, latency, active/idle/vectorless power (fallback corrected 3 Dec 2026: every net annotated) |
| [`results/ln_acceptance/v23/README.md`](results/ln_acceptance/v23/README.md) | REQ-AGT-1 acceptance of the agent's v2.3 block: passes all six items, both placements of the whole engine meet 50 MHz, 2.53 / 2.36 mW against the fallback's 3.02 / 2.87 mW; wired into the engine (INV-14, DEC-15) |
| [`results/ln_acceptance/v21/README.md`](results/ln_acceptance/v21/README.md) | REQ-AGT-1 acceptance of A3 at sub-spec v2.1, EPS_SHIFT 26 and 30: passes every item, engine benches pass as a literal drop-in (INV-10); taken back out when the engine missed 50 MHz with it on Vivado 2026.1 (INV-12) |
| `results/ooc_token_engine_agentln_20.0ns_*` | Whole engine with the agent-built LayerNorm, Vivado 2025.2, clock unbuffered: WNS +0.310 ns (on 2026.1 with the clock buffer modelled it misses: INV-12) |
| [`results/vivado_2026_1/README.md`](results/vivado_2026_1/README.md) | Every current Vivado build re-run on 2026.1: the engine meets 50 MHz (WNS +0.067 ns with the hand-written LayerNorm; +1.4 to +2.1 ns after the top-k fix, with either block, INV-14; clock buffer modelled with `OOC_CLK_SRC`); LayerNorm alone and INT8 units unchanged; Vivado's own `power_opt_design` saves 0.03 mW or less on the LayerNorm |
| [`results/ln_acceptance/README.md`](results/ln_acceptance/README.md) | REQ-AGT-1 acceptance of FPGA Force's LayerNorm candidate A3: passes every check except the power targets (owner decision DEC-11) |
| `docs/defect_log.md` | Defects found by verification, with effect, fix and evidence |
| `docs/site_plan.md` | Plan for the project website: main page, one sub-page per variant, links to the explainer sites |
| `model/precision_sweep.py`, [`notebooks/precision_sweep_colab.ipynb`](notebooks/precision_sweep_colab.ipynb) | Precision sweep (REQ-ALG-1): Q8.8, INT8, INT4 (per row and per 32), FP8, MXFP8, MXFP4 for weights, activations and KV cache; PTQ and QAT over 3 seeds; Colab notebook (GPU, resumable on Drive) |
| [`docs/site_agent_features.md`](docs/site_agent_features.md) | Site copy for "Built for agents": token mask and prefill mode, why agents need them, interface, rules, cycles, verification, limits |
| [`results/precision_sweep/README.md`](results/precision_sweep/README.md) | Precision sweep (REQ-ALG-1): 11 number formats × 3 seeds on a T4 GPU, PTQ and QAT; findings and the RTL shortlist for approval; per-run JSON and summary |
| [`results/precision_sweep_3000/README.md`](results/precision_sweep_3000/README.md) | Precision sweep follow-up (DEC-09): 3,000-step fine-tune of 5 configurations × 3 seeds, CPU on this PC; 4-bit weights do not recover (80.0% against 97.0% for INT8; INV-11) |
| [`docs/investigation.md`](docs/investigation.md) | Investigation into optimising a system for agentic workloads: evidence ladder R1 to R4, research questions RQ-1 to RQ-12, provisional acceptance rows REQ-INV-1 to REQ-INV-12 (DEC-14) |
| `model/agent_traces.py`, `model/test_agent_traces.py` | Seeded agent-trace generator (JSONL; presets `tiny` and `realistic`) and its tests |
| `model/engine_cost_model.py`, `model/test_engine_cost_model.py`, `tb/decoder/tb_engine_stage_probe.sv`, `scripts/inv01_probe.py` | R3 engine cost model (cycles per stage, energy, lever hooks), the testbench probe that measures cycles per stage in simulation, and the tests |
| `scripts/inv01_task_costs.py`, `scripts/inv01_resize_probe.py`, [`results/investigation/README.md`](results/investigation/README.md) | Task-level costs with each lever on and off (lever table, charts), the resize check of the RTL, and the results write-up |
| [`results/agent_features_2026-12-04.md`](results/agent_features_2026-12-04.md), `results/agent_features_2026-12-04.json` | Token mask and prefill mode after LN-272: bit-exact run (120 tokens), cycle formulae with the agent-built LayerNorm (119,626 / 86,096 + 304 p), hand checks; the JSON is the site's data file |
| [`results/agent_features_2026-12-02.md`](results/agent_features_2026-12-02.md), `results/agent_features_2026-12-02.json` | The 2 Dec record of the same features with the hand-written LayerNorm (80 tokens; 119,701 / 86,156 + 304 p), kept as history |
| `scripts/gpu_power/` (`harness.py`, `loadgen.py`, `power.py`, `analyse.py`, `common.py`, `test_gpu_power.py`, [`rented_gpu.md`](scripts/gpu_power/rented_gpu.md)), [`notebooks/gpu_power_colab.ipynb`](notebooks/gpu_power_colab.ipynb) | INV-04: harness that serves a model with vLLM, replays agent sessions (INV-03 fit, scaled) with each lever off and on, and logs GPU board power through NVML; owner-run Colab notebook (about 45 min on a T4 or L4), rented H100 or B200 guide, and the analysis (energy per token and per task, Pareto charts, comparison with the R4 simulator). First measured run: Colab L4, 4 Dec 2026 (see the next row); `diagnose.py` reads tokens per task, n-gram acceptance and the repeated-n-gram share of the prompts from a results zip; prompt generator version 2, the `respec` preset and `--prompt-generator` added by INV-04b |
| [`results/investigation/inv04_gpu_energy_l4.md`](results/investigation/inv04_gpu_energy_l4.md), [`results/investigation/design_decisions_inv04b.md`](results/investigation/design_decisions_inv04b.md), [`results/gpu_power/colab_l4_2026-12-04/`](results/gpu_power/colab_l4_2026-12-04/) (`gpu_power_results.zip`, [`analysis/inv04_gpu_energy.md`](results/gpu_power/colab_l4_2026-12-04/analysis/inv04_gpu_energy.md), `diagnosis.json`) | INV-04 first measured run (R1-GPU, Colab L4, Llama-3.2-1B, vLLM 0.34.0, one repeat): predicted against measured, diagnosis of the n-gram speculation and structured-output rows (harness artefact suspected, re-run pending), three headlines, proposed updates to decisions 2, 6 and 8 |
| [`results/investigation/inv04_gpu_vs_prediction.json`](results/investigation/inv04_gpu_vs_prediction.json), `scripts/gpu_power/vs_prediction.py`, `scripts/gpu_power/test_vs_prediction.py` | INV-04b: the first measured GPU run against the committed predictions, one row per configuration and concurrency (predicted and measured J/task, sign, output tokens per task, reading flag); read by the site's GPU section |
| `scripts/device_bench/` (`bench.py`, `fit.py`, `synth.py`, `device_common.py`, `test_device_bench.py`), [`rented_gpu.md`](scripts/gpu_power/rented_gpu.md) (section "Device calibration session"), [`docs/investigation.md`](docs/investigation.md) ("Device calibration and the confirmation loop", "Cloud FPGA (AWS F2)") | INV-07: GPU microbenchmarks (memory bandwidth, paged KV gathers, matmul bf16/fp8, attention, host link, real vLLM step, power states and power against utilisation), the fit to efficiency curves and a power model with 20% held out, the opt-in fitted device model in `Disaggregated_Inference_Sim` (`--device-model fitted:FILE`, `--project TARGET`), and the confirmation loop. Prepared and tested on synthetic data only; no measurement yet |
| [`results/investigation/inv05_node_energy.md`](results/investigation/inv05_node_energy.md), `inv05_node_energy.json`, `inv05_sram_asic_preset.json`, `scripts/inv05_node_table.py`, `model/node_energy.py`, `model/test_node_energy.py`, `scripts/inv05/` | INV-05: cited table of energy per operation and per bit at 7, 5 and 3 nm (27 of 42 cells filled; DeepScaleTool scaling stops at 7 nm), CACTI 22 nm SRAM runs, adapter for ASIC energy per token, and the prepared Yosys-to-ASAP7 script (not yet run: no heavy slot, no approved timing tool) |
| [`results/investigation/inv06_screening.md`](results/investigation/inv06_screening.md), `inv06_screening.json`, [`results/investigation/inv06_gpu_predictions.json`](results/investigation/inv06_gpu_predictions.json), `scripts/gpu_power/predict.py` | INV-06: ranking and routing of every simulator lever (R4, 2,124 runs, sensitivity to the uncertain inputs), and the simulator's GPU predictions on T4, L4, A100 and H100, committed before any GPU run |
| [`results/investigation/inv08_memory_hierarchy.md`](results/investigation/inv08_memory_hierarchy.md), `inv08_memory_hierarchy.json`, [`results/investigation/design_decisions.json`](results/investigation/design_decisions.json), `inv08_*.png`, `scripts/inv08_memory_hierarchy.py`, `scripts/inv08_design_decisions.py` | INV-08: the design decisions table (above the research questions in `docs/investigation.md`) and the memory-hierarchy sweep (where the weights and the KV live, chips per model, dense or mixture-of-experts, cost per successful task against H100 and B200), rung R4 |
| [`results/investigation/inv10_pipeline_overlap.md`](results/investigation/inv10_pipeline_overlap.md), `inv10_pipeline_overlap.json`, `scripts/inv10_pipeline_overlap.py` | INV-10: opt-in micro-batch pipelining across stages in the simulator and a re-run of the pipelined placements of INV-08 (decisions 3, 9 and 12 updated), rung R4 |
| [`results/investigation/inv11_public_traces.md`](results/investigation/inv11_public_traces.md), `inv11_public_traces.json`, `model/public_trace_stats.py` (tests: `model/test_public_trace_stats.py`) | INV-11: a second workload source: the INV-03 and INV-09 statistics on three published agent-trajectory datasets (4,497 sampled, licences CC-BY-4.0 and MIT, one open tokenizer; aggregates only, no trajectory text), the comparison with the author's own traces, and the `agent_public` preset (`fit_params`, no tool timings because the data has none) |
| [`results/investigation/inv23_timed_public_traces.md`](results/investigation/inv23_timed_public_traces.md), `inv23_timed_public_traces.json`, `model/tracelab_stats.py` (tests: `model/test_tracelab_stats.py`), `scripts/inv23_report.py`, `model/trace_stats.py` (split by model) | INV-23: the INV-03 statistics on TraceLab (arXiv 2606.30560, CC BY 4.0), a timed public corpus of Claude Code and Codex sessions (665,453 model calls, 8,058 sessions, 52 users; aggregates only): the long tool tail and the cached-prefix shape reproduce, the tool share of task time does not (20% to 48% against the author's 53% to 88%); call length by model in the author's traces (the 3.2 s against 4.8 s gap is the model) and in TraceLab (unattended Opus calls shorter than interactive); the timed `agent-timed-public*` presets (pooled, interactive, unattended, one per model tier); results on RQ-13, RQ-14, RQ-16 and design decision 1 |
| [`results/investigation/inv12_who_schedules.md`](results/investigation/inv12_who_schedules.md), `inv12_who_schedules.json`, `inv12_sched_placement_raw.json`, `scripts/inv12_who_schedules.py` | INV-12: who schedules, an on-chip runtime or the host (design decision 11): an opt-in scheduling-placement model in the simulator (host, on-chip, one step ahead), 480 runs over three chips, two model sizes and the two agent workloads; a host round trip of 2 to 50 us costs 0.1% to 1.1% of busy time at 5 to 24 ms steps, host scheduler time is what costs (rung R4, assumptions stated) |
| [`results/investigation/inv13_three_workloads.md`](results/investigation/inv13_three_workloads.md), `inv13_three_workloads.json`, `inv13_raw_tables.json`, `scripts/inv13_three_workloads.py` | INV-13: the main findings of INV-06, INV-08, INV-09 and INV-12 on three workloads (the assumed trace, one author's measured sessions, and INV-11's public-trace fit with borrowed tool waits): 22 of 29 keep sign and winner on all three; what changes is the size of the prefix-caching gain, the best tool-wait KV policy and the cheapest 8B placement (rung R4, assumptions stated); the simulator gains `--workload agent-public` |
| [`results/investigation/inv15_speed_vs_capacity.md`](results/investigation/inv15_speed_vs_capacity.md), `inv15_speed_vs_capacity.json`, `scripts/inv15_speed_vs_capacity.py` | INV-15: where a speed-first SRAM design beats a capacity-first HBM design, mapped over the input-to-output token ratio and the tool share of task time (Llama-3-70B and 8B, one seed, rung R4, assumptions stated): the capacity-first design is cheaper in every cell, the speed-first design faster in every cell; site page `/levers/speed-vs-capacity` (`site/crossover.py`) |
| [`results/investigation/inv19_probe_audit.md`](results/investigation/inv19_probe_audit.md), `inv19_probe_audit.json`, [`inv19_site_wording.md`](results/investigation/inv19_site_wording.md), `scripts/inv19_probe_audit.py` | INV-19: audit of the capacity probe: the 2.75x between INV-08 and INV-15 traced to one cell 0.6 points under the 90% target (the two probes are the same code), six cells x five seeds under the old probe and an opt-in bracketing probe (rung R4): the old probe's cost ratio has a seed spread of 4% to 128% and credited the speed-first cluster 14x to 40x too little capacity; with a measured capacity the cost ratio is 1.1x to 27x and INV-17's break-even value of time falls to a few dollars an hour; consequences for each range quoted in INV-15, INV-16 and INV-17, and proposed site wording |
| [`results/investigation/inv20_corrected_crossover.md`](results/investigation/inv20_corrected_crossover.md), `inv20_corrected_crossover.json`, `inv20_map_raw.json`, `scripts/inv20_corrected_crossover.py`, `scripts/test_inv20_corrected_crossover.py` | INV-20: INV-15's speed-first against capacity-first map re-run with INV-19's bracketing capacity probe (rung R4): 70B on the 6 x 6 grid with 2 seeds, 8B on 3 x 3, the three measured workloads, INV-18's per-stage cross-check and INV-16's KV ladder; With a measured capacity the capacity-first design is cheaper per successful task in all 36 of 36 cells of the 70B map and in every one of the 72 cell-seeds, by 1.3x to 47x; the gap is 1.3x to 1.7x in the coding corner and 13x to 47x in the reasoning corner. There is no cost crossover on this map: the closest cell is the coding shape (309 input tokens per output token) at a 2% tool share at 1.3x (1.1x to 1.6x over two seeds), and no seed of any cell favours the speed-first design. The break-even value of time is $1.38 to $71 an hour at 70B and $0.97 to $8.90 at 8B: the faster design has the lower total cost for someone waiting at a developer's wage, and not for an unattended agent. A dated correction of INV-15, INV-16 and INV-17 is in the write-up; the site and decisions 1, 3, 4, 9, 10 and 12 are updated. |
| [`results/investigation/inv22_ngram_drafter.md`](results/investigation/inv22_ngram_drafter.md), `inv22_ngram_drafter.json`, `inv22_sim_runs.json`, [`inv22_respec_prediction_2026-12-05.json`](results/investigation/inv22_respec_prediction_2026-12-05.json), `scripts/inv22_ngram_drafter.py`, `scripts/test_inv22_ngram_drafter.py` | INV-22: a prompt-lookup (n-gram) drafter in the simulator (rung R4, calibrated on the first L4 run) and why the first GPU run missed on n-gram speculation: the committed head-drafter prediction (+6.6% and +10.1% energy per task) against the measured -33.1% and -25.1%, the calibrated lookup drafter's -30.6% and -23.9% (a consistency check on the same run, with speed overstated at concurrency 8), the speculative lever with both drafters on INV-06's twelve cells over a share axis and the CPU search cost, and the dated prediction for the next GPU run (the `respec` preset, range between two acceptance curves). The earlier predictions are untouched. |
| [`results/investigation/inv22b_respec_score.md`](results/investigation/inv22b_respec_score.md), `inv22b_respec_score.json`, `scripts/inv22b_respec_score.py`, `scripts/test_inv22b_respec_score.py`, [`results/gpu_power/colab_l4_respec_2026-12-05/`](results/gpu_power/colab_l4_respec_2026-12-05/) (results zip and analysis) | INV-22b: the respec GPU run (Colab L4, Llama-3.2-1B, vLLM 0.34.0, concurrency 8, three repeats, version-2 prompts, outputs forced to length; rung R1-GPU) scored against the INV-22 prediction committed before it, per repeat and as a mean: energy per task and tokens/s/user beyond the predicted range (more saving, more speed), task latency p50 inside it on the mean, mean acceptance length 3.81 against a predicted 1.74 to 2.45. The prompts' repeated-4-gram share (0.109) does not explain the acceptance (the first run's prompts: 0.366, acceptance 3.47); the run stored no outputs, so repetition of the model's own forced-length output is the candidate and is not measured. The INV-22 acceptance curve stays unconfirmed. Harness change behind a new preset, defaults unchanged: `respec_eos` (natural stops, output token ids and self-repetition and context-echo shares stored; `--natural-stop`, `--output-stats`), to be run on the L4 by the owner. Decision 8 updated. |
| [`results/investigation/inv17_value_of_latency.md`](results/investigation/inv17_value_of_latency.md), `inv17_value_of_latency.json`, `inv17_winner_maps.png`, `scripts/inv17_value_of_latency.py`, `scripts/test_inv17_value_of_latency.py`, [`design_decisions_row12_inv17.md`](results/investigation/design_decisions_row12_inv17.md) | INV-17: what a faster task is worth: the break-even value of time at which the speed-first design wins on total cost per task, for every INV-15 cell, the three measured workloads, three value-of-time scenarios and the tool-share sensitivity (post-processed from existing results, rung R4, assumptions stated) |
| [`results/investigation/inv16_model_churn.md`](results/investigation/inv16_model_churn.md), `inv16_model_churn.json`, `scripts/inv16_model_churn.py` | INV-16: does a smaller KV per token (latent attention, sliding-window hybrid) or a mixture of experts (Mixtral-8x22B) move the memory answers? INV-15's map at 3 x 3 per shape, a KV-multiplier ladder down to 1/16 of dense GQA, and a second seed of INV-15's 70B map (rung R4): no crossover, the capacity-first design moves further ahead; a cell's cost ratio moves up to 69% between seeds |
| [`results/investigation/inv18_stage_fill.md`](results/investigation/inv18_stage_fill.md), `inv18_stage_fill.json`, `inv18_stage_fill_runs.json`, `scripts/inv18_stage_fill.py`, `scripts/test_inv18_stage_fill.py`, [`design_decisions_inv18.md`](results/investigation/design_decisions_inv18.md) | INV-18: does pipeline stage fill hold: the speed-first design simulated with every pipeline stage its own server at 1x to 24x the INV-15 probe's sessions (42 runs, rung R4), the achieved stage busy fraction, the binding limit, and INV-15's cost ratio and INV-17's break-even recomputed at the simulated fill (provisional until INV-19's capacity probe); proposed updates to decisions 3, 9 and 12 |
| [`results/investigation/inv09_tool_call_stats.md`](results/investigation/inv09_tool_call_stats.md), `inv09_tool_call_stats.json`, `model/tool_call_stats.py`, [`results/investigation/inv09_tool_calling.md`](results/investigation/inv09_tool_calling.md), `inv09_tool_calling.json`, `design_decisions_row14.json` | INV-09: tool calls measured in real agent traces (aggregates only) and a screen of tool-calling levers (R4, 752 runs), routed to the rung that can verify each |
| `docs/verification_plan.md` | How each requirement is checked: golden model, levels, block chains, coverage, formal, mutation, CI, power method |

## Origin

The decoder RTL comes from [LLM_Transformer_Decoder_RTL](https://github.com/BrendanJamesLynskey/LLM_Transformer_Decoder_RTL)
(same author, MIT). This repository extends it into a full model on a board.

## License

MIT. See `LICENSE`.
