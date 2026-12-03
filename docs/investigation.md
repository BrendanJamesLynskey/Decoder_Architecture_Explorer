# Investigation: optimising a system for agentic workloads (draft specification section, 3 Dec 2026)

> **Draft.** Every REQ-INV row is *(SHOULD, provisional)* and waits for the owner's confirmation. The requirements in
> `docs/specification.md` stay as written; they are the platform these questions run on. Decision record: DEC-14.

## Aim

Find out how much each known lever improves inference for **agentic workloads**, and how those gains change with scale.
An agentic workload is a chain of model calls separated by tool waits, where input tokens outnumber output tokens, many
calls share a long prefix, replies are often short and structured, and sessions spend most of their time idle.

The token engine (a bit-exact decoder in FPGA fabric, checked against a golden model) is the measuring instrument. The
results are comparisons and trends, each tagged with the rung of evidence that produced it. The unit of account is the
task (a whole chain of calls), with per-call measures (TTFT, TPOT, tokens/s/user) reported beside it.

## Evidence ladder

Each lever is measured on the lowest rung it can reach, and each rung is checked against the rung below before its
numbers are used.

| Rung | What it measures | Checked against |
|---|---|---|
| R1 Board | The engine on the Nexys A7 (2 layers, d_model 64): cycles, wall time, board power and idle power from a USB power meter, driven by a scripted agent loop (REQ-API-2) | The golden model, bit for bit; R2 cycles, which must match exactly |
| R2 RTL simulation | The same RTL in simulation: cycles per stage, bit-exact outputs, energy from switching activity (Vivado out-of-context power with SAIF), area and timing from Vivado; scaled configurations once the generator exists | The golden model; R1 on the shared configuration |
| R3 Engine cost model | An analytical model of the engine's cycles per stage, memory traffic and energy, fitted to R2. Fast what-if sweeps for any configuration and any agent trace. Source: `model/engine_cost_model.py` | R2 on cases not used in the fit; the maximum held-out error is printed beside every figure |
| R4 System simulation | Real-scale systems, with agent sessions (tool waits, prefix growth, fan-out) in `Disaggregated_Inference_Sim`. Reference systems: GPUs (H100, B200 class) and a generic SRAM-heavy transformer ASIC, each from a roofline device model. TTFT, TPOT, tokens/s/user against tokens/s per device, goodput, energy per task | R3 at overlapping points; published serving numbers where they exist |

Three rules keep the trends credible:

1. Every extrapolated figure prints its calibration error against the rung below.
2. Every lever result names the rung it came from (R1 measured, R2 simulated, R3 modelled, R4 simulated).
3. Stacked levers are measured together on the same traces and are never multiplied from single-lever gains, because
   gains overlap (prefix reuse and park/resume, for example).

Compute is the owner's PC plus Colab; Verilator is to be added for larger RTL simulations. Method for every figure
(tool and version, flow, clock, how power was obtained) is stated beside it.

## Workload

Results are reported per call and per task. Synthetic agent tasks come from a seeded generator
(`model/agent_traces.py`) with these parameters: steps per task, system-prompt and tool-definition length, input growth
per turn, output-length mix (short tool calls against long reasoning), tool-wait distribution, and fan-out (sub-agents
sharing a prefix). The `tiny` preset fits the engine (context 128, vocabulary 512); the `realistic` preset has thousands
of tokens per step for R4. A real scripted agent loop on the board (R1) anchors the synthetic traces.

## Research questions

Each question names its lever, the rungs it can reach and the result that would count against the expectation.
Expectations are written before the measurement and are kept if they turn out wrong.

| ID | Lever | Question | Rungs | Expectation, and what would contradict it |
|---|---|---|---|---|
| RQ-1 | Weight and activation precision (Q8.8, w8a8) | How much does INT8 weights and activations cut energy per task and weight memory, and at what accuracy cost, as model size grows? | R1 R2 R3 R4 | Memory halves; energy per task falls less than memory because the LayerNorm, softmax and residual stay Q8.8. Contradicted if the energy saving is below the memory saving at every size. |
| RQ-2 | KV precision (kv8, kv4) | At what context length does a smaller KV format change sessions per device, and what does it cost in next-token agreement? | R2 R3 R4 | KV footprint matters only once KV bytes rival weight bytes; at context 128 on the tiny model it should change nothing measurable in time. Contradicted if cycles or time per token change at the built size. |
| RQ-3 | Prefill mode (skip the LM head) | How much time and energy per task does skipping the final LayerNorm, LM head and sampler on prompt tokens save, as the share of prompt tokens grows? | R2 R3 R4 | 28% fewer cycles per prompt token at position 0 and 21% at position 127 (measured, R2); the task saving follows the prompt-token share. Contradicted if R3 differs from R2 by more than its printed error. |
| RQ-4 | Constrained decoding (token mask) | How do cycles per generated token and retries per task fall as the allowed set shrinks? | R2 R3 R4 | Cycles fall by 64 per masked row (measured, R2); retries fall to zero. Contradicted if a tight mask saves less than 20% of a generated token's cycles at position 0. |
| RQ-5 | Prefix reuse (KV snapshot) | How much does prefix reuse cut energy per agent task as shared-prefix length grows, and where does the saving stop growing? | R3 R4, R2 once built | The saving grows with the shared fraction of the input and flattens as new tokens and output dominate. Contradicted if the saving is not monotonic in prefix length at fixed new tokens per step. |
| RQ-6 | Park and resume across tool waits | For which tool-wait lengths and context lengths is keep, swap or recompute cheapest in time and in energy? | R3 R4, R2 once built | Recompute wins for short contexts and long waits only when idle power is high; swap wins once the move cost is below the recompute cost. Contradicted if one option wins at every wait length. |
| RQ-7 | Concurrency (sessions per engine) | What does interleaving N sessions do to the engine's tokens/s/user and aggregate tokens/s? | R3 R4, R2 once built | A single serial engine gains no aggregate throughput from N sessions (the multiply-accumulate unit is already busy); it only hides tool waits. Contradicted if aggregate tokens/s rises with N at zero tool wait. |
| RQ-8 | Speculative decoding (verify k drafted tokens) | At which acceptance rate does verifying k tokens as a short prefill burst beat k single-token steps? | R3 R4 | The break-even acceptance rate falls as the LM head's share of a token's cycles grows. Contradicted if verify-k never beats single steps at an acceptance rate below 100%. |
| RQ-9 | Idle power (clock and block-RAM enables) | What share of energy per task is idle, and how much does cutting idle power change energy per task as the tool-wait fraction grows? | R1 R2 R3 R4 | The idle share approaches the tool-wait fraction when idle power is a large fraction of active power, as it is in FPGA fabric (clock tree). Contradicted if the idle share of energy is below the idle share of time at every tool-wait fraction. |
| RQ-10 | Parallelism (multiply-accumulate lanes, array width) | How do time and energy per task scale with the number of multiply-accumulate lanes, and where does the serial remainder (LayerNorm, softmax, sampler) take over? | R2 R3 R4 | Time follows 1/lanes until the serial stages dominate; energy per task falls more slowly than time. Contradicted if energy per task falls as fast as time. |
| RQ-11 | Weights on chip against off chip | When do weights in block RAM beat weights streamed from DDR, in time and in energy per token, as model size grows? | R2 R3 R4 | On-chip weights win for as long as the model fits; the gap is the weight-traffic energy. Contradicted if the DDR option is within 10% in energy per token at a model that fits. |
| RQ-12 | Prefill and decode disaggregation, chunked prefill | For agent traces, does separating prefill from decode raise goodput under separate TTFT and TPOT limits, and does it still pay when most input is a cached prefix? | R3 R4 | The benefit shrinks as the cached share grows, because the prefill work itself shrinks. Contradicted if goodput gain grows with the cached share. |

## Acceptance rows

Provisional until the owner confirms. Rung gives where the check is made.

| ID | Requirement | Acceptance | Rung | Status |
|---|---|---|---|---|
| REQ-INV-1 | *(SHOULD, provisional)* Every extrapolated figure prints its calibration error. | In each results table, every R3 or R4 figure has beside it the largest error found when the rung below was checked on cases not used in the fit. | R3 R4 | Pending |
| REQ-INV-2 | *(SHOULD, provisional)* Every lever result names its rung. | Each lever-table row states R1 measured, R2 simulated, R3 modelled or R4 simulated, and the method (tool, version, flow, clock, power method). | all | Pending |
| REQ-INV-3 | *(SHOULD, provisional)* Stacked levers are measured together. | For each pair or set of levers that overlap, a run with all of them on is reported next to the single-lever runs on the same traces; no combined figure is a product of single-lever gains. | R3 R4 | Pending |
| REQ-INV-4 | *(SHOULD, provisional)* Expectations are stated before measurement and negative results are kept. | The expectation column of each RQ is committed before its first measurement; a result that contradicts it stays in the lever table with the same prominence. | all | Pending |
| REQ-INV-5 | *(SHOULD, provisional)* The R3 engine model reproduces the R2 cycle counts. | At the built configuration the model equals every logged R2 cycle formula (full, prefill and masked tokens) exactly; on cases not used in the fit (positions, top-k values, mask sizes) the maximum error is printed. | R3 | Pending |
| REQ-INV-6 | *(SHOULD, provisional)* Agent traces are seeded and reproducible. | The trace generator gives byte-identical output for the same seed and parameters; the presets and every parameter are documented, and each default value carries its source or the label "assumption". | R3 R4 | Pending |
| REQ-INV-7 | *(SHOULD, provisional)* Results are reported per task. | Time per task, energy per task and the split into prefill, decode, idle and park/restore are reported, with the idle share of time and of energy. | R2 R3 R4 | Pending |
| REQ-INV-8 | *(SHOULD, provisional)* Energy is reported with its method. | Each energy figure states the power source (for example Vivado 2025.2, out of context, vectorless, 0.418 W; or SAIF-based), the clock and the time base; vectorless figures are labelled as such. | R2 R3 | Pending |
| REQ-INV-9 | *(SHOULD, provisional)* The system simulation is checked against the engine model. | At the points where R3 and R4 overlap, the R4 figures agree with R3 to within the printed error, or the difference is reported and explained. | R4 | Pending |
| REQ-INV-10 | *(SHOULD, provisional)* Trends against scale are reported with their validated range. | Each trend chart marks the sizes that R2 has checked and the sizes that are extrapolated; size scaling stays marked unvalidated until scaled RTL configurations have been simulated. | R2 R3 | Pending |
| REQ-INV-11 | *(SHOULD, provisional)* A scripted agent loop anchors the synthetic traces on the board. | A scripted agent task runs on the board through the host API; its cycles and time per step are compared with R3 on the same step list, and the difference is reported. | R1 | Pending |
| REQ-INV-12 | *(SHOULD, provisional)* Each lever that exists only in the model is labelled "modelled". | A lever not built in RTL (prefix reuse, park and resume, concurrency, speculative verify-k, off-chip weights) is marked "modelled" with its assumed bandwidths and latencies until an R2 build has measured it. | R3 | Pending |

## Status of the ladder (3 Dec 2026)

- R1: engine on the board not yet run (REQ-PERF-1 needs the full board build).
- R2: cycles per stage measured in simulation (`results/investigation/inv01_probe_stages.json`); energy from the
  vectorless estimate only.
- R3: first version (`model/engine_cost_model.py`); results in `results/investigation/README.md`.
- R4: not started; `Disaggregated_Inference_Sim` needs agent sessions (next phase).
