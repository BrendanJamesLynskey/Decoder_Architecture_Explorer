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
- R4: first lever sweeps (INV-02) and the lever screening with sensitivity (INV-06, see the Screening section below); GPU predictions committed before any GPU run.

## Device calibration and the confirmation loop (INV-07, 4 Dec 2026)

The simulator's device model multiplies datasheet peaks by two constant efficiencies and carries illustrative power
coefficients. INV-07 replaces them, as an opt-in, with curves fitted to measurements on rented hardware, and keeps a loop of
occasional real runs that confirm or correct the model. Rung: the fitted model is R4 (simulation) whose inputs are R1
measurements of a GPU; it says nothing about the FPGA engine.

**Suite and fit.** `scripts/device_bench/bench.py` measures (quick mode on a Colab T4 or L4, full mode on a rented whole
H100, about 60 to 75 minutes by the plan's estimate, not yet measured); `fit.py` fits and writes
`results/investigation/inv07_device_<gpu>.json` and a `.md` write-up. Method: each timed window runs at least a stated
time with NVML power at 10 to 20 Hz (INV-04 logger); a point is the median of repeats; about 20% of each benchmark's points
are held out at random (recorded seed, stratified by benchmark) and the error is the relative error of the achieved rate.
Until a real run exists, every file produced by the tests is synthetic and flagged.

**JSON schema `device_fit_v1`** (read by `disagg-sim --device-model fitted:FILE`):

| Key | Content |
|---|---|
| `schema`, `gpu`, `preset` | `"device_fit_v1"`; the NVML name; the simulator preset whose datasheet peaks the efficiencies are relative to |
| `datasheet` | `peak_flops` (dense bf16), `mem_bw`, `mem_capacity`, `tdp_w`, `fp8_speedup`, `source` |
| `env` | driver, CUDA, torch, vLLM, attention kernel and version, whole device or MIG, power limit, clocks |
| `fit` | `seed`, `holdout_fraction`, `n_points`, `n_train`, `n_holdout`, `source_zip`, `synthetic`, `form`, `created` |
| `curves.<name>` | `form`, `params`, `x`, `y`, `quality` (train, held-out, all-points: MAPE, median, p90, max, R2) |
| `overhead` | `step_s` and its method: near-empty step on a tiny model minus its weight-stream time |
| `power` | `idle_w`, `loaded_idle_w` (and its source), `pj_per_flop`, `pj_per_byte`, `quality` |
| `holdout` | the held-out points per curve and their errors |
| `engine_check` | simulator decode-step time against the measured vLLM step (not used in the fit) |

Curve names: `mem_stream` and `mem_gather` (fraction of peak bandwidth against bytes moved), `matmul_bf16` and `matmul_fp8`
(fraction of peak FLOP/s against M and N times K), `attn_decode` (fraction of peak bandwidth against context per sequence
and sequences), `attn_prefill` (fraction of peak FLOP/s against sequence length and batch), `host_<h2d|d2h>_<pinned|pageable>`
(bytes per second against bytes). Forms: `saturating` e_max x / (x + x_half), `sat2` e_max x/(x + x_half) y/(y + y_half),
`pwl` (piecewise-linear in log x). Power: P = loaded idle + pJ per FLOP x FLOP/s + pJ per byte x byte/s, non-negative least
squares; windows at 97% or more of the board limit are left out (the clocks throttle there).

**Confirmation loop.**

1. Before each rental, the simulator's predictions for that session are committed (INV-06's pre-registered list, plus the
   engine-step and energy predictions the fitted model makes for the planned runs), with the simulator commit and the fit
   file's hash.
2. After the session, `scripts/gpu_power/analyse.py RESULTS.zip --device-model FIT.json` reports, for every configuration,
   the measurement beside both predictions, and `scripts/device_bench/fit.py --check FIT.json NEW.zip` reports each curve's
   error on the new points.
3. Two kinds of check are kept, and neither replaces the other: (a) the uncalibrated datasheet model against the measurement
   (does the model's structure hold with no calibration), and (b) the fitted model on held-out or projected devices against
   the measurement (does calibration transfer). The projected-device check, for example the H100 efficiencies carried to a
   B200, is the only evidence for the projection's assumption.
4. The fit is refitted only when a confirmation misses by more than the stated error: a curve misses when its mean error on
   the new points exceeds 1.5 times the largest of its train MAPE, held-out MAPE and held-out 90th-percentile error
   (`fit.py --check` exits non-zero). Each refit is recorded here with its date and reason.

| Date | Fit | Reason | Result |
|---|---|---|---|
| (none yet) | | No real run exists. | |

## Screening (INV-06, 4 Dec 2026)

Rung R4 throughout; nothing here is measured on hardware. [`results/investigation/inv06_screening.md`](../results/investigation/inv06_screening.md)
(and `.json`) ranks every lever of the system simulator on twelve cells (Llama-3-8B and 70B; H100, B200 and the illustrative
`sram-asic`; the `agent` and `agent-measured` workloads), gives each gain as a range, marks it robust only when its sign holds in every
one-at-a-time perturbation of an uncertain input (static power, tool-wait fraction, shared-prefix length, sub-agent fan-out, offered load,
host-link bandwidth, speculative acceptance, parse-failure probability), names what the gain depends on and the input that limits
confidence in it, and routes each lever to the rung that can verify it best. It is a screen: one-at-a-time and stacked, then one input
moved at a time, not a full factorial (about 10^4 runs). The idle-gating saving is an assumption (50% of static power while a device is
not executing a step, range 25% to 75%); wake latency is not modelled.

**Reading.** (1) Against the bare baseline prefix caching and the tool-wait KV policies are one saving; with a prefix cache the KV policy
adds a median 6% of energy per task (and swap is worse than discarding on the SRAM ASIC). (2) Idle gating is never worse and is worth about
1% of energy per task on H100 and B200 but 5% to 12% on the SRAM ASIC, up to 31% with long tool waits: it depends on the hardware design
and on the assumed saving. (3) Structured output and the LM-head skip are small (about 1% to 4% at most) and rest on assumptions
(parse-failure probability) or on a naive baseline. (4) Disaggregation without a prefix cache loses.

**Routing.** GPU verification set (R1-GPU, INV-04 harness on vLLM): prefix caching, chunked prefill, speculative decoding, KV fp8,
structured output, concurrency. Hardware candidates for the RTL or board rung (R2/R1), in order: idle power through tool waits, KV park
and resume, the token-mask datapath. Simulation only for now: int4 KV and disaggregation.

**Statuses changed by this screening** (R4 only; none moves to measured):

| Item | Status after INV-06 |
|---|---|
| RQ-3 prefill mode | LM-head skip at system level is about 1% of energy per task (range -1% to +3%); not robust; R2 stays the measurement |
| RQ-4 constrained decoding | gain at system level is 0.2% (p = 0.01) to 3% (p = 0.2) of energy per task, set by the assumed parse-failure probability; R2 cycle cost unchanged |
| RQ-5 prefix reuse | gain rises from 1,000 to 32,000 shared tokens on every system (energy per task, median: H100 58% to 71%, B200 50% to 72%, SRAM ASIC 23% to 42%); the flattening is not tested at two points |
| RQ-6 park and resume | no option wins in every cell (swap loses on the SRAM ASIC; keep's gain is the most sensitive to the shared-prefix length); consistent with the expectation, R3/R4 only |
| RQ-7 concurrency | offered load x3 raises tokens/s/device by a median 16% and lowers tokens/s/user by 7% at nonzero tool wait; the serial-engine claim is not tested here |
| RQ-8 speculative decoding | gain in energy per task, median by system, 3% to 16% across acceptance 0.5 to 0.9 (assumed 0.7; largest cell 27%); the break-even is not tested |
| RQ-9 idle power | gain grows with the tool-wait fraction (SRAM ASIC 2.6% to 23% for waits x0.25 to x4); supported at R4, R1/R2 pending |
| RQ-12 disaggregation | disaggregation alone loses (task latency -14%, energy -8%, median); dependence on the cached share not tested here |
| REQ-INV-3 stacked levers | met at R4 for the stacks in the table (each stack run as one configuration, none a product of single gains) |
| REQ-INV-4 expectations before measurement | for the GPU rung: `inv06_gpu_predictions.json` is committed before any GPU run |

**GPU predictions.** `results/investigation/inv06_gpu_predictions.json` (made by `scripts/gpu_power/predict.py` with the datasheet
presets, no fitted device model: kind (a) of the confirmation loop above) predicts each lever's change in task latency, tokens/s/user,
tokens/s/GPU and energy per task on T4, L4, A100 40 GB and H100, for the harness's own scaled sessions as a closed loop. `analyse.py`
reports predicted against measured with the error in percentage points. Owner steps are in `scripts/gpu_power/rented_gpu.md`.

## Tool calling (INV-09, 4 Dec 2026)

Design decision 14: how tool calls flow through a token-in, token-out inference system. Task 1 measured tool calls in the author's own agent sessions (aggregates only: [`results/investigation/inv09_tool_call_stats.md`](../results/investigation/inv09_tool_call_stats.md)); Task 2 added opt-in tool-calling levers to the simulator (early dispatch, parallel calls, jump-forward of grammar-fixed tokens, result handling, resume priority, a per-category wait hint, a host round trip); Task 3 screened them one at a time and stacked on the INV-06 best software stack ([`results/investigation/inv09_tool_calling.md`](../results/investigation/inv09_tool_calling.md), rung R4, 752 runs). Headlines: on the best stack the tool itself is 82% of a task's time; the system-side tool levers together give about +4% task latency p50 and are not robust; shrinking tool results helps more but changes the workload and carries an accuracy risk that is not modelled. Row 14 of the decisions table is in `results/investigation/design_decisions_row14.json` (the table's own file did not exist yet when this was written; the planner merges it).

## Cloud FPGA (AWS F2): what it would calibrate (plan only, no code)

Not started; follows the INV-06 hardware candidates, and the owner confirms the spend before any instance is booked. One
F2 instance carries an AMD Virtex UltraScale+ HBM part (the instance type and its HBM size and bandwidth are to be read from
AWS's page at booking). A session would measure three things that the simulator currently takes from assumptions:

1. **HBM efficiency for the engine's access patterns.** Achieved bandwidth against burst size, number of outstanding
   requests, channel interleaving and access pattern (weight streaming, paged KV-block gathers), from a small memory-test
   kernel and then from the engine's own memory master. Output: curves in the same form as `mem_stream` and `mem_gather`,
   labelled FPGA HBM.
2. **Clock and power for a scaled engine.** Place and route of the engine at a realistic number of lanes on the F2 part
   (maximum clock, resource use), and power from the post-route estimate with switching activity from simulation (the R2
   method), plus whatever power reading the instance exposes (to be confirmed; if there is none, the figure stays an
   estimate and is labelled so).
3. **The cost of each hardware mechanism at realistic size.** Each mechanism (prefix reuse, park and resume, speculative
   verify, a wider array, idle-power gating) built alone and compared with the base build: resources, maximum clock, power,
   and cycles per task from the board where the build runs.

How the results would feed the `sram-asic` and custom-accelerator setting through INV-05's node scaling: items 1 and 3 give
relative costs and efficiencies (a mechanism's extra logic as a fraction of the base engine, HBM efficiency by pattern),
which carry to an ASIC as ratios. Absolute energy and clock would be scaled from the F2 part's node to the target node with
INV-05's table, and the soft-logic gap between an FPGA and an ASIC (published ratios, for example Kuon and Rose, IEEE TCAD
2007, in the region of 35x in area and 14x in dynamic power for soft logic, to be re-read before use) would be applied
explicitly and shown as a range.

Limits. An FPGA is not an ASIC. FPGA static power is a property of the programmable fabric and says nothing about the idle
and leakage power of an SRAM-heavy ASIC, which is the least certain input behind INV-02's finding that the SRAM chip costs
about twice as much per task; F2 cannot calibrate it. HBM efficiency on the FPGA reflects its memory controller and the
engine's own request generator, not a GPU's. Routing and clock results depend on the build, and a larger engine than the
one measured is an extrapolation.
