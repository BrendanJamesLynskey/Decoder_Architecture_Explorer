# Investigation INV-04: measured GPU energy for agentic serving

Source: `gpu_power_results.zip`. Every figure below states how it was obtained; nothing here is a simulation except the section that says so.

## Headline

- At concurrency 2 the largest change in energy per task is `all_on`: -56.7% against the baseline (single repeat, no spread).
- At concurrency 8 the largest change in energy per task is `all_on`: -59.1% against the baseline (single repeat, no spread).
- The R4 simulator's J per token differs from the measurement by a median of 51.2% (maximum 64.9%) over 8 configurations.
- Predicted against measured change in task latency p50 (datasheet-preset simulator, predictions written before the run): median absolute error 10.6 percentage points over 12 configurations.
- Predicted against measured change in tok/s/user (datasheet-preset simulator, predictions written before the run): median absolute error 15.3 percentage points over 12 configurations.
- Predicted against measured change in tok/s/GPU (datasheet-preset simulator, predictions written before the run): median absolute error 17.7 percentage points over 12 configurations.
- Predicted against measured change in J/task (datasheet-preset simulator, predictions written before the run): median absolute error 17.0 percentage points over 12 configurations.

## Setup

| Item | Value |
|---|---|
| GPU | NVIDIA L4, 22.49 GB, compute capability 8.9, power limit 72.0 W, MIG: False |
| Driver, CUDA runtime | 580.82.07, 13.0 |
| vLLM, torch, transformers, nvidia-ml-py | 0.34.0, 2.14.0, 5.22.2, 13.615.71 |
| Model | meta-llama/Llama-3.2-1B-Instruct, max length 16384 |
| Workload | INV-03 fit, class `interactive`; lengths scaled by 0.10488 (fit system+user+steps x growth to 60% of the model length), steps capped at 8, tool waits capped at 5.0 s, fan-out off |
| Energy source | energy_counter |
| Repeats | 1 per configuration and concurrency |

## Results

Mean ± sample sd over the repeats (no sd with one repeat). Energy is idle-inclusive: the whole window, tool waits included.

| Config | Conc | tok/s/GPU | tok/s/user | TTFT p50/p95 (s) | TPOT p50/p95 (ms) | J/token (incl. idle) | J/token (active) | J/task | Mean W | Idle W | Prefix hit |
|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline | 2 | 46.9 | 78.3 | 0.384 / 0.641 | 12.2 / 17.7 | 1.2 | 0.588 | 411 | 56.4 | 28.8 | n/a |
| baseline | 8 | 101 | 40.7 | 0.48 / 1.88 | 31.9 / 61.1 | 0.669 | 0.366 | 152 | 67.7 | 30.6 | n/a |
| prefix_cache | 2 | 54.4 | 83.6 | 0.0419 / 0.253 | 11.6 / 15.2 | 1.02 | 0.443 | 349 | 55.5 | 31.4 | 85.2% |
| prefix_cache | 8 | 148 | 68 | 0.0713 / 0.485 | 13.8 / 21.5 | 0.429 | 0.211 | 97.2 | 63.6 | 32.4 | 84.1% |
| kv_fp8 | 2 | 47.6 | 83.2 | 0.395 / 0.658 | 11.3 / 17 | 1.2 | 0.533 | 411 | 57.2 | 31.9 | n/a |
| kv_fp8 | 8 | 111 | 40.7 | 0.471 / 1.76 | 28.8 / 58.1 | 0.617 | 0.328 | 140 | 68.6 | 32.1 | n/a |
| chunked_prefill | 2 | 46.8 | 78.5 | 0.405 / 0.63 | 12.2 / 16.8 | 1.23 | 0.57 | 421 | 57.7 | 31 | n/a |
| chunked_prefill | 8 | 108 | 39.9 | 0.48 / 1.97 | 30.4 / 51.7 | 0.637 | 0.339 | 144 | 68.8 | 32.2 | n/a |
| spec_ngram | 2 | 65.1 | 240 | 0.392 / 0.646 | 4 / 10.8 | 0.804 | 0.323 | 275 | 52.3 | 31.3 | n/a |
| spec_ngram | 8 | 130 | 92.5 | 0.512 / 1.74 | 15.6 / 63.3 | 0.501 | 0.248 | 113 | 65.3 | 32.9 | n/a |
| structured | 2 | 31.9 | 73.6 | 0.398 / 0.487 | 12.1 / 28.5 | 1.77 | 0.807 | 306 | 56.6 | 30.9 | n/a |
| structured | 8 | 60.8 | 33.7 | 0.411 / 1.76 | 41.8 / 109 | 1.12 | 0.575 | 114 | 67.8 | 32.9 | n/a |
| all_on | 2 | 47.5 | 228 | 0.0356 / 0.256 | 4.46 / 21.9 | 0.892 | 0.238 | 178 | 42.4 | 31 | 84.9% |
| all_on | 8 | 93.7 | 142 | 0.117 / 0.429 | 8.46 / 73.1 | 0.526 | 0.183 | 61.9 | 49.3 | 32.2 | 83.9% |

## Lever deltas against the baseline (same concurrency)

| Config | Conc | J/task | J/token (incl. idle) | tok/s/GPU | tok/s/user | TTFT p50 | TPOT p50 | Task latency p50 |
|---|---|---|---|---|---|---|---|---|
| prefix_cache | 2 | -15.0% (n=1, no spread) | -15.0% (n=1, no spread) | +15.8% (n=1, no spread) | +6.7% (n=1, no spread) | -89.1% (n=1, no spread) | -5.3% (n=1, no spread) | -10.7% (n=1, no spread) |
| prefix_cache | 8 | -35.8% (n=1, no spread) | -35.8% (n=1, no spread) | +46.4% (n=1, no spread) | +67.1% (n=1, no spread) | -85.1% (n=1, no spread) | -56.7% (n=1, no spread) | -44.3% (n=1, no spread) |
| kv_fp8 | 2 | +0.1% (n=1, no spread) | +0.1% (n=1, no spread) | +1.4% (n=1, no spread) | +6.3% (n=1, no spread) | +2.8% (n=1, no spread) | -7.6% (n=1, no spread) | -1.5% (n=1, no spread) |
| kv_fp8 | 8 | -7.8% (n=1, no spread) | -7.8% (n=1, no spread) | +9.9% (n=1, no spread) | -0.1% (n=1, no spread) | -1.8% (n=1, no spread) | -9.5% (n=1, no spread) | -7.9% (n=1, no spread) |
| chunked_prefill | 2 | +2.6% (n=1, no spread) | +2.6% (n=1, no spread) | -0.3% (n=1, no spread) | +0.2% (n=1, no spread) | +5.6% (n=1, no spread) | -0.2% (n=1, no spread) | +0.1% (n=1, no spread) |
| chunked_prefill | 8 | -4.7% (n=1, no spread) | -4.7% (n=1, no spread) | +6.8% (n=1, no spread) | -2.0% (n=1, no spread) | +0.0% (n=1, no spread) | -4.5% (n=1, no spread) | -9.8% (n=1, no spread) |
| spec_ngram | 2 | -33.1% (n=1, no spread) | -33.1% (n=1, no spread) | +38.6% (n=1, no spread) | +206.9% (n=1, no spread) | +2.1% (n=1, no spread) | -67.3% (n=1, no spread) | -24.9% (n=1, no spread) |
| spec_ngram | 8 | -25.1% (n=1, no spread) | -25.1% (n=1, no spread) | +28.8% (n=1, no spread) | +127.3% (n=1, no spread) | +6.7% (n=1, no spread) | -51.1% (n=1, no spread) | -14.7% (n=1, no spread) |
| structured | 2 | -25.4% (n=1, no spread) | +47.7% (n=1, no spread) | -32.0% (n=1, no spread) | -6.0% (n=1, no spread) | +3.7% (n=1, no spread) | -1.2% (n=1, no spread) | -12.6% (n=1, no spread) |
| structured | 8 | -25.1% (n=1, no spread) | +66.9% (n=1, no spread) | -39.9% (n=1, no spread) | -17.1% (n=1, no spread) | -14.4% (n=1, no spread) | +31.2% (n=1, no spread) | +2.8% (n=1, no spread) |
| all_on | 2 | -56.7% (n=1, no spread) | -25.8% (n=1, no spread) | +1.2% (n=1, no spread) | +191.0% (n=1, no spread) | -90.7% (n=1, no spread) | -63.5% (n=1, no spread) | -35.8% (n=1, no spread) |
| all_on | 8 | -59.1% (n=1, no spread) | -21.3% (n=1, no spread) | -7.4% (n=1, no spread) | +248.4% (n=1, no spread) | -75.7% (n=1, no spread) | -73.4% (n=1, no spread) | -59.5% (n=1, no spread) |

### Workload check: output tokens per task

- `structured` at concurrency 2: output tokens per task -49.5% against the baseline. The lever changed the workload (the model stopped earlier or later), so J/task and task latency are not a like-for-like speed-up; compare J/token.
- `structured` at concurrency 8: output tokens per task -55.1% against the baseline. The lever changed the workload (the model stopped earlier or later), so J/task and task latency are not a like-for-like speed-up; compare J/token.
- `all_on` at concurrency 2: output tokens per task -41.6% against the baseline. The lever changed the workload (the model stopped earlier or later), so J/task and task latency are not a like-for-like speed-up; compare J/token.
- `all_on` at concurrency 8: output tokens per task -48.1% against the baseline. The lever changed the workload (the model stopped earlier or later), so J/task and task latency are not a like-for-like speed-up; compare J/token.

Charts: `inv04_interactivity_vs_throughput.png`, `inv04_energy_pareto.png`, `inv04_lever_deltas.png`, `inv04_sim_vs_measured.png`.

## Comparison with the R4 simulator (`Disaggregated_Inference_Sim`)

Device `l4`, model `llama3.2-1b`. Simulator run colocated on one device, paged KV, sessions at the measured session rate, turns = mean steps, think time = mean capped tool wait (the simulator draws it exponentially, the harness lognormally), new input per turn = mean new input of later steps, system prompt of the scaled length. Error = (simulator - measured) / measured, measured idle-inclusive.

| Config | Conc | J/token sim | J/token measured | error | J/task sim | J/task measured | error | TPOT p50 error |
|---|---|---|---|---|---|---|---|---|
| baseline | 2 | 0.431 | 1.2 | -64% | 145 | 411 | -65% | +8% |
| baseline | 8 | 0.413 | 0.669 | -38% | 93.4 | 152 | -38% | -61% |
| prefix_cache | 2 | 0.367 | 1.02 | -64% | 123 | 349 | -65% | +1% |
| prefix_cache | 8 | 0.29 | 0.429 | -32% | 65.8 | 97.2 | -32% | -13% |
| kv_fp8 | 2 | 0.425 | 1.2 | -65% | 143 | 411 | -65% | +8% |
| kv_fp8 | 8 | 0.388 | 0.617 | -37% | 87.8 | 140 | -37% | -57% |
| chunked_prefill | 2 | 0.432 | 1.23 | -65% | 145 | 421 | -66% | +5% |
| chunked_prefill | 8 | 0.4 | 0.637 | -37% | 90.6 | 144 | -37% | -59% |

Median absolute error of J per token: 51.2%; maximum: 64.9%. The simulator's power coefficients are datasheet-based and labelled illustrative; this table is their first calibration against a measurement.
- `spec_ngram` at concurrency 2 not compared: the simulator has no n-gram speculation (its speculative mode needs a draft model and an assumed acceptance rate).
- `spec_ngram` at concurrency 8 not compared: the simulator has no n-gram speculation (its speculative mode needs a draft model and an assumed acceptance rate).
- `structured` at concurrency 2 not compared: the simulator has no constrained-decoding lever.
- `structured` at concurrency 8 not compared: the simulator has no constrained-decoding lever.
- `all_on` at concurrency 2 not compared: the combination includes levers the simulator does not model.
- `all_on` at concurrency 8 not compared: the combination includes levers the simulator does not model.

## Predicted against measured (INV-06, datasheet presets)

Simulator e963e96, GPU `l4`. Change from the baseline at the same concurrency, predicted by the simulator on the datasheet preset (predict.py; written before the run) against measured. error_pp = predicted - measured, in percentage points. sign_agrees is left empty when either change is under 0.5%.

| Config | Conc | task latency p50: pred / meas / err | tok/s/user: pred / meas / err | tok/s/GPU: pred / meas / err | J/task: pred / meas / err |
|---|---|---|---|---|---|
| prefix_cache | 2 | -8.9% / -10.7% / +1.7 pp | +3.3% / +6.7% / -3.4 pp | +12.2% / +15.8% / -3.6 pp | -18.5% / -15.0% / -3.4 pp |
| prefix_cache | 8 | -31.0% / -44.3% / +13.3 pp | +36.9% / +67.1% / -30.2 pp | +21.4% / +46.4% / -25.0 pp | -26.9% / -35.8% / +9.0 pp |
| kv_fp8 | 2 | -1.9% / -1.5% / -0.4 pp | +5.6% / +6.3% / -0.7 pp | +1.8% / +1.4% / +0.4 pp | -2.3% / +0.1% / -2.4 pp |
| kv_fp8 | 8 | -2.8% / -7.9% / +5.1 pp | +13.5% / -0.1% / +13.5 pp | +1.9% / +9.9% / -8.1 pp | -3.4% / -7.8% / +4.4 pp |
| chunked_prefill | 2 | -0.5% / +0.1% / -0.6 pp | +1.3% / +0.2% / +1.1 pp | +0.2% / -0.3% / +0.5 pp | +0.8% / +2.6% / -1.8 pp |
| chunked_prefill | 8 | -1.2% / -9.8% / +8.6 pp | +6.0% / -2.0% / +8.1 pp (sign differs) | +2.7% / +6.8% / -4.1 pp | -0.7% / -4.7% / +4.0 pp |
| spec_ngram | 2 | +2.2% / -24.9% / +27.1 pp (sign differs) | -2.9% / +206.9% / -209.8 pp (sign differs) | -3.1% / +38.6% / -41.7 pp (sign differs) | +6.6% / -33.1% / +39.7 pp (sign differs) |
| spec_ngram | 8 | +7.5% / -14.7% / +22.2 pp (sign differs) | -5.8% / +127.3% / -133.1 pp (sign differs) | -5.3% / +28.8% / -34.1 pp (sign differs) | +10.1% / -25.1% / +35.3 pp (sign differs) |
| structured | 2 | +0.0% / -12.6% / +12.6 pp | +0.0% / -6.0% / +6.0 pp | +0.0% / -32.0% / +32.0 pp | +0.0% / -25.4% / +25.4 pp |
| structured | 8 | +0.0% / +2.8% / -2.8 pp | +0.0% / -17.1% / +17.1 pp | +0.0% / -39.9% / +39.9 pp | +0.0% / -25.1% / +25.1 pp |
| all_on | 2 | -9.5% / -35.8% / +26.3 pp | +4.9% / +191.0% / -186.1 pp | +11.6% / +1.2% / +10.4 pp | -16.4% / -56.7% / +40.2 pp |
| all_on | 8 | -35.2% / -59.5% / +24.3 pp | +50.5% / +248.4% / -197.9 pp | +22.2% / -7.4% / +29.7 pp (sign differs) | -24.7% / -59.1% / +34.5 pp |

- task latency p50: median absolute error 10.6 pp, maximum 27.1 pp over 12 rows; sign agrees in 7 of 9 comparable rows.
- tok/s/user: median absolute error 15.3 pp, maximum 209.8 pp over 12 rows; sign agrees in 5 of 8 comparable rows.
- tok/s/GPU: median absolute error 17.7 pp, maximum 41.7 pp over 12 rows; sign agrees in 6 of 9 comparable rows.
- J/task: median absolute error 17.0 pp, maximum 40.2 pp over 12 rows; sign agrees in 7 of 9 comparable rows.

## Method notes

- **What NVML measures.** Board power of the GPU: die, HBM and board losses. It excludes the host CPU, DRAM, network and cooling, so a rack-level energy figure is higher by those shares.
- **Sampling.** NVML is polled at 20.0 Hz. Its power reading is averaged inside the driver over an interval of roughly 0.1 to 1 s depending on the part, so it smooths short bursts. Where the GPU has the cumulative energy counter, run energy is the counter's difference between the window ends (counter and integral agree to -2.4% to 0.4% over runs); otherwise power is integrated with the trapezoid rule. The method is named per row.
- **Idle-inclusive and active.** Idle power is measured for the idle period of each run with the model loaded and no requests. Active energy subtracts that idle power over the window. Tool waits are inside the window, as in a real agent fleet, so idle-inclusive figures depend on the wait cap and on concurrency.
- **Load.** Closed loop, a fixed number of sessions per run, a warm-up with other sessions first (so a shared prefix is already cached when prefix caching is on). Sessions are synthetic: lengths come from the INV-03 fit and are scaled down; prompt text is synthetic tool-output-like text, so n-gram speculation sees a plausible but not real acceptance rate. The last sessions of a window run at lower concurrency (tail effect).
- **Shared tenancy.** A rented or Colab GPU may share the host, the power budget and the PCIe fabric with other tenants; a MIG slice shares the board's power reading. The harness refuses MIG unless told otherwise. Neighbour load cannot be observed from inside the VM, so the repeat spread is the only check.
- **Which parts.** Colab offers older parts (T4, L4, A100), so a figure for a modern part (H100, B200) needs the rented-GPU run (`scripts/gpu_power/rented_gpu.md`). Figures from different parts are not interchangeable.
- **Clocks and thermals.** SM and memory clocks and temperature are logged per sample; throttling shows as a clock drop in the CSV. Runs are not thermally equilibrated beyond the idle period and warm-up.

