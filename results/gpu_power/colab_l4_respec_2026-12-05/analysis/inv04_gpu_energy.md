# Investigation INV-04: measured GPU energy for agentic serving

Source: `gpu_power_results.zip`. Every figure below states how it was obtained; nothing here is a simulation except the section that says so.

## Headline

- At concurrency 8 the largest change in energy per task is `spec_ngram`: -26.1% against the baseline (beyond the repeat spread).
- No simulator comparison for this device and model: --no-sim.
- Predicted against measured change in task latency p50 (datasheet-preset simulator, predictions written before the run): median absolute error 20.9 percentage points over 2 configurations.
- Predicted against measured change in tok/s/user (datasheet-preset simulator, predictions written before the run): median absolute error 77.8 percentage points over 2 configurations.
- Predicted against measured change in tok/s/GPU (datasheet-preset simulator, predictions written before the run): median absolute error 22.0 percentage points over 2 configurations.
- Predicted against measured change in J/task (datasheet-preset simulator, predictions written before the run): median absolute error 19.9 percentage points over 2 configurations.

## Setup

| Item | Value |
|---|---|
| GPU | NVIDIA L4, 22.49 GB, compute capability 8.9, power limit 72.0 W, MIG: False |
| Driver, CUDA runtime | 580.82.07, 13.0 |
| vLLM, torch, transformers, nvidia-ml-py | 0.34.0, 2.14.0, 5.22.2, 13.615.71 |
| Model | meta-llama/Llama-3.2-1B-Instruct, max length 16384 |
| Workload | INV-03 fit, class `interactive`; lengths scaled by 0.10488 (fit system+user+steps x growth to 60% of the model length), steps capped at 8, tool waits capped at 5.0 s, fan-out off |
| Energy source | energy_counter |
| Repeats | 3 per configuration and concurrency |
| Prompt generator | version 2 |

## Results

Mean ± sample sd over the repeats (no sd with one repeat). Energy is idle-inclusive: the whole window, tool waits included.

| Config | Conc | tok/s/GPU | tok/s/user | TTFT p50/p95 (s) | TPOT p50/p95 (ms) | J/token (incl. idle) | J/token (active) | J/task | Mean W | Idle W | Prefix hit |
|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline | 8 | 104 ± 1.2 | 37.8 ± 0.81 | 0.419 ± 0.0029 / 1.7 ± 0.061 | 33.4 ± 0.67 / 58.7 ± 9 | 0.649 ± 0.011 | 0.354 ± 0.025 | 170 ± 18 | 67.7 ± 0.73 | 30.8 ± 1.9 | n/a |
| spec_ngram | 8 | 136 ± 8.6 | 94.3 ± 3.8 | 0.616 ± 0.098 / 1.75 ± 0.046 | 16.3 ± 1.1 / 48.9 ± 4.1 | 0.481 ± 0.027 | 0.247 ± 0.014 | 126 ± 13 | 65.1 ± 0.83 | 31.7 ± 0.38 | n/a |
| structured | 8 | 95.3 ± 2.7 | 37.6 ± 0.35 | 0.455 ± 0.028 / 1.71 ± 0.051 | 33.5 ± 0.57 / 69.5 ± 10 | 0.706 ± 0.014 | 0.375 ± 0.0029 | 164 ± 17 | 67.3 ± 0.75 | 31.6 ± 0.29 | n/a |

## Lever deltas against the baseline (same concurrency)

| Config | Conc | J/task | J/token (incl. idle) | tok/s/GPU | tok/s/user | TTFT p50 | TPOT p50 | Task latency p50 |
|---|---|---|---|---|---|---|---|---|
| spec_ngram | 8 | -26.1% | -26.0% | +30.2% | +149.1% | +46.9% | -51.2% | -23.0% (within spread) |
| structured | 8 | -3.7% (within spread) | +8.8% | -8.6% | -0.6% (within spread) | +8.6% | +0.2% (within spread) | -11.3% (within spread) |

### Workload check: output tokens per task

- `structured` at concurrency 8: output tokens per task -11.6% against the baseline. The lever changed the workload (the model stopped earlier or later), so J/task and task latency are not a like-for-like speed-up; compare J/token.

Charts: `inv04_interactivity_vs_throughput.png`, `inv04_energy_pareto.png`, `inv04_lever_deltas.png`.

## Comparison with the R4 simulator (`Disaggregated_Inference_Sim`)

Not available for this run: --no-sim.

## Predicted against measured (INV-06, datasheet presets)

Simulator e963e96, GPU `l4`. Change from the baseline at the same concurrency, predicted by the simulator on the datasheet preset (predict.py; written before the run) against measured. error_pp = predicted - measured, in percentage points. sign_agrees is left empty when either change is under 0.5%.

| Config | Conc | task latency p50: pred / meas / err | tok/s/user: pred / meas / err | tok/s/GPU: pred / meas / err | J/task: pred / meas / err |
|---|---|---|---|---|---|
| spec_ngram | 8 | +7.5% / -23.0% / +30.6 pp (sign differs) | -5.8% / +149.1% / -154.9 pp (sign differs) | -5.3% / +30.2% / -35.5 pp (sign differs) | +10.1% / -26.1% / +36.2 pp (sign differs) |
| structured | 8 | +0.0% / -11.3% / +11.3 pp | +0.0% / -0.6% / +0.6 pp | +0.0% / -8.6% / +8.6 pp | +0.0% / -3.7% / +3.7 pp |

- task latency p50: median absolute error 20.9 pp, maximum 30.6 pp over 2 rows; sign agrees in 0 of 1 comparable rows.
- tok/s/user: median absolute error 77.8 pp, maximum 154.9 pp over 2 rows; sign agrees in 0 of 1 comparable rows.
- tok/s/GPU: median absolute error 22.0 pp, maximum 35.5 pp over 2 rows; sign agrees in 0 of 1 comparable rows.
- J/task: median absolute error 19.9 pp, maximum 36.2 pp over 2 rows; sign agrees in 0 of 1 comparable rows.

## Method notes

- **What NVML measures.** Board power of the GPU: die, HBM and board losses. It excludes the host CPU, DRAM, network and cooling, so a rack-level energy figure is higher by those shares.
- **Sampling.** NVML is polled at 20.0 Hz. Its power reading is averaged inside the driver over an interval of roughly 0.1 to 1 s depending on the part, so it smooths short bursts. Where the GPU has the cumulative energy counter, run energy is the counter's difference between the window ends (counter and integral agree to 0.1% to 1.2% over runs); otherwise power is integrated with the trapezoid rule. The method is named per row.
- **Idle-inclusive and active.** Idle power is measured for the idle period of each run with the model loaded and no requests. Active energy subtracts that idle power over the window. Tool waits are inside the window, as in a real agent fleet, so idle-inclusive figures depend on the wait cap and on concurrency.
- **Load.** Closed loop, a fixed number of sessions per run, a warm-up with other sessions first (so a shared prefix is already cached when prefix caching is on). Sessions are synthetic: lengths come from the INV-03 fit and are scaled down; prompt text is synthetic tool-output-like text, so n-gram speculation sees a plausible but not real acceptance rate. The last sessions of a window run at lower concurrency (tail effect).
- **Shared tenancy.** A rented or Colab GPU may share the host, the power budget and the PCIe fabric with other tenants; a MIG slice shares the board's power reading. The harness refuses MIG unless told otherwise. Neighbour load cannot be observed from inside the VM, so the repeat spread is the only check.
- **Which parts.** Colab offers older parts (T4, L4, A100), so a figure for a modern part (H100, B200) needs the rented-GPU run (`scripts/gpu_power/rented_gpu.md`). Figures from different parts are not interchangeable.
- **Clocks and thermals.** SM and memory clocks and temperature are logged per sample; throttling shows as a clock drop in the CSV. Runs are not thermally equilibrated beyond the idle period and warm-up.

