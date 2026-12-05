# Investigation INV-04: measured GPU energy for agentic serving

Source: `gpu_power_results.zip`. Every figure below states how it was obtained; nothing here is a simulation except the section that says so.

## Headline

- At concurrency 8 the largest change in energy per task is `spec_ngram`: -25.7% against the baseline (beyond the repeat spread).
- No simulator comparison for this device and model: --no-sim.
- Predicted against measured change in task latency p50 (datasheet-preset simulator, predictions written before the run): median absolute error 28.7 percentage points over 1 configurations.
- Predicted against measured change in tok/s/user (datasheet-preset simulator, predictions written before the run): median absolute error 165.4 percentage points over 1 configurations.
- Predicted against measured change in tok/s/GPU (datasheet-preset simulator, predictions written before the run): median absolute error 34.6 percentage points over 1 configurations.
- Predicted against measured change in J/task (datasheet-preset simulator, predictions written before the run): median absolute error 35.9 percentage points over 1 configurations.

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
| baseline | 8 | 105 ± 1.2 | 38.6 ± 0.99 | 0.428 ± 0.011 / 1.67 ± 0.067 | 32.8 ± 0.51 / 53.9 ± 2.7 | 0.645 ± 0.01 | 0.356 ± 0.026 | 169 ± 18 | 67.6 ± 0.85 | 30.3 ± 2 | n/a |
| spec_ngram | 8 | 136 ± 9.3 | 100 ± 5.7 | 0.634 ± 0.019 / 1.72 ± 0.034 | 16.2 ± 1.4 / 49.7 ± 6.2 | 0.479 ± 0.028 | 0.248 ± 0.017 | 125 ± 14 | 64.8 ± 0.56 | 31.3 ± 0.69 | n/a |

## Lever deltas against the baseline (same concurrency)

| Config | Conc | J/task | J/token (incl. idle) | tok/s/GPU | tok/s/user | TTFT p50 | TPOT p50 | Task latency p50 |
|---|---|---|---|---|---|---|---|---|
| spec_ngram | 8 | -25.7% | -25.7% | +29.3% | +159.6% | +48.3% | -50.7% | -21.2% (within spread) |

### Workload check: output tokens per task

Output tokens per task (completion tokens of the window over sessions done) stay within 5% of the baseline in every configuration: the levers did not change the amount of output, so J/task compares like with like.

Charts: `inv04_interactivity_vs_throughput.png`, `inv04_energy_pareto.png`, `inv04_lever_deltas.png`.

## Comparison with the R4 simulator (`Disaggregated_Inference_Sim`)

Not available for this run: --no-sim.

## Predicted against measured (INV-06, datasheet presets)

Simulator e963e96, GPU `l4`. Change from the baseline at the same concurrency, predicted by the simulator on the datasheet preset (predict.py; written before the run) against measured. error_pp = predicted - measured, in percentage points. sign_agrees is left empty when either change is under 0.5%.

| Config | Conc | task latency p50: pred / meas / err | tok/s/user: pred / meas / err | tok/s/GPU: pred / meas / err | J/task: pred / meas / err |
|---|---|---|---|---|---|
| spec_ngram | 8 | +7.5% / -21.2% / +28.7 pp (sign differs) | -5.8% / +159.6% / -165.4 pp (sign differs) | -5.3% / +29.3% / -34.6 pp (sign differs) | +10.1% / -25.7% / +35.9 pp (sign differs) |

- task latency p50: median absolute error 28.7 pp, maximum 28.7 pp over 1 rows; sign agrees in 0 of 1 comparable rows.
- tok/s/user: median absolute error 165.4 pp, maximum 165.4 pp over 1 rows; sign agrees in 0 of 1 comparable rows.
- tok/s/GPU: median absolute error 34.6 pp, maximum 34.6 pp over 1 rows; sign agrees in 0 of 1 comparable rows.
- J/task: median absolute error 35.9 pp, maximum 35.9 pp over 1 rows; sign agrees in 0 of 1 comparable rows.

## Method notes

- **What NVML measures.** Board power of the GPU: die, HBM and board losses. It excludes the host CPU, DRAM, network and cooling, so a rack-level energy figure is higher by those shares.
- **Sampling.** NVML is polled at 20.0 Hz. Its power reading is averaged inside the driver over an interval of roughly 0.1 to 1 s depending on the part, so it smooths short bursts. Where the GPU has the cumulative energy counter, run energy is the counter's difference between the window ends (counter and integral agree to -0.1% to 0.5% over runs); otherwise power is integrated with the trapezoid rule. The method is named per row.
- **Idle-inclusive and active.** Idle power is measured for the idle period of each run with the model loaded and no requests. Active energy subtracts that idle power over the window. Tool waits are inside the window, as in a real agent fleet, so idle-inclusive figures depend on the wait cap and on concurrency.
- **Load.** Closed loop, a fixed number of sessions per run, a warm-up with other sessions first (so a shared prefix is already cached when prefix caching is on). Sessions are synthetic: lengths come from the INV-03 fit and are scaled down; prompt text is synthetic tool-output-like text, so n-gram speculation sees a plausible but not real acceptance rate. The last sessions of a window run at lower concurrency (tail effect).
- **Shared tenancy.** A rented or Colab GPU may share the host, the power budget and the PCIe fabric with other tenants; a MIG slice shares the board's power reading. The harness refuses MIG unless told otherwise. Neighbour load cannot be observed from inside the VM, so the repeat spread is the only check.
- **Which parts.** Colab offers older parts (T4, L4, A100), so a figure for a modern part (H100, B200) needs the rented-GPU run (`scripts/gpu_power/rented_gpu.md`). Figures from different parts are not interchangeable.
- **Clocks and thermals.** SM and memory clocks and temperature are logged per sample; throttling shows as a clock drop in the CSV. Runs are not thermally equilibrated beyond the idle period and warm-up.

