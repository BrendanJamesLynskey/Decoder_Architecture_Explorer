# INV-22: a prompt-lookup (n-gram) drafter in the simulator, and why the first GPU run missed it

Rung R4 (system simulation) for the model and the at-scale table; R1-GPU for the one run the acceptance is calibrated on (Colab L4, Llama-3.2-1B, vLLM 0.34.0, one repeat). Simulator commit `5d49cb4`. Raw simulator output: `inv22_sim_runs.json`; this file is written by `scripts/inv22_ngram_drafter.py` from it, the run's zip and `analysis/inv04_gpu_energy.json`.

## Headlines

1. **The committed prediction missed because it modelled a different drafter.** It used a one-layer draft head that costs compute, at an assumed acceptance of 0.5 per drafted token: +6.6% and +10.1% J per task (concurrency 2 and 8). The run used vLLM's n-gram (prompt-lookup) drafter, which runs no model. With a drafter of that kind, at the acceptance the run measured, the simulator gives -30.6% and -23.9% against the measured -33.1% and -25.1%.
2. **This is a consistency check, not a prediction.** The acceptance (the per-position rates and the share of repeated text) is calibrated on the same run. The energy and speed change is not fitted: the simulator's cost model was committed before the run and has no free parameter that touches the measured energy, but the number that decides the sign (accepted tokens per step) comes from that run. Errors against the run: +2.5 and +1.3 percentage points on energy per task. Speed is overstated, most at concurrency 8: tokens/s/user +206% against the measured +127% (+33 and +79 points at concurrency 2 and 8) and task latency -37.1% against -14.7%. The simulator has no per-step host cost for the speculative path (scheduling, rejection sampling); that was not tested as the cause.
3. **At scale, which drafter pays depends on the share of repeated text in the context, which no trace measured.** At a repeated-4-gram share of 0.26 the lookup's energy per task against the same cell's baseline is -25.6% to -9.7% on the calibrated (power) curve and -24.0% to -8.2% on the proportional (linear) curve; the draft head's is -24.0% to -3.3%. The lookup beats the head on energy per task in 12 of 12 cells on the power curve and in 11 of 12 on the linear curve. With nothing repeating (share 0) the lookup costs +2.0% to +11.8% energy per task in every cell; it breaks even at a share of 0.02 to 0.07 on the linear curve (power curve: at most 0.05). INV-03 and INV-11 hold token counts, not text, so the share is an axis, not a result.
4. **The CPU search cost decides the result on the fastest chip with long contexts.** At ten times the assumed cost (1e-07 s per context token per row, serial) the lookup uses more energy per task than the baseline in 2 of 12 cells on the power curve and 2 of 12 on the linear curve (llama3-70b sram-asic agent-measured, llama3-8b sram-asic agent-measured), and takes longer per task in 3 and 4; at a tenth of the cost nothing changes sign. The assumed cost has no measurement behind it; a lookup that overlaps the GPU step or runs in parallel threads removes the effect.
5. **Prediction for the next L4 run (respec, version-2 prompts, share about 0.11):** energy per task -13.7% to -19.9% against the baseline and mean acceptance length 1.74 to 2.45, the range between the two curves (`inv22_respec_prediction_2026-12-05.json`, committed before the run).

## Method

| Item | Value and how it was obtained |
|---|---|
| Mechanism modelled | vLLM's `ngram` speculative method (prompt lookup): the last 2 to 4 tokens of a request are searched for in its own earlier tokens; the tokens that followed the match are the draft; the target model verifies them in one pass. It runs on the CPU, with no draft model (vLLM docs, "Speculative Decoding", n-gram method; `vllm/v1/spec_decode/ngram_proposer.py`; prompt lookup decoding: Saxena 2023, github.com/apoorvumang/prompt-lookup-decoding; LLMA, Yang et al., arXiv:2304.04487) |
| Simulator option | `Speculative(drafter="lookup", gamma, ngram_share, lookup_s_per_token)`; `drafter="head"` (default) is the earlier model, bit-identical (golden digests of INV-02, INV-06, INV-07, INV-08 and INV-10 pass) |
| What the lookup costs | no draft compute, no draft weights, no draft KV; the verify pass is the target's, over gamma + 1 positions for every row (a row with no match would verify one position in vLLM: the simulator over-costs those rows); a CPU search of 1e-08 s per context token per row per step, serial over the rows, added to the step (ASSUMPTION, no measurement; x0.1 and x10 are run) |
| Acceptance model | `q_j(s) = s ** theta_j`: the probability that at least j drafted tokens of a step are accepted, a power of the share `s` of the context's 4-token windows that repeat an earlier window; one draw per step, positions nested; end points 0 to 0 and 1 to 1; the family is chosen for those end points, not tested on a second share |
| Calibration data | the L4 run's server log (`SpecDecoding` lines: 9 lines, 2650 verify steps, 6541 of 10600 drafted tokens accepted = 61.7%), pooled per-position acceptance 0.809, 0.615, 0.540, 0.504; mean acceptance length 3.47 pooled over steps (3.52 as the mean of the log lines) |
| Calibration share | the repeated-4-gram share of the 95 prompts of that run, rebuilt with the harness's own generator (version 1) and seeds, weighted by planned output tokens: 0.3658 (95 requests and 7490 output tokens, equal to the run's `requests_ok` and `output_tokens`); the model's own output is not in the prompt (not saved in the zip); Qwen2.5 tokenizer as a stand-in for the gated Llama one |
| Fitted exponents | theta = 0.211, 0.483, 0.613, 0.682 (one per position, `ln q_j / ln s`) |
| Simulator constants equal these inputs | yes |
| Caveat on the pooled rates | the server log holds every line of the server's life, the warm-up sessions (another seed) and the two runs; the share is that of the measured sessions only |

## 1. L4 consistency check (calibrated on the same run)

Simulator on the datasheet L4 preset (as the committed prediction), the harness's scaled sessions, gamma 4. Baseline J per task equals the committed prediction's baseline: yes at both concurrencies. Change from the same concurrency's baseline.

| Quantity | Conc | Committed prediction (head, alpha 0.5) | Lookup, calibrated | Measured | Lookup minus measured |
|---|---|---|---|---|---|
| J per task | 2 | +6.6% | -30.6% | -33.1% | +2.5 points |
| Tokens/s/user | 2 | -3% | +240% | +207% | +33 points |
| Task latency p50 | 2 | +2.2% | -26.6% | -24.9% | -1.7 points |
| J per task | 8 | +10.1% | -23.9% | -25.1% | +1.3 points |
| Tokens/s/user | 8 | -6% | +206% | +127% | +79 points |
| Task latency p50 | 8 | +7.5% | -37.1% | -14.7% | -22.3 points |

Sign of the energy change: lookup agrees with the measurement at both concurrencies; the committed head prediction differs at both. Tokens per verify step in the simulator: 3.42 (concurrency 2) and 3.37 (concurrency 8), against the closed form 3.47 and the log's 3.47.

Sensitivity to the CPU search cost (the one assumed input of this check), J per task change:

| Conc | cost 0 | x1 (1e-08 s per token) | x10 | x100 | Measured |
|---|---|---|---|---|---|
| 2 | -30.6% | -30.6% | -30.3% | -27.3% | -33.1% |
| 8 | -24.0% | -23.9% | -23.4% | -19.5% | -25.1% |

Reading. The gap the committed prediction showed (about 40 and 35 points) closes to about 2 and 1 points once the drafter is modelled as what it is. What this does not show: that the acceptance model transfers to another share (one share was used to fit it), that 62% acceptance holds on real tool output, or that the forced output length (`ignore_eos`) did not raise the acceptance (the output text was not saved). The respec run measures the first of those.

## 2. At scale: the speculative lever with both drafters on the INV-06 cells

Llama-3-8B and 70B on H100, B200 and the SRAM chip, the `agent` and `agent-measured` traces, seed 1, the INV-06 reference arrival rate, two colocated instances (INV-06's cells). Head: INV-06's lever (MTP head, gamma 3, alpha 0.7). Lookup: gamma 4, repeated-4-gram share 0.26 unless a table says otherwise, CPU cost 1e-08 s per context token, on two acceptance curves that agree at the calibration share and differ elsewhere: `power` (`q_j = s ** theta_j`, the calibrated model, concave) and `linear` (proportional to the share; below the calibration share 0.37 the lower bracket, above it the higher; `min(1, q_j(s0) s / s0)`). One run fixes neither shape. Change from the same cell's baseline (no speculation, no other lever); negative is better for energy, latency and cost. Energy and latency are medians per task, cost is per successful task (INV-06 conventions).

Share 0.26 is the median of this repository's Markdown files read as tool-result-like text (3,913-token chunks, `inv04_gpu_energy_l4.md`); Python files give 0.18, build logs and reports 0.63, the L4 run's prompts 0.37. It is a placeholder for the share of real agent context, which no file here measures.

| Model | System | Trace | Devices | Head: energy | latency | cost | Lookup, power: energy | latency | cost | Lookup, linear: energy | latency | cost | Tokens per verify: head, power, linear |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| llama3-70b | b200 | agent | 4 | -7.5% | -18.0% | -9.8% | -12.0% | -25.8% | -12.8% | -10.0% | -20.9% | -12.0% | 2.52, 3.09, 2.74 |
| llama3-70b | b200 | agent-measured | 4 | -7.2% | -15.2% | -17.4% | -9.7% | -18.9% | -20.2% | -8.2% | -18.0% | -19.0% | 2.53, 3.10, 2.74 |
| llama3-70b | h100 | agent | 8 | -6.4% | -17.2% | -9.8% | -9.7% | -23.1% | -13.4% | -9.8% | -18.1% | -12.3% | 2.52, 3.09, 2.74 |
| llama3-70b | h100 | agent-measured | 8 | -8.4% | -22.4% | -18.5% | -11.0% | -25.6% | -22.0% | -10.1% | -21.6% | -20.3% | 2.53, 3.10, 2.74 |
| llama3-70b | sram-asic | agent | 128 | -12.2% | -13.2% | -32.2% | -13.7% | -14.0% | -32.9% | -13.0% | -13.4% | -29.9% | 2.52, 3.09, 2.74 |
| llama3-70b | sram-asic | agent-measured | 128 | -13.1% | -39.3% | -36.3% | -13.5% | -37.7% | -32.9% | -12.2% | -33.2% | -27.7% | 2.53, 3.10, 2.74 |
| llama3-8b | b200 | agent | 2 | -5.6% | -14.9% | -10.5% | -14.4% | -21.0% | -17.6% | -12.7% | -17.8% | -16.2% | 2.52, 3.09, 2.74 |
| llama3-8b | b200 | agent-measured | 2 | -10.8% | -37.2% | -20.3% | -16.2% | -38.1% | -24.9% | -15.1% | -35.5% | -22.5% | 2.53, 3.10, 2.74 |
| llama3-8b | h100 | agent | 2 | -3.3% | -18.7% | -9.3% | -11.3% | -28.6% | -17.0% | -11.2% | -24.8% | -15.8% | 2.52, 3.09, 2.74 |
| llama3-8b | h100 | agent-measured | 2 | -8.2% | -22.7% | -20.9% | -14.5% | -25.6% | -28.2% | -12.7% | -23.3% | -26.1% | 2.53, 3.10, 2.74 |
| llama3-8b | sram-asic | agent | 16 | -10.8% | -13.7% | -32.4% | -14.6% | -15.1% | -35.8% | -13.3% | -14.0% | -32.7% | 2.52, 3.09, 2.74 |
| llama3-8b | sram-asic | agent-measured | 16 | -24.0% | -49.6% | -40.3% | -25.6% | -50.1% | -41.1% | -24.0% | -44.9% | -37.3% | 2.53, 3.10, 2.74 |

### Where each drafter pays, by repeated-4-gram share

Energy per task change from the cell's baseline at each share, with the head for comparison. "Break-even" is the share at which the lookup's energy (or latency) per task equals the baseline's, "beats head" the share above which its energy per task is below the head's (linear between the runs; "none" when not reached by 0.63). Share 0 is the same run on both curves: nothing is accepted, so the lookup is pure cost.

**Curve `power`**

| Model | System | Trace | share 0 | share 0.1 | share 0.18 | share 0.26 | share 0.37 | share 0.63 | Head | Break-even, energy | Break-even, latency | Beats head, energy |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| llama3-70b | b200 | agent | +3.2% | -9.6% | -10.3% | -12.0% | -12.4% | -12.8% | -7.5% | 0.02 | 0.01 | 0.08 |
| llama3-70b | b200 | agent-measured | +4.1% | -8.3% | -8.1% | -9.7% | -11.8% | -11.9% | -7.2% | 0.03 | 0.02 | 0.09 |
| llama3-70b | h100 | agent | +3.3% | -9.2% | -9.9% | -9.7% | -10.8% | -12.0% | -6.4% | 0.03 | 0.04 | 0.08 |
| llama3-70b | h100 | agent-measured | +3.1% | -9.6% | -10.9% | -11.0% | -11.0% | -12.4% | -8.4% | 0.02 | 0.00 | 0.09 |
| llama3-70b | sram-asic | agent | +2.0% | -11.3% | -13.0% | -13.7% | -15.1% | -16.0% | -12.2% | 0.02 | 0.01 | 0.14 |
| llama3-70b | sram-asic | agent-measured | +10.1% | -10.8% | -12.4% | -13.5% | -15.3% | -19.1% | -13.1% | 0.05 | 0.06 | 0.24 |
| llama3-8b | b200 | agent | +2.4% | -11.6% | -13.0% | -14.4% | -15.6% | -16.6% | -5.6% | 0.02 | 0.01 | 0.06 |
| llama3-8b | b200 | agent-measured | +6.8% | -12.3% | -14.9% | -16.2% | -18.2% | -20.5% | -10.8% | 0.04 | 0.04 | 0.09 |
| llama3-8b | h100 | agent | +3.9% | -9.1% | -10.5% | -11.3% | -11.8% | -13.7% | -3.3% | 0.03 | 0.00 | 0.06 |
| llama3-8b | h100 | agent-measured | +6.2% | -13.1% | -12.7% | -14.5% | -16.9% | -17.3% | -8.2% | 0.03 | 0.03 | 0.07 |
| llama3-8b | sram-asic | agent | +2.7% | -12.0% | -13.7% | -14.6% | -15.7% | -17.2% | -10.8% | 0.02 | 0.02 | 0.09 |
| llama3-8b | sram-asic | agent-measured | +11.8% | -22.3% | -23.2% | -25.6% | -29.2% | -29.9% | -24.0% | 0.03 | 0.05 | 0.21 |

**Curve `linear`**

| Model | System | Trace | share 0 | share 0.1 | share 0.18 | share 0.26 | share 0.37 | share 0.63 | Head | Break-even, energy | Break-even, latency | Beats head, energy |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| llama3-70b | b200 | agent | +3.2% | -5.7% | -7.5% | -10.0% | -12.7% | -13.8% | -7.5% | 0.04 | 0.02 | 0.18 |
| llama3-70b | b200 | agent-measured | +4.1% | -4.2% | -7.1% | -8.2% | -10.2% | -11.1% | -7.2% | 0.05 | 0.04 | 0.19 |
| llama3-70b | h100 | agent | +3.3% | -5.2% | -7.8% | -9.8% | -11.7% | -13.0% | -6.4% | 0.04 | 0.06 | 0.14 |
| llama3-70b | h100 | agent-measured | +3.1% | -5.8% | -9.1% | -10.1% | -10.6% | -12.9% | -8.4% | 0.04 | 0.00 | 0.16 |
| llama3-70b | sram-asic | agent | +2.0% | -7.3% | -10.7% | -13.0% | -15.0% | -17.0% | -12.2% | 0.02 | 0.02 | 0.23 |
| llama3-70b | sram-asic | agent-measured | +10.1% | -4.6% | -9.9% | -12.2% | -16.2% | -18.3% | -13.1% | 0.07 | 0.08 | 0.29 |
| llama3-8b | b200 | agent | +2.4% | -7.1% | -10.1% | -12.7% | -15.4% | -17.8% | -5.6% | 0.03 | 0.02 | 0.08 |
| llama3-8b | b200 | agent-measured | +6.8% | -9.0% | -11.4% | -15.1% | -15.9% | -18.8% | -10.8% | 0.04 | 0.05 | 0.16 |
| llama3-8b | h100 | agent | +3.9% | -4.6% | -8.5% | -11.2% | -12.7% | -14.4% | -3.3% | 0.05 | 0.00 | 0.08 |
| llama3-8b | h100 | agent-measured | +6.2% | -6.1% | -9.6% | -12.7% | -16.1% | -18.4% | -8.2% | 0.05 | 0.04 | 0.15 |
| llama3-8b | sram-asic | agent | +2.7% | -7.5% | -11.1% | -13.3% | -15.5% | -17.7% | -10.8% | 0.03 | 0.03 | 0.17 |
| llama3-8b | sram-asic | agent-measured | +11.8% | -13.9% | -20.2% | -24.0% | -27.0% | -29.7% | -24.0% | 0.05 | 0.06 | 0.26 |

### Sensitivity to the CPU search cost, at share 0.26

| Model | System | Trace | Power: energy x0.1 | x1 | x10 | Power: latency x0.1 | x1 | x10 | Linear: energy x0.1 | x1 | x10 | Linear: latency x0.1 | x1 | x10 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| llama3-70b | b200 | agent | -11.0% | -12.0% | -8.9% | -24.0% | -25.8% | -13.9% | -9.9% | -10.0% | -8.8% | -19.1% | -20.9% | -11.6% |
| llama3-70b | b200 | agent-measured | -10.3% | -9.7% | -6.4% | -21.5% | -18.9% | -2.0% | -9.9% | -8.2% | -6.0% | -19.3% | -18.0% | -0.5% |
| llama3-70b | h100 | agent | -11.0% | -9.7% | -9.8% | -26.0% | -23.1% | -17.0% | -9.8% | -9.8% | -7.3% | -17.4% | -18.1% | -15.2% |
| llama3-70b | h100 | agent-measured | -11.0% | -11.0% | -9.0% | -23.8% | -25.6% | -12.2% | -10.1% | -10.1% | -7.6% | -23.1% | -21.6% | -10.6% |
| llama3-70b | sram-asic | agent | -14.5% | -13.7% | -10.3% | -14.8% | -14.0% | -6.5% | -13.1% | -13.0% | -8.4% | -14.1% | -13.4% | -3.7% |
| llama3-70b | sram-asic | agent-measured | -15.6% | -13.5% | +11.3% | -42.5% | -37.7% | +84.3% | -13.9% | -12.2% | +19.0% | -38.0% | -33.2% | +115.5% |
| llama3-8b | b200 | agent | -13.9% | -14.4% | -12.4% | -20.5% | -21.0% | -9.8% | -11.9% | -12.7% | -11.0% | -17.9% | -17.8% | -7.7% |
| llama3-8b | b200 | agent-measured | -17.1% | -16.2% | -6.3% | -43.0% | -38.1% | +23.8% | -17.4% | -15.1% | -2.8% | -43.0% | -35.5% | +37.8% |
| llama3-8b | h100 | agent | -11.1% | -11.3% | -9.4% | -27.3% | -28.6% | -14.7% | -10.6% | -11.2% | -8.6% | -28.9% | -24.8% | -14.5% |
| llama3-8b | h100 | agent-measured | -13.1% | -14.5% | -8.8% | -26.0% | -25.6% | -3.7% | -13.8% | -12.7% | -7.3% | -27.5% | -23.3% | +0.1% |
| llama3-8b | sram-asic | agent | -15.2% | -14.6% | -10.7% | -15.9% | -15.1% | -6.3% | -13.9% | -13.3% | -8.0% | -14.5% | -14.0% | -2.5% |
| llama3-8b | sram-asic | agent-measured | -28.4% | -25.6% | +0.6% | -55.4% | -50.1% | +37.1% | -25.5% | -24.0% | +7.0% | -53.1% | -44.9% | +58.0% |

### On top of the four other levers

Prefix cache, adaptive tool-wait KV, chunked prefill and FP8 KV on; change from that stack when the head (INV-06's `all`) or the lookup (share 0.26, both curves) is added.

| Model | System | Trace | Head: energy | latency | cost | Lookup, power: energy | latency | cost | Lookup, linear: energy | latency | cost |
|---|---|---|---|---|---|---|---|---|---|---|---|
| llama3-70b | b200 | agent | -26.9% | -31.1% | -39.1% | -32.6% | -36.2% | -43.1% | -28.1% | -33.1% | -41.3% |
| llama3-70b | b200 | agent-measured | -27.5% | -47.9% | -34.7% | -31.5% | -53.4% | -37.6% | -27.2% | -48.4% | -34.2% |
| llama3-70b | h100 | agent | -27.3% | -32.9% | -36.6% | -30.2% | -38.8% | -43.4% | -28.6% | -35.3% | -40.1% |
| llama3-70b | h100 | agent-measured | -22.3% | -49.0% | -40.4% | -28.2% | -53.6% | -44.5% | -25.7% | -48.7% | -40.2% |
| llama3-70b | sram-asic | agent | -15.1% | -11.0% | -34.1% | -16.2% | -11.6% | -35.8% | -14.9% | -10.5% | -30.3% |
| llama3-70b | sram-asic | agent-measured | -20.1% | -29.9% | -38.2% | -22.4% | -25.7% | -38.8% | -19.5% | -25.2% | -31.4% |
| llama3-8b | b200 | agent | -21.1% | -13.1% | -37.0% | -31.5% | -16.0% | -43.6% | -29.2% | -14.8% | -40.2% |
| llama3-8b | b200 | agent-measured | -20.1% | -38.7% | -32.3% | -33.9% | -41.1% | -40.5% | -30.4% | -39.1% | -34.8% |
| llama3-8b | h100 | agent | -19.5% | -22.9% | -34.7% | -30.7% | -30.5% | -45.4% | -27.8% | -28.1% | -41.7% |
| llama3-8b | h100 | agent-measured | -23.4% | -51.9% | -37.7% | -31.9% | -56.4% | -43.2% | -28.3% | -52.3% | -40.8% |
| llama3-8b | sram-asic | agent | -14.5% | -11.5% | -41.9% | -16.3% | -12.2% | -42.7% | -15.0% | -11.3% | -39.2% |
| llama3-8b | sram-asic | agent-measured | -27.9% | -41.9% | -46.3% | -29.0% | -38.9% | -43.8% | -26.8% | -35.3% | -38.1% |

## 3. Prediction for the next GPU run (respec preset, 3 repeats)

Committed before that run: `inv22_respec_prediction_2026-12-05.json`. The run replays baseline, `spec_ngram` and `structured` at concurrency 8, 24 sessions, 3 repeats (seeds 8, 1008, 2008), with the version-2 prompt generator. The prediction is for the `spec_ngram` rows against the baseline of the same repeat. It uses the lookup drafter at the repeated-4-gram share of each repeat's own prompts (version-2 generator, same method as the calibration share) and the committed cost assumption. Because one run cannot say how acceptance falls with the share, the prediction is the range between the two curves (at these shares linear gives lower acceptance, power higher); it is not a point.

| GPU (model) | Mean share of the 3 repeats | Predicted J per task, linear to power | Predicted tokens/s/user | Predicted mean acceptance length | Power curve, share x0.5 to x2: J per task | Power curve, cost x10: J per task |
|---|---|---|---|---|---|---|
| a100-40g (meta-llama/Llama-3.1-8B-Instruct) | 0.109 | -3.2% to -5.0% | +47% to +117% | 1.74 to 2.45 | -4.5% to -6.4% | -4.8% |
| h100 (meta-llama/Llama-3.1-8B-Instruct) | 0.109 | -4.7% to -7.6% | +51% to +104% | 1.74 to 2.45 | -6.3% to -8.8% | -6.3% |
| l4 (meta-llama/Llama-3.2-1B-Instruct) | 0.109 | -13.7% to -19.9% | +58% to +113% | 1.74 to 2.45 | -17.4% to -22.7% | -19.5% |
| t4 (meta-llama/Llama-3.2-1B-Instruct) | 0.109 | -8.0% to -13.6% | +59% to +103% | 1.74 to 2.45 | -11.0% to -15.3% | -12.7% |

What the run can show: whether the J per task and the mean acceptance length (the `SpecDecoding` log line) land inside the range, and whether the sign holds; which curve it falls nearer to is the first measurement of how acceptance depends on the share. What it cannot separate: the share of the text from the effect of the forced output length. A mean acceptance length above the range at version-2 prompts would point to the output text (the model repeating itself under `ignore_eos`), not to the prompts.

## Limits

- One measured run (one repeat, 1B model, L4) fixes the acceptance curve at one share. The `power` family is an interpolation with correct end points and a steep rise at low shares (q_1 = 0.62 at a share of 0.1); the `linear` one is its opposite bracket (lower below the calibration share of 0.37, higher above it). Neither is tested at any other share. Break-even shares and the margin over the head at low shares are properties of these two shapes, not findings.
- The share of the L4 run's prompts excludes the model's own output, which a prompt-lookup drafter also matches against; the real generation text (forced to a fixed length) may repeat more or less than the prompts.
- No repeated-n-gram share was measured on real agent context. INV-03 and INV-11 carry token counts and cached shares (a different quantity: the share of a prompt that is an earlier prompt's prefix), not text. The at-scale tables are over a share axis.
- The CPU search cost is an assumption (1e-08 s per context token per row, serial); it matters most on fast chips with long contexts (the SRAM chip rows). vLLM may overlap or parallelise it; the x0.1 and x10 rows bound that.
- Every simulated row verifies gamma + 1 positions even when the lookup found no match; vLLM verifies one. At small batch on a memory-bound GPU the difference is small; on a compute-bound chip it overstates the cost of low shares.
- Board power only for the measured run; the simulator's energy is board-side as well. CPU energy of the lookup is not counted.
- The at-scale runs are one seed (1), one arrival rate, two colocated instances; no run-to-run spread. The effect of that noise is visible: energy per task rises with the share in 4 of 120 steps between neighbouring shares by at most 0.4 points (a median over 16 to 24 tasks and different acceptance draws), so differences of a point or two between rows are not results.

