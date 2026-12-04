# INV-18: does pipeline stage fill hold?

Rung R4 (system-level simulation): the saturation runs are new simulations (`Disaggregated_Inference_Sim` `examples/stage_fill.py`, 42 runs, one seed, 2 workers); the cost and break-even figures are post-processing by `scripts/inv18_stage_fill.py` of those runs, `inv15_speed_vs_capacity.json` and INV-17's code. Nothing was measured on a chip.

## Headlines

1. **The pipeline fills past what INV-10 assumed: the simulated speed-first design held 0.49 to 1.61 sessions per chip at 70B and 8.9 to 16.6 at 8B while meeting the 30 ms per-token target, against 0.26 to 0.69 and 0.25 to 0.31 in INV-10's stage-fill reading (185 to 314% and 3322 to 6668% of it).** Method: the speed-first design run with every pipeline stage its own server at 1x to 24x the INV-15 probe's sessions (40 k sessions at 3 k per second), three cells per size, scored with INV-08's rule and no extrapolation above a simulated point. Rung R4. Caveat: INV-10's figure was extrapolated from a probe that held only 14 sessions (70B) or 9 to 14 (8B) in progress, so the large ratio says more about that probe than about the stage model; INV-19 is re-measuring the probe itself.
2. **Stage fill is not what binds: at 70B the busiest stage is only 34 to 38% busy at the operating point and no limit was reached in two of three cells (the best probe is the largest, 24x; the per-token p95 is 31 to 31 ms against the 30 ms target, so the target is next to bind, and it already fails at 16x in the coding anchor); at 8B the KV capacity binds (92% to 99% of it used from 8x or 16x) with the busiest stage 81 to 93% busy (p95 13 to 26 ms).** Method: per-run stage busy time, link busy time, KV peak and the first limit that holds (thresholds in the JSON meta; the 70B runs end in the label that none of them held). Rung R4. Caveat: the 70B figures are a lower bound on capacity because the grid stops at 24x; busy fraction is the run's mean over the steady window, the busiest-stage figure scales it by the stage imbalance (embedding and LM head stages); one seed.
3. **Provisional, not a verdict: at the simulated fill the 70B speed-first cost per task is 3.2 to 3.8x the capacity-first design's (INV-15: 19.9 to 46.8x on instance busy time, 3.5 to 4.6x under the stage-fill reading), so the cost answer at 70B does not change; at 8B it is coding anchor 1.57x, middle 0.30x, reasoning anchor 0.27x, so speed-first is cheaper in 2 of 3 cells.** Method: INV-15's capacity-first costs and task latencies (unchanged) against the speed-first cost of the simulated operating point; break-even value of time by INV-17's code. Rung R4. Caveat: the capacity-first figures still come from INV-15's old capacity probe, which cannot hold more than about 300 sessions in progress, so every ratio here is biased towards speed-first and awaits INV-19's probe; do not quote these ratios as final.

## Method

The simulator's new `Parallel.pipeline = "stages"` option makes every pipeline stage its own server: a micro-batch of rows moves stage to stage over the stage link (NVLink 5 preset, 900 GB/s, 5 us, illustrative), so different micro-batches occupy different stages at once; a row's next token cannot start before its previous one has left the last stage; the instance's KV capacity is the smallest of the stages'; the running rows are split into about pp micro-batches; each micro-batch carries 1/pp of the 8,192-token chunk budget (at least half of that, ASSUMPTION). With the option off every earlier number is bit-identical (golden fixtures). INV-15's speed-first design (SRAM + attached HBM for KV, 1 GiB SRAM per chip, INV-06's software stack, 40 stages at 70B and 4 at 8B) was run at k = 1, 2, 4, 8, 16, 24 times the INV-15 probe (40 k sessions arriving at 3 k per second), in three INV-15 cells per size: the coding anchor (309 to 1, 10% tool share), a middle cell (30 to 1, 30%) and the reasoning anchor (2 to 1, 10%), plus one light-load run per cell for the task latency. The row limit of an instance (256) is lifted so that KV and the stages bind. Cost per task is INV-08's `score` on the run with the utilisation limit capped at the run's own (no extrapolation above a simulated point); the operating point is the run that meets the latency target (90% of model calls inside the TTFT and TPOT SLOs) with the most sessions per chip.

# Tables

## 70B: cells run

| Cell | Ratio to INV-15 | Cost ratio, instance reading | Cost ratio, stage-fill reading (INV-10) | Cost ratio, simulated | Operating point k | Stage busy (mean / busiest) | Fill vs INV-10 (sessions per chip) | Per-token p50 / p95 (ms) | Binding limit | v* INV-15 / stage-fill / simulated |
|---|---|---|---|---|---|---|---|---|---|---|
| coding anchor (10% tool) | 309 to 1 | 19.9x | 3.5x | 3.8x | 8x | 37% / 38% | 185% | 25.2 / 31.5 | sessions in flight (a row's next token waits for its last; the pipeline is not full) | $83 / $11 / $16 |
| middle (30% tool) | 30 to 1 | 46.4x | 4.1x | 3.4x | 24x | 36% / 36% | 221% | 28.0 / 31.1 | sessions in flight (a row's next token waits for its last; the pipeline is not full) | $181 / $12 / $9.93 |
| reasoning anchor (10% tool) | 2 to 1 | 46.8x | 4.6x | 3.2x | 24x | 34% / 34% | 314% | 28.4 / 30.6 | sessions in flight (a row's next token waits for its last; the pipeline is not full) | $96 / $7.53 / $4.64 |

### 70B, coding anchor (10% tool share): saturation runs

| k | Sessions offered | In progress | Meets target | Per-token p50 / p95 (ms) | SLO attainment | Stage busy mean / busiest | Link busy | KV peak | Tokens/s/device | Sessions per chip | Cost per task | Binding limit |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 40 | 36 | yes | 13.0 / 15.0 | 100% | 30% / 31% | 0% | 3% | 3.90 | 0.065 | $0.91 | sessions in flight (a row's next token waits for its last; the pipeline is not full) |
| 2 | 80 | 69 | yes | 15.0 / 22.7 | 100% | 34% / 35% | 0% | 5% | 4.70 | 0.123 | $0.60 | sessions in flight (a row's next token waits for its last; the pipeline is not full) |
| 4 | 160 | 138 | yes | 17.8 / 28.9 | 100% | 34% / 35% | 0% | 10% | 9.17 | 0.247 | $0.31 | sessions in flight (a row's next token waits for its last; the pipeline is not full) |
| 8 | 320 | 273 | yes | 25.2 / 31.5 | 97% | 37% / 38% | 0% | 20% | 16.04 | 0.487 | $0.20 | sessions in flight (a row's next token waits for its last; the pipeline is not full) |
| 16 | 640 | 545 | no | 30.1 / 33.4 | 48% | 40% / 40% | 0% | 41% | 28.37 | 0.000 | n/a | sessions in flight (a row's next token waits for its last; the pipeline is not full) |
| 24 | 960 | 820 | no | 32.7 / 35.6 | 11% | 41% / 41% | 0% | 61% | 36.70 | 0.000 | n/a | sessions in flight (a row's next token waits for its last; the pipeline is not full) |

INV-10's stage-fill reading for this cell: probe of 36 sessions in progress at a stage busy fraction of 18% (INV-10 M = pp), scaled 4.1x to 70% busy: 0.264 sessions per chip, $0.19 per task.

### 70B, middle (30% tool share): saturation runs

| k | Sessions offered | In progress | Meets target | Per-token p50 / p95 (ms) | SLO attainment | Stage busy mean / busiest | Link busy | KV peak | Tokens/s/device | Sessions per chip | Cost per task | Binding limit |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 40 | 35 | yes | 10.9 / 12.2 | 100% | 23% / 24% | 0% | 1% | 3.11 | 0.062 | $1.33 | sessions in flight (a row's next token waits for its last; the pipeline is not full) |
| 2 | 80 | 71 | yes | 11.3 / 20.4 | 100% | 35% / 36% | 0% | 2% | 4.65 | 0.127 | $0.69 | sessions in flight (a row's next token waits for its last; the pipeline is not full) |
| 4 | 160 | 142 | yes | 15.4 / 28.7 | 100% | 34% / 35% | 0% | 4% | 8.49 | 0.254 | $0.41 | sessions in flight (a row's next token waits for its last; the pipeline is not full) |
| 8 | 320 | 284 | yes | 21.0 / 29.5 | 100% | 34% / 35% | 0% | 7% | 14.15 | 0.507 | $0.24 | sessions in flight (a row's next token waits for its last; the pipeline is not full) |
| 16 | 640 | 569 | yes | 26.0 / 30.4 | 100% | 35% / 35% | 0% | 15% | 26.46 | 1.016 | $0.14 | sessions in flight (a row's next token waits for its last; the pipeline is not full) |
| 24 | 960 | 854 | yes | 28.0 / 31.1 | 96% | 36% / 36% | 0% | 21% | 38.20 | 1.524 | $0.10 | sessions in flight (a row's next token waits for its last; the pipeline is not full) |

INV-10's stage-fill reading for this cell: probe of 35 sessions in progress at a stage busy fraction of 9% (INV-10 M = pp), scaled 11.1x to 70% busy: 0.689 sessions per chip, $0.12 per task.

### 70B, reasoning anchor (10% tool share): saturation runs

| k | Sessions offered | In progress | Meets target | Per-token p50 / p95 (ms) | SLO attainment | Stage busy mean / busiest | Link busy | KV peak | Tokens/s/device | Sessions per chip | Cost per task | Binding limit |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 40 | 37 | yes | 10.9 / 14.4 | 100% | 32% / 33% | 0% | 1% | 2.18 | 0.067 | $1.34 | sessions in flight (a row's next token waits for its last; the pipeline is not full) |
| 2 | 80 | 75 | yes | 13.6 / 29.5 | 100% | 34% / 35% | 0% | 2% | 1.86 | 0.135 | $0.85 | sessions in flight (a row's next token waits for its last; the pipeline is not full) |
| 4 | 160 | 150 | yes | 17.4 / 30.2 | 100% | 34% / 35% | 0% | 3% | 4.07 | 0.268 | $0.51 | sessions in flight (a row's next token waits for its last; the pipeline is not full) |
| 8 | 320 | 301 | yes | 23.4 / 30.2 | 100% | 34% / 35% | 0% | 7% | 7.79 | 0.537 | $0.29 | sessions in flight (a row's next token waits for its last; the pipeline is not full) |
| 16 | 640 | 600 | yes | 26.6 / 30.3 | 100% | 34% / 35% | 0% | 13% | 15.09 | 1.071 | $0.17 | sessions in flight (a row's next token waits for its last; the pipeline is not full) |
| 24 | 960 | 900 | yes | 28.4 / 30.6 | 100% | 34% / 34% | 0% | 20% | 21.71 | 1.607 | $0.12 | sessions in flight (a row's next token waits for its last; the pipeline is not full) |

INV-10's stage-fill reading for this cell: probe of 37 sessions in progress at a stage busy fraction of 10% (INV-10 M = pp), scaled 7.7x to 70% busy: 0.511 sessions per chip, $0.17 per task.

## 8B: cells run

| Cell | Ratio to INV-15 | Cost ratio, instance reading | Cost ratio, stage-fill reading (INV-10) | Cost ratio, simulated | Operating point k | Stage busy (mean / busiest) | Fill vs INV-10 (sessions per chip) | Per-token p50 / p95 (ms) | Binding limit | v* INV-15 / stage-fill / simulated |
|---|---|---|---|---|---|---|---|---|---|---|
| coding anchor (10% tool) | 309 to 1 | 18.0x | 13.8x | 1.6x | 16x | 93% / 93% | 3322% | 22.5 / 25.7 | KV capacity | $37 / $28 / $1.40 |
| middle (30% tool) | 30 to 1 | 11.1x | 6.9x | 0.3x | 24x | 84% / 84% | 5043% | 12.1 / 13.8 | KV capacity | $120 / $70 / speed-first cheaper and faster |
| reasoning anchor (10% tool) | 2 to 1 | 14.4x | 7.9x | 0.3x | 24x | 80% / 81% | 6668% | 10.5 / 13.4 | KV capacity | $65 / $33 / speed-first cheaper and faster |

### 8B, coding anchor (10% tool share): saturation runs

| k | Sessions offered | In progress | Meets target | Per-token p50 / p95 (ms) | SLO attainment | Stage busy mean / busiest | Link busy | KV peak | Tokens/s/device | Sessions per chip | Cost per task | Binding limit |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 40 | 14 | yes | 6.3 / 8.8 | 100% | 51% / 51% | 0% | 15% | 39.81 | 0.284 | $0.09 | sessions in flight (a row's next token waits for its last; the pipeline is not full) |
| 2 | 80 | 29 | yes | 7.4 / 10.3 | 100% | 66% / 66% | 0% | 25% | 71.77 | 0.597 | $0.05 | sessions in flight (a row's next token waits for its last; the pipeline is not full) |
| 4 | 160 | 56 | yes | 9.3 / 11.6 | 100% | 74% / 75% | 0% | 46% | 115.95 | 1.091 | $0.03 | sessions in flight (a row's next token waits for its last; the pipeline is not full) |
| 8 | 320 | 255 | yes | 13.8 / 15.6 | 100% | 84% / 84% | 0% | 92% | 416.61 | 4.505 | $0.01 | KV capacity |
| 16 | 640 | 522 | yes | 22.5 / 25.7 | 100% | 93% / 93% | 0% | 99% | 558.96 | 8.888 | $0.01 | KV capacity |
| 24 | 960 | 794 | no | 27.8 / 33.7 | 34% | 92% / 96% | 0% | 99% | 627.80 | 0.000 | n/a | KV capacity |

INV-10's stage-fill reading for this cell: probe of 14 sessions in progress at a stage busy fraction of 77% (INV-10 M = pp), scaled 0.9x to 70% busy: 0.268 sessions per chip, $0.07 per task.

### 8B, middle (30% tool share): saturation runs

| k | Sessions offered | In progress | Meets target | Per-token p50 / p95 (ms) | SLO attainment | Stage busy mean / busiest | Link busy | KV peak | Tokens/s/device | Sessions per chip | Cost per task | Binding limit |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 40 | 9 | yes | 4.3 / 5.5 | 100% | 36% / 36% | 0% | 4% | 25.67 | 0.180 | $0.16 | sessions in flight (a row's next token waits for its last; the pipeline is not full) |
| 2 | 80 | 18 | yes | 5.6 / 5.9 | 100% | 44% / 44% | 0% | 8% | 47.97 | 0.365 | $0.08 | sessions in flight (a row's next token waits for its last; the pipeline is not full) |
| 4 | 160 | 135 | yes | 6.1 / 6.5 | 100% | 63% / 63% | 0% | 16% | 319.38 | 2.805 | $0.01 | sessions in flight (a row's next token waits for its last; the pipeline is not full) |
| 8 | 320 | 267 | yes | 7.2 / 8.0 | 100% | 71% / 72% | 0% | 33% | 580.82 | 5.553 | $0.01 | sessions in flight (a row's next token waits for its last; the pipeline is not full) |
| 16 | 640 | 538 | yes | 9.5 / 10.7 | 100% | 81% / 81% | 0% | 66% | 971.32 | 10.756 | $0.00 | sessions in flight (a row's next token waits for its last; the pipeline is not full) |
| 24 | 960 | 814 | yes | 12.1 / 13.8 | 100% | 84% / 84% | 0% | 99% | 1245.34 | 15.417 | $0.00 | KV capacity |

INV-10's stage-fill reading for this cell: probe of 8 sessions in progress at a stage busy fraction of 62% (INV-10 M = pp), scaled 1.8x to 70% busy: 0.306 sessions per chip, $0.09 per task.

### 8B, reasoning anchor (10% tool share): saturation runs

| k | Sessions offered | In progress | Meets target | Per-token p50 / p95 (ms) | SLO attainment | Stage busy mean / busiest | Link busy | KV peak | Tokens/s/device | Sessions per chip | Cost per task | Binding limit |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 40 | 9 | yes | 4.2 / 5.6 | 100% | 43% / 43% | 0% | 4% | 37.39 | 0.194 | $0.18 | sessions in flight (a row's next token waits for its last; the pipeline is not full) |
| 2 | 80 | 18 | yes | 5.5 / 5.9 | 100% | 51% / 51% | 0% | 8% | 65.19 | 0.371 | $0.10 | sessions in flight (a row's next token waits for its last; the pipeline is not full) |
| 4 | 160 | 38 | yes | 6.0 / 6.5 | 100% | 62% / 62% | 0% | 15% | 121.10 | 0.783 | $0.05 | sessions in flight (a row's next token waits for its last; the pipeline is not full) |
| 8 | 320 | 73 | yes | 6.9 / 7.8 | 100% | 68% / 68% | 0% | 31% | 207.59 | 1.529 | $0.03 | sessions in flight (a row's next token waits for its last; the pipeline is not full) |
| 16 | 640 | 572 | yes | 8.7 / 10.5 | 100% | 77% / 77% | 0% | 60% | 811.65 | 11.363 | $0.01 | sessions in flight (a row's next token waits for its last; the pipeline is not full) |
| 24 | 960 | 862 | yes | 10.5 / 13.4 | 100% | 80% / 81% | 0% | 94% | 1048.43 | 16.637 | $0.00 | KV capacity |

INV-10's stage-fill reading for this cell: probe of 9 sessions in progress at a stage busy fraction of 55% (INV-10 M = pp), scaled 1.4x to 70% busy: 0.249 sessions per chip, $0.12 per task.

## Assumptions

- INV-08 and INV-15 assumptions unchanged (price rule, die areas, static power, SLOs 2 s and 30 ms, capacity-first costs from INV-15's probe).
- Link: NVLink 5 preset, one direction, illustrative, not varied here. Scheduling overhead (0.5 ms per micro-batch) is added to a micro-batch's latency and holds no stage (ASSUMPTION; a launch-rate limit exists as an option and was not run).
- Micro-batches: rows split evenly into M = pp groups, oldest-waiting first; prefill chunk per micro-batch = budget / M, at least half of it; paged KV is allocated at launch and a preemption victim is never in flight.
- Operating point: the best probe that meets the target among the six; utilisation limit capped at the run's own, so capacity is a simulated number, not an extrapolation, and probably an under-estimate (no probe above 24x was run).
- Latency in the break-even is the light-load task latency, as in INV-15 and INV-17; the speed-first task latency at the operating point is longer than the capacity-first light-load latency, so a loaded comparison needs the capacity-first design at its own load (INV-19).
- Stage busy fraction: mean over the steady window of launch-time stage-seconds; the busiest-stage figure scales it by the whole-run imbalance between stages. One seed.

## Limits

- The capacity-first side of every ratio is INV-15's, from the old probe at a fixed 3 sessions per second; INV-19 found it cannot hold more than about 300 sessions in progress. These ratios and break-evens are therefore provisional and biased towards speed-first.
- Not run: launch-rate limit, other stage links, other seeds, k above 24, the Mixtral model, the capacity-first design at k times the sessions.
- Per-token latency is the pooled inter-token time of the steady window, not the per-request average the SLO uses.

