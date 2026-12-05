# INV-21: the coding corner under the per-stage pipeline model and other model shapes (5 Dec 2026)

Rung R4 (system-level simulation; nothing measured on hardware). Post-processed by `scripts/inv21_coding_corner.py` from the simulator's `examples/coding_corner.json` and INV-20's brackets; INV-19's bracketing probe, score(extrapolate=False); same price rule as INV-20.

## Headline

Under the per-stage pipeline model the speed-first design costs 2.1x to 6.5x the capacity-first design per task in the coding column (4.4x to 13x at 99 to 1), against 1.3x to 1.7x in the map's instance model; no cell and no seed of either column favours the speed-first design in either model.

Headline model: the per-stage model. It simulates every pipeline stage as a server with micro-batches moving between them and a row's next token waiting for its previous one, so the sessions in progress at the target are simulated rather than assumed to fill the bubbles. In the coding column the per-stage model holds 0.33 to 0.60 times the sessions in progress that the instance model holds at the latency target (the ratio of the two models' sessions in progress, per cell), with the busiest pipeline stage 37% to 39% busy and 12 to 16 of the 40 micro-batch slots in flight on average. No stage is saturated and no KV is blocked: the 90% latency target is what binds, so the speed-first design reaches it with its pipeline well under half used, and the instance model, which charges every stage for the whole step and fills the pipeline with more sessions, charges less per task.

Crossover: none. Lowest ratio of any bracket in this brief: 1.1x.

## Task 1: coding column, speed-first in both pipeline models (70B, mean of seeds 1 and 2)

| Shape | Tool share | Cost ratio, per-stage model (seeds) | Cost ratio, map's instance model (seeds) | Sessions in progress: per-stage, instance, capacity-first | Busiest stage busy | Micro-batches in flight (of 40) |
|---|---|---|---|---|---|---|
| coding shape (309 to 1) | 2% | 5.3x (4.2x to 6.8x) | 1.3x (1.1x to 1.6x) | 319, 950, 25 | 38% | 16 |
| coding shape (309 to 1) | 10% | 5.7x (4.7x to 7.0x) | 1.4x (1.2x to 1.8x) | 337, 1,021, 29 | 37% | 16 |
| coding shape (309 to 1) | 30% | 6.5x (6.1x to 6.9x) | 1.7x (1.6x to 1.8x) | 414, 1,230, 38 | 39% | 16 |
| coding shape (309 to 1) | 50% | 5.9x (5.7x to 6.2x) | 1.6x (1.6x to 1.7x) | 534, 1,576, 44 | 38% | 15 |
| coding shape (309 to 1) | 70% | 4.7x (4.3x to 5.1x) | 1.4x (1.3x to 1.5x) | 826, 2,414, 56 | 38% | 14 |
| coding shape (309 to 1) | 90% | at most 2.1x (2.0x to 2.2x) | 1.3x (1.2x to 1.5x) | 2,000, 3,308, 61 | 38% | 13 |
| next shape (99 to 1) | 2% | 12x (11x to 13x) | 4.4x (4.1x to 4.7x) | 515, 755, 89 | 37% | 14 |
| next shape (99 to 1) | 10% | 13x (13x to 13x) | 4.5x (4.2x to 4.8x) | 514, 827, 96 | 37% | 13 |
| next shape (99 to 1) | 30% | 12x (11x to 13x) | 4.5x (4.2x to 4.8x) | 641, 1,082, 106 | 37% | 13 |
| next shape (99 to 1) | 50% | 10x (10x to 10x) | 4.1x (4.0x to 4.2x) | 805, 1,451, 123 | 37% | 13 |
| next shape (99 to 1) | 70% | 7.3x (7.3x to 7.4x) | at most 3.1x (3.0x to 3.2x) | 1,238, 2,398, 132 | 37% | 12 |
| next shape (99 to 1) | 90% | at most 4.4x (4.2x to 4.7x) | at most 4.1x (3.9x to 4.3x) | 2,315, 2,306, 144 | 36% | 10 |

"At most" marks a cell where a speed-first bracket met the target at the highest ceiling tried (the cost is at the largest count tried, so the ratio is an upper bound).

## Task 2: other model shapes, seed 1, bracketing probe

| Model shape | Input to output | Tool share | Cost, capacity-first | Cost, speed-first | Ratio | Notes |
|---|---|---|---|---|---|---|
| Mixtral-8x22B shape | coding shape (309 to 1) | 2% | $0.0156 | $0.0345 | 2.2x |  |
| Mixtral-8x22B shape | coding shape (309 to 1) | 30% | $0.0182 | $0.0353 | 1.9x |  |
| Mixtral-8x22B shape | coding shape (309 to 1) | 90% | $0.0453 | $0.166 | at most 3.7x |  |
| Mixtral-8x22B shape | next shape (99 to 1) | 2% | $0.0082 | $0.0438 | 5.3x |  |
| Mixtral-8x22B shape | next shape (99 to 1) | 30% | $0.0083 | $0.0439 | 5.3x |  |
| Mixtral-8x22B shape | next shape (99 to 1) | 90% | $0.0216 | $0.158 | at most 7.3x |  |
| DeepSeek-V3 shape | coding shape (309 to 1) | 2% | n/a | n/a | n/a | moe-mla: speed needs over 640 chips |
| DeepSeek-V3 shape | coding shape (309 to 1) | 30% | $15.2 | n/a | n/a | moe-mla: speed needs over 640 chips |
| DeepSeek-V3 shape | coding shape (309 to 1) | 90% | $22.9 | n/a | n/a | moe-mla: speed needs over 640 chips |
| DeepSeek-V3 shape | next shape (99 to 1) | 2% | n/a | n/a | n/a | moe-mla: speed needs over 640 chips |
| DeepSeek-V3 shape | next shape (99 to 1) | 30% | n/a | n/a | n/a | moe-mla: speed needs over 640 chips |
| DeepSeek-V3 shape | next shape (99 to 1) | 90% | $18.4 | n/a | n/a | moe-mla: speed needs over 640 chips |

## KV-scale ladder (coding shape, 2%... cell of INV-16/INV-20: shape t = 0, 90% tool share, seed 1)

| KV per token, fraction of dense | Cost, capacity-first | Cost, speed-first | Ratio | Ratio in INV-20 | Ceiling (sessions) |
|---|---|---|---|---|---|
| 1 | $0.0966 | $0.141 | 1.5x | at most 1.8x | 10,240 |
| 0.5 | $0.0452 | $0.0607 | 1.3x | at most 3.9x | 10,240 |
| 0.25 | $0.0293 | $0.0465 | 1.6x | at most 6.0x | 10,240 |
| 0.125 | $0.0292 | $0.0464 | 1.6x | at most 6.0x | 10,240 |
| 0.0625 | $0.0267 | $0.0464 | 1.7x | at most 6.6x | 10,240 |

## Limits

- Per-stage brackets: 24, of which 3 met the target at the ceiling of 2,560 sessions (upper bounds).
- Two seeds for the pipeline comparison, one for the shapes and the ladder; the target-met test is noisy near the threshold.
- The capacity-first side is INV-20's bracket of the same cell and seed; the per-stage model was not run for the capacity-first design (its pipeline is not overlapped).

