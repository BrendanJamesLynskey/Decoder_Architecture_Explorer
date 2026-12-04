# Investigation INV-08: the memory hierarchy (design decisions 3, 4, 9, 10 and 12)

Rung R4 (the system-level simulator, `Disaggregated_Inference_Sim`, sweep of 2026-12-04): 1259 simulated runs, nothing measured on a chip or a GPU. Source: `examples/memory_hierarchy.json` of the simulator repository, produced by `examples/memory_hierarchy.py`; the numbers below are generated from it by `scripts/inv08_memory_hierarchy.py`. A token-in, token-out inference system for agent workloads is the subject throughout.

## What was asked

Where should the weights and the KV cache live, how many chips does a model need, does a mixture-of-experts model change the answer, and is a chip built for this worth building against a GPU? The levers are the means of answering: one generic accelerator family, one software stack, three models, two workloads.

## Method

- **Device family (illustrative).** One logic die for every placement (1,000 TFLOP/s BF16, 0.28 pJ/FLOP: INV-02's rule from INV-05's whole-chip anchor), plus on-chip SRAM of 0.25, 0.5 or 1 GiB (40 TB/s per GiB, 0.273 pJ/bit: INV-05 `sram_large_read_bit`, range 0.146 to 0.495), and no DRAM, one HBM3e stack (24 GB, 1.2 TB/s, 4.2 pJ/bit: `hbm3_hbm3e_bit`), four stacks (96 GB, 4.8 TB/s) or an LPDDR5X pool (64 GB, 0.6 TB/s, 5 pJ/bit: `lpddr5_bit`). INV-05 has no 5 nm SRAM energy: the 7 nm value is used at both nodes.
- **Weight placements.** `sram-only` (all weights in SRAM over N chips, KV beside them), `sram+hbm-kv` and `sram+lpddr-kv` (weights in SRAM over N chips, KV in the attached DRAM), `sram-cache+hbm` and `sram-cache+lpddr` (weights fill the SRAM first and spill to DRAM, the simulator's static two-level placement), `hbm-1` and `hbm-4` (no SRAM).
- **KV placements.** `native` (where the device holds it, pinned over tool waits), `park-host` (adaptive policy, parked to host DRAM over PCIe Gen5 x16 per chip) and `park-lpddr` (a local LPDDR5X pool per chip).
- **Chips per model.** The smallest tensor x pipeline split (tp up to 8, pp a divisor of the layer count, at most 640 chips per instance) whose heaviest stage fits a share of its chips' weight memory: 65% where the SRAM also holds the KV, 90% where the KV is elsewhere, 65% of SRAM plus DRAM where weights spill. Stage hops and all-reduces use the NVLink 5 preset (illustrative).
- **Models.** Llama-3-8B and Llama-3-70B (Hugging Face config.json); Mixtral-8x7B (8 experts of width 14,336, top 2; 46.7B parameters, 12.9B active; arXiv:2401.04088), expert parallelism over the tensor group with the busiest chip carrying 1.2x the mean expert load (assumption).
- **Workloads and stack.** `agent` (INV-01's assumed trace) and `agent-measured` (one author's sessions on one provider, INV-03); INV-06's best software stack on for every system: prefix caching, the adaptive tool-wait KV policy (`keep` for the native KV placement), chunked prefill, FP8 KV. Speculative decoding is not in the primary stack because the simulator does not model it with pipeline parallelism; it is run for the single-stage systems and reported separately. H100 and B200 run the same stack with tensor parallelism over their NVLink.
- **A screen, not a factorial.** Stage 1: all 306 configurations at the reference load. Stage 2: the best configuration of each placement and the baselines at five offered loads (390 runs; the Pareto chart). Stage 4 and 5: capacity probes, two configurations of each placement and the baselines, with 4 to 60 sessions (403 runs). Stage 3: probes with every tool wait x0.25 and x4 (160 runs). The other sensitivities are exact re-scorings of the same runs. One seed per point.
- **Capacity and cost.** The probe's concurrent sessions are scaled by the utilisation law (busy time under 70%, KV pool under 90%, at most 30x) and Little's law gives tasks per second; the highest concurrency that meets the latency target (90% of model calls inside the preset's TTFT and TPOT SLOs) is the one scored. This is an extrapolation from one run, not a simulated saturation, and the target is not re-checked at the extrapolated load. Cost per successful task is capital cost (relative chip cost from die area, DRAM and package, scaled so an H100 is $3.00 per hour; H100 $3 and B200 $5 as in the earlier sweeps) over the sustained tasks per second, plus electricity ($0.08/kWh, PUE 1.3).

Area and cost proxy (an assumption, no source: SRAM 6T bit cell 0.027 um2 at 7 nm and 0.021 um2 at 5 nm at 50% array efficiency, a 350 mm2 logic allowance at 7 nm and 0.7x at 5 nm, 100 mm2 of 7 nm die = 1 relative-cost unit, 5 nm 1.4x per mm2, HBM3e stack 3 units, LPDDR5X pool 2, package 1):

| Placement | SRAM per chip | Die at 7 nm (mm2) | Die at 5 nm (mm2) | Relative cost (7 nm) | $/hour (7 nm) |
|---|---|---|---|---|---|
| sram-only | 0.25 GiB | 466 | 335 | 5.66 | $0.73 |
| sram-only | 0.5 GiB | 582 | 425 | 6.82 | $0.88 |
| sram-only | 1 GiB | 814 | 606 | 9.14 | $1.18 |
| sram+hbm-kv | 0.25 GiB | 466 | 335 | 8.66 | $1.12 |
| sram+hbm-kv | 0.5 GiB | 582 | 425 | 9.82 | $1.27 |
| sram+hbm-kv | 1 GiB | 814 | 606 | 12.14 | $1.57 |
| sram+lpddr-kv | 0.25 GiB | 466 | 335 | 7.66 | $0.99 |
| sram+lpddr-kv | 0.5 GiB | 582 | 425 | 8.82 | $1.14 |
| sram+lpddr-kv | 1 GiB | 814 | 606 | 11.14 | $1.44 |
| sram-cache+hbm | 0.25 GiB | 466 | 335 | 8.66 | $1.12 |
| sram-cache+hbm | 0.5 GiB | 582 | 425 | 9.82 | $1.27 |
| sram-cache+hbm | 1 GiB | 814 | 606 | 12.14 | $1.57 |
| sram-cache+lpddr | 0.25 GiB | 466 | 335 | 7.66 | $0.99 |
| sram-cache+lpddr | 0.5 GiB | 582 | 425 | 8.82 | $1.14 |
| sram-cache+lpddr | 1 GiB | 814 | 606 | 11.14 | $1.44 |
| hbm-1 | 0 GiB | 350 | 245 | 7.50 | $0.97 |
| hbm-4 | 0 GiB | 350 | 245 | 16.50 | $2.13 |

## Findings (plain words; each with its method and caveat)

1. **A chip with four HBM3e stacks and no SRAM was the cheapest per successful task in 5 of 6 cells; on-chip SRAM did not pay as modelled.** Method: best configuration of each placement per cell, cost at the capacity estimate. On `agent` the four-stack chip was -36% (Llama-3-8B), -24% (70B) and -19% (Mixtral) against the best of H100 and B200; the exception is Llama-3-8B on the 65,000-token trace, where B200 is cheaper. Caveat: the lead rests on an assumed price rule and is smaller than its range (see the sensitivity table: it reverses when DRAM cost doubles).
2. **The SRAM result is a floor, not a verdict.** Method: the same runs re-scored with busy time divided by the stage count (an ideal pipeline that overlaps successive steps; a bound, not a model): the best SRAM placement then costs 0.21x (70B, 65,000-token trace), 0.31x (Mixtral, same trace) and 0.97x (70B, assumed trace) of the best GPU, against 7.5x, 1.7x and 32.7x as simulated. On the long-context trace the GPU and four-stack placements hold the latency target for 70B only up to 15 to 16 sessions, the SRAM placements at 54 to 55. Caveat: the simulator runs one step at a time per instance, so an 80-stage pipeline keeps one stage busy; the embedding in the first stage and the LM head in the last can double the chips an SRAM placement needs; the bound removes both costs at once.
3. **Where the KV is parked during a tool wait barely changes the cost.** Method: matched pairs of the same weight placement, size, model and workload. Parking to host DRAM over PCIe Gen5 changes cost per task by a median +3.0% (27 pairs, range 0% to +18%), to a local LPDDR5X pool +0.5% (14 pairs, -64% to +3%). Caveat: prefix caching and the adaptive policy are on, probes hold 4 to 60 sessions, host memory is unlimited and every chip has its own link. KV in SRAM is what limits the all-SRAM placements (Llama-3-8B: $0.62 per task with KV in SRAM, $0.165 with KV in attached HBM).

Cost per successful task of the cheapest placement against the best GPU, per cell (the SRAM column is the best placement that has on-chip SRAM, which may be a small cache over HBM):

| Model | Workload | Cheapest placement | Cost per successful task | Best of H100, B200 | Difference | Best SRAM placement / best GPU | Same, ideal pipeline (bound) |
|---|---|---|---|---|---|---|---|
| Llama-3-8B | agent | hbm-4 | $0.0117 | $0.0184 | -36% | 1.05 (sram-cache+hbm) | 1.05 |
| Llama-3-8B | agent-measured | b200 | $0.0123 | $0.0123 | a GPU is cheapest | 2.92 (sram-cache+hbm) | 1.46 |
| Llama-3-70B | agent | hbm-4 | $0.0658 | $0.0868 | -24% | 32.70 (sram+lpddr-kv) | 0.97 |
| Llama-3-70B | agent-measured | hbm-4 | $0.1219 | $0.1556 | -22% | 7.47 (sram+hbm-kv) | 0.21 |
| Mixtral-8x7B | agent | hbm-4 | $0.0288 | $0.0357 | -19% | 1.78 (sram-cache+hbm) | 1.25 |
| Mixtral-8x7B | agent-measured | hbm-4 | $0.0424 | $0.0539 | -21% | 1.68 (sram-cache+hbm) | 0.31 |

## The per-decision answers

- **3, where the weights live** (`assumed`). Weights in high-bandwidth DRAM won (finding 1); SRAM as a 0.25 GiB cache over one HBM stack is at parity with an H100 and does not change the picture; all weights in SRAM cost 5 to 34 times the best GPU as simulated and may not (finding 2). Caveat: price rule; no cross-step pipelining; BF16 weights only.
- **4, where the KV lives and how much per session** (`partial`). KV per token at FP8 is 65.5 kB (Llama-3-8B, Mixtral-8x7B) and 164 kB (70B): 65,000 tokens are 4.3 GB and 10.7 GB. Sessions per chip at the latency target are in the tables below (for example 14.8 per H100 for Llama-3-8B on `agent`, 6.3 on `agent-measured`). The parking tier barely matters (finding 3); KV in SRAM limits all-SRAM placements. Caveat: capacity is extrapolated.
- **9, scale-out** (`assumed`). Chips per model are in the tables (Llama-3-8B 1 on H100, B200 and the four-stack chip, 24 or 32 with weights in 1 GiB SRAM; 70B 4, 2, 3 and 280 or 560; Mixtral 2, 1, 2 and 112 or 192). Caveat: the link is one illustrative preset and was not varied; link time is not broken out.
- **10, dense or mixture-of-experts** (`partial`). Mixtral-8x7B costs 0.44x of the dense 70B per task on the four-stack chip and 0.41x on B200 (`agent`) and needs 0.4x the SRAM chips. By the simulator's expert-touch rule a batch of 16 or more touches 7.9 of 8 experts per layer, so decode reads nearly all weights. Caveat: one MoE model, one assumed imbalance (1.2; range 1.0 to 1.6, not varied).
- **12, worth building** (`assumed`). As modelled the four-stack chip is 19% to 36% cheaper than the best GPU in 5 of 6 cells; the lead is smaller than the assumptions' range. Not a basis for a build decision.

## The winner and how robust it is

Each cell of the table is the cheapest generic-chip configuration over the cheapest of H100 and B200 (below 1: the generic chip is cheaper), with its placement, then the same ratio for the best placement with on-chip SRAM. All rows but "tool waits" are exact re-scorings of the same runs.

| Case | Llama-3-8B agent | Llama-3-8B agent-measured | Llama-3-70B agent | Llama-3-70B agent-measured | Mixtral-8x7B agent | Mixtral-8x7B agent-measured |
|---|---|---|---|---|---|---|
| reference | 0.64 (hbm-4) / 1.05 | 1.63 (hbm-4) / 2.92 | 0.76 (hbm-4) / 32.70 | 0.78 (hbm-4) / 7.47 | 0.81 (hbm-4) / 1.78 | 0.79 (hbm-4) / 1.68 |
| SRAM free | 0.64 (hbm-4) / 0.91 | 1.63 (hbm-4) / 2.46 | 0.76 (hbm-4) / 19.13 | 0.78 (hbm-4) / 4.53 | 0.81 (hbm-4) / 1.54 | 0.79 (hbm-4) / 1.46 |
| SRAM cost x0.5 | 0.64 (hbm-4) / 0.98 | 1.63 (hbm-4) / 2.73 | 0.76 (hbm-4) / 25.92 | 0.78 (hbm-4) / 6.05 | 0.81 (hbm-4) / 1.66 | 0.79 (hbm-4) / 1.57 |
| SRAM cost x2 | 0.64 (hbm-4) / 1.19 | 1.63 (hbm-4) / 3.31 | 0.76 (hbm-4) / 46.27 | 0.78 (hbm-4) / 10.31 | 0.81 (hbm-4) / 2.02 | 0.79 (hbm-4) / 1.90 |
| SRAM cost x4 | 0.64 (hbm-4) / 1.47 | 1.63 (hbm-4) / 4.09 | 0.76 (hbm-4) / 72.96 | 0.78 (hbm-4) / 16.00 | 0.81 (hbm-4) / 2.49 | 0.79 (hbm-4) / 2.35 |
| static power x0.25 | 0.64 (hbm-4) / 1.05 | 1.63 (hbm-4) / 2.92 | 0.76 (hbm-4) / 32.68 | 0.78 (hbm-4) / 7.46 | 0.81 (hbm-4) / 1.78 | 0.79 (hbm-4) / 1.68 |
| static power x4 | 0.64 (hbm-4) / 1.05 | 1.63 (hbm-4) / 2.92 | 0.76 (hbm-4) / 32.77 | 0.78 (hbm-4) / 7.48 | 0.81 (hbm-4) / 1.78 | 0.79 (hbm-4) / 1.68 |
| 5 nm cost and area | 0.63 (hbm-4) / 1.05 | 1.62 (hbm-4) / 2.93 | 0.75 (hbm-4) / 33.70 | 0.78 (hbm-4) / 7.68 | 0.80 (hbm-4) / 1.79 | 0.78 (hbm-4) / 1.69 |
| logic area x2 (700 mm2) | 0.77 (hbm-4) / 1.47 | 1.97 (hbm-4) / 4.09 | 0.92 (hbm-4) / 42.94 | 0.95 (hbm-4) / 9.61 | 0.98 (hbm-4) / 2.49 | 0.95 (hbm-4) / 2.36 |
| DRAM cost x2 | 1.09 (hbm-4) / 1.41 | 2.80 (hbm-4) / 3.93 | 1.30 (hbm-4) / 38.55 | 1.35 (hbm-4) / 9.16 | 1.39 (hbm-4) / 2.39 | 1.35 (hbm-4) / 2.26 |
| generic chips priced as an H100 ($3.00/h) | 0.89 (hbm-4) / 2.80 | 2.29 (hbm-4) / 7.55 | 1.06 (hbm-4) / 65.00 | 1.10 (hbm-4) / 14.25 | 1.13 (hbm-4) / 4.74 | 1.10 (hbm-4) / 4.49 |
| electricity $0.15/kWh | 0.64 (hbm-4) / 1.04 | 1.62 (hbm-4) / 2.90 | 0.76 (hbm-4) / 32.29 | 0.78 (hbm-4) / 7.42 | 0.81 (hbm-4) / 1.77 | 0.79 (hbm-4) / 1.67 |
| busy limit 50% | 0.62 (hbm-4) / 1.05 | 1.63 (hbm-4) / 2.93 | 0.76 (hbm-4) / 32.84 | 0.78 (hbm-4) / 7.49 | 0.81 (hbm-4) / 1.79 | 0.79 (hbm-4) / 1.68 |
| busy limit 90% | 0.82 (hbm-4) / 1.23 | 1.43 (hbm-4) / 2.86 | 0.77 (hbm-4) / 27.75 | 0.80 (hbm-4) / 7.45 | 0.81 (hbm-4) / 1.71 | 0.79 (hbm-4) / 1.72 |
| ideal pipeline overlap (bound) | 0.64 (hbm-4) / 1.05 | 1.46 (sram+hbm-kv) / 1.46 | 0.76 (hbm-4) / 0.97 | 0.21 (sram+lpddr-kv) / 0.21 | 0.81 (hbm-4) / 1.25 | 0.31 (sram+hbm-kv) / 0.31 |
| tool waits x0.25 | 0.71 (hbm-4) / 1.20 | n/a | 29.09 (sram+lpddr-kv) / 29.09 | n/a | 0.77 (hbm-4) / 1.70 | n/a |
| tool waits x4 | 0.67 (hbm-4) / 0.80 | n/a | 0.69 (hbm-4) / 30.66 | n/a | 0.83 (hbm-4) / 1.67 | n/a |

Reading: the four-stack chip stays cheapest through SRAM cost, static power, node, electricity price and the busy limit, none of which touches its cost much; it is fragile to the price assumptions that decide it (DRAM cost, a flat price per chip, the logic allowance) and to tool waits. SRAM placements do not win under any re-scoring except the ideal-pipeline bound, where they win the long-context 70B and Mixtral cells.

## Per-placement tables (best configuration of each placement per cell)

Sessions per chip is the capacity estimate, tokens/s/device is the probe's scaled by the same factor, energy per task is at that capacity with static power shared over it. A placement with no row has no configuration that meets the latency target at 4 sessions or more, or is not feasible within 640 chips per instance (the KV and weight sizes put the 0.25 and 0.5 GiB SRAM placements out of reach for 70B).

**Llama-3-8B, `agent`**

| Placement (best configuration) | Chips per model | $/chip-hour | Sessions per chip | tokens/s/user | tokens/s/device | Cost per successful task | Energy per task (kJ) | Task latency p50 / p95 (s) |
|---|---|---|---|---|---|---|---|---|
| sram-only 1 GiB, KV park-lpddr | 32 | $1.18 | 0.19 | 136 | 13 | $0.6217 | 88.3 | 229 / 1020 |
| sram+hbm-kv 1 GiB, KV native | 24 | $1.57 | 0.67 | 143 | 54 | $0.1648 | 23.3 | 172 / 615 |
| sram+lpddr-kv 1 GiB, KV native | 24 | $1.44 | 0.65 | 126 | 50 | $0.1658 | 23.9 | 183 / 665 |
| sram-cache+hbm 0.25 GiB, KV native | 2 | $1.12 | 6.81 | 56 | 360 | $0.0193 | 7.3 | 294 / 1087 |
| sram-cache+lpddr | none meets the latency target at 4 sessions or more, or not feasible | | | | | | | |
| hbm-1, KV native | 2 | $0.97 | 7.12 | 56 | 374 | $0.0162 | 6.9 | 296 / 1108 |
| hbm-4, KV native | 1 | $2.13 | 14.64 | 120 | 1131 | $0.0117 | 6.5 | 190 / 707 |
| h100, KV native | 1 | $3.00 | 14.78 | 79 | 938 | $0.0198 | 13.3 | 237 / 868 |
| b200, KV native | 1 | $5.00 | 16.98 | 223 | 1712 | $0.0184 | 11.1 | 136 / 530 |

**Llama-3-8B, `agent-measured`**

| Placement (best configuration) | Chips per model | $/chip-hour | Sessions per chip | tokens/s/user | tokens/s/device | Cost per successful task | Energy per task (kJ) | Task latency p50 / p95 (s) |
|---|---|---|---|---|---|---|---|---|
| sram-only 0.5 GiB, KV park-lpddr | 112 | $0.88 | 0.06 | 187 | 7 | $0.5109 | 69.2 | 108 / 261 |
| sram+hbm-kv 1 GiB, KV native | 24 | $1.57 | 1.01 | 89 | 57 | $0.0678 | 11.1 | 130 / 363 |
| sram+lpddr-kv 1 GiB, KV park-host | 24 | $1.44 | 0.96 | 57 | 35 | $0.0893 | 14.1 | 189 / 472 |
| sram-cache+hbm 0.25 GiB, KV native | 2 | $1.12 | 3.05 | 44 | 94 | $0.0359 | 9.4 | 388 / 620 |
| sram-cache+lpddr | none meets the latency target at 4 sessions or more, or not feasible | | | | | | | |
| hbm-1, KV park-lpddr | 2 | $0.97 | 3.19 | 42 | 96 | $0.0306 | 8.6 | 378 / 636 |
| hbm-4, KV native | 1 | $2.13 | 6.52 | 92 | 287 | $0.0201 | 7.4 | 221 / 389 |
| h100, KV native | 1 | $3.00 | 6.27 | 62 | 215 | $0.0377 | 16.1 | 305 / 483 |
| b200, KV native | 1 | $5.00 | 24.38 | 67 | 679 | $0.0123 | 6.6 | 194 / 435 |

**Llama-3-70B, `agent`**

| Placement (best configuration) | Chips per model | $/chip-hour | Sessions per chip | tokens/s/user | tokens/s/device | Cost per successful task | Energy per task (kJ) | Task latency p50 / p95 (s) |
|---|---|---|---|---|---|---|---|---|
| sram-only 1 GiB, KV native | 560 | $1.18 | 0.03 | 80 | 1 | $4.2054 | 590.9 | 250 / 847 |
| sram+hbm-kv 1 GiB, KV native | 280 | $1.57 | 0.05 | 74 | 3 | $2.9546 | 377.5 | 265 / 894 |
| sram+lpddr-kv 1 GiB, KV native | 280 | $1.44 | 0.05 | 68 | 3 | $2.8370 | 366.6 | 270 / 936 |
| sram-cache+hbm | none meets the latency target at 4 sessions or more, or not feasible | | | | | | | |
| sram-cache+lpddr | none meets the latency target at 4 sessions or more, or not feasible | | | | | | | |
| hbm-1 | none meets the latency target at 4 sessions or more, or not feasible | | | | | | | |
| hbm-4, KV park-lpddr | 3 | $2.13 | 4.79 | 45 | 165 | $0.0658 | 35.5 | 390 / 1357 |
| h100, KV native | 4 | $3.00 | 1.39 | 47 | 53 | $0.3922 | 174.9 | 422 / 1884 |
| b200, KV native | 2 | $5.00 | 7.06 | 56 | 295 | $0.0868 | 54.8 | 318 / 1106 |

**Llama-3-70B, `agent-measured`**

| Placement (best configuration) | Chips per model | $/chip-hour | Sessions per chip | tokens/s/user | tokens/s/device | Cost per successful task | Energy per task (kJ) | Task latency p50 / p95 (s) |
|---|---|---|---|---|---|---|---|---|
| sram-only 1 GiB, KV native | 560 | $1.18 | 0.04 | 77 | 2 | $1.4251 | 204.7 | 140 / 459 |
| sram+hbm-kv 1 GiB, KV park-host | 280 | $1.57 | 0.08 | 61 | 3 | $1.1623 | 154.5 | 172 / 529 |
| sram+lpddr-kv 1 GiB, KV park-host | 280 | $1.44 | 0.08 | 52 | 3 | $1.2256 | 163.9 | 194 / 613 |
| sram-cache+hbm | none meets the latency target at 4 sessions or more, or not feasible | | | | | | | |
| sram-cache+lpddr | none meets the latency target at 4 sessions or more, or not feasible | | | | | | | |
| hbm-1 | none meets the latency target at 4 sessions or more, or not feasible | | | | | | | |
| hbm-4, KV native | 3 | $2.13 | 2.00 | 44 | 45 | $0.1219 | 41.4 | 434 / 735 |
| h100, KV native | 4 | $3.00 | 1.52 | 39 | 34 | $0.2389 | 94.0 | 460 / 783 |
| b200, KV native | 2 | $5.00 | 3.06 | 54 | 90 | $0.1556 | 62.4 | 367 / 607 |

**Mixtral-8x7B, `agent`**

| Placement (best configuration) | Chips per model | $/chip-hour | Sessions per chip | tokens/s/user | tokens/s/device | Cost per successful task | Energy per task (kJ) | Task latency p50 / p95 (s) |
|---|---|---|---|---|---|---|---|---|
| sram-only 1 GiB, KV park-lpddr | 192 | $1.18 | 0.08 | 206 | 7 | $0.9576 | 136.0 | 147 / 537 |
| sram+hbm-kv 1 GiB, KV native | 112 | $1.57 | 0.14 | 161 | 11 | $0.7394 | 96.4 | 170 / 592 |
| sram+lpddr-kv 1 GiB, KV park-host | 112 | $1.44 | 0.14 | 150 | 11 | $0.7127 | 94.2 | 172 / 612 |
| sram-cache+hbm 0.25 GiB, KV native | 7 | $1.12 | 2.11 | 51 | 81 | $0.0635 | 18.2 | 333 / 1074 |
| sram-cache+lpddr | none meets the latency target at 4 sessions or more, or not feasible | | | | | | | |
| hbm-1, KV native | 7 | $0.97 | 2.12 | 50 | 81 | $0.0553 | 17.1 | 338 / 1078 |
| hbm-4, KV native | 2 | $2.13 | 7.47 | 67 | 379 | $0.0288 | 14.4 | 278 / 868 |
| h100, KV native | 2 | $3.00 | 7.39 | 47 | 268 | $0.0517 | 28.6 | 353 / 1098 |
| b200, KV native | 1 | $5.00 | 15.33 | 59 | 687 | $0.0357 | 20.2 | 304 / 972 |

**Mixtral-8x7B, `agent-measured`**

| Placement (best configuration) | Chips per model | $/chip-hour | Sessions per chip | tokens/s/user | tokens/s/device | Cost per successful task | Energy per task (kJ) | Task latency p50 / p95 (s) |
|---|---|---|---|---|---|---|---|---|
| sram-only 1 GiB, KV park-lpddr | 192 | $1.18 | 0.12 | 177 | 12 | $0.2768 | 40.9 | 81 / 257 |
| sram+hbm-kv 1 GiB, KV native | 112 | $1.57 | 0.21 | 117 | 16 | $0.2616 | 36.3 | 103 / 316 |
| sram+lpddr-kv 1 GiB, KV native | 112 | $1.44 | 0.22 | 102 | 14 | $0.2658 | 37.4 | 115 / 361 |
| sram-cache+hbm 0.25 GiB, KV native | 7 | $1.12 | 1.01 | 54 | 38 | $0.0906 | 20.2 | 300 / 557 |
| sram-cache+lpddr | none meets the latency target at 4 sessions or more, or not feasible | | | | | | | |
| hbm-1, KV native | 7 | $0.97 | 1.01 | 54 | 37 | $0.0793 | 18.6 | 303 / 562 |
| hbm-4, KV native | 2 | $2.13 | 3.35 | 73 | 136 | $0.0424 | 14.5 | 243 / 421 |
| h100, KV native | 2 | $3.00 | 3.18 | 51 | 102 | $0.0814 | 31.1 | 333 / 526 |
| b200, KV native | 1 | $5.00 | 6.67 | 62 | 258 | $0.0539 | 20.7 | 266 / 452 |

Charts (copies of the simulator's, in this directory): `inv08_cost_vs_size.png`, `inv08_pareto_agent.png`, `inv08_pareto_agent-measured.png`, `inv08_sensitivity.png`.

## Assumptions (each with its source or the label)

- **SRAM 6T bit cell**: 0.027 um2 at 7 nm, 0.021 um2 at 5 nm; 50% array efficiency (7 nm: INV-02's rule; 5 nm and the 50%: assumption (range 40 to 60%)).
- **logic allowance**: 350 mm2 at 7 nm (0.7x at 5 nm), the same compute for every placement (assumption, range 250 to 450 mm2).
- **relative cost**: 100 mm2 of 7 nm die = 1 unit; 5 nm 1.4x, 4N 1.5x per mm2; HBM3e stack (24 GB) 3 units (4 stacks: 12); LPDDR5X pool (64 GB) 2; package 1 (assumption; no source for any of them).
- **price per device-hour**: $0.1293 per relative-cost unit, set so an H100 (814 mm2, 80 GB HBM3) is $3.00; H100 $3 and B200 $5 as in the earlier sweeps (assumption (a stated rule, not a quote)).
- **electricity**: $0.08/kWh, PUE 1.3 (assumption, ranges $0.05 to 0.15 and 1.1 to 1.5).
- **static power**: 20 W logic + 25 W per GiB SRAM + 8 W per HBM stack + 4 W per LPDDR pool (assumption; CACTI 22 nm leakage spans 0.26 to 303 W per GiB (INV-02)).
- **board power limit**: static + 300 W compute budget + memory at full bandwidth (rule).
- **SRAM bandwidth**: 40 TB/s per GiB (INV-02's CACTI-based rule).
- **HBM3e and LPDDR5X energy**: 4.2 and 5 pJ/bit (INV-05 hbm3_hbm3e_bit, lpddr5_bit; ranges 3.0 to 5.74 and 5 to 6.6) (INV-05, illustrative).
- **SRAM read energy**: 0.273 pJ/bit (INV-05 sram_large_read_bit; range 0.146 to 0.495); INV-05 has no 5 nm cell, so the 7 nm figure is used at both nodes (INV-05, illustrative).
- **capacity rule**: weights at most 65% of SRAM where the SRAM also holds KV, 90% where KV is elsewhere, 65% of SRAM+DRAM where weights spill; heaviest stage (embedding or LM head) sets the split (assumption).
- **chip-to-chip link**: NVLink 5 preset (900 GB/s one way, 5 pJ/bit, 5 us) (illustrative preset; not varied in this screen).
- **KV parking**: PCIe Gen5 x16 host link (64 GB/s) or a LPDDR5X pool (0.6 TB/s) per chip, KV sharded over the chips; host memory unlimited (assumption).
- **latency target**: 90% of model calls meet the preset's TTFT and TPOT SLOs (assumption).
- **capacity estimate**: the probe's concurrent sessions x min(0.70 / busy fraction, 0.90 / KV occupancy), at most 30x; Little's law for tasks per second (assumption (utilisation limits 0.5 to 0.9 re-scored); an extrapolation from one probe run, the latency target is NOT re-checked at the extrapolated load).
- **expert imbalance (Mixtral-8x7B)**: busiest chip carries 1.2x the mean expert load, expert parallelism over the tensor group (ep = tp) (assumption, range 1.0 to 1.6; not varied).
- **pipeline overlap**: the simulator runs one step at a time per instance (no overlap across pipeline stages); the ideal case divides busy device-seconds by pp (bound, not a model).
- **retry model**: parse-failure probability 0.05, 3 retries (agent_metrics.py) (assumption).
- **workloads**: `agent` INV-01's assumed trace; `agent-measured` one author's sessions on one provider (as in INV-02).
- **model configurations**: Llama-3-8B and 70B (Hugging Face config.json), Mixtral-8x7B (8 experts, top-2, d_ff 14,336; arXiv:2401.04088) (published).

## Not done

- The chip-to-chip link and host-link bandwidth were not varied; the Mixtral expert imbalance was not varied; no weight format other than BF16 (RQ-1 and RQ-2 are separate); no TCO beyond capital cost and electricity.
- Speculative decoding is outside the primary stack. Run for the single-stage systems (the four-stack chip, one-stack and cache placements, H100, B200), it lowers cost per task on all of them: see `with_speculative_decoding` in the JSON. The acceptance rate (0.7) is an assumption, and one cell (Mixtral on `agent-measured`, four-stack chip with speculation: $0.0098 against $0.0424 without) looks like an outlier that was not investigated.
- One seed per point; at most 60 sessions in a run; the capacity is an extrapolation by the utilisation law, not a simulated saturation.
