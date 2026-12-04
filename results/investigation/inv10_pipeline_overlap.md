# INV-10: pipeline overlap across stages, and the all-SRAM placements again (4 Dec 2026)

Design decisions 3, 9 and 12. Rung R4 (system-level simulation) for every figure; nothing is measured on a chip or a GPU. Source:
the simulator's `examples/pipeline_overlap.json` (67 runs: INV-08's cheapest configuration of each pipelined placement per cell, probed again with
M = 2, 4 and the stage count micro-batches), method and assumptions in its `examples/pipeline_overlap.py`, README section "Pipeline overlap" and `results.md` section 32.

## What was added

An opt-in simulator option, `Parallel.pp_microbatches` M (default 1 = every earlier number, bit-identical, proven by digests computed before the change). A step's
sequences are split into M micro-batches that cycle through the pipeline stages in steady state. Each stage's time per micro-batch is its roofline time (its layers'
weights are re-read for each micro-batch; the first stage adds the embedding rows, the last the LM head: the stage imbalance), plus its scale-up traffic and one activation hop over the
chip-to-chip link. A step takes the larger of one micro-batch's trip through every stage and M times the busiest stage's time. Energy is counted per stage (busy and idle).
Simplifications: equal micro-batches, steady state (no drain between steps), no activation buffers reserved, MoE experts touched counted over the whole step. The idea follows
GPipe's batch splitting (arXiv:1811.06965) and Megatron-LM's interleaved pipeline schedule (arXiv:2104.04473); vLLM exposes pipeline parallelism as `pipeline_parallel_size` (its documentation);
the step-time formula is the simulator's own.

## Results

Cost per successful task, INV-08's capacity rule (utilisation-law extrapolation of one probe; the latency target is not re-checked at the extrapolated load). Floor: INV-08's result
(M = 1). Modelled, instance: the re-run charges every stage busy for the whole step. Modelled, stage fill: only stage-busy time is charged, assuming extra sessions fill the bubbles (assumption, an upper estimate;
consistent only at M = pp). Bound: INV-08's ideal pipeline (busy time divided by stage count). GPUs and the four-stack chip use one stage in every chosen configuration, so the option does not touch them.

| Model | Workload | Placement (pp) | Floor (M=1) | Modelled, instance (best M) | Modelled, stage fill (best M) | Bound | Gap closed (instance) | Best GPU |
|---|---|---|---|---|---|---|---|---|
| Llama-3-8B | agent | sram-only (4) | $0.6217 | $0.1930 (M=4) | $0.1930 (M=4) | $0.6217 | KV-limited | $0.0184 |
| Llama-3-8B | agent | sram+hbm-kv (4) | $0.1648 | $0.1318 (M=4) | $0.0526 (M=2) | $0.0413 | 16% | $0.0184 |
| Llama-3-8B | agent | sram+lpddr-kv (4) | $0.1658 | $0.1286 (M=4) | $0.0553 (M=2) | $0.0415 | 18% | $0.0184 |
| Llama-3-8B | agent-measured | sram-only (16) | $0.5109 | $0.4668 (M=4) | $0.4593 (M=4) | $0.5109 | KV-limited | $0.0123 |
| Llama-3-8B | agent-measured | sram+hbm-kv (4) | $0.0678 | $0.0456 (M=4) | $0.0249 (M=2) | $0.0179 | 30% | $0.0123 |
| Llama-3-8B | agent-measured | sram+lpddr-kv (4) | $0.0893 | $0.0553 (M=4) | $0.0368 (M=2) | $0.0224 | 35% | $0.0123 |
| Llama-3-70B | agent | sram-only (80) | $4.21 | $3.99 (M=4) | $3.82 (M=80) | $4.09 | KV-limited | $0.0868 |
| Llama-3-70B | agent | sram+hbm-kv (40) | $2.95 | $2.75 (M=4) | $0.1323 (M=2) | $0.1136 | 2% | $0.0868 |
| Llama-3-70B | agent | sram+lpddr-kv (40) | $2.84 | $2.70 (M=40) | $0.1430 (M=2) | $0.0845 | 1% | $0.0868 |
| Llama-3-70B | agent-measured | sram-only (80) | $1.43 | $1.31 (M=80) | $1.22 (M=80) | $1.34 | KV-limited | $0.1556 |
| Llama-3-70B | agent-measured | sram+hbm-kv (40) | $1.16 | $0.9123 (M=40) | $0.1013 (M=4) | $0.0612 | 8% | $0.1556 |
| Llama-3-70B | agent-measured | sram+lpddr-kv (40) | $1.23 | $0.9718 (M=40) | $0.1870 (M=40) | $0.0331 | 6% | $0.1556 |
| Mixtral-8x7B | agent | sram-only (32) | $0.9576 | $0.9255 (M=32) | $0.9255 (M=32) | $0.9576 | KV-limited | $0.0357 |
| Mixtral-8x7B | agent | sram+hbm-kv (16) | $0.7394 | $0.6630 (M=16) | $0.0673 (M=2) | $0.0464 | 4% | $0.0357 |
| Mixtral-8x7B | agent | sram+lpddr-kv (16) | $0.7127 | $0.6349 (M=16) | $0.0683 (M=2) | $0.0447 | 4% | $0.0357 |
| Mixtral-8x7B | agent-measured | sram-only (32) | $0.2768 | $0.2485 (M=32) | $0.2485 (M=32) | $0.2768 | KV-limited | $0.0539 |
| Mixtral-8x7B | agent-measured | sram+hbm-kv (16) | $0.2616 | $0.2049 (M=16) | $0.0302 (M=2) | $0.0165 | 9% | $0.0539 |
| Mixtral-8x7B | agent-measured | sram+lpddr-kv (16) | $0.2658 | $0.2053 (M=16) | $0.0408 (M=2) | $0.0167 | 9% | $0.0539 |

Winner per cell:

| Model | Workload | INV-08 winner | Instance reading | Stage fill, M = pp | Stage fill, best M (upper estimate) | Bound |
|---|---|---|---|---|---|---|
| Llama-3-8B | agent | hbm-4 | hbm-4 | hbm-4 | hbm-4 | hbm-4 |
| Llama-3-8B | agent-measured | b200 | b200 | b200 | b200 | b200 |
| Llama-3-70B | agent | hbm-4 | hbm-4 | hbm-4 | hbm-4 | hbm-4 |
| Llama-3-70B | agent-measured | hbm-4 | hbm-4 | hbm-4 | sram+hbm-kv | sram+lpddr-kv |
| Mixtral-8x7B | agent | hbm-4 | hbm-4 | hbm-4 | hbm-4 | hbm-4 |
| Mixtral-8x7B | agent-measured | hbm-4 | hbm-4 | hbm-4 | sram+hbm-kv | sram+hbm-kv |

## Headlines

1. **Modelling the overlap moves the all-SRAM result only a little way from the floor towards the bound, and the winner does not change in any of the six cells.** Method: R4, best M per placement, share of the log gap between floor and bound; the instance reading closes 1% to 35% of it. Caveat: one seed; only INV-08's cheapest configuration of each placement was re-run.
2. **The bound is out of reach because a pipeline cannot share weight reads between micro-batches.** In a memory-bound decode step each micro-batch re-reads the stage's weights, so overlap removes the drain the earlier GPipe path charged (at most 2x) but not the weight traffic; the bound's gain needs pp times the sequences in flight, and the all-SRAM placement with KV in SRAM is KV-limited (its bound is within 10% of its floor; modelling the overlap lowers its cost by 3% to 10% in five cells and by 69% in Llama-3-8B `agent`, where the re-run meets the latency target at 40 sessions). Where the KV sits in attached DRAM and stage time follows micro-batch size (65,000-token decode), M = pp lowers cost by about 22% (70B, Mixtral on `agent-measured`); too few micro-batches (M = 2) can cost 4.5 times the floor.
3. **If extra sessions can fill the bubbles (upper estimate), two cells flip to SRAM plus attached HBM, but not at M = pp.** 70B and Mixtral on `agent-measured`; this reading is not a result: for M below pp it assumes up to 24 times the probe's sessions at an unchanged step time.

## Limits

Second-best configurations were not re-run; chip-to-chip link bandwidth and latency not varied; speculative decoding with pipeline parallelism still not modelled; price rule and every INV-08 assumption unchanged (see `inv08_memory_hierarchy.md`); sessions never exceed 60 in a run.
