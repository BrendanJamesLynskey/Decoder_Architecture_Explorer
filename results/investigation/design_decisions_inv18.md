# Decisions 3, 9 and 12: proposed updates from INV-18 (not applied: `design_decisions.json` and its generator are edited elsewhere; the planner merges)

Rung R4. The saturation runs are new simulations (42 runs, one seed); the cost ratios are post-processed from them and from INV-15, and are provisional: INV-15's capacity-first figures come from its old capacity probe, which INV-19 found cannot hold more than about 300 sessions in progress, so every ratio below is biased towards speed-first and awaits INV-19's probe. Figures: `inv18_stage_fill.md`.

## Decision 3 (where the weights live): proposed text to append to `current_answer`, after the INV-15 sentences

> INV-18 (R4) replaced INV-10's assumed bubble filling with a simulated pipeline (every stage its own server; micro-batches move stage to stage; a row's next token waits for its last; the KV capacity is the smallest stage's). The speed-first design held 0.49 to 1.61 sessions per chip at 70B and 8.9 to 16.6 at 8B while meeting the 30 ms per-token target, from 185% to 314% (70B) of INV-10's stage-fill reading, so the pipeline does fill, and well past that reading, because that reading started from a probe holding only 14 sessions. At that fill the speed-first cost per task is 3.2 to 3.8 times the capacity-first design's at 70B (three cells; INV-15 had 19.9 to 46.8 times on instance busy time and 3.5 to 4.6 under the stage-fill reading), so the 70B cost answer does not change; at 8B it is 1.57, 0.30 and 0.27 times (coding anchor, middle, reasoning anchor), so speed-first would be cheaper in two of three 8B cells. These ratios are provisional until the capacity-first side is re-measured with INV-19's probe.

Proposed `next_step` addition: repeat the comparison with INV-19's capacity probe on both designs.

## Decision 9 (scale-out: chips per model, links, host link): proposed text to append

> INV-18 (R4) simulated the stage fill that INV-10 assumed. At 70B (40 stages) the busiest stage stays 34% to 38% busy up to 900 sessions in progress and the per-token p95 reaches 31 ms, so the number of stages (a token must cross all 40) sets the latency, not the stage busy time; the coding anchor already misses the 30 ms target at 16 times the INV-15 probe. At 8B (4 stages) the KV capacity binds (92% to 99% used) with the busiest stage 81% to 93% busy. The stage link (NVLink 5 preset, illustrative) was not varied; link busy time was recorded in every run and is in the JSON.

Proposed `next_step`: vary the stage link bandwidth and latency (the simulator option and the per-run link busy fraction exist; the runs do not).

## Decision 12 (is it worth building): proposed text to append

> INV-18 (R4): with the pipeline simulated, the 70B speed-first design is still 3.2 to 3.8 times dearer per successful task than the four-HBM-stack chip in the three cells run (provisional, see above), so the build case at 70B still rests on latency, and INV-17's break-even value of time falls from $83 to $181 an hour to $4.64 to $16 an hour at the simulated fill (light-load task latency; the stage-fill reading gave $7.53 to $12). At 8B the speed-first design is cheaper per task in the middle and reasoning anchor cells at the simulated fill, so the 8B verdict is open until the capacity-first design is re-measured with INV-19's probe.

Proposed `sources` addition: `results/investigation/inv18_stage_fill.md`.
