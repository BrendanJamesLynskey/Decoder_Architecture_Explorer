# Decisions 2, 6 and 8: proposed updates from the first measured GPU run (INV-04b, 4 Dec 2026; not applied: `design_decisions.json` and its generator are edited elsewhere; the planner merges)

Rung R1-GPU: Colab L4, Llama-3.2-1B-Instruct, vLLM 0.34.0, one repeat, synthetic workload. Figures and methods: [`inv04_gpu_energy_l4.md`](inv04_gpu_energy_l4.md); data in `results/gpu_power/colab_l4_2026-12-04/`. The n-gram speculation and structured-output rows are marked "harness artefact suspected; re-run pending" and are used below only as stated.

## Decision 2 (the metric: cost and energy per successful task): proposed text to append to `current_answer`

> First measurement (R1-GPU, INV-04, Colab L4, Llama-3.2-1B, vLLM 0.34.0, one repeat, synthetic scaled workload): energy per task read from the GPU's energy counter, idle-inclusive, tool waits (capped at 5 s) inside the window. A lever that changes the amount of output changes what a task is: structured output cut the output tokens per task by 49% to 55% because the model stops when the JSON is complete, so its -25% energy per task was not a speed-up, and the all-levers stack's -57% to -59% includes that effect. Energy per task is therefore reported with the output tokens per task and with the energy per output token (the analysis now flags any lever that moves the output by more than 5%). Prefix caching, which leaves the output unchanged, cut energy per task by 15% (concurrency 2) to 36% (concurrency 8); the simulator's sign agreed in 7 of 9 comparable rows, the two that differ being the n-gram speculation rows (re-run pending).

Proposed `next_step` change: keep "replace the assumed parse-failure probability with a measured rate", and add that the harness does not parse structured outputs, so the first run gives no rate; add output validity to the harness before the next structured run. Add the measured L4 energy basis ("price basis" stays open).

Proposed `sources` addition: `results/investigation/inv04_gpu_energy_l4.md`.

## Decision 6 (power through tool waits): proposed text to append to `current_answer`

> First measurement (R1-GPU, L4, one repeat, tool waits capped at 5 s): the GPU idles at 28.8 to 32.9 W with the model loaded (40% to 46% of its 72 W limit, 60 s with no request in flight), and idle power is 45% to 73% of the energy of a task (energy of the window minus active energy, active meaning the measured idle power subtracted over the window): 45% to 51% for the baseline at concurrency 8 and 2, 65% to 73% with all levers on. The pool that gating could draw on is large on a real GPU too, as the simulator found for the SRAM chip (89%). The 50% saving of that pool when gated is still an assumption: no gating was applied, and idle power was not measured between the steps of a busy session.

Proposed `confidence`: unchanged ("assumed" for the saving; the idle share is measured on one part).

Proposed `next_step` change: measure idle power in the gaps between a session's steps while other sessions run (existing 20 Hz power log against the request timestamps), then the engine's idle power with and without clock and block-RAM enables (R1), as before.

Proposed `sources` addition: `results/investigation/inv04_gpu_energy_l4.md`.

## Decision 8 (compute against bandwidth, prefill and decode separation, speculative decoding): proposed text to append to `current_answer`

> First GPU measurement (R1-GPU, L4, 1B model, one repeat): chunked prefill changed energy per task by +2.6% (concurrency 2) and -4.7% (concurrency 8) and fp8 KV cache by +0.1% and -7.8%, within what one repeat cannot separate; prefix caching cut it by 15% to 36%. N-gram speculation accepted 62% of drafted tokens (mean acceptance length 3.5 of at most 5, from the server log) and cut energy per task by 25% to 33% with tokens/s/user +127% to +207% on synthetic prompts that repeat about twice as much as typical source code: the simulator's committed prediction (+7% to +10% energy per task, tokens/s/user -3% to -6%, from a draft head that costs compute at an assumed acceptance of 0.5) has the wrong sign, and even at its acceptance of 0.7 it gives -1% to -6% and +37% to +39%. The prediction's drafter model is the larger part of the miss (an n-gram lookup costs no compute); whether the measured acceptance holds on real tool results is not known, a re-run with a non-repeating prompt generator is pending. Speculation by draft head and by n-gram lookup are different mechanisms for the engine: the lookup needs no weight reuse, only a match against the context and a verify step.

Proposed `next_step` change: re-run n-gram speculation with the version-2 prompt generator, 3 repeats (the `respec` preset); add an n-gram drafter to the simulator (acceptance as a measured per-position profile, no draft compute) so the prediction can be checked like for like.

Proposed `sources` addition: `results/investigation/inv04_gpu_energy_l4.md`.
