# INV-04: first measured GPU run (Colab L4, 4 Dec 2026), and what it does and does not show

Rung R1-GPU: measured on a real GPU, serving a real model with vLLM, under a synthetic agent workload. One repeat per point, so no spread is available for any figure below. Raw data and the regenerated analysis: [`results/gpu_power/colab_l4_2026-12-04/`](../gpu_power/colab_l4_2026-12-04/) (`gpu_power_results.zip`, `analysis/inv04_gpu_energy.md` and `.json`, four charts, `diagnosis.json`). Predictions committed before the run: [`inv06_gpu_predictions.json`](inv06_gpu_predictions.json).

Status of two of the seven configurations: **`spec_ngram` and `structured` are marked "harness artefact suspected; re-run pending".** Their rows stay in every table. The diagnosis below says which part of each is a harness effect, which part is real, and which part is not yet known.

## Method

| Item | Value and how it was obtained |
|---|---|
| Device and software | NVIDIA L4 (22.49 GB, power limit 72 W), driver 580.82.07, CUDA 13.0, vLLM 0.34.0, torch 2.14.0 (`env.json` of the zip) |
| Model | `meta-llama/Llama-3.2-1B-Instruct`, bfloat16, max length 16,384 |
| Workload | INV-03 fit, class `interactive`, token counts scaled by 0.10488, at most 8 steps per session, output capped at 160 tokens per step, tool waits capped at 5 s, fan-out off; closed loop; 6 sessions at concurrency 2 and 24 at concurrency 8 (`sessions_done` of the runs); prompt text from the version-1 generator (see below) |
| Configurations | baseline, prefix caching, fp8 KV cache, chunked prefill, n-gram speculation (4 tokens, prompt lookup 2 to 4), structured output (JSON schema), all five on; one vLLM server per configuration |
| Repeats | 1 per configuration and concurrency; 14 runs, all completed (`sweep_status.json`), 0 failed requests |
| Energy | the GPU's cumulative energy counter (NVML), difference between the ends of the window; the integral of 20 Hz power samples agrees within -2.4% to +0.4%. Board power only: host CPU, memory and cooling are not included |
| Idle power | measured per run with the model loaded and no request, 60 s |
| Idle-inclusive energy | the whole window, tool waits included; "active" subtracts the measured idle power over the window |
| Output length | every step of every non-structured configuration is pinned to its planned length (`min_tokens` and `ignore_eos`); structured steps cannot be pinned (the JSON ends when the schema is complete) |
| Analysis | `scripts/gpu_power/analyse.py` regenerated from the zip; equal to the planner's analysis in every number (one absolute path in the JSON differs; since then the script also writes a workload check and the output tokens per task). Diagnosis: `scripts/gpu_power/diagnose.py` |

The zip was checked for secrets (grep for `hf_`, `token`, `bearer`, `api_key`, `secret`, `password`, `authorization` in `env.json`, the run files and the logs): none found, nothing redacted.

## Predicted against measured

Predicted: the simulator on the datasheet L4 preset (Disaggregated_Inference_Sim e963e96, rung R4), committed before the run with n-gram speculation stood in for by a one-layer draft head at an assumed acceptance of 0.5 per drafted token, and no structured-output lever. Measured: this run. Change from the baseline at the same concurrency, in per cent. A sign is compared only when both changes are at least 0.5% in size (method of `analyse.py`).

| Configuration | Conc | J/task predicted | J/task measured | Sign | Output tokens per task against baseline | Reading |
|---|---|---|---|---|---|---|
| prefix caching | 2 | -18.5% | -15.0% | agrees | 0% | like for like |
| prefix caching | 8 | -26.9% | -35.8% | agrees | 0% | like for like |
| fp8 KV cache | 2 | -2.3% | +0.1% | not compared | 0% | like for like |
| fp8 KV cache | 8 | -3.4% | -7.8% | agrees | 0% | like for like |
| chunked prefill | 2 | +0.8% | +2.6% | agrees | 0% | like for like |
| chunked prefill | 8 | -0.7% | -4.7% | agrees | 0% | like for like |
| n-gram speculation | 2 | +6.6% | -33.1% | **differs** | 0% | like for like; harness artefact suspected, re-run pending |
| n-gram speculation | 8 | +10.1% | -25.1% | **differs** | 0% | like for like; harness artefact suspected, re-run pending |
| structured output | 2 | 0.0% | -25.4% | not compared (predicted 0) | -49.5% | workload changed; harness artefact suspected, re-run pending |
| structured output | 8 | 0.0% | -25.1% | not compared (predicted 0) | -55.1% | workload changed; harness artefact suspected, re-run pending |
| all five | 2 | -16.4% | -56.7% | agrees | -41.6% | workload changed (contains structured) |
| all five | 8 | -24.7% | -59.1% | agrees | -48.1% | workload changed (contains structured) |

Method of the last-but-one column: completion tokens of all requests in the window over sessions done, from each run's `latency` and `timing` blocks (`diagnose.py`, `analyse.py` workload check).

**Sign agreement.** The planner's reading is confirmed: the J/task sign agrees in 7 of 9 comparable rows; the two that differ are the two n-gram speculation rows. Two of the seven that agree are the `all five` rows, whose workload changed, so they are not a clean test. Of the five clean agreements, only prefix caching (two rows) moves by more than the 5% that one repeat can be trusted for; fp8 KV and chunked prefill agree in sign at changes of 0.1% to 7.8%, which one repeat cannot separate from noise. The sign test therefore confirms the direction for prefix caching and fails for n-gram speculation; for the other levers it does not discriminate.

Median absolute error of the J/task prediction: 17.0 percentage points over 12 rows (method of `analyse.py`; the figure includes the suspect rows and the workload-changed rows). Over the six prefix-cache, fp8 and chunked-prefill rows only it is 3.7 percentage points (median of the absolute errors 3.4, 9.0, 2.4, 4.4, 1.8 and 4.0 in the table of `analysis/inv04_gpu_energy.md`).

## Diagnosis of the two suspect rows

All figures from the zip and the generator itself (`diagnose.py`, `diagnosis.json`).

### Output and prompt tokens per task

| Configuration | Conc | Output tokens per task | Prompt tokens per task | J per output token, idle-inclusive | J per output token, active |
|---|---|---|---|---|---|
| baseline, prefix caching, fp8 KV, chunked prefill, n-gram speculation | 2 | 341.8 | 29,570.7 (29,570.7) | 1.20 (baseline) | 0.588 (baseline) |
| structured output | 2 | 172.7 | 29,129.2 | 1.77 | 0.807 |
| all five | 2 | 199.5 | 29,126.2 | 0.892 | 0.238 |
| baseline, prefix caching, fp8 KV, chunked prefill, n-gram speculation | 8 | 226.6 | 21,126.7 | 0.669 (baseline) | 0.366 (baseline) |
| structured output | 8 | 101.8 | 20,864.5 | 1.12 | 0.575 |
| all five | 8 | 117.6 | 20,935.6 | 0.526 | 0.183 |

The five non-structured configurations produce exactly the same number of output tokens (2,051 at concurrency 2, 5,439 at concurrency 8): the lengths are pinned, and the model is deterministic at temperature 0.

### `structured`: the J/task change is a workload change

- **Harness artefact.** The structured steps (74.6% of steps, `structured_share` of the workload summary) cannot be pinned to the planned length, so the model stops when the JSON is complete: output tokens per task fall by 49.5% (concurrency 2) and 55.1% (concurrency 8) against every other configuration. Prompt tokens per task are within 1.5% of the baseline. The task asks for roughly half the output, so J/task and task latency are not a speed-up. The predicted 0% was a prediction of an unchanged workload.
- **Real.** Per output token the structured run costs more, not less: active J per output token +37% at concurrency 2 and +57% at concurrency 8 (0.588 to 0.807; 0.366 to 0.575), and tokens/s/GPU fell by 32% and 40%. The run holds grammar compilation and the constrained-sampling path of vLLM 0.34.0 for a 1B model on a small GPU; the zip does not separate the two, and nothing here isolates the mechanism.
- **Not known.** Whether the output was valid JSON: the harness counts requests that returned tokens (0 failed) but does not parse them. No parse-failure rate comes out of this run, so decision 2's assumed 5% is untouched.
- **Consequence for `all five`.** The all-on row contains the structured lever, so its -57% and -59% J/task include the halved output (-42% and -48% output tokens per task). The clean figure for the stack would be a run of the other four levers together; it was not run.

### `spec_ngram`: measured acceptance, and what the prompt generator did

- **Real, measured.** Speculation accepted 6,541 of 10,600 drafted tokens (61.7%) over the server log of the spec_ngram configuration (all `SpecDecoding` log lines, warm-up and idle lines included, 9 log lines), with a mean acceptance length of 3.52 tokens per step (4 drafted tokens, so at most 5). Against the baseline the same tokens were produced (see above) with TPOT p50 -67% (concurrency 2) and -51% (concurrency 8), J/token -33% and -25%. On this text the speed-up and the energy saving are measured, not an artefact of counting.
- **Doubling hypothesis: refuted.** `TokenSource.ids` doubles the token list only when the encoded corpus is shorter than the requested length. It never fires: the generator builds `n` words and a word encodes to more than one token (the Qwen2.5 tokenizer, a stand-in for the gated Llama one, gives 6,817 tokens for a 2,887-token request and 8,876 for 3,913; checked on one text at each of 178, 2,887, 3,913 and 6,000 tokens, doubling never needed; a word always encodes to at least one token, so a text of `n` words never has fewer than `n` tokens). The text is cut, not repeated.
- **Prompt repetition: high for source code, inside the real range.** Repeated-4-gram share (share of 4-token windows whose 4-gram already occurred earlier in the same text; what a prompt-lookup drafter can match), measured with `TokenSource` itself on the Qwen2.5 tokenizer, mean of 20 texts:

| Generated text | Tokens | Version 1 (tonight) | Version 2 (new) |
|---|---|---|---|
| a later step's new input | 120 | 0.103 | 0.038 |
| system prompt | 2,887 | 0.291 | 0.087 |
| first prompt of a session (system + first input) | 6,800 | 0.368 | 0.108 |

  Real text for comparison, median share over chunks of 3,913 tokens (178 tokens in brackets): Python files 0.179 (0.051), Markdown files 0.256 (0.051), build logs and reports 0.628 (0.234).

  The real rows are chunks of this repository's own files read as tool-result-like text (Python: 70 files of `scripts/` and `model/`, 61 chunks of 3,913 tokens; Markdown: 27 files of `docs/` and `results/investigation/`, 34 chunks; logs and reports: 33 files of `results/`, 69 chunks; same tokenizer, consecutive non-overlapping chunks); INV-03 and INV-11 carry no n-gram statistic. The version-1 prompts repeat about twice as much as a typical source file but less than build logs. They are therefore not shown to be inflated against real tool output, only against code. The short new inputs of later steps (120 to 180 tokens) repeat 10%, between the real medians at that length (5% for Python and Markdown, 23% for logs).
- **Prediction side.** The committed prediction is a different mechanism: the simulator's drafter is a one-layer draft head that costs compute, at an assumed acceptance of 0.5. At the top of its own range (acceptance 0.7) it still gives -1.0% to -5.8% J/task and +37% to +39% tokens/s/user (`inv06_gpu_predictions.json`, L4, `colab` rows); measured is -25% to -33% J/task and +127% to +207%. The measured acceptance (0.62 per drafted token, falling from about 0.8 at the first position to about 0.5 at the fourth) is inside the assumed range 0.3 to 0.7. So the sign disagreement is mostly a prediction-model gap (a drafter that costs compute against an n-gram lookup that costs none, and a verification step that is nearly free for a 1B model at small batch), not only a harness effect.
- **Not known.** Whether acceptance of 62% holds on real agent tool results. Two effects of the harness could raise it and are not separable from the zip: the repetitive version-1 prompt text, and the forced output length (`ignore_eos`, a model made to keep writing past its natural stop tends to loop, and the output text is not saved in the zip). The re-run with the version-2 generator measures the first; the second is not covered by the re-run (it needs the output text kept, which the harness does not do).

### Verdict

| Row | Harness artefact | Real | Not yet known |
|---|---|---|---|
| structured, J/task -25% | yes: output per task halved (workload change) | per-token cost +37% to +57% (active) | validity of the output; mechanism of the per-token cost |
| all five, J/task -57% and -59% | partly: contains the halved output | prefix caching's share (see headline 1) | the clean four-lever stack |
| n-gram speculation, J/task -25% to -33% | doubling: refuted; prompt repetition: not shown to be inflated against real files | acceptance 62%, same output tokens, TPOT -51% to -67% on this text | acceptance on real tool results; effect of forced output length; the simulator's drafter model is the larger part of the prediction miss |

## Three headlines

1. **Prefix caching cut the energy of a task by 15% at concurrency 2 and 36% at concurrency 8, with the same output.** Cache hit rate 84% to 85% (vLLM's prefix-cache counters), output tokens per task identical to the baseline, J/task from the energy counter, the simulator's prediction (-18.5% and -26.9%) within 3.4 and 9.0 percentage points. Caveats: one repeat; a 1B model on a small GPU; sessions are synthetic and share a 2,887-token system prompt by construction, which is what a prefix cache needs; 6 sessions at concurrency 2.
2. **Between 45% and 73% of the energy of a task was idle power.** The L4 idles at 28.8 to 32.9 W with the model loaded (40% to 46% of its 72 W limit, measured over 60 s with no request); the energy of the window minus the active energy (idle power times the window, `analyse.py` method) is 45% of J per token for the baseline at concurrency 8, 51% at concurrency 2 and 65% to 73% for all five levers on, with tool waits capped at 5 s. Caveats: idle power was measured with no request in flight, not between the steps of a busy session; the wait cap shortens the real tool waits (median 1.1 s, long tail); one repeat; the L4 is an inference part with a low idle, so a larger part would idle at a larger absolute value.
3. **Two of the seven configurations cannot be quoted yet.** Structured output asked for half the output tokens, so its -25% J/task is a different task, and per token it cost 37% to 57% more energy; n-gram speculation cut J/task by 25% to 33% on prompts that repeat more than typical code. Both stay in the tables, marked "harness artefact suspected; re-run pending". Caveats: one repeat; the structured output was not checked for validity; the Llama tokenizer was not available for the repeat measurement, so the Qwen2.5 one stands in.

## What the idle power means for decision 6 (power through tool waits)

Decision 6 rests on an assumed saving: clock enables and power gating through waits save 50% of static power while a device idles (range 25% to 75%, no source). This run gives the first measurement of the quantity the assumption multiplies: on a real GPU running the workload, static (idle) power is 45% to 73% of the energy of a task when tool waits are capped at 5 s (R1-GPU, one repeat, L4). That is the same order as the simulator's 89% of a waiting chip's task energy for the SRAM chip (R4, INV-02), on a part that is a GPU with no designed-in gating. It does not measure the saving: no clock or power gating was applied, and a GPU's idle P-state already reflects whatever gating the vendor built in. What it does fix is the size of the pool a saving would come from, and it shows that the pool is large on a GPU too. It does not yet separate waits from the rest of the window; the next measurement is idle power in the gap between a session's steps, with other sessions running (sampled from the existing 20 Hz power log against the request timestamps; the CSV and the run records already hold both).

## Proposed updates to decisions 2, 6 and 8

Not applied here: `design_decisions.json`, its generator and `site/` are edited elsewhere. The proposals are in [`design_decisions_inv04b.md`](design_decisions_inv04b.md).

## Next run

`respec` preset: baseline, n-gram speculation and structured output only, the version-2 prompt generator, 3 repeats, concurrency 8 (9 runs, about 18 minutes on an L4 by `harness.py plan`). Command and notebook setting in [`scripts/gpu_power/rented_gpu.md`](../../scripts/gpu_power/rented_gpu.md) ("Re-run of the two suspect rows (respec)"). What it settles: whether n-gram acceptance and the J/task gain survive text that repeats about as much as typical code instead of 2x as much; the spread over 3 repeats; the workload check for structured output (output tokens per task are reported by the analysis and flagged when they move more than 5%). What it does not settle: acceptance on real tool results, a clean four-lever stack, and the validity of structured output (the harness does not parse outputs).

## Limits

One repeat per point and no spread; a 1B model; an L4 (inference part, low idle, 72 W); the synthetic workload (INV-03 fit scaled to a tenth, 8 steps at most, waits capped at 5 s); Colab VMs can share the host; board power only. Negative results are kept: the simulator's median J per token error is 51% (maximum 65%) on the four configurations it models (`analysis/inv04_gpu_energy.md`), the n-gram sign is wrong, and the structured prediction (0%) missed the workload change.
