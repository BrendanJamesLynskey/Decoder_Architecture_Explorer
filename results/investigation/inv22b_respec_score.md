# INV-22b: the respec GPU run scored against the INV-22 prediction

Rung: R1-GPU (one Colab L4, Llama-3.2-1B-Instruct, vLLM 0.34.0, concurrency 8, 24 sessions, 3 repeats) scored against an R4 prediction. Prediction: `inv22_respec_prediction_2026-12-05.json`, committed before the run and not edited. Run: `results/gpu_power/colab_l4_respec_2026-12-05` (analysis in its `analysis/` folder). Written by `scripts/inv22b_respec_score.py` from the prediction file and the run's zip.

Change = spec_ngram against baseline of the same repeat (same seed, same sessions). Predicted range = between the linear and the power acceptance curve at that repeat's prompt share (not a confidence interval). Error = distance to the nearest edge of the range, in percentage points (negative: below the range, a larger saving or a larger drop than predicted).

## Headlines

1. **Energy per task, mean of the repeats:** -26.1% against a predicted -13.7% to -19.9% (linear to power curve): below, 6.2 points beyond the nearest edge. Repeats -24.9%, -23.8%, -29.3% (sample sd 2.9 points).
2. **Task latency p50, mean:** -23.0% against a predicted -16.8% to -26.0% (linear to power curve): inside. Repeats -24.4%, -24.7%, -20.6%; per repeat: inside, below, inside.
3. **Tokens/s/user, mean:** +149.1% against a predicted +57.6% to +112.9% (linear to power curve): above, 36.2 points beyond the nearest edge. Repeats +155.6%, +139.9%, +151.8%.
4. **Mean acceptance length: 3.81 pooled over verify steps (3.69 as the mean of the 19 log lines) against a predicted 1.74 to 2.45:** above the range by 1.36; the first run, on prompts with about three times the repeated-text share, measured 3.47.
5. **The prompts do not explain the acceptance.** The repeated-4-gram share of the prompts the harness built is 0.109 (version 2) against 0.366 for the first run's (version 1), a fall to 30% of it, while acceptance rose by 10%. On the calibrated power curve the measured acceptance needs a share of 0.48, 4.4 times the prompts' share. The repeated text that the lookup matched was therefore mostly not in the prompts as built; the model's own earlier output is the candidate (see section 3), and the run did not store it.

## 1. Score per repeat and as a mean

| Metric | Repeat | Predicted range | Measured | Position | Error (points) |
|---|---|---|---|---|---|
| J per task | 0 | -12.7% to -19.6% | -24.9% | below | -5.3 |
| J per task | 1 | -14.5% to -20.7% | -23.8% | below | -3.1 |
| J per task | 2 | -13.9% to -19.4% | -29.3% | below | -9.9 |
| **J per task** | **mean** | -13.7% to -19.9% | -26.1% | below | -6.2 |
| Task latency p50 | 0 | -19.2% to -33.6% | -24.4% | inside | +0.0 |
| Task latency p50 | 1 | -14.1% to -18.4% | -24.7% | below | -6.3 |
| Task latency p50 | 2 | -17.0% to -25.9% | -20.6% | inside | +0.0 |
| **Task latency p50** | **mean** | -16.8% to -26.0% | -23.0% | inside | +0.0 |
| Tokens/s/user | 0 | +68.3% to +128.9% | +155.6% | above | +26.7 |
| Tokens/s/user | 1 | +56.7% to +113.8% | +139.9% | above | +26.1 |
| Tokens/s/user | 2 | +47.9% to +95.9% | +151.8% | above | +56.0 |
| **Tokens/s/user** | **mean** | +57.6% to +112.9% | +149.1% | above | +36.2 |
| Mean acceptance length | 0 | 1.74 to 2.45 | 3.76 | above | +1.31 |
| Mean acceptance length | 1 | 1.74 to 2.45 | 3.82 | above | +1.37 |
| Mean acceptance length | 2 | 1.74 to 2.45 | 3.85 | above | +1.40 |
| **Mean acceptance length** | **pooled** | 1.74 to 2.45 | 3.81 | above | +1.36 |

Spread and what it means:
- J per task: repeats -24.9%, -23.8%, -29.3%; sample sd 2.9 points; distance to the range 6.2 points, beyond the spread.
- Task latency p50: repeats -24.4%, -24.7%, -20.6%; sample sd 2.3 points; distance to the range 0.0 points, within the spread; the mean is inside the range while a repeat is not.
- Tokens/s/user: repeats +155.6%, +139.9%, +151.8%; sample sd 8.2 points; distance to the range 36.2 points, beyond the spread.

Acceptance method: the log is cut into repeats at gaps of 15 s or more between `SpecDecoding` lines (cut gave 3 groups); each group includes that run's warm-up traffic. Pooled over all 19 lines: 17102 of 24340 drafted tokens accepted (70.3%), mean acceptance length 3.81 (3.69 as the mean of the lines' own figures). Tokens out per group over the run's output tokens: 1.27, 1.21, 1.22 (the excess is the warm-up).

Per-position acceptance (probability the j-th drafted token is accepted):

| Position | 1 | 2 | 3 | 4 |
|---|---|---|---|---|
| Predicted, linear curve | 0.241 | 0.184 | 0.161 | 0.150 |
| Predicted, power curve | 0.627 | 0.343 | 0.257 | 0.221 |
| Measured, respec run (pooled) | 0.793 | 0.732 | 0.657 | 0.629 |
| Measured, first run (version 1 prompts) | 0.809 | 0.615 | 0.540 | 0.504 |

## 2. Prompts: share of repeated text

Repeated-4-gram share of each request's prompt as the harness builds it (`loadgen.repeated_ngram_share`: the share of 4-token windows that occurred earlier in the same prompt, which is what a prompt-lookup drafter can match), rebuilt with the harness's generator and seeds and the Qwen2.5-1.5B-Instruct tokenizer as a stand-in for the gated Llama one (token counts differ slightly; the prediction used the same stand-in and its shares are reproduced below). Model output is not in these prompts.

| Run | Seed | Requests | Mean prompt tokens | Share, output-weighted | Share, mean of requests | First prompts only | Later prompts (new text only) |
|---|---|---|---|---|---|---|---|
| Respec (version 2) | 8 | 71 | 6999 | 0.109 | 0.109 | 0.108 | 0.110 |
| Respec (version 2) | 1008 | 84 | 7108 | 0.109 | 0.109 | 0.108 | 0.109 |
| Respec (version 2) | 2008 | 77 | 7181 | 0.109 | 0.110 | 0.108 | 0.110 |
| First run (version 1) | 2 | 24 | 7172 | 0.368 | 0.368 | 0.367 | 0.368 |
| First run (version 1) | 8 | 71 | 6999 | 0.365 | 0.364 | 0.363 | 0.365 |

The share the prediction assumed (committed file) per repeat: 0.1092, 0.1092, 0.1089; rebuilt here: 0.1092, 0.1092, 0.1089 (equal to 4 decimals).
The shares of real files that INV-04 measured at the same chunk size (Python 0.179, Markdown 0.256, build logs and reports 0.628) are in `inv04_gpu_energy_l4.md`; the version-2 prompts sit below the first two.

What this separates: the INV-22 prediction took each repeat's prompt share as the only input. Acceptance went the other way from that input between the two runs (share down to about a third, acceptance up). Implied share on the calibrated power curve (the share that curve needs to give the measured mean acceptance length): 0.46, 0.49, 0.50 per repeat, 0.48 pooled.

## 3. Evidence of self-repetition in the outputs

Stored in the run: no. the run JSON and CSV hold energy, latency and power only; the harness keeps the output token ids in memory to build the next step's context and does not write them out; the server log holds only the aggregated `SpecDecoding` lines.

So the share of the outputs that repeat themselves **cannot be measured from this run**. What the run does show, as indirect evidence only:

- Acceptance is not tracking the prompt share (section 2): a fall of the share to about a third was followed by a rise of acceptance.
- The mechanism is open to it: the harness forces every output to its planned length (`min_tokens` with `ignore_eos`, at temperature 0, with outputs of tens of tokens), builds the next step's context from the model's own output tokens (`history_mode` = `server_tokens`), and a 1B model made to continue past its natural stop on text of random pseudo-words tends to loop or to copy. A loop makes the model's output match its own earlier output, which a prompt-lookup drafter finds.
- It is not shown. Natural text from a real agent may also repeat its context (quoting tool output), which is what the drafter is meant to catch. No figure in this note separates self-repetition from echo of the context.

The INV-22 acceptance curve is therefore **unconfirmed**: it was fitted at one share (version 1 prompts) and the second share did not land on it. It is not re-fitted: two points, with the second one produced by a different, unmeasured source of repeated text, do not identify a curve in the share of the prompts.

## 4. What is and is not settled

- Settled (R1-GPU, one L4, one 1B model, three repeats): with the harness as it was run, a prompt-lookup drafter cut energy per task and task latency and raised per-user speed by more than the simulator predicted, and accepted about 2.8 of 4 drafted tokens per step on average.
- Not settled: whether that acceptance comes from the context or from the model repeating itself under forced output length. Without that, no figure from this run carries over to an agent on a chip, a larger model or natural stops.
- Next step: the `respec_eos` preset (natural stops, output statistics stored); see `scripts/gpu_power/harness.py` and the INV-22b report.
