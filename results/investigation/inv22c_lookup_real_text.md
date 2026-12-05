# INV-22c: the natural-stop GPU run, and prompt-lookup potential on real agent text

Framing: what would make a chip optimal for agentic workloads. Prompt-lookup (n-gram) speculation needs no draft model, only a match against the context, so a chip that makes the lookup nearly free gains on agent text only if agent text repeats its context. Two measurements, each with its rung. GPU part: R1-GPU (one Colab L4, Llama-3.2-1B-Instruct, vLLM 0.34.0, concurrency 8, 24 sessions, 3 repeats, natural stops, outputs stored), scored beside the forced-length run of INV-22b. Replay part: trace replay (CPU only), the INV-11 public trajectories replayed through an n-gram drafter of the vLLM kind. Written by `scripts/inv22c_lookup_real_text.py` from `inv22c_lookup_real_text.json`; the replay by `model/lookup_replay.py` (aggregates in `inv22c_replay.json`).

## Plain headlines

1. **Natural stopping changed nothing on the GPU, so the planner's first reading holds.** 0 of 232 baseline requests and 0 of 232 spec_ngram requests stopped before their planned length (R1-GPU, per-run `output_repetition`). Energy per task changed -25.7% with natural stops (repeats -25.0%, -22.7%, -29.3%) against -26.1% forced to length (repeats -24.9%, -23.8%, -29.3%).
2. **The 1B model's own output is what repeats.** In the stored outputs 75% of baseline requests contain one 4-gram at least 8 times (82% of output tokens), and 79% to 86% of the 4-token output windows have occurred earlier in the same output (self share, 3 repeats; context share 59% to 70%). Method: 4-token windows of each output, as the harness defines them; no output text is in the repository.
3. **Real agent text gives lower acceptance than the L4 runs, and a smaller step saving.** Replayed through the same drafter (draft length 4, n-gram size 2 to 4) on 71,786 recorded assistant turns, the mean acceptance length on drafting steps is 2.79 and the tokens per forward step (drafting or not, the upper bound on the decode-step saving before verify and search costs) are 2.04, against the L4's 3.80 per verify step on synthetic text. The lookup share of the output windows is 60% against the L4's 94%.
4. **Quoted commands and call arguments match best; free prose matches least.** Pooled, the call part of a turn (command or call arguments) has acceptance length 2.98 and tokens per step 2.27; the prose part 2.40 and 1.68. Tokens per step over whole turns that hold a call: 2.02; turns with no call (summaries): 2.30.
5. **The INV-22 acceptance curve does not transfer.** At the repeated-4-gram shares measured on real context (0.47 to 0.48 over the three datasets) the curve gives 3.77 to 3.81; replay gives 2.66 to 3.08. It stays unconfirmed (see the section on the curve).

## 1. The natural-stop GPU run

Run `results/gpu_power/colab_l4_respec_eos_2026-12-05`: Llama-3.2-1B-Instruct, vLLM 0.34.0, one L4, concurrency 8, 24 sessions per run, 3 repeats, baseline and spec_ngram (`num_speculative_tokens` 4, prompt lookup 2 to 4), temperature 0, natural stops allowed (`ignore_eos` off; `max_tokens` still the planned length), output token ids stored. Prompt generator version 2. Change = spec_ngram against baseline of the same repeat (same seed and sessions); the mean row is the change of the repeat means.

### Score beside the forced-length run

| Measure | Natural stops: change, mean (repeats) | Forced length (INV-22b): change, mean (repeats) |
|---|---|---|
| J per task | -25.7% (-25.0%, -22.7%, -29.3%) | -26.1% (-24.9%, -23.8%, -29.3%) |
| Task latency p50 | -21.2% (-24.7%, -20.7%, -20.0%) | -23.0% (-24.4%, -24.7%, -20.6%) |
| Tokens/s/user | +159.6% (+165.3%, +163.2%, +149.9%) | +149.1% (+155.6%, +139.9%, +151.8%) |
| Mean acceptance length per verify step (server log, pooled) | 3.80 (3.75, 3.81, 3.83) | 3.81 (3.76, 3.82, 3.85) |
| Mean of the server log's lines | 3.84 | 3.69 |
| Share of drafted tokens accepted | 70.0% | 70.3% |

Absolute values (mean over repeats, baseline then spec_ngram): J per task 168.59 then 125.20; Task latency p50 11.69 then 9.21; Tokens/s/user 38.58 then 100.15. Per-repeat spread (sample sd of the change, percentage points): J per task 3.37; Task latency p50 2.50; Tokens/s/user 8.36. Natural minus forced change (percentage points): J per task +0.3 (within the larger of the two repeat sds); Task latency p50 +1.8 (within the larger of the two repeat sds); Tokens/s/user +10.5 (beyond the larger of the two repeat sds). The runs are two Colab sessions with the same seeds and prompts.

### Repetition per repeat (the model's output, 4-token windows)

| Config | Repeat | Requests | Stopped early | Mean output tokens | Self share | Context share | Lookup share | Mean acceptance length |
|---|---|---|---|---|---|---|---|---|
| baseline | 0 | 71 | 0 | 76.6 | 85.7% | 65.7% | 93.8% | n/a |
| spec_ngram | 0 | 71 | 0 | 76.6 | 83.2% | 67.8% | 93.6% | 3.75 |
| baseline | 1 | 84 | 0 | 78.7 | 78.7% | 70.3% | 94.1% | n/a |
| spec_ngram | 1 | 84 | 0 | 78.7 | 74.8% | 69.7% | 93.6% | 3.81 |
| baseline | 2 | 77 | 0 | 88.3 | 78.6% | 58.9% | 94.8% | n/a |
| spec_ngram | 2 | 77 | 0 | 88.3 | 75.8% | 59.2% | 94.9% | 3.83 |

Self share: windows seen earlier in the same output. Context share: windows seen in the request's prompt. Lookup share: either. Windows are positions, not distinct n-grams, weighted over requests (`loadgen.output_stats`).

### Degenerate loops in the stored outputs

A request "loops" at N when one 4-gram occurs at least N times in its output (token ids only; `model/lookup_replay.max_repeat`). Median output 78 tokens, so N = 8 means that one 4-gram covers at least 32 of about 78 tokens. Shares are over all three repeats.

| Config | Requests | N = 4 | N = 8 | N = 16 | Median of the largest repeat count |
|---|---|---|---|---|---|
| baseline | 232 | 84% of requests (91% of tokens) | 75% of requests (82% of tokens) | 67% of requests (76% of tokens) | 41 |
| spec_ngram | 232 | 83% of requests (90% of tokens) | 74% of requests (80% of tokens) | 66% of requests (74% of tokens) | 38 |

The same measure on real agent turns (section 2) is the comparison: see the loop column there.

### Does the planner's reading hold?

- **No request stopped early (0 of 232 and 0 of 232): natural stopping changed nothing.** Holds. The forced run was not forced into anything the model would have stopped before: its outputs reach the planned length either way.
- **The 1B model at temperature 0 loops on the synthetic prompts; its output repeats itself and lookup matches that.** Holds on the measures above: 81% of output windows repeat an earlier window of the same output, and the lookup share is 94%. Whether the repetition is a degenerate loop or copying of the prompt's text cannot be told apart from the shares alone: the context share is 65%, and the self share, which the context share does not explain, is the larger part.
- **So the L4 gain says nothing yet about real agent text.** Holds, and section 2 measures the real-text case.

## 2. Lookup potential on real agent text (replay, CPU only)

Data: the three INV-11 public trajectory datasets (CC BY 4.0 or MIT; `results/investigation/inv11_public_traces.md`), the same files as INV-11, 600 trajectories per dataset drawn as INV-11 drew its 1,500 (random.Random(seed).sample over row indices of the file INV-11 used (the same draw as INV-11), rows with no assistant tokens dropped; a different, smaller subset), SWE-agent text commands, Llama 3 models: 599 usable; OpenHands function calls, Qwen3-Coder: 600 usable; SWE-agent function calls, Claude models: 600 usable. Downloaded files stay in the private directory; only aggregates are here. Tokenizer: Qwen2.5-Coder BPE, the one INV-11 used. TraceLab rows carry no text (token counts, timings and tool-family names only), so they cannot be replayed and were not used; nothing else was fetched.

Per assistant turn, with the whole earlier conversation as context (system, user, tool results, earlier turns): the three shares of the harness (self, context, lookup; 4-token windows, window-weighted), and an exact replay of the drafter over the turn's recorded tokens. The drafter at each step proposes the 4 tokens that followed the **most recent** earlier occurrence of the longest matching suffix (2 to 4 tokens), accepts while they equal the recorded next tokens, and emits the accepted tokens plus one; a step with no match is a plain step of one token; the first token of a turn is a plain step. **Mean acceptance length** = 1 + accepted per drafting step, the quantity of vLLM's `SpecDecoding` log line (the L4's 3.8 is this quantity). **Tokens per step** = output tokens over all forward steps (drafting or not): the factor by which the decode-step count falls, before verify and search costs. **Coverage** = share of decode steps that had a draft.

### Per dataset and pooled (all assistant turns)

| Dataset | Turns | Output tokens | Self | Context | Lookup | Mean acceptance length | Tokens per step | Coverage | Tokens per step, earliest-match rule |
|---|---|---|---|---|---|---|---|---|---|
| SWE-agent text commands, Llama 3 models | 15,548 | 1,569,301 | 7% | 62% | 63% | 2.94 | 2.10 | 58% | 2.02 |
| OpenHands function calls, Qwen3-Coder | 38,558 | 8,321,113 | 22% | 50% | 57% | 2.66 | 1.95 | 57% | 1.88 |
| SWE-agent function calls, Claude models | 17,680 | 3,526,526 | 30% | 61% | 68% | 3.08 | 2.27 | 61% | 2.21 |
| pooled | 71,786 | 13,416,940 | 22% | 54% | 60% | 2.79 | 2.04 | 58% | 1.97 |

Spread over trajectory folds (5 folds by trajectory index, sample sd of the fold values): SWE-agent text commands, Llama 3 models: lookup share 1.5%, acceptance 0.05, tokens per step 0.04; OpenHands function calls, Qwen3-Coder: lookup share 0.7%, acceptance 0.01, tokens per step 0.02; SWE-agent function calls, Claude models: lookup share 0.7%, acceptance 0.03, tokens per step 0.03.

Synthetic L4 runs for comparison (R1-GPU, section 1): lookup share 94%, mean acceptance length 3.80 per verify step (forced run 3.81).

### By turn type and by part of the turn

A turn is a **tool-call turn** when it holds a call, else a **prose turn**. Within a turn, tokens are the **text** part (prose before or after the call) or the **call** part (the command in the last fenced block for the text-command scaffold; the serialised call name and arguments for function calling). A window or a step belongs to the part of its first token.

| Dataset, split | Turns | Output tokens | Self | Context | Lookup | Mean acceptance length | Tokens per step | Coverage | Tokens per step, earliest-match rule |
|---|---|---|---|---|---|---|---|---|---|
| SWE-agent text commands, Llama 3 models, tool call | 15,548 | 1,569,301 | 7% | 62% | 63% | 2.94 | 2.10 | 58% | 2.02 |
| SWE-agent text commands, Llama 3 models, call | 0 | 550,884 | 9% | 76% | 78% | 3.29 | 2.63 | 71% | 2.59 |
| SWE-agent text commands, Llama 3 models, text | 15,548 | 1,018,417 | 5% | 55% | 56% | 2.75 | 1.90 | 52% | 1.81 |
| OpenHands function calls, Qwen3-Coder, prose | 1 | 1,692 | 11% | 18% | 24% | 1.78 | 1.36 | 46% | 1.33 |
| OpenHands function calls, Qwen3-Coder, tool call | 38,557 | 8,319,421 | 22% | 50% | 57% | 2.66 | 1.95 | 57% | 1.88 |
| OpenHands function calls, Qwen3-Coder, call | 11,113 | 6,799,231 | 26% | 56% | 64% | 2.87 | 2.16 | 62% | 2.08 |
| OpenHands function calls, Qwen3-Coder, text | 27,445 | 1,521,882 | 5% | 23% | 24% | 1.80 | 1.35 | 44% | 1.32 |
| SWE-agent function calls, Claude models, prose | 6,320 | 1,258,581 | 28% | 64% | 69% | 3.09 | 2.30 | 62% | 2.23 |
| SWE-agent function calls, Claude models, tool call | 11,360 | 2,267,945 | 31% | 60% | 67% | 3.08 | 2.25 | 60% | 2.19 |
| SWE-agent function calls, Claude models, call | 1,392 | 1,865,966 | 37% | 67% | 76% | 3.30 | 2.61 | 70% | 2.53 |
| SWE-agent function calls, Claude models, text | 16,288 | 1,660,560 | 22% | 54% | 59% | 2.84 | 1.98 | 54% | 1.93 |
| pooled, prose | 6,321 | 1,260,273 | 28% | 63% | 69% | 3.09 | 2.30 | 62% | 2.23 |
| pooled, tool call | 65,465 | 12,156,667 | 22% | 53% | 60% | 2.77 | 2.02 | 58% | 1.95 |
| pooled, call | 12,505 | 9,216,081 | 27% | 60% | 67% | 2.98 | 2.27 | 64% | 2.18 |
| pooled, text | 59,281 | 4,200,859 | 12% | 43% | 46% | 2.40 | 1.68 | 49% | 1.63 |

### Loops on real turns (the same measure as the GPU outputs)

| Dataset | Turns | N = 4 | N = 8 | N = 16 |
|---|---|---|---|---|
| SWE-agent text commands, Llama 3 models | 15,548 | 9.8% | 0.7% | 0.1% |
| OpenHands function calls, Qwen3-Coder | 38,558 | 21.0% | 9.1% | 2.5% |
| SWE-agent function calls, Claude models | 17,680 | 22.5% | 8.9% | 2.0% |
| pooled | 71,786 | 18.9% | 7.2% | 1.9% |

Real turns average 187 output tokens against 81 for the GPU's requests; a count of one 4-gram repeated N times is the same test for both, but a single repeated token counts as a loop.

### Sensitivity to the drafter's match rule

Taking the **earliest** occurrence instead of the most recent (the engine version's rule is not checked here) changes tokens per step pooled from 2.04 to 1.97 and mean acceptance length from 2.79 to 2.64. The most recent rule is the one in the headline.

## 3. The INV-22 acceptance curve against the replay

INV-22's curve gives the mean acceptance length from the repeated-4-gram share `s` of the context: `1 + sum_j s^theta_j`, theta = 0.21, 0.48, 0.61, 0.68 (fitted to the first L4 run, share 0.37, acceptance 3.47; the respec run's prompts had share 0.11 and acceptance 3.81). Each real-text point uses the output-token-weighted repeated-4-gram share of the context before each turn (the same quantity, `loadgen.repeated_ngram_share`) and the replayed acceptance length.

| Dataset | Split | Context share | Replayed acceptance length | Curve at that share | Replay minus curve |
|---|---|---|---|---|---|
| SWE-agent text commands, Llama 3 models | all | 0.47 | 2.94 | 3.77 | -0.83 |
| SWE-agent text commands, Llama 3 models | turns: tool_call | 0.47 | 2.94 | 3.77 | -0.83 |
| SWE-agent text commands, Llama 3 models | segment: text | 0.47 | 2.75 | 3.77 | -1.01 |
| SWE-agent text commands, Llama 3 models | segment: call | 0.47 | 3.29 | 3.77 | -0.48 |
| SWE-agent function calls, Claude models | all | 0.48 | 3.08 | 3.81 | -0.73 |
| SWE-agent function calls, Claude models | turns: tool_call | 0.48 | 3.08 | 3.81 | -0.73 |
| SWE-agent function calls, Claude models | turns: prose | 0.48 | 3.09 | 3.81 | -0.72 |
| SWE-agent function calls, Claude models | segment: text | 0.48 | 2.84 | 3.81 | -0.96 |
| SWE-agent function calls, Claude models | segment: call | 0.48 | 3.30 | 3.81 | -0.51 |
| OpenHands function calls, Qwen3-Coder | all | 0.47 | 2.66 | 3.78 | -1.13 |
| OpenHands function calls, Qwen3-Coder | turns: tool_call | 0.47 | 2.66 | 3.78 | -1.13 |
| OpenHands function calls, Qwen3-Coder | turns: prose | 0.47 | 1.78 | 3.78 | -2.00 |
| OpenHands function calls, Qwen3-Coder | segment: text | 0.47 | 1.80 | 3.78 | -1.98 |
| OpenHands function calls, Qwen3-Coder | segment: call | 0.47 | 2.87 | 3.78 | -0.91 |
| pooled | all | 0.48 | 2.79 | 3.79 | -0.99 |
| pooled | turns: tool_call | 0.48 | 2.77 | 3.79 | -1.02 |
| pooled | turns: prose | 0.48 | 3.09 | 3.79 | -0.70 |
| pooled | segment: text | 0.48 | 2.40 | 3.79 | -1.39 |
| pooled | segment: call | 0.48 | 2.98 | 3.79 | -0.81 |

14 distinct dataset and split points, but only 3 distinct shares (spread 0.02). Re-fit: **not done**. The share variable does not order the points: at one share (spread 0.02 over the three datasets) the replayed acceptance runs from 2.66 to 3.08 against the curve's 3.77 to 3.81, and every split lies below the curve; a single-share curve cannot be fitted to points that cluster at one share and disagree with the run it was calibrated on, so the curve is recorded as not confirmed on real text.

INV-22's acceptance curve stays **unconfirmed**, now with a second kind of evidence against it: the share of the context that repeats a 4-gram does not predict how much of the next output a lookup can match, because what matters is whether the *next tokens* copy the context, which differs between a model looping on its own output (the L4) and an agent quoting a file or a command (the replay).

## What it means for a chip design

*(rung: replay of recorded text for the shares and acceptance; the GPU for the L4 numbers; nothing here is a chip measurement, and the step saving is before verify and search costs.)*

- A lookup engine is not a headline feature on the L4's numbers: those came from a 1B model repeating itself. On real agent turns the replay gives 2.04 tokens per forward step pooled (1.95 to 2.27 by dataset), against 3.80 on the L4: a decode-step saving of about 51%, not about 74%.
- Reasoning from these numbers, not a chip measurement: it is worth silicon where it is nearly free: the match is a lookup in the context, no draft model and no weights, so a chip that makes the verify burst cheap and the search a hardware block keeps the saving; a chip with a slow search or an expensive multi-token verify loses it.
- Where it pays: the **call part** of a turn (paths, commands, code quoted from tool results: tokens per step 2.27 pooled) far more than free text (1.68); a draft exists on 64% of the decode steps in the call part, and the rest are plain steps.

## Limits

- The replay is exact for the recorded text and says nothing about text the serving model would write: under its own sampling a different model repeats differently. The three datasets come from other models (Llama 3, Claude, Qwen3-Coder), software-repair tasks only, one shard each.
- Chat-template and tool-definition tokens are not in the stream (the datasets hold message text), so the context is understated; a real prompt holds more text (tool definitions repeat every turn), which would probably raise coverage and context shares a little. Not measured.
- vLLM's n-gram rule (which occurrence is taken, how ties break) is not checked against the 0.34 source here; both the most recent and the earliest rule are replayed. The GPU server's per-step cost (verify burst, CPU search) is not in the replay.
- The first L4 run and the respec runs use a 1B model on synthetic prompts, one GPU, 24 sessions per run, 3 repeats; no figure from them is a figure for an agent.
- In INV-11's per-step output counts for the text-command scaffold the command is counted twice (once inside the text, once as the call); the replay does not do this (the command is a segment of the text).

