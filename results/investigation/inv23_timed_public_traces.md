# INV-23: timed public coding-agent traces (TraceLab) against the author's own, and call length by model

Source label: TraceLab, a public corpus of Claude Code and Codex sessions (arXiv 2606.30560, release v0.0.2), compared with the author's own agent sessions (INV-03) and the three untimed public datasets of INV-11. Rung: trace (statistics of recorded sessions, not a ladder rung). Aggregates only: token counts, timestamps, tool-family names and counts. No trajectory text, prompt, path or tool input is in any output, and no downloaded data is committed. Every bin holds at least 5 sessions. Values are in `inv23_timed_public_traces.json`; the loader and fitter are `model/tracelab_stats.py` (tests: `model/test_tracelab_stats.py`), the author's-class split by model is in `model/trace_stats.py`, and this text is written by `scripts/inv23_report.py` from the JSON.

## Plain headlines

1. **An independent timed source reproduces the long tool tail, not the high tool share.** TraceLab's Claude Code sessions (1,273 interactive, 4,030 unattended) have a median tool wait of 0.15 s and a p99 of 233 s. Tool wait is 46% of task time interactive and 42% unattended (48% for sessions of 50 or more steps), where the author's own sessions give 53% interactive and 84% to 88% unattended, measured with the same code. Codex is lower still (20% and 21%). In design decision 1's simulations the tool shares of 88% (assumed trace) and 87% (public preset with borrowed waits) are above anything TraceLab measures, and the 55% of the author's measured workload is the nearest to its interactive figure.
2. **The shape of the workload holds on every source with provider cache fields.** The token-weighted cached share of input is 95.2% (Claude interactive), 96.3% (Claude unattended) and 96.5% (Codex interactive), against 98.5% for the author. Context length of an interactive call (median 200,120 tokens) is close to the author's (214,711).
3. **The 3.2 s against 4.8 s call-time gap in the author's traces is the model, not the task.** Opus 5.5 sub-agent calls take a median 5.05 s against 4.84 s for Opus 5.5 interactive calls (+4%), and Sonnet 5.5 sub-agent calls 3.26 s against 3.21 s for the one-brief Sonnet 5.5 sessions (+1%); inside the unattended sub-agent class Opus is +55% on model time and +18% on output against Sonnet.
4. **In TraceLab the mode matters as well as the model.** Within one Claude model, unattended calls have a median output -40% and model time -26% against interactive calls (Opus tier; -31% and -18% inside claude-opus-4-8). The author's data shows no such split (-1% on output); its unattended class is sub-agents working on long tasks, and that is the likeliest reason. TraceLab's unattended class is every session with fewer than 3 typed messages and cannot be separated into sub-agents and headless runs (see the limits).
5. **Presets now exist from a timed independent source:** `agent-timed-public` (Claude Code, both modes), `-interactive`, `-unattended` (50 or more steps), and one per model tier (`-opus`, `-sonnet`, `-haiku`, `-fable`), each a `fit_params` block in the INV-03 schema with measured wait keys. INV-24 and the bottleneck analysis can take them unchanged. They bracket the author's measured presets rather than replace them: the author's unattended tool tails are heavier (p90 170 s sub-agent against 4.2 s for TraceLab's 50+ step sessions), the TraceLab median tool wait is shorter and its interactive model time longer.

## The dataset, its licence and how it is cited

- **What:** TraceLab (SyFI Lab, University of Washington). Sanitised, normalised traces of Claude Code and Codex use, one row per model call, with provider token fields (cache-prefix split included), ordered timing events and per-tool latencies. Release TraceLab public coding-agent trace, release v0.0.2 (syfi_coding_trace.jsonl.gz, 100,939,722 bytes), SHA-256 `11ce51ec0a25e3d1d95b025bca2f7d1647e47571eb7cc968acd5fc64d4b4fb65` (checked, and `gzip -t` passed). 665,453 rows (model calls), 8,058 sessions, 52 pseudonymous users; claude 305,445 rounds in 5,319 sessions; codex 360,008 rounds in 2,739 sessions. Downloaded to a private directory outside every repository; never committed.
- **Licence:** data: Creative Commons Attribution 4.0 International (LICENSE-DATASET.md of the repository); code: Apache-2.0; the README asks that the data be used responsibly and not re-identified. Analysis and republishing of aggregates are permitted with attribution. Source: `LICENSE-DATASET.md` and the README of https://github.com/uw-syfi/TraceLab, read before any analysis. Nothing in the terms forbids analysis or republishing of aggregates.
- **Citation:** K. Zhu, M. Jacob, C. Ma, Y. Pan, S. Wang, A. Krishnamurthy, B. Kasikci, TraceLab: Characterizing Coding Agent Workloads for LLM Serving, arXiv:2606.30560, 2026 (SyFI Lab, University of Washington); repository https://github.com/uw-syfi/TraceLab.
- **Sanitisation:** ids are pseudonymised; local paths, working directories and tool inputs are stripped; tool outputs are kept as character counts only. The README asks that the data be used responsibly and not re-identified. Only aggregates are published here.

## Fields used and definitions

Fields of one row: `provider`, `session_id`, `round_index`, `model`; `prefix_tokens` (the cached prefix: cache read), `newly_append_tokens` (new input: uncached plus cache write), `claude_cache_creation_input_tokens` (cache write), `output_tokens` (thinking included); `timing_events[]` (`event_type` and `timestamp`: user_message, tool_result, reasoning, text, tool_call, usage_report); `tools[]` (`tool_name`, `tool_wall_latency_ms` = `result_at` minus `emitted_at`, `result_at`, `emitted_at`). Rows are mapped one to one onto the per-step records `trace_stats.aggregate_class` already uses (`n`, `cr`, `cw`, `out`, `wait`, `model_s`, ...), so the statistics are computed by the unchanged INV-03 code; the author's own classes were recomputed through the same code in this run and reproduce INV-03's figures.

- **Step:** one row (one model call). **Task:** a human turn (interactive) or a session (unattended), as in INV-03.
- **Interactive** is 3 or more `user_message` events in the session (INV-03's rule). The dataset has no interactive or unattended label, so the rule is applied; Codex's automatic-review sessions (model `codex-auto-review`, 328 sessions, median model time 33 s, tool share 0.2%) write `user_message` events without a person and are a separate class that no comparison uses. Unattended sessions of 50 or more steps are a cut of the unattended class chosen to be nearer the author's sub-agent class (median 81 steps); the cut is this report's, not the dataset's.
- **Tool wait:** per step, the longest tool wall latency among its calls (as INV-03 takes the longest of parallel calls); sub-agent calls (Claude Agent, Codex spawn_agent and wait_agent) and calls that wait for a person are excluded; waits over one hour are dropped as stale. Wall latency is used (not the runner-reported duration) so that it is the time the loop waited, as in INV-03; it includes permission prompts, polling and background waits. Codex commands that run longer than the CLI's yield time appear as several polling steps (waits stack up at 5, 10, 30 and 180 s), so Codex tool time is the sum of the polls.
- **Model time (Claude):** the latest input event of the round to the last model-output event, TraceLab's observable generation time; the same as INV-03's definition. **(Codex):** its rollouts stamp a tool call and its result alike, so that span is zero; instead, the last event of the previous round to the round's last event, with the usage report taken as the end of generation. Codex model time therefore includes reasoning and the provider's queueing, is not comparable in tokens per second with Claude's, and is shown for comparison of modes within Codex only.
- **Tool timing not recorded:** older Codex CLIs record a command and its result at the same instant. A Codex session with 5 or more shell commands, 95% of which returned within 5 ms of their start, has its tool waits removed (not estimated); this covers 72 interactive and 29 unattended Codex sessions, and the gpt-5 and gpt-5-codex model rows. Their model time and tokens are kept.
- **Human gap:** the last event before a `user_message` to that message. It cannot tell a person from an injected message, so it is indicative only.
- **Model groups:** Claude by tier (the model name contains opus, sonnet, haiku or fable) and by exact model string; Codex by exact model. A session belongs to a model when at least 90% of its calls are that model's; the rest are counted, not published. A group needs 5 sessions.
- **Pooled ratio of tool to model time:** `tool_share_of_task_time` = total tool wait over total (tool wait plus model time), on steps that have both. It is an addition to `trace_stats.aggregate_class` (key `tool_wait_vs_model_time`) and it adds `model_time_s_later_steps` and `output_tokens_per_model_second_later_steps`; existing outputs are unchanged.

## Side-by-side: the author's classes, INV-11, TraceLab

| measure | author interactive | author unattended | author sub-agent | INV-11 public pooled | TraceLab Claude interactive | TraceLab Claude unattended | TraceLab Claude unattended, 50+ steps | TraceLab Codex interactive | TraceLab Codex unattended | TraceLab Codex unattended, 50+ steps |
|---|---|---|---|---|---|---|---|---|---|---|
| models | Opus 5.5 (100%) | Sonnet 5.5 (100%) | sonnet 76%, opus 23% (all 5.5) | Llama 3, Claude 3.x Sonnet, Qwen3-Coder | opus 91%, sonnet 6%, fable 4% | opus 62%, haiku 25%, sonnet 10% | opus 89%, sonnet 5%, fable 3% | GPT-5.x variants | GPT-5.x variants | GPT-5.x variants |
| sessions | 25 | 8 | 783 | 4,497 | 1,273 | 4,030 | 232 | 1,062 | 1,348 | 118 |
| steps (model calls) | 19,913 | 478 | 91,274 | 181,325 | 232,699 | 72,004 | 25,400 | 316,290 | 30,308 | 11,802 |
| steps per task, median | 5 per human turn | 62 per session | 81 per session | 35 per session | 2 per human turn | 10 per session | 77 per session | 4 per human turn | 13 per session | 80 per session |
| new input per later step, median (p90) | 907 (2,924) | 1,376 (7,245) | 1,003 (5,026) | 411 (1,496) | 942 (5,209) | 1,084 (6,163) | 676 (3,211) | 1,030 (7,116) | 1,225 (10,730) | 842 (4,695) |
| output per later step, median (p90) | 415 (1,341) | 362 (1,692) | 363 (1,944) | 69 (533) | 427 (2,311) | 197 (1,117) | 196 (925) | 199 (843) | 198 (1,038) | 122 (728) |
| whole input per later step (context), median (p90) | 214,711 (509,144) | 114,414 (180,320) | 254,671 (512,679) | 20,285 (46,587) | 200,120 (616,488) | 60,127 (171,099) | 115,546 (254,224) | 130,791 (210,683) | 65,147 (148,668) | 89,403 (175,933) |
| first-call whole input, median | 64,831 | 36,548 | 51,018 | 1,979 | 27,196 | 17,344 | 16,262 | 15,808 | 14,328 | 19,240 |
| whole input to output | 411 to 1 | 154 to 1 | 339 to 1 | 118 to 1 | 289 to 1 | 155 to 1 | 329 to 1 | 346 to 1 | 150 to 1 | 280 to 1 |
| new input to output | 6.2 to 1 | 10.9 to 1 | 9.3 to 1 | 3.8 to 1 | 13.9 to 1 | 7.0 to 1 | 5.4 to 1 | 12.3 to 1 | 8.4 to 1 | 7.0 to 1 |
| cached share of input, token-weighted | 98.5% | 93.2% | 97.4% | n/a (derived upper bound 96.9%) | 95.2% | 96.3% | 98.4% | 96.5% | 94.7% | 97.6% |
| model time per call, median / p90 (s) | 4.84 / 13.5 | 3.18 / 11.7 | 3.66 / 14.8 | not recorded | 8.11 / 33.7 | 4.71 / 18.5 | 5.02 / 15.1 | 7.76 / 34.5 | 7.04 / 27.3 | 6.01 / 21.4 |
| tool wait p50 / p90 / p99 (s) | 0.93 / 9.68 / 156.85 | 0.1 / 75.94 / 598.03 | 0.87 / 170.3 / 354.86 | not recorded | 0.15 / 12.85 / 233.41 | 0.08 / 3.75 / 149.89 | 0.06 / 4.21 / 165.72 | 0.71 / 16.45 / 120.01 | 0.55 / 6.86 / 59.16 | 1.24 / 10.05 / 60.01 |
| total tool wait over total model time | 1.126 | 7.091 | 5.094 | not recorded | 0.842 | 0.715 | 0.92 | 0.257 | 0.27 | 0.392 |
| tool share of task time (tool / (tool + model)) | 53% | 88% | 84% | not recorded | 46% | 42% | 48% | 20% | 21% | 28% |
| steps that call a tool | 80% | 97% | 98% | 91% | 83% | 95% | 99% | 90% | 95% | 98% |
| human think-time gap, median (s), interactive classes | 114 | n/a | n/a | n/a | 168 | n/a | n/a | 108 | n/a | n/a |
| sessions with no recorded tool time | n/a | n/a | n/a | n/a | 0 | 0 | 0 | 72 | 29 | 4 |

Reading notes. The author's columns are INV-03's values recomputed in this run (25, 8 and 783 sessions; one author, one provider, 24 October to 3 December 2026). The INV-11 column is a derived, untimed pooled sample (token counts from one open tokenizer, cached share an upper bound). The TraceLab columns are 52 users' sessions between 3 October 2025 and 24 July 2026 (earlier models than the author's). Tool wait and model time of Codex are on the definitions above.

Median tool wait by tool family (steps whose longest wait is in that family; the count of such steps is in brackets):

| class | shell | read | edit | search | web | shell share of timed steps |
|---|---|---|---|---|---|---|
| author interactive | 0.98 s, p90 10.3 s (13,873) | 0.07 s, p90 0.3 s (270) | 1.99 s, p90 8.4 s (534) | 0.01 s, p90 0.0 s (150) | 7.66 s, p90 12.5 s (111) | 89% |
| author sub-agent | 0.95 s, p90 170.4 s (85,485) | 0.05 s, p90 0.3 s (929) | 0.07 s, p90 0.2 s (1,190) | 0.02 s, p90 0.0 s (304) | 8.10 s, p90 14.3 s (579) | 95% |
| TraceLab Claude interactive | 0.94 s, p90 30.3 s (108,426) | 0.04 s, p90 0.2 s (29,068) | 0.08 s, p90 2.2 s (36,548) | 0.04 s, p90 0.2 s (2,983) | 10.57 s, p90 35.5 s (477) | 57% |
| TraceLab Claude unattended | 0.11 s, p90 5.5 s (39,051) | 0.02 s, p90 0.3 s (18,624) | 0.04 s, p90 1.0 s (6,090) | 0.13 s, p90 0.7 s (1,653) | 9.57 s, p90 111.2 s (1,928) | 57% |
| TraceLab Codex interactive | 1.10 s, p90 19.2 s (239,623) | 0.23 s, p90 0.8 s (670) | 0.05 s, p90 1.3 s (29,770) | n/a | n/a | 88% |
| TraceLab Codex unattended | 0.67 s, p90 7.8 s (26,042) | n/a | 0.01 s, p90 0.2 s (1,188) | n/a | n/a | 95% |

## What holds across sources and what does not

- **Holds:** input dominates (whole input to output is 289 to 1 in TraceLab Claude interactive, 411 to 1 for the author, 118 to 1 in the untimed benchmark trajectories); almost all of it is cached prefix (94.7% or more in every TraceLab class; the smallest model cohorts of 20 sessions or more fall to 87%); shell commands are most of the timed steps in every class (57% to 95%); median tool wait is 1.2 s or less in every class.
- **Holds with a different size:** the long tool tail (p99 of tool wait is 59 to 233 s across TraceLab cohorts against 157 s interactive and 355 s sub-agent for the author); the tool share of task time (20% to 48% in TraceLab against 53% to 88%).
- **Does not hold:** the very heavy unattended tail (the author's sub-agent p90 tool wait is 170 s; TraceLab's unattended Claude p90 is 3.8 s and 4.2 s for 50+ step sessions), the first-call size (median 27,196 tokens against 64,831), and the number of steps per human turn (median 2 against 5). Interactive model time is longer in TraceLab (8.1 s against 4.8 s median), which is part of why its tool share is lower.
- **Differs by agent:** Codex has a lower tool share (20%), less output per call (median 199 tokens) and tool waits that stack in polls; it is one more agent, not the same workload.

## Call length by model, in the author's traces and in TraceLab

Model time here is per call over later steps (the first call of a session is left out so that the typed message that starts a task does not enter it). Output, new input and context are per later call. Tokens per model second is total output over total model time and is not comparable for Codex.

| source | mode | model | sessions | steps | model time per call, p50 / p90 (s) | output per call, p50 / p90 | new input, p50 / p90 | context, p50 / p90 | output tokens per model second |
|---|---|---|---|---|---|---|---|---|---|
| author | interactive | Opus 5.5 | 25 | 19,913 | 4.84 / 13.56 (n=19,887) | 415 / 1,341 (n=19,888) | 907 / 2,924 | 214,711 / 509,144 | 93 |
| author | sub-agent | Opus 5.5 | 119 | 21,287 | 5.05 / 18.79 (n=21,168) | 411 / 1,995 (n=21,168) | 1,131 / 4,742 | 295,100 / 587,203 | 98 |
| author | sub-agent | Sonnet 5.5 | 633 | 69,642 | 3.26 / 13.68 (n=69,007) | 348 / 1,919 (n=69,009) | 956 / 5,083 | 243,814 / 483,932 | 130 |
| author | unattended (one brief) | Sonnet 5.5 | 8 | 478 | 3.21 / 11.75 (n=470) | 362 / 1,692 (n=470) | 1,376 / 7,245 | 114,414 / 180,320 | 136 |
| TraceLab Claude | interactive | Opus (4.6 to 4.8) | 1,053 | 201,373 | 7.88 / 32.50 (n=200,257) | 425 / 2,240 (n=200,320) | 919 / 4,972 | 201,186 / 606,108 | 63 |
| TraceLab Claude | interactive | Sonnet (4.5 to 5) | 179 | 11,218 | 5.93 / 28.64 (n=11,031) | 254 / 1,726 (n=11,039) | 812 / 5,094 | 90,561 / 157,711 | 53 |
| TraceLab Claude | unattended | Opus (4.5 to 4.8) | 2,344 | 44,310 | 5.87 / 20.64 (n=41,957) | 257 / 1,258 (n=41,966) | 1,052 / 6,004 | 76,437 / 206,690 | 56 |
| TraceLab Claude | unattended | Sonnet (4.5 to 5) | 436 | 7,366 | 5.55 / 24.05 (n=6,924) | 257 / 1,285 (n=6,930) | 1,028 / 5,998 | 56,560 / 110,854 | 49 |
| TraceLab Claude | unattended | Haiku 4.5 | 1,102 | 18,124 | 2.26 / 4.75 (n=17,020) | 120 / 291 (n=17,022) | 1,138 / 6,358 | 42,268 / 70,913 | 65 |
| TraceLab Claude | unattended, 50+ steps | Opus (4.6 to 4.8) | 192 | 22,591 | 4.99 / 14.83 (n=22,395) | 194 / 908 (n=22,399) | 647 / 3,083 | 118,765 / 263,853 | 52 |
| TraceLab Claude | interactive | claude-opus-4-8 | 615 | 108,796 | 8.80 / 34.17 (n=108,150) | 520 / 2,401 (n=108,181) | 966 / 5,279 | 210,435 / 584,973 | 65 |
| TraceLab Claude | unattended | claude-opus-4-8 | 1,312 | 21,489 | 7.18 / 27.97 (n=20,177) | 359 / 1,837 (n=20,177) | 1,561 / 7,606 | 72,164 / 180,566 | 61 |
| TraceLab Claude | interactive | claude-opus-4-7 | 301 | 69,990 | 7.00 / 31.50 (n=69,667) | 368 / 2,169 (n=69,689) | 938 / 4,548 | 213,090 / 693,678 | 63 |
| TraceLab Claude | unattended | claude-opus-4-7 | 428 | 19,066 | 4.88 / 14.67 (n=18,632) | 207 / 908 (n=18,638) | 744 / 3,885 | 87,006 / 254,178 | 53 |
| TraceLab Claude | unattended, 50+ steps | claude-opus-4-7 | 108 | 13,492 | 4.73 / 13.24 (n=13,380) | 192 / 814 (n=13,384) | 644 / 2,853 | 116,640 / 305,048 | 51 |
| TraceLab Claude | interactive | claude-sonnet-4-6 | 131 | 9,211 | 5.62 / 30.73 (n=9,072) | 243 / 1,733 (n=9,080) | 742 / 4,704 | 91,134 / 154,329 | 52 |
| TraceLab Claude | unattended | claude-sonnet-4-6 | 219 | 3,219 | 5.27 / 29.23 (n=2,994) | 215 / 1,059 (n=3,000) | 1,026 / 6,252 | 52,998 / 102,392 | 41 |
| TraceLab Codex | interactive | gpt-5.5 | 422 | 144,823 | 7.09 / 34.72 (n=142,974) | 215 / 798 (n=144,401) | 1,031 / 7,720 | 136,142 / 213,162 | not comparable |
| TraceLab Codex | unattended | gpt-5.5 | 634 | 12,537 | 7.26 / 24.59 (n=11,887) | 223 / 918 (n=11,903) | 1,259 / 14,675 | 72,478 / 140,364 | not comparable |
| TraceLab Codex | unattended, 50+ steps | gpt-5.5 | 54 | 5,075 | 4.25 / 14.64 (n=5,017) | 76 / 515 (n=5,021) | 578 / 4,958 | 84,486 / 157,939 | not comparable |

Change of the first group against the second, in percent of the median or p90 (negative: the first is smaller or faster):

| comparison (first against second) | model time p50 | model time p90 | output p50 | output p90 | new input p50 | context p50 |
|---|---|---|---|---|---|---|
| author: sub-agent Opus 5.5 against sub-agent Sonnet 5.5 (same tasks' kind, different model) | +55% | +37% | +18% | +4% | +18% | +21% |
| author: sub-agent Opus 5.5 against interactive Opus 5.5 (same model, unattended against interactive) | +4% | +39% | -1% | +49% | +25% | +37% |
| author: sub-agent Sonnet 5.5 against one-brief unattended Sonnet 5.5 (same model, same mode, 633 against 8 sessions) | +1% | +16% | -4% | +13% | -30% | +113% |
| TraceLab Claude: Opus unattended against Opus interactive | -26% | -36% | -40% | -44% | +14% | -62% |
| TraceLab Claude: Opus unattended 50+ steps against Opus interactive | -37% | -54% | -54% | -59% | -30% | -41% |
| TraceLab Claude: claude-opus-4-8 unattended against interactive (one version) | -18% | -18% | -31% | -23% | +62% | -66% |
| TraceLab Claude: claude-opus-4-7 unattended against interactive (one version) | -30% | -53% | -44% | -58% | -21% | -59% |
| TraceLab Claude: claude-sonnet-4-6 unattended against interactive (one version) | -6% | -5% | -12% | -39% | +38% | -42% |
| TraceLab Claude: Sonnet against Opus, unattended | -5% | +17% | +0% | +2% | -2% | -26% |
| TraceLab Claude: Sonnet against Opus, interactive | -25% | -12% | -40% | -23% | -12% | -55% |
| TraceLab Codex: gpt-5.5 unattended against interactive | +2% | -29% | +4% | +15% | +22% | -47% |
| TraceLab Codex: gpt-5.5 unattended 50+ steps against interactive | -40% | -58% | -65% | -35% | -44% | -38% |

**Answer.** In the author's traces the gap between interactive (4.8 s) and unattended (3.2 s) calls is the model. Matched on the model, the unattended sub-agent calls of Opus 5.5 are +4% on model time, -1% on output and +25% on new input against the interactive Opus 5.5 calls (context is longer, +37%, because sub-agents run for many steps), and Sonnet 5.5 against Sonnet 5.5 is +1% and -4%; the two models inside the unattended class are +55% apart on model time (p90 +37%) with output +18%. Unattended calls are not simpler there. Medians and p90 with sample sizes are in the table above. In TraceLab, the same model's unattended calls are shorter than its interactive calls: output -40% (Opus tier; p90 -44%) and model time -26%; within one model version (claude-opus-4-8) -31% and -18%; Codex gpt-5.5 output +4%. The tier effect also appears (TraceLab Sonnet against Opus: model time -25% interactive, -5% unattended), smaller than the author's Opus-to-Sonnet gap (+55%). The statement that survives both sources: the model explains the author's gap; a public population of mixed usage shows mode matters too, by a third to a half of output, and what the unattended class holds there (sub-agents, headless runs, short tasks) is not recorded. A run that used per-call length as an input (INV-24) should take the model tier and mode from the same preset and not pair an interactive model time with an unattended output.

## Verdicts against the expectations written before measuring

The expectations are kept as written in `docs/investigation.md`; the result is beside each.

- **RQ-13 (representativeness).** Expectation: the shape (prefix reuse above 95%, new input several times the output) holds across models and agents; absolute call times and context lengths do not. Contradicted if an independent timed source shows a cached share below 80% or tool time under half of task time for coding agents. The shape held; one contradiction condition (tool time under half of task time) is met. In every TraceLab cohort of at least 5 sessions the token-weighted cached share is at least 94.7% (lowest cohort codex_unattended); the 20-session model cohorts' lowest are codex interactive gpt-5-codex 87.4%, codex unattended gpt-5-codex 90.1%, codex interactive gpt-5.1-codex-max 91.5%; none is near the 80% line. New input is 13.9 to 1 against output (Claude interactive; author 6.2 to 1) and the whole input is 289 to 1 (author 411 to 1). Context length of an interactive Claude call is close to the author's (median 200,120 against 214,711) and the INV-11 benchmark trajectories are 10 times smaller; absolute call time is not the same: median model time 8.1 s in TraceLab Claude interactive against 4.8 s for the author, and Codex output per call is smaller (199 against 427 tokens). The tool-time clause of the contradiction condition is met: tool time is under half of task time in every TraceLab cohort (RQ-14).
- **RQ-14 (independent tool timings).** Expectation: public timed traces show a heavy tool-time tail like the author's own; contradicted if their tool share of task time is below 50% where the author's is 55% to 88%. Tail held, share contradicted. Tool wait has the long tail the author's traces show: p99 of 233 s (Claude interactive), 150 s (Claude unattended) and 120 s (Codex interactive) against medians of 0.15 s, 0.08 s and 0.71 s. The tool share of task time is below the 50% line the expectation set in every TraceLab cohort: Claude interactive 46%, Claude unattended 42% (48% with 50+ steps), Codex 20% (interactive) and 21% (unattended); the author's, measured with the same code, are 53%, 88% (8 sessions) and 84% (sub-agent). The figure that rested on one author (84% to 88% unattended) is not reproduced by an independent source; the interactive figure nearly is (46% against 53%).
- **RQ-16 (call complexity).** Expectation: the 3.2 s against 4.8 s gap is mostly the model; matched by model, calls differ by under 20% in output and model time; contradicted if same-model calls still differ by more than 30%. Held in the author's traces, contradicted in TraceLab for Claude Opus. Author: the 4.8 s against 3.2 s gap is the model. The same model changes little between modes (Opus 5.5 sub-agent against Opus 5.5 interactive: model time +4%, output -1%; Sonnet 5.5 sub-agent against Sonnet 5.5 one-brief: +1% and -4%), while the two models differ within the same unattended class (sub-agent Opus against Sonnet: model time +55%, output +18%, new input +18%, context +21%). TraceLab: for Opus, the same model differs between modes by more than the 30% line on output: unattended against interactive output -40% and model time -26% (-31% and -18% within claude-opus-4-8 alone; -54% and -37% for 50+ step sessions). It does not for Sonnet (claude-sonnet-4-6: output -12%, model time -6%) nor for Codex gpt-5.5 over all unattended sessions (output +4%, model time +2%; -65% and -40% for 50+ step sessions). Unattended Opus calls are therefore somewhat simpler, and shorter in context (-62%, mostly because those sessions are shorter), not only a different model; the mode effect is not general.

## Presets for the simulator

`inv23_timed_public_traces.json` key `presets`: `fit_params` blocks in INV-03's schema (`params` keys of `agent_traces.TraceParams`, plus `wait_sigma_robust_iqr` and `prefix_reuse_share_later_steps`; `method` per key; `observed` plain medians and means; `source`). `max_context` is absent on purpose (the dataset records no context limit): a consumer supplies and labels its own. The presets are built from TraceLab's Claude Code sessions, the only agent there with Claude's cache fields; Codex blocks are in `fit_params` beside the class results. A task is a human turn when the session has typed messages and a session otherwise (the INV-03 convention), so `steps_mean` of the pooled preset mixes the two.

| key | agent-timed-public | agent-timed-public-fable | agent-timed-public-haiku | agent-timed-public-interactive | agent-timed-public-opus | agent-timed-public-sonnet | agent-timed-public-unattended |
|---|---|---|---|---|---|---|---|
| steps_mean | 6.4 | 5.4 | 15.8 | 5.4 | 5.9 | 7.8 | 94.8 |
| steps_max | 64 | 50 | 48 | 56 | 64 | 53 | 726 |
| system_tokens | 12355 | 7957 | 10869 | 14816 | 12978 | 13027 | 7606 |
| user_tokens | 6471 | 11647 | 3497 | 12380 | 8768 | 6787 | 8656 |
| growth_mean | 3401.0 | 2924.9 | 3297.9 | 3276.5 | 3349.8 | 2424.7 | 1240.8 |
| growth_sigma | 2.167 | 2.061 | 1.65 | 2.221 | 2.2 | 1.997 | 1.757 |
| p_short | 0.859 | 0.898 | 0.939 | 0.831 | 0.846 | 0.89 | 0.99 |
| short_out | [103, 1988] | [137, 1909] | [2, 251] | [127, 2314] | [115, 2025] | [83, 1436] | [5, 884] |
| long_out_mean | 1735.3 | 704.5 | 92798.6 | 1279.5 | 1525.1 | 2024.1 | 11722.2 |
| long_out_sigma | 2.019 | 1.437 | 3.391 | 1.868 | 1.968 | 2.207 | 2.638 |
| wait_median_ms | 260.2 | 223.6 | 98.5 | 336.9 | 285.5 | 149.0 | 119.3 |
| wait_sigma | 2.515 | 2.317 | 1.798 | 2.54 | 2.531 | 2.608 | 2.375 |
| wait_sigma_robust_iqr | 2.652 | 2.172 | 1.376 | 2.707 | 2.671 | 2.269 | 1.474 |
| fanout_prob | 0.0052 | 0.0077 | 0.0 | 0.0062 | 0.0052 | 0.0066 | 0.0008 |
| fanout_width | 1.61 | 1.8 | absent | 1.59 | 1.64 | 1.2 | 1.3 |
| prefix_reuse_share_later_steps | 0.9531 | 0.9731 | 0.9372 | 0.9522 | 0.9502 | 0.957 | 0.9842 |
| sessions | 5,303 | 162 | 1,104 | 1,273 | 3,397 | 615 | 232 |
| steps | 304,703 | 7,782 | 18,379 | 232,699 | 245,683 | 18,584 | 25,400 |

The lognormal moment fits (`growth_mean`, `long_out_mean`) with a sigma above 2 give means far above what was observed; the observed medians and means are listed below and a consumer that wants the body of the distribution should use them or the sigma of the interquartile range.

| preset | tool wait, observed median / mean (ms) | final-step output, observed median / mean | new input minus previous output, observed median / mean |
|---|---|---|---|
| agent-timed-public | 124 / 10,606 | 281 / 916 | 287 / 9,964 |
| agent-timed-public-fable | 152 / 6,446 | 304 / 605 | 330 / 8,843 |
| agent-timed-public-haiku | 81 / 2,523 | 1,852 / 2,190 | 986 / 2,644 |
| agent-timed-public-interactive | 155 / 12,290 | 259 / 811 | 242 / 12,097 |
| agent-timed-public-opus | 131 / 11,493 | 262 / 874 | 254 / 11,204 |
| agent-timed-public-sonnet | 74 / 10,710 | 281 / 802 | 290 / 3,008 |
| agent-timed-public-unattended | 56 / 7,472 | 1,142 / 1,245 | 249 / 1,832 |

Recommended use. Interactive mode: `agent-timed-public-interactive` (independent, timed, 1,273 sessions) with the author's `interactive` preset as the second run. Unattended mode: `agent-timed-public-unattended` (50 or more steps, 232 sessions) and the author's `subagent` preset as the heavy-tail bracket (783 sessions; tool tail p90 170 s against 4.2 s). Model size: `-opus`, `-sonnet`, `-haiku` (tier names; the sizes are not published) pooled over both modes; a tier preset carries its own model time only through the measured results in the table above, since the simulator takes the device's speed, not the model's, from the chip. The preset's tool-wait median (`wait_median_ms`) is a geometric mean of the waits, as in INV-03.

## Limits

- **TraceLab is its authors' own usage, a small set of people:** 52 pseudonymous users whose occupation and projects are not recorded; it is not a sample of coding-agent users. Sessions are not weighted by user and a few users may dominate a cohort; per-user splits were not made (a bin of fewer than 5 sessions is never published, but 5 sessions can come from one user).
- **Models and dates:** Claude Opus 4.5 to 4.8, Sonnet 4 to 5, Haiku 4.5, Fable 5, a few non-Anthropic models behind Claude Code (not published: fewer than 5 sessions), and GPT-5 to 5.6 variants; collected October 2025 to July 2026. The author's sessions are Opus 5.5 and Sonnet 5.5 in October to December 2026. Tool time and call time move with the model generation, so a comparison across the two is a comparison of populations as well as of models.
- **How its tool time is measured:** from the timestamps of the tool-use block and its result in the CLI's own log (wall latency), including permission prompts and polling, not a measurement of the tool alone; the runner-reported duration exists for some calls and is not used. Some Codex CLI versions record no command time (flagged, removed); Codex long commands appear as polling steps; a background command that returns at once is a short wait in both agents (its real running time is not in the step). Tool waits are logged by the client, so a client that was suspended or throttled inflates them.
- **Unattended is a rule, not a label:** sessions with fewer than 3 typed messages include sub-agent sessions written as separate files, headless runs and abandoned sessions; the dataset cannot separate them (no sidechain flag), which is the likeliest reason the unattended class is shorter and simpler than the author's sub-agent class. The 50-step cut narrows this and is the report's choice.
- **Mixed model versions in a tier** (Opus 4.6, 4.7 and 4.8 are different models); the exact-model rows are given beside the tier rows for the pairs that matter. Thinking budgets and effort settings are not recorded.
- **Model time:** the client's view, including the provider's queueing and any network delay; for Codex the usage report stands in for the end of generation.
- **One session appears in two places in the file;** its second part is dropped (the effect on counts is one session of 8,058).
- **No simulator run was made.** The presets are inputs for INV-24 and the bottleneck analysis; no result of the simulator here depends on them yet.

## Reproduce

```
python3 -I model/tracelab_stats.py extract --jsonl PRIVATE/syfi_coding_trace.jsonl.gz --out PRIVATE/extracts
python3 -I model/tracelab_stats.py aggregate --extracts PRIVATE/extracts --author-extracts PRIVATE/agent_traces --out results/investigation/inv23_timed_public_traces.json
python3 scripts/inv23_report.py
```
