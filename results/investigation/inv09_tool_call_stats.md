# INV-09 Task 1: tool calls in real agent traces (aggregates only)

Source: the author's own agent sessions (coding and hardware-design agents): 25 interactive sessions, 8 unattended, 802 sub-agent files and 187 hardware-design headless invocations, 2026-10-24 to 2026-12-04 (headless: 2026-11-02 to 2026-11-09). Extractor and fitter `model/tool_call_stats.py` (tests in `model/test_tool_call_stats.py`); numbers only, no content, paths, tool names or arguments; raw per-session extracts stay in a private directory outside any repository. Rung R1 (measured from one provider's transcripts, one author) except where marked ESTIMATED. Full numbers: `inv09_tool_call_stats.json`.

## Plain headlines

1. **Most of a tool call is argument text, not grammar.** 93-96% of a call's characters are argument values; punctuation and key names, the part a call grammar fixes, are 3.6-6.1% (interactive 6.1%, sub-agent 3.7%). Counting the fixed per-step wrapper tokens as scaffolding too gives an upper bound of 17-21%. Method: character classes of each call's JSON, exact; the tokens are ESTIMATED with a least-squares fit of output tokens on characters over the steps holding one call and nothing else (0.415 tokens per character, 75 fixed tokens per step). Jumpable tokens come to about 17-24 per call, 2-4% of a step's output tokens. A jump-forward lever has little to remove on these traces. Caveat: a coding agent writes long arguments (commands, file edits); a design with short enumerated arguments would have a larger scaffolding share.
2. **Parallel calls are rare in these traces.** 9.7% of interactive tool steps and 4.6% of sub-agent tool steps issue two or more calls (mean 1.12 and 1.09 calls per step; sub-agent spawns excluded: 8.2% and 4.6%). In those steps, running the calls one after another would take 1.5x (interactive) to 2.0x (sub-agent) the longest call (mean of per-step sum over max, from the measured per-call durations); the recorded wait is the longest call. The hardware-design agent is the exception: 52% of its tool steps issue several calls. Caveat: the transcripts show one agent harness, which already runs concurrent calls; a loop that serialises calls would show other numbers.
3. **Early dispatch has a window only in multi-call steps.** A step with a single call has no later token after the call is complete, so the window is 0 (one timestamp per content block). Steps with two or more calls show a median 2.4 s (p90 8.2 s) interactive and 1.2 s (p90 3.4 s) sub-agent between the first call's block and the last event of the message. That is 5-10% of tool steps. Conveyor's partial execution (starting before the call is complete) is not visible in a transcript at all.

## Tool calls per step and per task

| Class | Sessions | Steps | Tool steps | Calls per tool step (mean) | Steps with 2+ calls | Calls per task, median |
|---|---|---|---|---|---|---|
| interactive | 25 | 20,261 | 80.3% | 1.12 | 9.7% | 390 per session (4 per human turn) |
| unattended | 8 | 478 | 97.3% | 1.05 | 3.4% | 63 |
| sub-agent | 802 | 93,226 | 98.4% | 1.09 | 4.6% | 90.5 |
| hardware-design headless | 187 | 1,147 | 83.7% | 1.73 | 51.7% | 6 |

Calls per tool step, shares of 1 / 2 / 3 / 4+ calls: interactive 90.3 / 8.0 / 1.3 / 0.4%; sub-agent 95.4 / 2.8 / 0.9 / 1.0%; hardware-design 48.3 / 36.9 / 10.7 / 4.1%. Unattended has N=8 sessions: indicative.

## Tool-call output (ESTIMATED tokens; character shares exact)

| Class | Call tokens, median (p90) | Call tokens over step output tokens | Punctuation | Keys | Tool name | Values | Jumpable (punct + keys) | Upper bound (with wrapper tokens) |
|---|---|---|---|---|---|---|---|---|
| interactive | 191 (844) | 62% | 2.9% | 3.3% | 0.5% | 93.4% | 6.1% | 21.5% |
| unattended | 113 (996) | 59% | 1.8% | 1.8% | 0.4% | 96.0% | 3.6% | 17.9% |
| sub-agent | 137 (982) | 58% | 1.9% | 1.9% | 0.4% | 95.9% | 3.7% | 17.4% |

The rest of a step's output is thinking and free text (the transcripts hide thinking, so it is the remainder). By category the jumpable character share is highest for short calls: search 57-63%, file read 26%, web 20-23%, shell 4-7%, edit 0.5-1%. The hardware-design headless stream's output-token counts are not final counts, so its token figures are left out (character shares only: 3.2% jumpable).

## Tool results (the prefill appended on resume)

New input tokens of the next step less the previous step's output, per call, same human turn: median 252 (p90 1,470) interactive; 280 (p90 2,883) sub-agent; 491 (p90 4,389) unattended; 935 (p90 4,731) hardware-design. The tail is long (sub-agent mean 2,492, p99 53,600).

## Tool duration by category (per call, tool_use event to result event)

Coarse categories only. Waits include permission prompts and polling; waits over an hour are dropped as stale. Sub-agent spawns are sub-agent run times, kept apart.

| Category | Calls (sub-agent class) | Share | Median s | p90 s | p99 s |
|---|---|---|---|---|---|
| shell | 92,691 | 93.2% | 1.04 | 174.7 | 544.7 |
| web | 1,741 | 1.7% | 6.9 | 10.9 | 61.1 |
| file read | 1,966 | 2.0% | 0.046 | 0.49 | 7.7 |
| edit | 1,372 | 1.4% | 0.067 | 0.57 | 27.3 |
| search | 357 | 0.4% | 0.017 | 0.031 | 1.0 |
| other | 1,243 | 1.2% | 0.14 | 0.77 | 2.4 |

Interactive class: shell 82% of calls, median 1.0 s, p90 9.9 s; web median 7.3 s; edit median 2.1 s. The shell p90 of 175 s in the sub-agent class is long builds and waits; it dominates total tool time.

## Failed and retried calls

2.0% of interactive calls, 2.6% of sub-agent calls and 4.3% of unattended calls return an error (file read 2.9% interactive; shell 2-4%). After a step with an errored call the next step starts with a call of the same category 77% (interactive) to 87% (sub-agent) of the time: a retry or a repair in the same tool. The hardware-design agent's error share (28%) is its harness's convention for non-zero tool exits and is not comparable.

## Fit parameters

The `tool_calls` block of `fit_params` (per class, in `inv09_tool_call_stats.json`) holds the calls-per-step shares, a lognormal of call tokens (median, sigma), the character shares, the jumpable share (and its upper bound), a lognormal of result tokens, and per category a call share and a lognormal duration (median, sigma, mean). The simulator copy is `src/disagg_sim/data/inv09_tool_fit.json` in the simulator repository.

## Limits

One author, one provider, one harness. Call tokens are estimated from characters, not counted. Tool durations are upper bounds for the tool itself. Parallel-call counts depend on the harness (the one measured runs concurrent calls). The retry measure is a category match, not a content match.
