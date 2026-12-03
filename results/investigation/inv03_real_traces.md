# INV-03: shape of real agent workloads, measured

Source label: the author's own agent sessions (coding and hardware-design agents). Numbers and structure only: token
counts, timestamps, tool-family names, step order. No message text, tool inputs or outputs, paths, prompts or names were
read into any output. Every histogram bin holds at least 5 sessions (bins merged otherwise). All values are in
`inv03_trace_stats.json`; the extractor and fitter is `model/trace_stats.py` (tests: `model/test_trace_stats.py`).

## Headline

**About 97 to 98 percent of each coding-agent step's input is prefix reuse, and a step's own new input is only about 1,000
tokens against about 400 output tokens.** Median tool wait is under 1 second against 3 to 5 seconds of model time per step,
but the tail is heavy: long waits (build and test commands, sleeping polls) make total tool wait 1.1 to 7 times total model
time, depending on class.

| class | sessions | steps | dates | steps per task (median) | new input / step (median) | output / step (median) | cached share of input, token-weighted | cached share, median step | tool wait p50 / p90 (s) | model time p50 (s) | steps that are tool calls |
|---|---|---|---|---|---|---|---|---|---|---|---|
| interactive coding (person in the loop) | 25 | 19,913 | 2026-10-24 to 2026-12-03 | 5 per human turn (mean 11) | 907 | 415 | 98.5% | 99.6% | 0.93 / 9.7 | 4.8 | 80% |
| unattended coding (one brief) | 8 | 478 | 2026-11-28 to 2026-11-29 | 62 | 1,376 | 362 | 93.2% | 98.8% | 0.10 / 76 | 3.2 | 97% |
| sub-agent | 783 | 91,274 | 2026-10-24 to 2026-12-03 | 81 | 1,003 | 363 | 97.4% | 99.6% | 0.87 / 170 | 3.7 | 98% |
| hardware-design agent (headless invocations) | 187 | 1,147 | 2026-11-02 to 2026-11-09 | 5 | 1,377 | 8 | 89.5% | 94.1% | 0.04 / 0.32 | 4.5 | 84% |
| graph-agent nodes (single-shot calls) | 534 | 3,205 | 2026-10-08 to 2026-10-10 | 3 calls | 3,612 | 263 | not recorded | not recorded | none | 5.3 | 100% structured |

"New input" is input plus cache-write tokens, steps after the first. "Steps per task": one session for unattended,
sub-agent and hardware-design invocations; one human turn for interactive.

## What the measurements say

- **Input to output.** Counting the whole context as input, the ratio is 340 to 520 : 1 in the coding classes (150 : 1 for
  the unattended class). Counting only new input, it is 6 to 11 : 1. External reference: Manus reports about 100 : 1
  (their blog post, 2025; not measured here).
- **Context size.** The first step already carries a large fixed prefix: median total input 65k tokens (interactive), 51k
  (sub-agent), 37k (unattended), 15k (hardware-design). The warm shared part (cache read on step 1) is 27k, 19k, 13k and
  1k. Median context grows to about 223k (interactive) and 327k (sub-agent) after step 50.
- **Sub-agents do not start from the parent's context.** A sub-agent's first step carries about 51k tokens of fresh
  context (19k of it a warm shared prefix), not the parent's history. The generator's assumption that a sub-agent's first
  step reuses the parent's whole context at the fork does not match this provider.
- **Steps.** Sub-agents run a median 81 steps (p90 263); unattended sessions 62 (p90 84, only 8 sessions); interactive
  turns 5 (p90 24); a hardware-design invocation 5 (p90 13).
- **Structured output.** 80 to 98 percent of steps end in a tool call. Output on those steps has a median of 364 to 419
  tokens in the coding classes (it includes thinking tokens and any prose before the call), so the "short structured call"
  is not short here. Steps without a tool call (final answers) have a median of 32 to 395 tokens. In the hardware-design
  agent, tool-call steps are very short (median 7 tokens). The graph-agent calls are 99.97 percent schema-parsed output.
- **Tool wait against model time.** Median wait by tool family (sub-agents): search 0.02 s, read 0.05 s, edit 0.07 s,
  shell 0.95 s, web 8 s. The shell tail drives the totals: p90 170 s for sub-agents. Sub-agent total tool wait is 5.1 times
  total model time; interactive 1.1; unattended 7.1; hardware-design 0.66. 31 percent of sub-agent steps wait longer than the
  model ran. In the hardware-design headless invocations the recorded tool waits are brief (median 40 ms, p99 195 s)
  because synthesis and place-and-route are launched as background builds, so their minutes-to-hours do not appear as a
  tool wait inside a step (see caveats).
- **Fan-out.** 72 percent of interactive sessions spawn sub-agents, a median 15 and mean 31 sub-agent sessions each. 2.8
  percent of interactive steps call the sub-agent tool, with 1.19 calls in a spawning step: fan-out is mostly sequential,
  not wide. Unattended sessions in this set spawned none.
- **Cache misses.** A step whose cache read falls below half of the previous step's input happens in 1.8 percent
  (interactive), 2.0 percent (sub-agent), 6.0 percent (unattended) of steps; 0 percent in hardware-design invocations.
- **Human think time** (interactive): median gap 114 s, mean 2,213 s (p90 3,176 s). It is excluded from tool wait.

## Charts

`inv03_cached_share.png` (prefix reuse per step), `inv03_tokens_per_step.png`, `inv03_tool_wait.png`,
`inv03_steps_per_session.png`.

## Method and caveats

- **Sources.** (1) Claude Code transcripts on one machine: 2,965 session files, of which 33 hold a real session (25
  interactive, 8 unattended) and 785 sub-agent files (783 usable); the rest are empty stubs. (2) The hardware-design
  agent's headless agent streams (187 invocations in 16 runs). Its older trace files were not used for timing: their
  `seconds` fields are zero. (3) 534 single-call LLM traces of a LangGraph hardware design-space agent: per-call input and
  output tokens and latency, no cache or tool data. The other LangGraph projects hold no per-step records (empty trace
  directory, three demo traces, fixtures) and were skipped. No agent was re-run. External statistics (SWE-bench
  trajectories) were not collected.
- **Classes.** Main sessions with 3 or more typed messages are interactive, the rest unattended (one brief, no person in
  the loop). Sub-agent files are their own class. Only 8 unattended sessions exist and all fall on two days, so that class
  is indicative only; the 783 sub-agent sessions are the largest unattended sample. A "task" in an interactive session is
  one human turn, which is a convention.
- **Cache semantics are the provider's.** `cache_read` is exact-prefix prompt caching with a time-to-live (mostly 1 hour
  here) and a minimum length. It measures what this provider's cache reused, a lower bound on the prefix reuse that a
  serving stack with its own KV management could achieve. The cached share is 0 percent for the first step of a session
  with a cold cache, which lowers the means.
- **Tool wait** is the time from the event carrying a tool call to its result. It includes permission prompts and background
  or polling commands, so it overstates the tool's own run time; waits over one hour are dropped as stale (none occurred).
  The longest of parallel calls is used. Sub-agent calls and calls waiting for a person are excluded.
- **Model time** includes thinking and streaming and the provider's queueing; it is measured at the client, not on the
  provider.
- **Output tokens** include thinking tokens.
- **Resumed history.** Message ids already counted in another file were dropped so that copied history is not double counted.
- **Session wall time** (`session_wall_s`) spans idle time between steps and is not a task duration.
- All sessions are one author's, one provider, 24 October to 3 December 2026, mostly one model family: treat the numbers as
  one real workload, not a general one.

## Hook for the generator

`fit_params` in `inv03_trace_stats.json` has one block per class; its `params` keys match
`agent_traces.TraceParams` (`steps_mean`, `steps_max`, `system_tokens`, `tool_def_tokens`, `user_tokens`,
`growth_mean`, `growth_sigma`, `p_short`, `short_out`, `long_out_mean`, `long_out_sigma`, `wait_median_ms`, `wait_sigma`,
`fanout_prob`, `fanout_width`, `fanout_steps`), plus two extra keys (`wait_sigma_robust_iqr`,
`prefix_reuse_share_later_steps`); `method` says how each was fitted. Use the `subagent` block for a large unattended
agent, `interactive` for a person-in-the-loop one. Differences from the generator's model: `system_tokens` holds system
prompt and tool definitions together (`tool_def_tokens` is 0), `growth_mean` is new input minus the previous step's
output, and `wait_sigma` is large (about 2 to 3) because the tail is heavy, so a lognormal with that sigma overstates the
extreme waits (use `wait_sigma_robust_iqr` for the body).
