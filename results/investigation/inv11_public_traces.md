# INV-11: a second workload source: public agent trajectories, aggregates only

Source label: three published datasets of coding-agent trajectories on software-repair tasks (SWE-agent with Llama 3 models, SWE-agent with Claude 3.5 and 3.7 Sonnet, OpenHands with Qwen3-Coder-480B), compared with the author's own agent sessions (INV-03 and INV-09). Rung: trace (statistics of recorded sessions, not a ladder rung), as for INV-03. Numbers only: no trajectory text, tool arguments, paths or repository names appear in any output. Extractor and fitter `model/public_trace_stats.py`, which reuses `trace_stats.aggregate_class` / `fit_params` and `tool_call_stats.aggregate_class` / `fit_block` unchanged (tests: `model/test_public_trace_stats.py`, synthetic fixtures only). Full numbers: `inv11_public_traces.json`.

## Plain headlines

1. **The shape of the workload holds on a second source: input dominates and nearly all of it is a reusable prefix.** Across 4,497 sampled trajectories (181,325 steps), 96.9% of the input of later steps is the previous step's whole input (token-weighted; per dataset 95.5% to 97.6%; median step 97.9%). That is an UPPER BOUND on what an exact-prefix cache could serve (no cache lifetime, no chat-template tokens), where the author's traces measure a provider's real cache reads at 97.4% to 98.5% (a lower bound). The two bracket the same answer. Method: per step, `cr` = whole input of the previous step, `n` = the rest.
2. **The scale is not the same: public tasks run in a context 5 to 10 times smaller.** The whole input at the first call has a median of 2.0k tokens (0.6k to 3.5k by dataset) against 15k to 65k for the author's classes; at step 51 or later the median input is 43k against 173k to 327k. The whole-input to output ratio is 118 to 1 (86 to 135) against 340 to 411 to 1 in the author's interactive and sub-agent classes. "Input dominates" survives; "a hundred thousand tokens of context per step" does not transfer to a benchmark task. Method: tokens of every message before a step, counted with one open tokenizer.
3. **Public scaffolds issue one tool call per step and spawn no sub-agents.** 0% of steps hold two or more calls and no dataset has sub-agent fan-out, against 9.7% (interactive) and 4.6% (sub-agent) multi-call steps and 72% of interactive sessions fanning out in the author's traces. Decision 1's "sequential, not wide" is the author's measurement and these scaffolds cannot confirm or deny it: they are built to one call per step.
4. **Tool durations cannot be compared: none of the three datasets has a timestamp.** The "tool is 82% of a task's time" figure of INV-09 is still one author, one provider; nothing here tests it. No wait, duration or model time is estimated.
5. **A grammar has a little more to remove in a text-command scaffold than in function calling.** Punctuation and key characters are 6.9% to 8.0% of a function-calling call (OpenHands, SWE-smith) and 19.9% of a SWE-agent text command (the wrapper counts as scaffolding), against 3.6% to 6.1% for the author's calls. Calls are about 72% of a step's output tokens pooled (the rest is the model's text), against 58% to 62% ESTIMATED for the author.

## The datasets

All three are Hugging Face datasets with a licence that allows use for analysis. Files were downloaded to a private directory outside any repository and never committed; one parquet shard (or the single file) per dataset, then a random sample of 1,500 trajectories (seed 0; Python `random.Random(0).sample` over row indices of that file).

| Dataset (key) | URL | Licence | Size | Scaffold and model | File used | Sample | Records | Lacks |
|---|---|---|---|---|---|---|---|---|
| `nebius_swe_agent` | https://huggingface.co/datasets/nebius/SWE-agent-trajectories | CC-BY-4.0 | 80,036 trajectories, 12 shards (about 1.1 GB) | SWE-agent, text commands in a fenced block; Llama 3 70B (90%), 8B, 405B | shard 0 of 12, 6,670 rows | 1,500 drawn, 1,499 usable; 20.1% resolved | message text by role, exit status, patch | provider token counts, timestamps, tool results with status |
| `smith_tool` | https://huggingface.co/datasets/SWE-bench/SWE-smith-trajectories | MIT | split `tool`: 24,100 trajectories (3 splits, 10.7 GB in all) | SWE-agent, function calling (bash, editor, submit); Claude 3.7 Sonnet (80%), 3.5 Sonnet; synthetic bugs | shard 0 of 8, 3,013 rows | 1,500 drawn, 1,500 usable; 46.7% resolved | OpenAI-style messages with tool calls | token counts, timestamps, tool definitions |
| `openhands` | https://huggingface.co/datasets/nebius/SWE-rebench-openhands-trajectories | CC-BY-4.0 | 67,074 trajectories (2.1 GB, one file) | OpenHands v0.54.0, function calling (bash, editor, think, finish); Qwen3-Coder-480B-A35B-Instruct (stated on the dataset card) | the single file | 1,500 drawn, 1,500 usable; 47.3% resolved | OpenAI-style messages with tool calls | token counts, timestamps; tool definitions are in a separate file, not counted |

Citations: the SWE-agent trajectories are by Nebius (Hugging Face dataset, 2024); SWE-smith is Yang et al., arXiv 2504.21798 (dataset by the SWE-bench group); the OpenHands trajectories are Trofimova et al., "OpenHands Trajectories with Qwen3-Coder-480B-A35B-Instruct" (Nebius blog, 2025). Datasets that were looked at and not used: those whose Hugging Face licence field is non-commercial or "other" (skipped as not clearly allowing analysis). Tool-use benchmark logs of the tau-bench kind and datasets with tool timings were not searched further under the usage budget, so a source with timestamps is still missing.

Sample caveat: a sample from one shard of a larger file. Shards were not checked for ordering by repository, model or date, so a shard may over-represent some of them (labelled ASSUMPTION: the shard is exchangeable with the rest). Resolved and unresolved trajectories are both kept; resolved share is 20% to 47%.

## Method

- **Tokenizer.** One open tokenizer for every dataset: the Qwen2.5-Coder BPE tokenizer (`tokenizer.json`, Apache-2.0, 151k vocabulary), via the `tokenizers` library. Each message is counted separately and the counts are summed; chat-template tokens and tool-definition tokens are not counted. A different tokenizer moves every token figure by a few percent to tens of percent; ratios and shares move less.
- **Step.** One assistant message. Output tokens = tokens of its text + tokens of each call serialised as `{"name":..,"input":..}`. Whole input of step k = tokens of every message before it. The first step's reusable part is the system message (the part shared across tasks). Later steps' reusable part is the previous step's whole input (exact-prefix cache upper bound; ASSUMPTION: nothing is evicted).
- **Calls.** SWE-agent: the last fenced block of an assistant message is one call and its first word is the tool name. Function-calling datasets: the message's `tool_calls`. The same character classes as INV-09 (punctuation, keys, tool name, values) are counted on the serialised call. Tokens per character of a call (0.26) are measured directly with the tokenizer on the call text, not fitted; the INV-09 figure is an ESTIMATE from output tokens.
- **Categories** are not like-for-like with INV-09. The author's categories come from the tool name (a Read, Grep or Edit tool); a public scaffold has one shell tool, so a command is split by its first word (`grep`, `find`, `ls` = search; `cat`, `head`, `sed -n`, `open` = file read; editor commands = edit/file read; the rest = shell). The public shell share (31% to 50%) is therefore not comparable with the author's 82% to 93%.
- **Absent, not estimated:** tool durations, waits, model time, errors (no tool-result status), cache accounting, sub-agent fan-out (none recorded). The preset leaves the keys out.
- Aggregates use the INV-03 rules: bins merged below 5 sessions; quantiles per step or per task.

## Comparison with the author's own traces

Author's columns are INV-03 and INV-09 values (interactive: 25 sessions, 19,913 steps; sub-agent: 783 sessions, 91,274 steps; the 8-session unattended class is left out). Public columns are medians or shares of the sample.

| Measure | Author, interactive | Author, sub-agent | Public pooled (4,497) | SWE-agent text, Llama 3 | SWE-smith, Claude | OpenHands, Qwen3-Coder |
|---|---|---|---|---|---|---|
| Steps per task, median (mean) | 5 per human turn (mean 11) | 81 (117) | 35 (40) | 17 (27) | 26 (30) | 61 (64) |
| Steps per task, p90 | not repeated | not repeated | 77 | 49 | 52 | 97 |
| First-call whole input, median | 64,831 | 51,018 | 1,979 | 1,976 | 614 | 3,468 |
| Whole input at step 51 or later, median | 223,321 | 327,252 | 43,410 | 23,434 | 47,877 | 47,060 |
| New input per later step, median | 907 | 1,003 | 411 | 275 | 414 | 439 |
| Output tokens per step, median | 415 | 363 | 69 | 100 | 56 | 63 |
| Prefix reuse, token-weighted | 98.5% measured (lower bound) | 97.4% measured | 96.9% upper bound | 95.7% | 95.5% | 97.6% |
| Whole input to output | 411 to 1 | 339 to 1 | 118 to 1 | 86 to 1 | 99 to 1 | 135 to 1 |
| New input to output | 6.2 to 1 | 9.3 to 1 | 3.8 to 1 | 4.0 to 1 | 4.6 to 1 | 3.4 to 1 |
| Steps that are tool calls | 80% | 98% | 91% | 100% | 65% | 100% |
| Steps with 2+ calls | 9.7% | 4.6% | 0% | 0% | 0% | 0% |
| Sessions that fan out to sub-agents | 72% | not applicable | none recorded | none | none | none |
| Tool result per call, median (mean) tokens | 252 (659) | 280 (2,492) | 235 (527) | 144 (424) | 254 (735) | 248 (507) |
| Call tokens, median | 221 ESTIMATED | 185 ESTIMATED | 51 | 26 | 51 | 68 |
| Punctuation + keys share of call characters | 6.1% | 3.7% | 8.1% | 19.9% | 8.0% | 6.9% |
| Calls as share of step output tokens | 62% ESTIMATED | 58% ESTIMATED | 72% | 31% | 82% | 81% |
| Shell-category share of calls | 82% | 93% | 41% (first-word split, not comparable) | 26% | 31% | 50% |
| Tool duration, wait over model time | 1.1 (all-class total) | 5.1 | not available | not available | not available | not available |

Rungs: author's columns R1 trace from one provider's usage fields (cache reads measured); public columns trace from message text with tokens counted by the Qwen2.5-Coder tokenizer and reuse DERIVED. The "calls as share of output" for the author estimates tokens from characters (INV-09); for public data the call and the text are each tokenised. In the SWE-agent text scaffold the model writes a long reasoning paragraph before each command, so calls are a smaller share of a step.

## What changes in the workload picture

- **Holds on both sources:** each step's input is almost all a prefix that the previous step already holds; new input per step is a few hundred to a thousand tokens; input outweighs output by two orders of magnitude; tool results are a few hundred tokens at the median with a heavy tail; a task is tens of steps.
- **Differs:** the size of the context (public 2k to 50k, author 15k to 330k), the output per step (public median 56 to 100 tokens, author 363 to 415, which includes thinking the transcript counts), the call structure (public: one call per step), and the sub-agent structure (public: none). A design sized for the public workload would under-provision KV capacity by an order of magnitude for the author's sessions and would not see a parallel-call or fan-out benefit.
- **Cannot be tested here:** how long tools run relative to the model. This is decision 1's largest caveat and INV-09's 82% tool-time share; it needs a dataset with timestamps, or an author with a different tool mix.
- **A rough per-task view:** a median public task of 35 steps at a median step input of about 20k tokens (later steps, median 20,285; p90 46,587) reads roughly 0.7M input tokens, of which 97% are the reusable prefix, and writes about 2.4k tokens (35 x 69). Method: product of the medians above; an indicative figure, not a measured per-task total.

## The `agent-public` preset (third workload preset)

`fit_params.agent_public` in `inv11_public_traces.json` has the same schema as `inv03_trace_stats.json` (`params`, `method`) plus a `tool_calls` block as in `inv09_tool_call_stats.json`. Fitted on a pool with the same number of trajectories (1,499) from each dataset, so the datasets weigh equally. Per-dataset blocks sit beside it.

| Parameter | Value | Method (as for INV-03) |
|---|---|---|
| `steps_mean` / `steps_max` | 40.3 / 101 | mean and 99th percentile of steps per trajectory |
| `system_tokens` | 1,119 | median system message (the part shared across tasks); tool schemas not counted |
| `user_tokens` | 860 | median first-step input minus `system_tokens` |
| `growth_mean` / `growth_sigma` | 613.6 / 1.511 | lognormal moment fit of new input per later step minus the previous output |
| `p_short` | 0.913 | share of steps with a tool call |
| `short_out` | [33, 517] | 10th and 90th percentile of output tokens on call steps |
| `long_out_mean` / `long_out_sigma` | 182.2 / 1.164 | lognormal fit of output on steps without a call |
| `fanout_prob` | 0.0 | no sub-agent tool in these scaffolds |
| `prefix_reuse_share_later_steps` | 0.969 | upper bound, derived (see Method) |
| `wait_median_ms`, `wait_sigma`, `max_context` | absent on purpose | no timestamps in the data; the simulator's consumer states its own value |

`model/agent_traces.TraceParams` accepts the block unchanged (extra keys are filtered as for the INV-03 fits); a missing wait falls back to the dataclass default of 100 ms, which is NOT a measurement, so a run on this preset should set `wait_median_ms` from a sweep or from the author's measured fit and say so. Not wired into `model/agent_traces.py` or the simulator (out of scope for this brief).

## Limits

- Benchmark tasks are not production traffic: one issue, one repository, a bounded context, resolved by an agent in tens of steps. Production agents with a person in the loop, long-lived sessions and large codebases behave like the author's classes more than like these.
- Replayed trajectories have no real tool timings; nothing in this note says how long a tool takes.
- Three scaffolds, three model families and one task family (software repair); the models differ (open-weight Llama 3, Claude, Qwen3-Coder), so their reasoning length and call style differ with them. Two datasets come from one publisher.
- One shard and 1,500 trajectories per dataset: standard errors are small for the shares quoted (n in the tens of thousands of steps) but the sample is not checked for shard bias.
- One open tokenizer applied to text from other models' conversations. Counts differ from each model's own tokenizer.
- Prefix reuse is derived, not measured, and an upper bound; no cache lifetime, eviction or minimum cacheable length is applied.
- Function-calling tool definitions (often thousands of tokens in a real prompt) are not in the text, so first-call input is understated for `smith_tool` and `openhands`.
- OpenHands `think` calls are counted as tool calls (category other).
