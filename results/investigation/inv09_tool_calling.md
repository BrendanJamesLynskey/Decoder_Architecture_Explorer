# Investigation INV-09: optimising tool calls (design decision 14), 4 Dec 2026

Rung R4 (the system-level simulator, `Disaggregated_Inference_Sim`, `examples/tool_screen.py`; 752 runs, nothing measured on hardware), driven by tool-call statistics measured on the author's own agent sessions (rung R1, [`inv09_tool_call_stats.md`](inv09_tool_call_stats.md)). Raw numbers: `inv09_tool_calling.json`. Papers read at the abstract before citing: Conveyor, arXiv:2406.00059 (tool partial execution, up to 38.8% lower request completion latency on some tools, negligible on others); LLMCompiler, arXiv:2312.04511 (parallel function calling, up to 3.7x speed-up against ReAct); SGLang, arXiv:2312.07104 (compressed finite state machines for faster structured output decoding); InferCept, arXiv:2402.01869 (pausing generation over external calls instead of recomputing, which it reports as 37-40% of model forward time); Autellix, arXiv:2502.13965 (program-level scheduling of agent programs, 4-15x program throughput against vLLM).

## Plain headlines

1. **On the best software stack, the tool itself is 82% of a task's time.** Mean per task on the critical path: 308 s of tool execution in 374 s; model decode 28 s and tool-call decode 25 s together 14%; result prefill 8.5 s; queueing 1.6 s; first prefill 1.9 s. Method: the critical-path decomposition of 8 cells (Llama-3-8B and 70B on H100 and the illustrative SRAM ASIC, two workloads) and 2 seeds, tool durations drawn from the fitted per-category lognormals of the interactive class. Caveat: the mean is carried by the tail of long shell waits (median call 1.0 s, p90 9.9 s in that class); on the bare baseline the same tool time is 301 s of 873 s (34%) because the model-side time is much longer.
2. **No tool-calling lever that changes the system moves a task by more than a few percent.** Stacked on the best stack, median over the 8 cells (task latency p50, energy and cost per task in the tables): parallel calls +2% (against a serial loop; +4% if half of the steps issue several calls), early dispatch +0% (+4% only if half of a call's tokens can start the tool early, an assumption), jump-forward of schema tokens +1% at the measured 3.7-6.1% jumpable character share (+4% at a hypothetical 50%), resume priority 0%, a per-category wait hint +1%, a host round trip of 1, 5 or 20 ms per call costs 0-1%. All of the system levers together: +4% latency p50 [+2%, +14%], +3% p95, +2% energy, +3% cost. The gains differ in sign between some cells, so none is robust by the 0.5% rule of INV-06. Method: one-at-a-time and stacked screen, gain against the baseline of the same cell, positive better; sensitivity to tool duration (x0.25, x4), parallel-step share (2%, 50%) and jumpable share (3%, 17%). Caveat: the levers shorten what the model side does around a tool call; the simulator has no lever that shortens the tool.
3. **Shrinking tool results helps more than any of them, at an accuracy risk that is not modelled.** Halving every result after the first step: +6% latency p50, +10% energy and +11% cost per task alone, +1% / +3% / +7% on the best stack; capping a result at 2,000 tokens: +3% alone, +1% on the stack. This is a change to the workload, not to the system: the information removed may be what the agent needs, and no accuracy model is attempted here. Caveat: the ratio and the cap are round numbers chosen for the screen (assumptions).

## What is simulated, and what is assumed

Each lever is opt-in (`SimConfig` and `toolcalls.ToolModel`); with all of them off every earlier simulator number is bit-identical (a test against the golden digests of the first agent-session commit). Recorded tool waits are replaced by modelled ones: per step the number of calls, the call tokens and a duration per call by category, all from the fitted `tool_calls` block; a step's wait is the sum of its calls (serial loop) or the longest (parallel). Baselines: `serial` for the parallel-calls lever, `parallel` (what the traces recorded) for every other lever.

| Lever | Mechanism in the simulator | Source |
|---|---|---|
| Early dispatch | The tool starts when the first call is complete in the token stream; the tokens decoded afterwards (calls 2..n, and an assumed share `partial_frac` of a call's own tokens) overlap the tool | Conveyor, arXiv:2406.00059 |
| Parallel calls | A step's wait is the longest call, not the sum | LLMCompiler, arXiv:2312.04511 |
| Jump-forward | The grammar-fixed share of a call's tokens is not decoded; the tokens join the next step's prefill (a simplification: no extra pass per jump run is charged) | SGLang, arXiv:2312.07104 |
| Result handling | Chunked prefill (the existing lever, 2,048 tokens); a cap or a ratio on tool results (workload change) | |
| Tool-aware scheduling | A resumed step with parked KV jumps the queue; the adaptive KV policy uses the step's predicted wait (its category's median) instead of one global mean | InferCept, arXiv:2402.01869; Autellix, arXiv:2502.13965 (the idea; neither mechanism is reproduced) |
| Host round trip | A per-call overhead added to the wait: stop detection, host interrupt, result transfer | none: an assumption, swept over 1, 5 and 20 ms |

## Assumptions (none measured here)

The call tokens are estimated from characters (0.415 tokens per character, fitted on single-call steps); jumpable share is a character share (measured 3.7% sub-agent, 6.1% interactive; 17-21% if wrapper tokens count); the fitted durations are of the interactive class, used for both workloads (the INV-01 `agent` preset's own waits are replaced); `partial_frac` 0.5, the result cap (2,000 tokens) and ratio (0.5), the host round trip (1, 5, 20 ms), the parse-failure model and the price per device-hour (agent_metrics, agentic.py) are choices; the resume-priority and wait-hint levers act only where the KV policy parks a session (the best stack does; the bare baseline does not). Task latency is the critical path; sub-agents run concurrently. The reference seeds are 1 and 2; two seeds is a small sample and differences of one or two percent between cells are noise (the noise is visible as sign changes in the cell ranges).

# Tables (generated by `examples/tool_screen.py`)

### Each lever alone (bare baseline: paged KV, KV freed at tool waits)

Gain on the baseline named in the second column, median [min, max] over the 8 cells (2 models x 2 systems x 2 workloads), positive better.

| Lever | vs | Latency p50 | Latency p95 | Energy per task | Cost per task | Robust (all four metrics, all sensitivity points) |
|---|---|---|---|---|---|---|
| `parallel-calls` | serial | +1% [-2%, +4%] | +1% [-0%, +4%] | +0% [-0%, +2%] | +0% [-1%, +1%] | no (sign changes or under 0.5% somewhere) |
| `early-dispatch` | parallel | +0% [-1%, +2%] | +0% [-0%, +2%] | +0% [-0%, +0%] | +0% [-0%, +1%] | no (sign changes or under 0.5% somewhere) |
| `early-dispatch+partial50` | parallel | +2% [-1%, +5%] | +3% [+0%, +4%] | +1% [+0%, +2%] | +1% [-0%, +2%] | no (sign changes or under 0.5% somewhere) |
| `jump-forward` | parallel | +1% [-3%, +5%] | +1% [-0%, +1%] | +0% [+0%, +1%] | +1% [+0%, +2%] | no (sign changes or under 0.5% somewhere) |
| `jump-forward-50pct` | parallel | +3% [+1%, +15%] | +5% [+2%, +10%] | +3% [+2%, +5%] | +8% [+5%, +16%] | yes, better |
| `result-cap` | parallel | +3% [+0%, +10%] | +2% [+0%, +9%] | +3% [+1%, +10%] | +3% [+0%, +8%] | no (sign changes or under 0.5% somewhere) |
| `result-ratio` | parallel | +6% [+1%, +14%] | +6% [+3%, +26%] | +10% [+3%, +33%] | +11% [+3%, +29%] | yes, better |
| `chunked-prefill` | parallel | +2% [+0%, +6%] | +3% [+0%, +5%] | -0% [-1%, +1%] | +4% [+0%, +5%] | no (sign changes or under 0.5% somewhere) |
| `host-1ms` | parallel | -0% [-5%, +0%] | +0% [-1%, +0%] | -0% [-0%, +0%] | +0% [-0%, +1%] | no (sign changes or under 0.5% somewhere) |
| `host-5ms` | parallel | -1% [-5%, +0%] | +0% [-1%, +1%] | -0% [-0%, +0%] | -0% [-0%, +0%] | no (sign changes or under 0.5% somewhere) |
| `host-20ms` | parallel | -1% [-1%, -0%] | -0% [-2%, +1%] | -0% [-0%, +0%] | -0% [-1%, +0%] | no (sign changes or under 0.5% somewhere) |
| `system-levers` | parallel | +1% [-2%, +4%] | +1% [-0%, +1%] | +1% [+0%, +1%] | +1% [+0%, +2%] | no (sign changes or under 0.5% somewhere) |
| `system-levers+cap` | parallel | +3% [+1%, +9%] | +4% [+1%, +10%] | +3% [+1%, +10%] | +4% [+3%, +9%] | yes, better |
| `all-tool-levers` | serial | +1% [-1%, +7%] | +1% [+0%, +6%] | +1% [+0%, +2%] | +1% [+1%, +3%] | no (sign changes or under 0.5% somewhere) |

### Each lever stacked on the INV-06 best software stack (`all`)

Gain on the baseline named in the second column, median [min, max] over the 8 cells (2 models x 2 systems x 2 workloads), positive better.

| Lever | vs | Latency p50 | Latency p95 | Energy per task | Cost per task | Robust (all four metrics, all sensitivity points) |
|---|---|---|---|---|---|---|
| `parallel-calls` | serial | +2% [-2%, +3%] | +1% [+1%, +2%] | +1% [-2%, +2%] | +0% [-3%, +1%] | no (sign changes or under 0.5% somewhere) |
| `early-dispatch` | parallel | +0% [-2%, +5%] | +0% [-2%, +5%] | +0% [-2%, +1%] | -0% [-2%, +0%] | no (sign changes or under 0.5% somewhere) |
| `early-dispatch+partial50` | parallel | +4% [+1%, +10%] | +2% [+1%, +6%] | +1% [+0%, +2%] | +1% [-0%, +2%] | no (sign changes or under 0.5% somewhere) |
| `jump-forward` | parallel | +1% [+0%, +3%] | +0% [-0%, +6%] | +0% [-0%, +1%] | +2% [-1%, +3%] | no (sign changes or under 0.5% somewhere) |
| `jump-forward-50pct` | parallel | +4% [+1%, +14%] | +3% [+1%, +10%] | +4% [+1%, +9%] | +13% [+7%, +18%] | yes, better |
| `result-cap` | parallel | +1% [+0%, +8%] | +0% [+0%, +5%] | +1% [+0%, +5%] | +2% [+0%, +5%] | no (sign changes or under 0.5% somewhere) |
| `result-ratio` | parallel | +1% [+0%, +7%] | +1% [+0%, +6%] | +3% [+1%, +8%] | +7% [+2%, +16%] | no (sign changes or under 0.5% somewhere) |
| `host-1ms` | parallel | -0% [-0%, +0%] | -0% [-1%, +0%] | +0% [-1%, +0%] | +0% [-2%, +2%] | no (sign changes or under 0.5% somewhere) |
| `host-5ms` | parallel | -0% [-0%, +1%] | -0% [-1%, +0%] | +0% [-0%, +0%] | +0% [-0%, +1%] | no (sign changes or under 0.5% somewhere) |
| `host-20ms` | parallel | -0% [-1%, -0%] | -0% [-1%, +1%] | -0% [-1%, +1%] | +1% [-0%, +2%] | no (sign changes or under 0.5% somewhere) |
| `system-levers` | parallel | +2% [+0%, +13%] | +1% [+0%, +10%] | +1% [-1%, +1%] | +4% [+1%, +8%] | no (sign changes or under 0.5% somewhere) |
| `system-levers+cap` | parallel | +3% [+0%, +15%] | +2% [+0%, +11%] | +2% [+1%, +6%] | +6% [+4%, +9%] | no (sign changes or under 0.5% somewhere) |
| `all-tool-levers` | serial | +4% [+2%, +14%] | +3% [+2%, +11%] | +2% [-1%, +3%] | +3% [+2%, +8%] | no (sign changes or under 0.5% somewhere) |
| `resume-priority` | parallel | +0% [-0%, +0%] | -0% [-0%, +0%] | -0% [-0%, +0%] | -0% [-1%, +0%] | no (sign changes or under 0.5% somewhere) |
| `wait-hint` | parallel | +1% [+0%, +6%] | +1% [+0%, +6%] | +0% [-2%, +1%] | +2% [+1%, +7%] | no (sign changes or under 0.5% somewhere) |

### Latency decomposition (mean seconds per task on the critical path, mean over 8 cells and 2 seeds)

| Configuration | queue | prefill_first | model_decode | tool_call_decode | result_prefill | tool_exec | host_round_trip | total |
|---|---|---|---|---|---|---|---|---|
| `base:serial` | 87.2 | 4.5 | 195.2 | 179.7 | 100.7 | 309.2 | 0.0 | 876.5 |
| `base:parallel` | 86.8 | 4.5 | 198.3 | 181.7 | 100.7 | 300.8 | 0.0 | 872.9 |
| `base:early-dispatch` | 88.9 | 4.5 | 198.7 | 182.5 | 100.7 | 295.0 | 0.0 | 870.3 |
| `base:jump-forward` | 86.1 | 4.5 | 198.1 | 174.5 | 100.7 | 302.2 | 0.0 | 866.2 |
| `base:result-cap` | 74.1 | 4.4 | 192.5 | 176.7 | 96.3 | 302.6 | 0.0 | 846.6 |
| `base:host-5ms` | 89.0 | 4.5 | 197.3 | 180.9 | 100.7 | 301.9 | 0.2 | 874.6 |
| `base:all-tool-levers` | 87.2 | 4.5 | 200.5 | 177.1 | 100.7 | 295.6 | 0.0 | 865.6 |
| `base:system-levers+cap` | 74.6 | 4.4 | 197.5 | 173.3 | 96.3 | 295.0 | 0.0 | 841.1 |
| `all:serial` | 1.4 | 1.8 | 28.0 | 25.4 | 8.5 | 314.9 | 0.0 | 380.1 |
| `all:parallel` | 1.6 | 1.9 | 28.1 | 25.2 | 8.5 | 308.2 | 0.0 | 373.6 |
| `all:early-dispatch` | 1.7 | 1.9 | 28.1 | 25.4 | 8.6 | 306.5 | 0.0 | 372.2 |
| `all:jump-forward` | 1.6 | 1.9 | 28.0 | 24.0 | 8.4 | 308.2 | 0.0 | 372.1 |
| `all:result-cap` | 1.4 | 1.9 | 27.1 | 24.8 | 7.8 | 308.2 | 0.0 | 371.2 |
| `all:host-5ms` | 1.7 | 1.9 | 28.2 | 25.3 | 8.4 | 308.2 | 0.2 | 373.9 |
| `all:all-tool-levers` | 1.2 | 1.8 | 26.7 | 23.0 | 7.7 | 306.6 | 0.0 | 367.0 |
| `all:system-levers+cap` | 1.1 | 1.7 | 25.9 | 22.6 | 7.2 | 306.6 | 0.0 | 365.2 |

## Routing: the rung that can verify each lever best

| Lever | Best rung | How, and what to check (docs read 4 Dec 2026; the pages state no release number, so name the installed version in the run record) |
|---|---|---|
| Parallel tool calls | GPU (R1-GPU) | vLLM `--enable-auto-tool-choice --tool-call-parser <parser>`; the tool-calling page says parallel calls are not supported for Llama 3 and are supported for Llama 4, Granite and xLAM models, so the GPU check needs one of those. Measure the step wait with one call against several. The overlap of the tools themselves is the agent loop's (host code), not the server's. |
| Early dispatch / partial execution | Simulation only; host code on a GPU box | Needs the call's tokens streamed to the host and a tool that can start on a partial call (Conveyor). A streaming-response client can measure the window (first call's closing token to end of stream) on vLLM's streamed tool-call deltas; the gain needs a tool that benefits, which no rung here has. |
| Jump-forward of schema tokens | GPU for the principle, RTL for the datapath | SGLang's grammar backend is selected with `--grammar-backend {xgrammar,outlines,llguidance}` (xgrammar default); the structured-outputs page read does not mention jump-forward, so check the installed version's release notes before claiming it. vLLM constrains with `--structured-outputs-config.backend` (xgrammar or guidance) and masks logits but does not skip steps. RTL: the mask datapath and a forced-token path (token emitted without a step, KV appended by a short prefill) in the token-in, token-out engine. |
| Tool-result handling: chunked prefill | GPU (R1-GPU) | vLLM `--enable-chunked-prefill` with `--max-num-batched-tokens`; already an INV-06 lever. |
| Result cap / compression | Simulation only | A workload change: its accuracy cost needs an agent task benchmark, which none of the rungs here runs. Stated as a caveat, not modelled. |
| Resume priority | GPU only if the server exposes it | Needs a scheduler with per-session priority and a retained KV; vLLM's request `priority` field with `--scheduling-policy priority` can be driven by the client for resumed sessions (check the installed version); the park itself is not in any server measured here, so the mechanism is an engine (RTL) test. |
| Per-category wait hint for the KV policy | RTL or board (R2/R1) with the park mechanism | The hint is host-side metadata; the policy it feeds needs the park and resume mechanism, tested on the engine. |
| Host round trip | RTL (R2) for the device side, board for the link | Stop-sequence detection in the engine's output path (a comparator against the stop-token set on each sampled token) and the interrupt and result transfer over the host link: cycles from the engine simulation, link latency from the board; the per-call figure here is an assumption until then. |

Anything neither rung can test (early dispatch of partial calls, result compression, tool-aware scheduling above a real server) stays simulation only, as the table says.

## Not done

No GPU run (the harness of INV-04 is not extended to tool calls); no RTL work; no accuracy model for result shrinking; the fitted durations are of one author's interactive sessions; sub-agent and hardware-design classes are not used as workloads (the sub-agent class appears only as a statistics source). The hardware-design agent's high parallel-call share (52% of tool steps) is not run as a workload.
