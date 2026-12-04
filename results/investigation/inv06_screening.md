# Investigation INV-06: lever screening, ranking and routing

Rung R4 (the system-level simulator, `Disaggregated_Inference_Sim` e963e96, sweep of 2026-12-04): 2124 simulated runs, nothing measured on hardware. Source: `examples/screening.json` in the simulator repository, produced by `examples/screening.py`; the raw numbers are in `inv06_screening.json` beside this file.

## How to read it

- **Cells.** Twelve: Llama-3-8B and Llama-3-70B, on H100, B200 and the illustrative SRAM-heavy ASIC (`sram-asic`), under the two agent workloads (`agent`: the INV-01 realistic trace preset; `agent-measured`: INV-03's measured interactive statistics). Two colocated instances, or one prefill plus one decode instance, at 0.1 sessions/s; the sweep's own header (`agentic.py`) states the rest of the setup.
- **Gain** is the change from the baseline of the same scenario (paged KV, KV freed at every tool wait, no cache), positive better: a lower latency, energy or cost, a higher tokens/s. Each entry is `median [min, max]` over the twelve cells at the reference point.
- **Robust** means the gain is better by more than 0.5% in every one of the cells and in every one-at-a-time perturbation of an uncertain input (below): its sign holds across every range. `no (sign changes)` names the inputs across which it flips.
- **Screen, not factorial.** A full factorial over every lever, cell and input would be about 10^4 runs. The sweep is one-at-a-time and stacked at the reference point, then each lever re-run with one input moved at a time. Two inputs moved together are not measured.
- **Uncertain inputs and ranges.** Static power `idle_w` x0.5 and x2 of the preset; tool waits x0.25 and x4; shared prefix 1,000 and 32,000 tokens (trace: 6,000); sub-agent fan-out none and twice the trace's; offered load 0.03 and 0.3 sessions/s; host-link bandwidth x0.5 and x2 of PCIe Gen5 x16 (swap-using levers only); speculative acceptance 0.5 and 0.9 (0.7 assumed); parse-failure probability 0.01 and 0.2 (0.05 assumed; re-scoring of the same runs); the model size and the workload preset are the cells.
- **Assumption labels.** Parse-failure probability and the retry cap, the speculative acceptance rate, the price per device-hour, the idle-gating saving (50% of static power while a device is not executing a step, range 25% to 75%; **no source: an assumption**, this sweep exists to show how much it matters) and the SRAM ASIC itself are assumptions. Wake-up latency and gating entry thresholds are not modelled.
- **Load regime.** At the reference load several cells are saturated (queueing dominates task latency, SLO attainment is low in the `agentic.json` table). Latency gains there are queueing gains; the load axis (0.03 and 0.3 sessions/s) shows how far they move.

## Ranking and routing

Rank is by the mean of the three median gains (latency p50, energy per task, cost per successful task) at the reference point, over all twenty-odd configurations together; single levers and stacks are listed apart below, keeping that rank.

### Single levers

| Rank | Lever | Task latency p50 | Energy per task | Cost per successful task | Robust | Depends on | Most limiting input | Best rung |
|---|---|---|---|---|---|---|---|---|
| 11 | `adaptive` | +47% [+5%, +66%] | +64% [+23%, +75%] | +52% [+18%, +70%] | yes | hardware design and scheduling | tool-wait fraction | RTL or board (R2/R1) |
| 12 | `swap` | +47% [-18%, +63%] | +64% [+19%, +75%] | +48% [-21%, +64%] | no: latency not robust (sign changes); cost not robust (sign changes) | hardware design (host or off-chip link) | tool-wait fraction | RTL or board (R2/R1) |
| 13 | `prefix` | +47% [+7%, +63%] | +55% [+25%, +75%] | +46% [+16%, +73%] | yes | scheduling software | shared-prefix length | GPU (R1-GPU, INV-04 harness on vLLM) |
| 14 | `keep` | +24% [+6%, +65%] | +38% [+21%, +74%] | +38% [+19%, +70%] | no: latency not robust (sign changes) | hardware design and scheduling | shared-prefix length | RTL or board (R2/R1) |
| 16 | `spec` | +18% [+13%, +50%] | +8% [+3%, +24%] | +19% [+9%, +40%] | no: energy not robust (sign changes) | scheduling software and the draft | tool-wait fraction | GPU (R1-GPU, INV-04 harness on vLLM) |
| 17 | `kv-int4` | +11% [-3%, +46%] | +5% [+1%, +22%] | +12% [+4%, +34%] | no: latency not robust (sign changes) | hardware support for the format | offered load | simulation only |
| 18 | `kv-fp8` | +9% [+2%, +32%] | +4% [+1%, +16%] | +8% [+2%, +23%] | no: latency not robust (sign changes); energy not robust (sign changes) | hardware support for the format | tool-wait fraction | GPU (R1-GPU, INV-04 harness on vLLM) |
| 19 | `chunked` | +7% [+0%, +14%] | +1% [-1%, +3%] | +5% [+2%, +6%] | no: latency not robust (sign changes); energy not robust (sign changes); cost not robust (sign changes) | scheduling software | shared-prefix length | GPU (R1-GPU, INV-04 harness on vLLM) |
| 20 | `lm-head-last` | +0% [-3%, +4%] | +1% [-1%, +3%] | +1% [-0%, +3%] | no: latency not robust (sign changes); energy not robust (sign changes) | engine datapath (the baseline is naive) | parse-failure p | RTL or board (R2/R1) |
| 21 | `idle-gate` | +0% [+0%, +0%] | +2% [+0%, +12%] | +0% [+0%, +0%] | no: latency robust no effect; cost robust no effect | hardware design | tool-wait fraction | RTL or board (R2/R1) |
| 22 | `structured` | +0% [+0%, +7%] | -0% [-0%, +1%] | +1% [+0%, +2%] | no: latency not robust (sign changes); energy not robust (sign changes) | scheduling software and the token-mask datapath | parse-failure p | GPU (R1-GPU, INV-04 harness on vLLM) for the software lever; RTL (R2) for the mask datapath |
| 23 | `disagg` | -14% [-62%, -3%] | -8% [-20%, +1%] | -9% [-28%, +15%] | no: latency not robust (sign changes); energy not robust (sign changes); cost not robust (sign changes) | scheduling software and the interconnect | shared-prefix length | simulation only |

### Stacks

| Rank | Lever | Task latency p50 | Energy per task | Cost per successful task | Robust | Depends on | Most limiting input | Best rung |
|---|---|---|---|---|---|---|---|---|
| 1 | `all-int4` | +75% [+18%, +91%] | +77% [+37%, +87%] | +80% [+63%, +85%] | yes | scheduling software and hardware design | parse-failure p | simulation only |
| 2 | `all+idle-gate` | +73% [+17%, +90%] | +78% [+55%, +86%] | +77% [+53%, +85%] | yes | scheduling software and hardware design | parse-failure p | RTL or board (R2/R1) |
| 3 | `all` | +73% [+17%, +90%] | +76% [+37%, +86%] | +77% [+53%, +85%] | yes | scheduling software and hardware design | tool-wait fraction | RTL or board (R2/R1) |
| 4 | `disagg+prefix+kv-fp8` | +57% [+5%, +74%] | +70% [+27%, +80%] | +70% [+49%, +83%] | yes | scheduling software and hardware design | parse-failure p | simulation only |
| 5 | `prefix+adaptive+chunked+kv-fp8` | +58% [+7%, +80%] | +71% [+25%, +82%] | +64% [+24%, +76%] | yes | scheduling software and hardware design | parse-failure p | RTL or board (R2/R1) |
| 6 | `prefix+adaptive+idle-gate` | +53% [+4%, +74%] | +68% [+36%, +79%] | +52% [+14%, +73%] | yes | scheduling software and hardware design | parse-failure p | RTL or board (R2/R1) |
| 7 | `prefix+keep` | +53% [+6%, +72%] | +65% [+26%, +77%] | +54% [+20%, +75%] | yes | scheduling software and hardware design | parse-failure p | RTL or board (R2/R1) |
| 8 | `prefix+adaptive` | +53% [+4%, +74%] | +66% [+22%, +79%] | +52% [+14%, +73%] | yes | scheduling software and hardware design | shared-prefix length | RTL or board (R2/R1) |
| 9 | `prefix+adaptive+chunked` | +52% [+3%, +72%] | +66% [+22%, +79%] | +53% [+15%, +74%] | yes | scheduling software and hardware design | parse-failure p | RTL or board (R2/R1) |
| 10 | `prefix+swap` | +48% [-19%, +69%] | +66% [+22%, +79%] | +51% [-20%, +68%] | no: latency not robust (sign changes); cost not robust (sign changes) | scheduling software and hardware design | parse-failure p | RTL or board (R2/R1) |
| 15 | `disagg+prefix` | +12% [-59%, +59%] | +28% [+9%, +79%] | +46% [+20%, +81%] | no: latency not robust (sign changes); energy not robust (sign changes) | scheduling software and hardware design | shared-prefix length | simulation only |

### Concurrency (offered load x3: 0.3 against 0.1 sessions/s, baseline configuration)

Not a lever that is better or worse; a trade. Median [min, max] over the twelve cells: task latency p50 -10% [-48%, +1%]; task latency p95 -2% [-14%, -0%]; energy per task +1% [-2%, +10%]; cost per successful task +2% [+0%, +14%]; tokens/s/user -7% [-36%, -1%]; tokens/s/device +16% [-6%, +49%]. Best rung: GPU (R1-GPU, INV-04 harness on vLLM). concurrency is an axis of the harness sweep; tokens/s per GPU against latency is the first thing a real GPU shows.

### Why each lever is routed where it is

- `all-int4` (stack): **simulation only**. contains a lever no rung here can test honestly yet (int4 KV, disaggregation): simulation only
- `all+idle-gate` (stack): **RTL or board (R2/R1)**. contains idle gating, a hardware-design lever: its mechanism is measured on the engine; the rest on the GPU one lever at a time
- `all` (stack): **RTL or board (R2/R1)**. contains the tool-wait KV policy (`adaptive` or `keep`/`swap`), which no serving stack here implements: the software levers in it are verified on the GPU one at a time, the KV policy's mechanism on the engine
- `disagg+prefix+kv-fp8` (stack): **simulation only**. contains a lever no rung here can test honestly yet (int4 KV, disaggregation): simulation only
- `prefix+adaptive+chunked+kv-fp8` (stack): **RTL or board (R2/R1)**. contains the tool-wait KV policy (`adaptive` or `keep`/`swap`), which no serving stack here implements: the software levers in it are verified on the GPU one at a time, the KV policy's mechanism on the engine
- `prefix+adaptive+idle-gate` (stack): **RTL or board (R2/R1)**. contains idle gating, a hardware-design lever: its mechanism is measured on the engine; the rest on the GPU one lever at a time
- `prefix+keep` (stack): **RTL or board (R2/R1)**. contains the tool-wait KV policy (`adaptive` or `keep`/`swap`), which no serving stack here implements: the software levers in it are verified on the GPU one at a time, the KV policy's mechanism on the engine
- `prefix+adaptive` (stack): **RTL or board (R2/R1)**. contains the tool-wait KV policy (`adaptive` or `keep`/`swap`), which no serving stack here implements: the software levers in it are verified on the GPU one at a time, the KV policy's mechanism on the engine
- `prefix+adaptive+chunked` (stack): **RTL or board (R2/R1)**. contains the tool-wait KV policy (`adaptive` or `keep`/`swap`), which no serving stack here implements: the software levers in it are verified on the GPU one at a time, the KV policy's mechanism on the engine
- `prefix+swap` (stack): **RTL or board (R2/R1)**. contains the tool-wait KV policy (`adaptive` or `keep`/`swap`), which no serving stack here implements: the software levers in it are verified on the GPU one at a time, the KV policy's mechanism on the engine
- `adaptive` (tool-wait KV): **RTL or board (R2/R1)**. a per-wait choice between keep, swap and discard rests on the same park-and-resume costs; those costs are what the small engine can measure.
- `swap` (tool-wait KV): **RTL or board (R2/R1)**. the cost is the copy over the host link and the resume; a park-and-resume datapath can be timed in RTL or on a board, a datacentre GPU's PCIe path cannot be changed.
- `prefix` (prefix caching): **GPU (R1-GPU, INV-04 harness on vLLM)**. vLLM implements automatic prefix caching; the harness's `prefix_cache` configuration measures its hit rate, latency and energy on a real GPU.
- `keep` (tool-wait KV): **RTL or board (R2/R1)**. pinning a waiting session's KV needs spare capacity; no serving stack here has a pin-over-tool-wait mode to measure, so the mechanism (park and resume) is tested on the small engine, scale stays simulated.
- `disagg+prefix` (stack): **simulation only**. contains a lever no rung here can test honestly yet (int4 KV, disaggregation): simulation only
- `spec` (speculative decoding): **GPU (R1-GPU, INV-04 harness on vLLM)**. vLLM implements n-gram and draft-model speculation; the acceptance rate, the sweep's main assumption, is only measurable on real text and a real model.
- `kv-int4` (KV format): **simulation only**. no vLLM release the harness pins serves an int4 KV cache, and the tiny engine cannot show a bandwidth effect at scale.
- `kv-fp8` (KV format): **GPU (R1-GPU, INV-04 harness on vLLM)**. vLLM's fp8 KV cache runs on compute capability 8.0 or later (L4, A100, H100); T4 is skipped by the harness.
- `chunked` (chunked prefill): **GPU (R1-GPU, INV-04 harness on vLLM)**. vLLM implements chunked prefill with a token budget; the harness's `chunked_prefill` configuration measures it.
- `lm-head-last` (prefill LM head): **RTL or board (R2/R1)**. serving stacks already compute logits only where a token is sampled, so on a GPU the lever is already in the baseline; the saving is a property of an engine datapath, which the RTL engine of INV-01 measures.
- `idle-gate` (idle power): **RTL or board (R2/R1)**. clock enables and power gating through tool waits are properties of the silicon; the small engine on a board with measurable rails can give the mechanism's saving and wake cost, which is the parameter this sweep assumes.
- `structured` (structured output): **GPU (R1-GPU, INV-04 harness on vLLM) for the software lever; RTL (R2) for the mask datapath**. vLLM implements guided JSON, so its overhead is measurable on a GPU; the parse-failure rate the gain rests on is an assumption only real traffic can set, and the mask datapath's cycle cost is an RTL measurement.
- `disagg` (disaggregation): **simulation only**. the harness drives one GPU and vLLM's disaggregated prefill needs two devices and a KV connector: no rung here can test it honestly yet.
- `load-x3` (concurrency): **GPU (R1-GPU, INV-04 harness on vLLM)**. concurrency is an axis of the harness sweep; tokens/s per GPU against latency is the first thing a real GPU shows.

## Marginal value inside a stack

A lever's gain against the bare baseline overstates what it adds once another lever has removed the same work (the tool-wait KV policies and prefix caching both stop the re-computation of a session's context). Marginal gain = 1 - (1 - stack gain) / (1 - gain of the stack without the lever), per cell, then the median [min, max] over the twelve cells at the reference point.

| Lever added | To | Task latency p50 | Energy per task | Cost per successful task |
|---|---|---|---|---|
| `adaptive` | `prefix` | -1% [-8%, +35%] | +6% [-4%, +51%] | +1% [-14%, +21%] |
| `keep` | `prefix` | +2% [-4%, +25%] | +7% [+1%, +40%] | +8% [+2%, +16%] |
| `swap` | `prefix` | -13% [-61%, +29%] | +4% [-17%, +50%] | -13% [-76%, +15%] |
| `chunked` | `prefix+adaptive` | +0% [-4%, +7%] | -0% [-3%, +4%] | +1% [-0%, +5%] |
| `kv-fp8` | `prefix+adaptive+chunked` | +11% [-0%, +40%] | +9% [+2%, +27%] | +18% [+1%, +30%] |
| `spec (and fp8 KV already on)` | `prefix+adaptive+chunked+kv-fp8` | +32% [+11%, +52%] | +22% [+15%, +28%] | +37% [+32%, +46%] |
| `idle-gate` | `prefix+adaptive` | +0% [+0%, +0%] | +5% [+1%, +20%] | +0% [+0%, +0%] |
| `idle-gate` | `all` | +0% [+0%, +0%] | +8% [+2%, +30%] | +0% [+0%, +0%] |
| `prefix` | `disagg` | +28% [+2%, +69%] | +33% [+22%, +82%] | +43% [+23%, +84%] |
| `kv-fp8` | `disagg+prefix` | +23% [+5%, +70%] | +13% [+5%, +74%] | +23% [+11%, +66%] |

## Gains at the tails and in throughput

| Lever | Latency p95 | Tokens/s/user | Tokens/s/device |
|---|---|---|---|
| `all-int4` | +74% [+27%, +85%] | +815% [+240%, +1105%] | +113% [+4%, +381%] |
| `all+idle-gate` | +72% [+23%, +83%] | +610% [+222%, +866%] | +113% [+3%, +357%] |
| `all` | +72% [+23%, +83%] | +610% [+222%, +866%] | +113% [+3%, +357%] |
| `disagg+prefix+kv-fp8` | +57% [+14%, +74%] | +133% [-14%, +226%] | +76% [+4%, +168%] |
| `prefix+adaptive+chunked+kv-fp8` | +63% [+14%, +74%] | +189% [+26%, +298%] | +79% [+5%, +225%] |
| `prefix+adaptive+idle-gate` | +51% [+11%, +71%] | +108% [+17%, +218%] | +59% [-1%, +155%] |
| `prefix+keep` | +52% [+15%, +73%] | +119% [+17%, +230%] | +66% [+5%, +173%] |
| `prefix+adaptive` | +51% [+11%, +71%] | +108% [+17%, +218%] | +59% [-1%, +155%] |
| `prefix+adaptive+chunked` | +51% [+12%, +71%] | +109% [+16%, +215%] | +58% [-1%, +164%] |
| `prefix+swap` | +49% [-15%, +67%] | +81% [-31%, +153%] | +53% [-8%, +126%] |
| `adaptive` | +50% [+17%, +69%] | +111% [+16%, +219%] | +55% [+3%, +113%] |
| `swap` | +46% [-14%, +63%] | +93% [-31%, +146%] | +52% [-9%, +92%] |
| `prefix` | +49% [+17%, +73%] | +95% [+19%, +224%] | +34% [+3%, +97%] |
| `keep` | +35% [+14%, +68%] | +70% [+16%, +223%] | +14% [-11%, +89%] |
| `disagg+prefix` | +20% [-28%, +69%] | +37% [-48%, +257%] | +10% [-24%, +94%] |
| `spec` | +16% [+8%, +39%] | +43% [+25%, +260%] | +14% [-8%, +41%] |
| `kv-int4` | +11% [+3%, +33%] | +24% [-11%, +188%] | +9% [+0%, +41%] |
| `kv-fp8` | +8% [-0%, +27%] | +13% [-18%, +87%] | +8% [+0%, +26%] |
| `chunked` | +4% [+1%, +8%] | +6% [+1%, +15%] | +3% [-1%, +14%] |
| `lm-head-last` | +1% [-1%, +3%] | +2% [-3%, +6%] | -0% [-2%, +5%] |
| `idle-gate` | +0% [+0%, +0%] | +0% [+0%, +0%] | +0% [+0%, +0%] |
| `structured` | +1% [+0%, +2%] | n/a | n/a |
| `disagg` | -24% [-40%, -2%] | +178% [-49%, +326%] | -5% [-32%, +8%] |

## Sensitivity: how far each gain moves

The median over the twelve cells of the largest change in a lever's gain (percentage points of the baseline) when one input is moved across its range, for energy per task. The largest per lever is the input that most limits confidence in that number.

| Lever | idle_w | tool-wait fraction | shared-prefix length | sub-agent fan-out | offered load | host-link bandwidth | speculative acceptance | parse-failure p |
|---|---|---|---|---|---|---|---|---|
| `all-int4` | - | - | - | - | - | - | - | 0.3 |
| `all+idle-gate` | - | - | - | - | - | - | - | 0.2 |
| `all` | 3.1 | 11.5 | 9.6 | 3.5 | 6.9 | 0.6 | 2.7 | 0.2 |
| `disagg+prefix+kv-fp8` | - | - | - | - | - | - | - | 0.3 |
| `prefix+adaptive+chunked+kv-fp8` | - | - | - | - | - | - | - | 0.4 |
| `prefix+adaptive+idle-gate` | - | - | - | - | - | - | - | 0.3 |
| `prefix+keep` | - | - | - | - | - | - | - | 0.5 |
| `prefix+adaptive` | 4.9 | 11.5 | 11.8 | 6.7 | 7.0 | 0.6 | - | 0.4 |
| `prefix+adaptive+chunked` | - | - | - | - | - | - | - | 0.6 |
| `prefix+swap` | - | - | - | - | - | - | - | 0.4 |
| `adaptive` | 5.0 | 12.6 | 10.3 | 5.2 | 6.4 | 0.6 | - | 0.4 |
| `swap` | 5.2 | 9.8 | 8.9 | 6.3 | 5.7 | 1.3 | - | 0.4 |
| `prefix` | 4.1 | 12.0 | 13.0 | 7.0 | 9.3 | - | - | 0.5 |
| `keep` | 7.2 | 12.9 | 15.3 | 8.7 | 8.9 | - | - | 0.6 |
| `disagg+prefix` | 6.8 | 9.7 | 10.8 | 7.1 | 8.3 | - | - | 0.3 |
| `spec` | 2.9 | 1.8 | 3.5 | 2.7 | 2.5 | - | 3.8 | 0.7 |
| `kv-int4` | 1.4 | 2.1 | 1.6 | 1.4 | 2.1 | - | - | 0.5 |
| `kv-fp8` | 1.7 | 2.2 | 1.1 | 1.4 | 1.8 | - | - | 0.3 |
| `chunked` | 2.3 | 1.0 | 1.3 | 0.8 | 1.3 | - | - | 0.2 |
| `lm-head-last` | - | - | - | - | - | - | - | 0.1 |
| `idle-gate` | 1.4 | 3.7 | 0.7 | 1.7 | 0.4 | - | - | 0.0 |
| `structured` | 0.1 | 0.2 | 0.1 | 0.2 | 0.0 | - | - | 2.8 |
| `disagg` | 2.0 | 3.0 | 6.5 | 3.9 | 4.9 | - | - | 0.5 |

## Energy-per-task gain by system, at the reference point

A gain that differs a lot between systems depends on the hardware design, one that does not is mostly software.

| Lever | h100 | b200 | sram-asic |
|---|---|---|---|
| `all-int4` | +84% | +79% | +49% |
| `all+idle-gate` | +85% | +80% | +61% |
| `all` | +84% | +79% | +47% |
| `disagg+prefix+kv-fp8` | +76% | +72% | +36% |
| `prefix+adaptive+chunked+kv-fp8` | +78% | +72% | +36% |
| `prefix+adaptive+idle-gate` | +75% | +70% | +38% |
| `prefix+keep` | +72% | +69% | +32% |
| `prefix+adaptive` | +74% | +69% | +28% |
| `prefix+adaptive+chunked` | +74% | +69% | +29% |
| `prefix+swap` | +73% | +68% | +24% |
| `adaptive` | +71% | +67% | +29% |
| `swap` | +70% | +66% | +26% |
| `prefix` | +62% | +63% | +29% |
| `keep` | +44% | +58% | +29% |
| `disagg+prefix` | +43% | +59% | +24% |
| `spec` | +7% | +7% | +13% |
| `kv-int4` | +6% | +5% | +5% |
| `kv-fp8` | +6% | +3% | +4% |
| `chunked` | +1% | +1% | -0% |
| `lm-head-last` | +1% | +2% | +1% |
| `idle-gate` | +1% | +1% | +9% |
| `structured` | -0% | -0% | +0% |
| `disagg` | -11% | -12% | -0% |

## Top hardware candidates

Single levers whose gain depends on the hardware design and whose best rung is RTL or board, in rank order (the generated list; the reading of it is in the INV-06 report and `docs/investigation.md`):

1. `adaptive`: energy per task +64% [+23%, +75%], latency p50 +47% [+5%, +66%], cost +52% [+18%, +70%]; robust: yes; most limiting input: tool-wait fraction.
2. `swap`: energy per task +64% [+19%, +75%], latency p50 +47% [-18%, +63%], cost +48% [-21%, +64%]; robust: no; most limiting input: tool-wait fraction.
3. `keep`: energy per task +38% [+21%, +74%], latency p50 +24% [+6%, +65%], cost +38% [+19%, +70%]; robust: no; most limiting input: shared-prefix length.
4. `lm-head-last`: energy per task +1% [-1%, +3%], latency p50 +0% [-3%, +4%], cost +1% [-0%, +3%]; robust: no; most limiting input: parse-failure p.
5. `idle-gate`: energy per task +2% [+0%, +12%], latency p50 +0% [+0%, +0%], cost +0% [+0%, +0%]; robust: no; most limiting input: tool-wait fraction.

Reading of the list. The three tool-wait KV levers head it because the baseline frees the KV at every wait and has no cache; once a prefix cache exists the adaptive policy adds a median +6% of energy per task (range -4% to +51%) and keep +7%, so park and resume is a smaller candidate than its rank suggests and mostly a candidate where device memory is short (swap is worse than discarding on the SRAM ASIC). Idle gating is never worse than the baseline; its energy-per-task gain at 50% saved is +1% on H100, +1% on B200 and +9% on the SRAM ASIC at the reference point, scaling with the tool-wait fraction, and it rests on an assumed saving the engine can measure. The report's three hardware candidates, in order: idle power through tool waits, KV park and resume, the token-mask datapath (small at system level, a few per cent at most; its cycle cost is what R2 adds).

## GPU verification set

Levers a serving stack implements, to be checked on a real GPU through the INV-04 harness (predictions in `inv06_gpu_predictions.json`, written first): `prefix`, `spec`, `kv-fp8`, `chunked`, `structured`, `load-x3`.
