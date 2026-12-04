# INV-02: the levers at system scale (R4)

Rung R4 of the ladder: agent sessions in [Disaggregated_Inference_Sim](https://github.com/BrendanJamesLynskey/Disaggregated_Inference_Sim), a SimPy discrete-event simulator of LLM serving with a roofline cost model, at commit `1c9d3f3` (the sweep itself ran on `d8da1fa`; results are in `inv02_agentic.json`, 2026-12-04). Everything on this page is **modelled**, not measured on hardware: the devices are datasheet-based rooflines (H100, B200) and an illustrative SRAM-heavy chip, and each number is one simulated run with one seed.

## Method

Simulator commit `d8da1fa`, 2026-12-04, seed 1. Two colocated instances (or one prefill and one decode instance for the disaggregated rows) of one model on one system; devices per instance llama3-8b on h100: 1, llama3-8b on b200: 1, llama3-8b on sram-asic: 8, llama3-70b on h100: 4, llama3-70b on b200: 2, llama3-70b on sram-asic: 64. Offered load for the lever tables: 0.1 sessions per second, 16 sessions of the `agent` preset and 24 of `agent-measured` per run. Every number is one simulated run (one seed), so differences of a few percent are noise. Illustrative: the SRAM-heavy ASIC and every price (per device-hour: h100 $3.00, b200 $5.00, sram-asic $2.00); an assumption: the parse-failure probability (0.05, retries up to 3) and the speculative acceptance rate (0.7).

The workload is INV-01's `realistic` trace preset (`agent`: assumed lengths, waits and fan-out; the step count from Manus's "about 50 tool calls per task") and the same generator driven by INV-03's measured statistics (`agent-measured`: one author's sessions on one provider). A step is one request; a tool wait holds no request; a sub-agent shares its parent's prefix and the parent's next step joins it. The per-task metrics are the critical path's model, queue and tool time, steps and tokens per task, energy per task (dynamic, plus the cluster's static power shared by task latency so that waits cost energy) and cost per successful task (retries under an assumed parse-failure probability, which a structured output removes). The SRAM-heavy chip's derivation, with its CACTI runs, is in the simulator's results.md section 29 and `inv02_cacti_1MiB_22nm_bus512.*`.

## Three findings

1. **Keeping a session's KV between calls is worth more than every other lever; what is done with it during a tool wait matters little once a prefix cache exists.** On an H100 serving Llama-3-8B (preset `agent`, 0.1 sessions per second), prefix caching alone changes the median task latency by -48% and the cost per successful task by -66%; the best lever that is not a form of KV reuse, speculative decoding, gives -19% and -9%. All levers stacked: -63% and -81%. With a prefix cache, keeping, swapping and the adaptive policy differ by 7 points of latency (-49%, -42%, -47%); without one, pinning the KV across waits alone reaches -48%, the same as the cache: park-and-resume is a session-private prefix cache. Disaggregation without a prefix cache in the prefill pool is +14% (worse) on the same devices. *Method: Disaggregated_Inference_Sim, two instances of one H100, 16 sessions per run, one seed, so differences of a few points are noise. Caveat: the `agent` trace is INV-01's assumed workload (tool-call-heavy, 50 steps, assumed lengths and waits); the cache is an LRU in device memory with no cost model beyond its memory.*

2. **Which KV policy wins depends on how long the contexts are: on the measured trace keeping collapses and swapping wins.** On the assumed trace, pinning the KV across waits (-48%) beats swapping it to host memory (-43%) for Llama-3-8B on an H100. On the measured trace (contexts of tens of thousands of tokens from the first call), pinning gives only -20% while swapping gives -51%, the adaptive policy -48% and the prefix cache -45%. On Llama-3-70B and four H100s, 171 of 289 kept contexts were dropped to make room, so most resumes recomputed: keep -22%, swap -62%, adaptive -65%. *Method: the same simulator and levers, only the trace changes. Caveat: the measured trace is one author's sessions on one provider; the adaptive policy is a simplification of InferCept's cost model (it keeps while device memory looks free and moves a kept context to host memory when room runs out), and host memory is assumed unlimited.*

3. **The SRAM-heavy chip is several times faster per user and still costs more per task, because the agent spends most of its time waiting.** For Llama-3-8B with every lever on, the illustrative SRAM ASIC decodes at 899 tokens/s/user against 219 on the H100 (4.1x) and cuts the model time on a task's critical path from 64 s to 16 s, but the task's median latency only goes from 185 s to 142 s because 127 s of it is tool waiting, and the cost per successful task is 2.2x (0.160 against 0.071 dollars) and the energy 2.1x (35 against 17 kJ), 89% of it static power of 16 chips that mostly wait. Per device it delivers 53 tokens/s against 404. Where waits are short (the measured trace) its latency edge is larger (40 s against 93 s) and the cost is still 2.3x. *Caveat: the chip is a stated-rule illustration, not a product: its 60 W static power is the least certain number (CACTI's leakage spans 0.25 mW to 296 mW per MiB), the device count (8 chips against 1 GPU per instance) and the $2 per device-hour price are assumptions, and 'cost' charges only the device-seconds a task uses. A real deployment would share idle chips between more sessions, which this load does not.*

## Lever table at R4

Change from the baseline (paged KV, KV freed at every tool wait, no prefix cache), same offered load. Each lever is one change; the lower rows stack them. The full per-system tables (p50, p95, p99, the model / queue / tool split, steps, tokens, energy, cost, tokens/s/user and /device) are in the simulator's [results.md section 29](https://github.com/BrendanJamesLynskey/Disaggregated_Inference_Sim/blob/main/examples/results.md) and in `inv02_agentic.json`.

**Task latency p50, `agent`:**

| Lever | llama3-8b H100-SXM | llama3-8b B200 | llama3-8b SRAM-ASIC (illustrative) | llama3-70b H100-SXM | llama3-70b B200 | llama3-70b SRAM-ASIC (illustrative) |
|---|---|---|---|---|---|---|
| Prefix caching | -48% | -27% | -7% | -61% | -61% | -7% |
| Keep KV pinned over tool waits | -48% | -26% | -6% | -60% | -61% | -7% |
| Swap KV to host over tool waits | -43% | -21% | -0% | -52% | -52% | +7% |
| Adaptive per wait (InferCept-style) | -46% | -25% | -5% | -59% | -60% | -7% |
| Chunked prefill, 2,048-token budget | -6% | -3% | -0% | -6% | -10% | -1% |
| Speculative, MTP head, gamma 3, alpha 0.7 | -19% | -15% | -14% | -17% | -18% | -13% |
| FP8 KV cache | -8% | -4% | -3% | -5% | -5% | -2% |
| INT4 KV cache | -9% | -7% | -6% | +3% | -11% | -2% |
| Skip the LM head on prompt tokens (the engine lever of INV-01) | -3% | -2% | +0% | +0% | +2% | -0% |
| Disaggregated 1P1D (same devices) | +14% | +3% | +4% | +33% | +29% | +4% |
| Prefix cache + keep | -49% | -27% | -6% | -62% | -62% | -7% |
| Prefix cache + swap | -42% | -22% | -1% | -53% | -54% | +7% |
| Prefix cache + adaptive | -47% | -25% | -4% | -62% | -61% | -7% |
| + chunked prefill | -45% | -25% | -3% | -62% | -62% | -7% |
| + FP8 KV | -52% | -29% | -8% | -65% | -64% | -7% |
| + speculative (all levers) | -63% | -38% | -19% | -76% | -75% | -17% |
| All levers, INT4 KV | -64% | -39% | -20% | -77% | -76% | -18% |
| Disaggregated + prefix cache | -40% | -23% | +1% | -59% | -59% | +1% |
| Disaggregated + prefix cache + FP8 KV | -51% | -28% | -7% | -64% | -63% | -5% |

**Cost per successful task, `agent`:**

| Lever | llama3-8b H100-SXM | llama3-8b B200 | llama3-8b SRAM-ASIC (illustrative) | llama3-70b H100-SXM | llama3-70b B200 | llama3-70b SRAM-ASIC (illustrative) |
|---|---|---|---|---|---|---|
| Prefix caching | -66% | -59% | -32% | -73% | -73% | -32% |
| Keep KV pinned over tool waits | -62% | -58% | -33% | -68% | -70% | -35% |
| Swap KV to host over tool waits | -60% | -49% | -13% | -64% | -63% | +21% |
| Adaptive per wait (InferCept-style) | -61% | -57% | -28% | -70% | -70% | -35% |
| Chunked prefill, 2,048-token budget | -5% | -4% | -4% | -4% | -4% | -2% |
| Speculative, MTP head, gamma 3, alpha 0.7 | -9% | -11% | -32% | -10% | -10% | -32% |
| FP8 KV cache | -7% | -6% | -14% | -2% | -3% | -5% |
| INT4 KV cache | -10% | -9% | -21% | -4% | -4% | -8% |
| Skip the LM head on prompt tokens (the engine lever of INV-01) | -3% | -2% | -1% | -0% | -1% | -1% |
| Disaggregated 1P1D (same devices) | +13% | +9% | -7% | +21% | +20% | -4% |
| Prefix cache + keep | -67% | -63% | -34% | -75% | -75% | -37% |
| Prefix cache + swap | -63% | -52% | -15% | -68% | -67% | +20% |
| Prefix cache + adaptive | -63% | -56% | -22% | -73% | -73% | -25% |
| + chunked prefill | -64% | -56% | -22% | -73% | -74% | -27% |
| + FP8 KV | -71% | -63% | -42% | -76% | -74% | -30% |
| + speculative (all levers) | -81% | -77% | -66% | -85% | -84% | -54% |
| All levers, INT4 KV | -83% | -79% | -73% | -85% | -85% | -63% |
| Disaggregated + prefix cache | -74% | -70% | -46% | -81% | -81% | -45% |
| Disaggregated + prefix cache + FP8 KV | -80% | -74% | -58% | -83% | -83% | -53% |

**Energy per task p50, `agent`:**

| Lever | llama3-8b H100-SXM | llama3-8b B200 | llama3-8b SRAM-ASIC (illustrative) | llama3-70b H100-SXM | llama3-70b B200 | llama3-70b SRAM-ASIC (illustrative) |
|---|---|---|---|---|---|---|
| Prefix caching | -67% | -53% | -25% | -75% | -72% | -25% |
| Keep KV pinned over tool waits | -67% | -53% | -25% | -74% | -71% | -25% |
| Swap KV to host over tool waits | -65% | -54% | -24% | -73% | -70% | -19% |
| Adaptive per wait (InferCept-style) | -66% | -53% | -23% | -74% | -71% | -25% |
| Chunked prefill, 2,048-token budget | +1% | +1% | +1% | -0% | -1% | +1% |
| Speculative, MTP head, gamma 3, alpha 0.7 | -3% | -6% | -11% | -6% | -8% | -12% |
| FP8 KV cache | -4% | -3% | -4% | -1% | -2% | -2% |
| INT4 KV cache | -4% | -4% | -5% | -1% | -3% | -2% |
| Skip the LM head on prompt tokens (the engine lever of INV-01) | -3% | -3% | -1% | -1% | -0% | -1% |
| Disaggregated 1P1D (same devices) | +9% | -0% | -0% | +16% | +18% | +1% |
| Prefix cache + keep | -69% | -55% | -26% | -77% | -74% | -26% |
| Prefix cache + swap | -69% | -56% | -23% | -76% | -73% | -22% |
| Prefix cache + adaptive | -69% | -55% | -24% | -77% | -74% | -22% |
| + chunked prefill | -68% | -55% | -24% | -77% | -74% | -22% |
| + FP8 KV | -71% | -58% | -29% | -78% | -74% | -25% |
| + speculative (all levers) | -77% | -67% | -39% | -84% | -81% | -37% |
| All levers, INT4 KV | -77% | -67% | -41% | -84% | -81% | -37% |
| Disaggregated + prefix cache | -71% | -59% | -25% | -79% | -77% | -24% |
| Disaggregated + prefix cache + FP8 KV | -74% | -61% | -30% | -80% | -78% | -27% |

**Task latency p50, `agent-measured`:**

| Lever | llama3-8b H100-SXM | llama3-8b B200 | llama3-8b SRAM-ASIC (illustrative) | llama3-70b H100-SXM | llama3-70b B200 | llama3-70b SRAM-ASIC (illustrative) |
|---|---|---|---|---|---|---|
| Prefix caching | -45% | -62% | -24% | -56% | -63% | -26% |
| Keep KV pinned over tool waits | -20% | -65% | -22% | -22% | -36% | -23% |
| Swap KV to host over tool waits | -51% | -54% | -4% | -62% | -63% | +18% |
| Adaptive per wait (InferCept-style) | -48% | -60% | -20% | -65% | -66% | -26% |
| Chunked prefill, 2,048-token budget | -11% | -8% | -9% | -14% | -8% | -5% |
| Speculative, MTP head, gamma 3, alpha 0.7 | -23% | -37% | -50% | -22% | -15% | -39% |
| FP8 KV cache | -19% | -23% | -32% | -19% | -9% | -16% |
| INT4 KV cache | -26% | -31% | -46% | -21% | -10% | -20% |
| Skip the LM head on prompt tokens (the engine lever of INV-01) | +3% | -4% | -2% | -2% | +2% | +0% |
| Disaggregated 1P1D (same devices) | +15% | +10% | +62% | +30% | +45% | +8% |
| Prefix cache + keep | -57% | -63% | -30% | -66% | -72% | -23% |
| Prefix cache + swap | -58% | -55% | -8% | -69% | -65% | +19% |
| Prefix cache + adaptive | -58% | -61% | -18% | -72% | -74% | -20% |
| + chunked prefill | -58% | -61% | -19% | -72% | -72% | -26% |
| + FP8 KV | -75% | -72% | -49% | -80% | -78% | -32% |
| + speculative (all levers) | -88% | -83% | -70% | -90% | -88% | -52% |
| All levers, INT4 KV | -90% | -84% | -74% | -91% | -90% | -55% |
| Disaggregated + prefix cache | -12% | -35% | +59% | -11% | -10% | +3% |
| Disaggregated + prefix cache + FP8 KV | -63% | -66% | -28% | -74% | -74% | -25% |

**Cost per successful task, `agent-measured`:**

| Lever | llama3-8b H100-SXM | llama3-8b B200 | llama3-8b SRAM-ASIC (illustrative) | llama3-70b H100-SXM | llama3-70b B200 | llama3-70b SRAM-ASIC (illustrative) |
|---|---|---|---|---|---|---|
| Prefix caching | -41% | -43% | -18% | -49% | -55% | -16% |
| Keep KV pinned over tool waits | -21% | -45% | -19% | -26% | -41% | -23% |
| Swap KV to host over tool waits | -47% | -40% | -10% | -53% | -54% | +4% |
| Adaptive per wait (InferCept-style) | -47% | -44% | -18% | -57% | -57% | -21% |
| Chunked prefill, 2,048-token budget | -5% | -5% | -6% | -5% | -5% | -2% |
| Speculative, MTP head, gamma 3, alpha 0.7 | -21% | -20% | -40% | -18% | -17% | -36% |
| FP8 KV cache | -17% | -14% | -23% | -10% | -8% | -9% |
| INT4 KV cache | -24% | -20% | -34% | -13% | -11% | -14% |
| Skip the LM head on prompt tokens (the engine lever of INV-01) | -1% | -2% | -0% | -0% | -1% | +0% |
| Disaggregated 1P1D (same devices) | +8% | +9% | -9% | +25% | +28% | -15% |
| Prefix cache + keep | -50% | -46% | -20% | -57% | -62% | -23% |
| Prefix cache + swap | -49% | -39% | -10% | -57% | -59% | +4% |
| Prefix cache + adaptive | -49% | -43% | -14% | -60% | -60% | -17% |
| + chunked prefill | -50% | -43% | -15% | -61% | -62% | -17% |
| + FP8 KV | -65% | -55% | -38% | -68% | -70% | -24% |
| + speculative (all levers) | -78% | -69% | -67% | -81% | -80% | -53% |
| All levers, INT4 KV | -80% | -74% | -73% | -82% | -81% | -64% |
| Disaggregated + prefix cache | -24% | -53% | -30% | -20% | -28% | -41% |
| Disaggregated + prefix cache + FP8 KV | -69% | -65% | -54% | -72% | -72% | -49% |

**Energy per task p50, `agent-measured`:**

| Lever | llama3-8b H100-SXM | llama3-8b B200 | llama3-8b SRAM-ASIC (illustrative) | llama3-70b H100-SXM | llama3-70b B200 | llama3-70b SRAM-ASIC (illustrative) |
|---|---|---|---|---|---|---|
| Prefix caching | -52% | -59% | -32% | -57% | -66% | -37% |
| Keep KV pinned over tool waits | -22% | -63% | -34% | -21% | -39% | -38% |
| Swap KV to host over tool waits | -67% | -62% | -29% | -75% | -74% | -27% |
| Adaptive per wait (InferCept-style) | -68% | -62% | -34% | -75% | -75% | -40% |
| Chunked prefill, 2,048-token budget | -2% | -1% | -3% | -3% | -1% | +0% |
| Speculative, MTP head, gamma 3, alpha 0.7 | -8% | -11% | -24% | -8% | -7% | -13% |
| FP8 KV cache | -10% | -9% | -16% | -8% | -4% | -3% |
| INT4 KV cache | -13% | -13% | -22% | -8% | -6% | -4% |
| Skip the LM head on prompt tokens (the engine lever of INV-01) | +1% | -3% | -1% | -1% | -0% | -1% |
| Disaggregated 1P1D (same devices) | +7% | +6% | +17% | +14% | +20% | -1% |
| Prefix cache + keep | -66% | -64% | -38% | -74% | -77% | -39% |
| Prefix cache + swap | -70% | -63% | -31% | -79% | -77% | -26% |
| Prefix cache + adaptive | -70% | -64% | -33% | -79% | -77% | -36% |
| + chunked prefill | -70% | -63% | -34% | -79% | -77% | -38% |
| + FP8 KV | -78% | -70% | -50% | -82% | -79% | -44% |
| + speculative (all levers) | -83% | -76% | -64% | -86% | -85% | -55% |
| All levers, INT4 KV | -84% | -77% | -67% | -87% | -85% | -57% |
| Disaggregated + prefix cache | -16% | -58% | -9% | -14% | -22% | -31% |
| Disaggregated + prefix cache + FP8 KV | -73% | -67% | -41% | -78% | -77% | -42% |

**Structured output** (all steps masked: no parse failures; the lever only removes retries at an assumed failure probability of 0.05):

| Model | System | Structured output off: cost per successful task | on (every step masked) | Change | Success rate off -> on | Latency p50 off -> on |
|---|---|---|---|---|---|---|
| llama3-8b | H100-SXM | $0.071 | $0.070 | -2% | 100% -> 100% | 185 -> 183 s |
| llama3-8b | B200 | $0.067 | $0.066 | -2% | 100% -> 100% | 152 -> 151 s |
| llama3-8b | SRAM-ASIC (illustrative) | $0.160 | $0.157 | -2% | 100% -> 100% | 142 -> 142 s |
| llama3-70b | H100-SXM | $0.383 | $0.374 | -2% | 100% -> 100% | 226 -> 223 s |
| llama3-70b | B200 | $0.284 | $0.278 | -2% | 100% -> 100% | 209 -> 207 s |
| llama3-70b | SRAM-ASIC (illustrative) | $1.444 | $1.415 | -2% | 100% -> 100% | 144 -> 143 s |

**The assumed and the measured trace side by side** (how much a conclusion depends on the numbers):

| Lever (model, system) | Change in task latency p50: assumed trace | measured trace | Change in cost per successful task: assumed | measured |
|---|---|---|---|---|
| Prefix caching (llama3-8b, h100) | -48% | -45% | -66% | -41% |
| Prefix caching (llama3-8b, sram-asic) | -7% | -24% | -32% | -18% |
| Prefix caching (llama3-70b, h100) | -61% | -56% | -73% | -49% |
| Keep KV pinned over tool waits (llama3-8b, h100) | -48% | -20% | -62% | -21% |
| Keep KV pinned over tool waits (llama3-8b, sram-asic) | -6% | -22% | -33% | -19% |
| Keep KV pinned over tool waits (llama3-70b, h100) | -60% | -22% | -68% | -26% |
| Swap KV to host over tool waits (llama3-8b, h100) | -43% | -51% | -60% | -47% |
| Swap KV to host over tool waits (llama3-8b, sram-asic) | -0% | -4% | -13% | -10% |
| Swap KV to host over tool waits (llama3-70b, h100) | -52% | -62% | -64% | -53% |
| Adaptive per wait (InferCept-style) (llama3-8b, h100) | -46% | -48% | -61% | -47% |
| Adaptive per wait (InferCept-style) (llama3-8b, sram-asic) | -5% | -20% | -28% | -18% |
| Adaptive per wait (InferCept-style) (llama3-70b, h100) | -59% | -65% | -70% | -57% |
| Prefix cache + adaptive (llama3-8b, h100) | -47% | -58% | -63% | -49% |
| Prefix cache + adaptive (llama3-8b, sram-asic) | -4% | -18% | -22% | -14% |
| Prefix cache + adaptive (llama3-70b, h100) | -62% | -72% | -73% | -60% |
| Chunked prefill, 2,048-token budget (llama3-8b, h100) | -6% | -11% | -5% | -5% |
| Chunked prefill, 2,048-token budget (llama3-8b, sram-asic) | -0% | -9% | -4% | -6% |
| Chunked prefill, 2,048-token budget (llama3-70b, h100) | -6% | -14% | -4% | -5% |
| Speculative, MTP head, gamma 3, alpha 0.7 (llama3-8b, h100) | -19% | -23% | -9% | -21% |
| Speculative, MTP head, gamma 3, alpha 0.7 (llama3-8b, sram-asic) | -14% | -50% | -32% | -40% |
| Speculative, MTP head, gamma 3, alpha 0.7 (llama3-70b, h100) | -17% | -22% | -10% | -18% |
| FP8 KV cache (llama3-8b, h100) | -8% | -19% | -7% | -17% |
| FP8 KV cache (llama3-8b, sram-asic) | -3% | -32% | -14% | -23% |
| FP8 KV cache (llama3-70b, h100) | -5% | -19% | -2% | -10% |
| Disaggregated 1P1D (same devices) (llama3-8b, h100) | +14% | +15% | +13% | +8% |
| Disaggregated 1P1D (same devices) (llama3-8b, sram-asic) | +4% | +62% | -7% | -9% |
| Disaggregated 1P1D (same devices) (llama3-70b, h100) | +33% | +30% | +21% | +25% |
| + speculative (all levers) (llama3-8b, h100) | -63% | -88% | -81% | -78% |
| + speculative (all levers) (llama3-8b, sram-asic) | -19% | -70% | -66% | -67% |
| + speculative (all levers) (llama3-70b, h100) | -76% | -90% | -85% | -81% |

![Lever effects, assumed trace](inv02_levers_agent.png)

![Lever effects, measured trace](inv02_levers_agent-measured.png)

## Interactivity against throughput

Tokens/s/user (the median over model calls of 1/TPOT) against tokens/s/device, one curve per lever stack, one point per offered load (0.01 to 1 sessions per second; the points carry each run's mean concurrent sessions, 0.7 to 57). Rings mark each panel's Pareto frontier. In every panel the all-levers stack is the frontier: stacking the levers moves the whole curve outward instead of trading one axis for the other, and the baseline is never on it.

| Model | Preset | System | Frontier points (lever @ sessions/s -> tokens/s/user, tokens/s/device) |
|---|---|---|---|
| llama3-8b | agent | H100-SXM | all @ 0.01 -> 268, 201; all @ 0.03 -> 215, 413; all @ 0.1 -> 158, 834; all @ 0.3 -> 152, 1020; all @ 1 -> 146, 1385 |
| llama3-8b | agent | B200 | all @ 0.01 -> 619, 111; all @ 0.03 -> 569, 464; all @ 0.1 -> 464, 1061; all @ 0.3 -> 448, 1274; all @ 1 -> 445, 1957 |
| llama3-8b | agent | SRAM-ASIC (illustrative) | all @ 0.01 -> 1048, 14; all @ 0.03 -> 964, 61; all @ 0.1 -> 759, 143; all @ 0.3 -> 721, 160; all @ 1 -> 709, 256 |
| llama3-8b | agent-measured | H100-SXM | all @ 0.01 -> 251, 60; all @ 0.03 -> 224, 176; all @ 0.1 -> 122, 486; all @ 0.3 -> 58, 563 |
| llama3-8b | agent-measured | B200 | all @ 0.01 -> 564, 54; all @ 0.03 -> 540, 141; all @ 0.1 -> 436, 592; all @ 0.3 -> 257, 1094; all @ 1 -> 169, 1689 |
| llama3-8b | agent-measured | SRAM-ASIC (illustrative) | all @ 0.01 -> 858, 7; all @ 0.03 -> 819, 18; all @ 0.1 -> 654, 78; all @ 0.3 -> 428, 142; all @ 1 -> 235, 263 |
| llama3-70b | agent | H100-SXM | all @ 0.01 -> 158, 43; all @ 0.03 -> 136, 108; all @ 0.1 -> 121, 194; all @ 0.3 -> 119, 230; all @ 1 -> 117, 308 |
| llama3-70b | agent | B200 | all @ 0.01 -> 188, 113; all @ 0.03 -> 166, 213; all @ 0.1 -> 149, 419; all @ 0.3 -> 146, 495; all @ 1 -> 144, 632 |
| llama3-70b | agent | SRAM-ASIC (illustrative) | all @ 0.01 -> 1037, 2; all @ 0.03 -> 1007, 8; all @ 0.1 -> 953, 18; all @ 1 -> 951, 33 |
| llama3-70b | agent-measured | H100-SXM | all @ 0.01 -> 157, 60; all @ 0.1 -> 98, 99; all @ 0.3 -> 58, 113 |
| llama3-70b | agent-measured | B200 | all @ 0.01 -> 186, 140; all @ 0.1 -> 129, 278; all @ 0.3 -> 82, 315 |
| llama3-70b | agent-measured | SRAM-ASIC (illustrative) | all @ 0.01 -> 976, 1; all @ 0.03 -> 955, 2; all @ 0.1 -> 905, 10; all @ 0.3 -> 814, 26; all @ 1 -> 658, 47 |

![Interactivity against throughput, llama3-8b, agent](inv02_pareto_llama3-8b_agent.png)

![Interactivity against throughput, llama3-8b, agent-measured](inv02_pareto_llama3-8b_agent-measured.png)

![Interactivity against throughput, llama3-70b, agent](inv02_pareto_llama3-70b_agent.png)

![Interactivity against throughput, llama3-70b, agent-measured](inv02_pareto_llama3-70b_agent-measured.png)

## Trends

**Tool-wait fraction.** The trace's tool waits scaled by 0.25 to 4. Task latency grows with the wait on every system, and cost per successful task grows more slowly (the work is the same; only the time a task occupies the cluster's static power grows). The SRAM chip's latency advantage over the H100 holds across the range, while its cost per task stays above the H100's at every point: it pays the same static power over a longer task on 8 or 64 chips.

![Trend with tool wait](inv02_trend_toolwait.png)

**Shared-prefix length.** The system prompt and tool definitions from 1,000 to 48,000 tokens. With a prefix cache the shared part is computed once, so latency rises slowly (every context grows, and each decode step reads more KV); on an H100 with Llama-3-8B and the adaptive stack the share of steps within their SLO falls from 98% to 76% at 48,000 tokens, because the median TPOT rises from 14 to 25 ms (every decode step reads more KV) and the p99 TTFT from 1.4 to 4.0 s (longer contexts to prefill).

![Trend with shared prefix](inv02_trend_sharedprefix.png)

**Concurrent sessions.** Read from the Pareto runs: tokens/s/device rises with concurrency while tokens/s/user falls, and without a prefix cache the baseline is already past its SLOs at 15 concurrent sessions on one H100 with Llama-3-8B (11% of steps within SLO) and 1% at 32.

![Trend with concurrent sessions](inv02_trend_sessions.png)

## Where R3 and R4 overlap

R3 (INV-01) prices the same levers on the tiny engine (a 50 MHz FPGA decoder, 128-token contexts, 512-token vocabulary, tiny traces); R4 prices them for 8B and 70B models on datacentre parts. The table sets each lever's change from its own baseline side by side, with whether the two agree and why they differ. Where they disagree the cause is stated; none is a bug in either model.

**Note, 4 Dec 2026 (INV-14, DEC-15).** The R3 column was computed with the engine's cycle formulae of 2 Dec (119,701 + 304 p per full token, 86,156 + 304 p per prefill token, R2 RTL simulation). The engine has since taken the agent-built LayerNorm and the top-k timing fix, and R3 was re-fitted to 0 error: 119,626 + 304 p and 86,096 + 304 p (`results/agent_features_2026-12-04.md`). A full token is 75 cycles (about 0.06%) cheaper, a prefill token 60 cycles (about 0.07%) cheaper, and a top-k token 1 cycle dearer. The change is below the resolution of every R3 against R4 comparison in this table (percentages rounded to whole numbers, one seed). The R3 figures above are left as run; they were not recomputed.

| Lever | R3, tiny engine: engine time / wall time / energy | R4, Llama-3-8B on an H100: model time / task latency / energy | R4 on the illustrative SRAM ASIC | Agree? |
|---|---|---|---|---|
| Skip the LM head on prompt tokens | -23% / -15% / -20% | -5% / -3% / -3% | +1% / +0% / -1% | Same sign, very different size. The tiny engine's head is about a quarter of a token's cycles (512-token vocabulary against a 64-wide model); at a 128,256-token vocabulary and 4,096 width it is 7% of the matmul parameters, and prefill is a minority of a task's time once KV is reused. |
| Reuse the KV of the whole context between calls (R3 *keep*; R4 *prefix cache*, whose chain includes the session's own earlier steps) | -58% / -39% / -50% | -60% / -48% / -67% | -21% / -7% / -25% | Yes on engine and model time (-58% against -60%), and on the sign everywhere. Wall time and energy differ because R4's tasks wait on tools for 127 s of 260 s and pay the static power of the whole cluster, and because the ASIC's model time is already small. |
| Keep the KV pinned over tool waits (no prefix cache) | -58% / -39% / -50% | -59% / -48% / -67% | -15% / -6% / -25% | Yes on the H100. R4 adds a capacity limit R3 does not model: pinned contexts are dropped when the device fills, which decides the measured-trace result in finding 2. |
| Swap the KV to host memory over tool waits (R3 DDR at 200 MB/s; R4 PCIe 5) | -58% / -39% / -50% | -54% / -43% / -65% | -7% / -0% / -24% | Yes in sign and order: swap trails keep by a few points on both (R3 trails only on the UART link, -58% engine time but +128% wall time; R4's link is fast, but swap-out and -in stall the next step). |
| Share only the system prompt between tasks (R3 *prefix reuse*) | -20% / -13% / -17% | not run | not run | Not comparable: R3 restores the shared prefix only, R4's cache also holds each session's history (the row two above). A shared-prefix-only cache is not a lever in R4. |
| Structured output (token mask) | -1% / -1% / -1% | none in model time; on the all-levers stack cost per successful task -2%, task latency -1% (retries only) | same | Same sign, similar size (a percent or two). R3 saves head work by masking the vocabulary (-1.2% engine time); R4 does not model that, only the retries a masked step avoids at an assumed 5% parse-failure rate. |
| Speculative decoding (gamma 3, alpha 0.7) | verify-k, k 4: 0.55x tokens/s as built (no weight reuse across the verified tokens); 2.21x if weights were reused 4x (assumption) | -26% / -19% / -3% | -55% / -14% / -11% | Agrees with R3's *assumed* weight-reuse case, not the engine as built: a GPU or the ASIC reads the weights once per verify pass, so model time falls about 26% (H100) and 55% (ASIC); R3's engine reads each weight once per token and loses. |

What transfers from the tiny engine to scale is the *structure* (keeping KV removes most of the model time; swapping trails keeping; the LM head's cost grows with the vocabulary; verification pays only if weights are reused across the verified tokens). What does not transfer is any size: the tiny engine's contexts, vocabulary and link speeds put its percentages on a different scale, and it does not calibrate a 70B chip.

## Coefficients for the site's calculators

`inv02_calculator_coefficients.json` (schema `inv02_calculator_v1`) carries what a "Try it" calculator needs, generated by the simulator (`examples/agentic_coefficients.py`) and never retyped:

| Key | Content |
|---|---|
| `schema` | this table, and the closed forms below, as text |
| `systems[model\|system]` | devices per instance; `flops_rate`, `byte_rate`, `sram_rate`, `sram_bytes` of the instance as one device; `step_overhead_s`; `idle_w`; `pj_per_flop`, `pj_per_byte`, `sram_pj_per_byte`; KV capacity in tokens for bf16, fp8 and int4; the host link; `model` (`matmul_params`, `n_layers`, `d_model`, `weight_bytes_total`, `weight_bytes_streamed`, `embedding_row_bytes`, `kv_bytes_per_token`); `vectors` (expected outputs of the cost model at 4 prefill, 3 decode and 3 swap points) |
| `closed_forms` | prefill chunk, decode step, swap, the SRAM split, energy and the adaptive rule, as formulas |
| `trends` | the sweep's own task-level numbers over the tool-wait scale and the shared-prefix length, for the prefix cache and for the adaptive stack, for loaded systems |
| `retry_model`, `presets`, `usd_per_device_hour` | the assumed parse-failure probability and retries, each preset's mean tool wait and SLOs, the prices |

The closed forms are for one session alone on an instance (no batching, no queueing); `trends` includes contention. The simulator's `tests/test_agentic.py` reproduces every stored vector from the closed forms to 1e-9 on all six model and system pairs, which is the check a calculator should repeat.

## Assumptions and limits

* The parse-failure probability (0.05, up to 3 retries) and the speculative acceptance rate (0.7) are assumptions; the retry model is applied after the simulation and does not load the system. With these values a task almost never fails outright, so the effect of structured output is a few percent of cost.
* Prices per device-hour (H100 $3.00, B200 $5.00, SRAM chip $2.00) are illustrative; the chip's is an assumption. Cost charges the device-seconds a task uses, not idle capacity.
* The SRAM chip is a stated-rule illustration: 1 GiB of SRAM per chip over one HBM stack, 60 W static power (the least certain number), 8 chips per 8B instance and 64 per 70B instance (about half the BF16 weights in SRAM). Its static energy dominates a task at these loads; a deployment that shared idle chips between more sessions would look different.
* An instance of n devices is one bigger device on every system (no tensor-parallel communication), a stated optimism; the SRAM chip cannot be combined with parallelism in the model.
* Colocated serving only for keep, swap and adaptive; disaggregated rows discard KV at waits and rely on the prefill pool's prefix cache. Host memory for swapped KV is unlimited. The adaptive policy is a simplification of InferCept's cost model.
* One seed, 16 sessions per run for `agent` and 24 for `agent-measured` at the reference load (more, up to 60, in the Pareto runs). Differences of a few points are noise. The measured trace is one author's sessions on one provider.
* Agent sessions, the tool-wait policy and the SRAM chip are in the simulator's Python only: the JavaScript and Rust ports do not include them yet and no parity is claimed.
