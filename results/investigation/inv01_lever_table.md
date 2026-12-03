# Lever table: tiny agent traces on the R3 engine model (INV-01)

Workload: `model/agent_traces.py` preset tiny, seed 1, 40 tasks (175 steps). Engine: R3 model, 50 MHz, Vivado 2025.2 out of context, post-route, vectorless report_power, 0.418 W (results/ooc_token_engine_20.0ns_power.rpt); idle power is an assumption. Baseline: every step recomputes its whole context with full tokens (no levers): 442.9 ms engine time, 661.1 ms wall time, 216.55 mJ per task (mean). Wall time includes tool waits (assumed lognormal, median 100 ms) and link time; idle power is an assumption (0.144 W).

Error column: for R2-measured mechanisms the R3 model equals the R2 cycles on every checked token (max held-out error 0 cycles), so the cycle part carries that error; for R3-modelled levers the link bandwidths, the idle power and the mask size are assumptions, so no calibration error exists; the range shown is the change when the link bandwidth is halved or doubled.

| Lever | Rung | Engine time per task | Wall time per task | Energy per task | Error or sensitivity |
|---|---|---|---|---|---|
| Prefill mode (skip LM head on prompt tokens) | R2-measured mechanism | -23.0% | -15.4% | -19.6% | max held-out error 0 cycles |
| Token mask on structured outputs (40 of 512 allowed, assumption) | R2-measured mechanism | -1.2% | -0.8% | -1.0% | max held-out error 0 cycles |
| Prefix reuse: snapshot restore of the shared prefix, UART link | R3-modelled | -19.8% | +16.0% | -4.1% | link bandwidth x0.5 to x2: wall +45.2% to +1.3%, energy +8.8% to -10.5% |
| Prefix reuse, DDR link (assumed 200 MB/s) | R3-modelled | -19.8% | -13.3% | -16.9% | link bandwidth x0.5 to x2: wall -13.2% to -13.3%, energy -16.9% to -16.9% |
| Keep KV over tool waits | R3-modelled | -58.0% | -38.9% | -49.6% | assumptions only (idle power, lanes); no R2 check at other sizes |
| Swap KV over tool waits, UART link | R3-modelled | -58.0% | +128.2% | +23.9% | link bandwidth x0.5 to x2: wall +295.3% to +44.7%, energy +97.3% to -12.9% |
| Swap KV over tool waits, DDR link | R3-modelled | -58.0% | -38.8% | -49.6% | link bandwidth x0.5 to x2: wall -38.7% to -38.8%, energy -49.5% to -49.6% |
| 4 multiply-accumulate lanes (what-if) | R3-modelled, size unvalidated | -71.3% | -47.7% | -60.9% | assumptions only (idle power, lanes); no R2 check at other sizes |
| Stack: prefill + mask + prefix (UART) + keep | R3-modelled | -81.7% | -25.5% | -57.0% | link bandwidth x0.5 to x2: wall +3.7% to -40.1%, energy -44.1% to -63.4% |
| Stack: prefill + mask + prefix (DDR) + swap (DDR) | R3-modelled | -81.7% | -54.6% | -69.8% | link bandwidth x0.5 to x2: wall -54.5% to -54.7%, energy -69.7% to -69.8% |

Stacked rows are run together on the same traces; they are not products of the single-lever rows.

## Speculative verify-k (modelled, position 40, greedy)

| Acceptance rate | k drafted | weight reuse across the k+1 tokens | Output tokens per second against single steps |
|---|---|---|---|
| 0.5 | 2 | 1 | 0.58x |
| 0.5 | 2 | 4 | 1.75x |
| 0.5 | 4 | 1 | 0.39x |
| 0.5 | 4 | 4 | 1.54x |
| 0.5 | 8 | 1 | 0.22x |
| 0.5 | 8 | 4 | 0.88x |
| 0.7 | 2 | 1 | 0.73x |
| 0.7 | 2 | 4 | 2.18x |
| 0.7 | 4 | 1 | 0.55x |
| 0.7 | 4 | 4 | 2.21x |
| 0.7 | 8 | 1 | 0.35x |
| 0.7 | 8 | 4 | 1.41x |
| 0.9 | 2 | 1 | 0.90x |
| 0.9 | 2 | 4 | 2.70x |
| 0.9 | 4 | 1 | 0.82x |
| 0.9 | 4 | 4 | 3.26x |
| 0.9 | 8 | 1 | 0.67x |
| 0.9 | 8 | 4 | 2.70x |

As built the engine reads each weight once per multiply-accumulate and has no reuse across tokens, so verifying k+1 tokens costs k+1 token passes: no gain (below 1x because rejected drafts are wasted). The weight-reuse 4 rows are an ASSUMPTION about hardware that is not built.
