# INV-26: GB10 run plan, with the smoke-check note (dated 5 Dec 2026)

The predictions in `inv26_gb10_prediction_2026-12-05.json` (commit 7697dba) are not edited. This note says what each predicted quantity is scored against.

Smoke check (owner, GPUwerk DGX Spark, 5 Dec 2026 15:40 UTC; `_handoff/rigpa_demo/gpu_runs/gb10_smoke_result_2026-12-05.md`): `nvidia-smi power.draw` and DCGM field 155 give GPU-domain power only, about 3.9 W at idle, updated about once a second. There is no energy counter, no power samples, no module, memory or SoC power, and no board sensor. Box-level idle (about 40 W) is GPUwerk's published figure, not measured here.

| predicted quantity | measured quantity it is scored against | scorable on this machine |
|---|---|---|
| tokens/s per user | mean of 1/TPOT over steps in the measured window | yes |
| tokens/s total | output tokens over the window | yes |
| task latency p50 | session latency p50 | yes |
| KV capacity in sessions | vLLM's logged KV cache size in tokens (server log) over the harness's mean session context | yes |
| expected binding limit | the throughput curve against concurrency and the decode step time against the 273 GB/s roofline | yes, by reading |
| J per task | GPU-domain J per task (integrated 1 Hz power) | no: the prediction is the whole SoC (static 25 W assumed), the measurement is the GPU domain, a lower bound; they differ by the CPU, memory and board share, which is not measured. Compare only the GPU-domain share against the prediction's dynamic compute and memory part |
| idle power share | none | no: the idle share of the box cannot be measured; the GPU-domain idle (about 4 W) is reported as such |

Box-level energy cannot be scored on this machine. Power is sampled at 1 Hz (`--sampler smi --hz 1`) and integrated; windows of a few minutes hold hundreds of samples, but power steps shorter than a second are smoothed.

Owner steps: `git clone https://github.com/BrendanJamesLynskey/Inference_Architecture_Lab`, `cd Inference_Architecture_Lab`, `export HF_TOKEN=...`, `bash scripts/gpu_power/run_gb10.sh` (no pasted heredoc). Copy back with `scp` the zip `gb10_out/gb10_results_<date>.zip`; or paste the table that the script prints at the end (also in `gb10_out/gb10_summary.txt`).
