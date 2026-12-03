# Precision sweep follow-up: 3,000-step fine-tune (DEC-09), 3 Dec 2026

DEC-09 kept 4-bit weights out of RTL until a longer quantisation-aware fine-tune showed whether their gap to INT8
closes. This run repeats five configurations of the sweep (`../precision_sweep/`) with 3,000 fine-tune steps in
place of 300; everything else is the same recipe (learning rate 1e-4, batch 32, cosine schedule, distillation from
`model/checkpoints/float_s1.pt`, alpha 0.1), 3 seeds each, 32,768 held-out positions.

Method: fake quantisation in PyTorch (`model/precision_sweep.py --steps 3000`), simulation of the numerics, not
hardware. **Run on CPU, this PC** (torch 2.10.0+cpu, 4 threads, 11 to 20 minutes per run), because the personal Colab
gave no GPU for this run. The 300-step figures are from the GPU run; the PTQ figures, which involve no training, agree
within 0.1 point between the two, so the runs compare. Per-run records: `run_<config>_s<seed>.json`; table: `summary.md`, `summary.json`.

| Config | Agreement after QAT, 300 steps | 3,000 steps | Perplexity rise, 300 steps | 3,000 steps |
|---|---|---|---|---|
| `q88_hw` (Q8.8 as built) | 95.4% ± 0.1 | 95.5% ± 0.1 | 0.2% | 0.3% |
| `w8a8` (INT8 with scales) | 96.9% ± 0.1 | 97.0% ± 0.0 | -0.2% | -0.3% |
| `w8a8_kv4` (INT8, KV cache INT4) | 89.0% ± 0.1 | 89.6% ± 0.1 | 4.4% | 4.0% |
| `w4g32a8` (INT4 weights, scale per 32) | 79.5% ± 0.1 | 80.0% ± 0.1 | 16.4% | 15.3% |
| `w4g32a8_kv4` | 77.4% ± 0.6 | 78.4% ± 0.3 | 20.6% | 18.7% |

## Result

Ten times the fine-tuning moves every configuration by at most one point. **4-bit weights do not recover:** `w4g32a8`
reaches 80.0% against 97.0% for INT8, and perplexity still rises 15%. The INT4 KV cache gains 0.6 points and stays 7.4
points below INT8 KV. The ranking and the DEC-09 shortlist are unchanged: INT8 with scales is the baseline, INT4 KV
stays an option with a measured cost, and 4-bit weights are not built at this model size (INV-11 in
`docs/decisions.yaml`).
