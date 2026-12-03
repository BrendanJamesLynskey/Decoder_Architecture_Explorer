# Precision sweep, 2 Dec 2026 (REQ-ALG-1)

Eleven number-format configurations of the trained model. Each is scored as is (post-training quantisation, PTQ) and
after 300 steps of quantisation-aware fine-tuning (QAT) distilled from the float model, over seeds 1, 2 and 3. Scores
are next-token agreement with the float model and the perplexity rise, on 32,768 held-out positions.

## Method

- **Script:** `model/precision_sweep.py`. Run on the owner's personal Colab (T4 GPU, torch 2.14.1+cu130) from
  `notebooks/precision_sweep_colab.ipynb` at main c1bf948.
- **Numerics:** fake quantisation in PyTorch with straight-through gradients. This is a simulation of the numerics on
  a GPU, not hardware. Weights, matmul inputs, attention probabilities and the KV cache are quantised; softmax,
  LayerNorm, accumulators and the residual stream stay at full precision. The `q88_hw` row is different: it is the
  exact emulation of the built engine's arithmetic (`model/qat.py`).
- **Inputs:** checked by checksum. The teacher is `model/checkpoints/float_s1.pt` (sha256 fd6a8e78…, identical in
  every run). train.bin and val.bin match `model/bin_SHA256SUMS`.
- **Recipe:** QAT 300 steps, learning rate 1e-4 with a cosine schedule, batch 32, KL + 0.1 × cross-entropy. Each
  run took 5 to 12 seconds on the T4.
- **Seeds:** PTQ is deterministic, so its spread is 0. The seed changes only the QAT batches.
- **Files:** `run_<config>_s<seed>.json` (one per run), `summary.json` and `summary.md` (mean ± standard deviation).

## Calibration

The emulation of the built Q8.8 engine scores **93.2%** before fine-tuning. That is the same figure as the bit-exact
golden engine on its own test (`results/accuracy_2026-12-02.md`), so the sweep's harness reproduces the hardware's
accuracy. After the short QAT it scores 95.4%; the 3,000-step checkpoint `qat_s1` reached 95.7%.

## Findings

1. **INT8 beats the built Q8.8 on every axis.** Configuration `w8a8` uses INT8 weights with a scale per row, INT8
   activations with a scale per token, and an INT8 KV cache.
   - Agreement: 96.4% as is and 96.9% after QAT, against Q8.8's 93.2% and 95.4%. Perplexity rise after QAT: −0.2%.
   - Cost: weights 142.8 KB against 274.5 KB, KV cache 288 bytes per token against 512, and int8 × int8 multipliers
     in place of int16 × int16.
   - Why: Q8.8 uses one fixed scale for every tensor. Per-row and per-token scales fit each tensor's actual range.
2. **A 4-bit KV cache costs about 8 points of agreement.** `w8a8_kv4` scores 89.0% after QAT, against 96.9% for
   `w8a8`, with a perplexity rise of 4.4%. It cuts the KV cache from 288 to 160 bytes per token.
3. **FP8 is worse than INT8 at the same width.** `fp8` (E4M3, per-row and per-token scales) scores 89.3% after QAT.
   With scales already fitting each range, INT8's evenly spaced 7 magnitude bits beat E4M3's 3 mantissa bits. MXFP8 (power-of-two
   scales per block of 32) is lower still, at 85.8%.
4. **4-bit weights lose too much with short QAT.**
   - `w4a8` scores 78.3% after QAT; a scale per 32 values (`w4g32a8`) raises that to 79.5%.
   - Both rise about 20 points from PTQ, so a longer QAT may recover more. The 300-step recipe is short.
   - At 140,544 parameters, the model has no spare capacity to absorb 4-bit noise, which larger models usually have.
5. **MXFP4 throughout is unusable here:** 55.6% agreement, and perplexity more than doubles (+107.3%).

## Shortlist for RTL (approved by the owner, 2 Dec 2026)

1. **`w8a8`:** INT8 weights with a scale per row, INT8 activations with a scale per token, INT8 KV cache.
   - It is the best on quality and on cost, so it becomes the candidate new baseline.
   - Hardware cost to measure: a per-token max reduction to set each activation scale, and one rescale per output row.
2. **INT4 KV as an option on top of `w8a8`:** the KV-cache store and load path only.
   - It is cheap to add, and it is the main lever for long contexts in the scaling projection (REQ-SCALE-1).
   - Its cost in quality is measured above.
3. **Before any 4-bit weights in RTL:** a GPU follow-up with 3,000-step QAT on `w4g32a8` and `w8a8_kv4`, about a
   minute per run on a T4, to see whether the gap closes.
   - Done 3 Dec 2026 (on CPU, this PC): the gap does not close. `w4g32a8` 80.0% after 3,000 steps against 79.5%
     after 300; `w8a8_kv4` 89.6% against 89.0%. See `../precision_sweep_3000/README.md` (INV-11).

Not recommended for RTL: FP8, MXFP8, MXFP4.
