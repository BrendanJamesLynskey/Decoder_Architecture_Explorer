# Investigation INV-01: engine cost model (R3) and agent-trace costs, 3 Dec 2026

First results of the investigation in [docs/investigation.md](../../docs/investigation.md): an agent-trace generator, a
cycle and energy model of the token engine calibrated against RTL simulation (rung R3), and the cost of tiny agent tasks
with each lever on and off. The tiny traces fit the engine (context 128, vocabulary 512). Nothing here is a board
measurement (R1) or a system simulation (R4).

## Method

| Item | How it was obtained |
|---|---|
| Cycles per stage (R2) | `tb/decoder/tb_engine_stage_probe.sv` attributes every clock cycle of a token (start accepted to valid, the count of `scripts/engine_vs_rtl.py`) to a stage from the engine and decoder state registers; `scripts/inv01_probe.py` runs it in iverilog 12 on `rtl/decoder/` unchanged. Data: `inv01_probe_stages.json` (140 tokens). |
| Stage structure (R3) | Read from the RTL loops (`token_engine.sv`, `transformer_decoder_stream.sv`, `multi_head_attention_stream.sv`, `feed_forward_stream.sv`, `layer_norm.sv`, `softmax_unit.sv`), as a function of d_model, heads, d_ff, layers, vocabulary, context and multiply-accumulate lanes. `model/engine_cost_model.py`. |
| Fitted numbers | One fixed overhead per stage (hand-shake and pipeline cycles), the mean residual over the 11 fit tokens (`inv01_calibration.json`). The residual had to be one number across the fit tokens or the fit stops. |
| Energy | Active power x time at 50 MHz. Power: Vivado 2025.2, out of context, post-route, **vectorless** `report_power`, xc7a100tcsg324-1, 20 ns: 0.418 W (0.329 W dynamic, 0.089 W device static; `results/ooc_token_engine_20.0ns_power.rpt`). A vectorless estimate has no switching activity, so every cycle gets the same power. `Power.source` in the model is the place for a SAIF-based figure. |
| Idle power | **Assumption**: 0.144 W (device static 0.089 W + clock tree 0.055 W, same report). It is applied to tool waits and KV transfers. No measurement exists; REQ-PWR-5 (board) and a SAIF run would replace it. |
| Traces | `model/agent_traces.py`, preset `tiny`, seed 1, 40 tasks (175 steps). Every value of `tiny` is an assumption chosen to fit 128 tokens. The `realistic` preset takes steps per task (about 50) and the input:output ratio (about 100:1) from Manus, "Context Engineering for AI Agents: Lessons from Building Manus" (manus.im/blog, 2025); all its other values are assumptions. |
| Task runner | `scripts/inv01_task_costs.py`. Lever semantics are in its docstring. Wall time = engine time + KV transfer time + tool waits (lognormal, median 100 ms, an assumption). |

## Calibration: the model against RTL simulation

- **Reproduction of the logged formulae: exact.** At the built configuration the model equals the full-token formula
  (119,626 + 304 p), the prefill formula (86,096 + 304 p) and the masked formula (119,626 + 304 p - 64 (512 - n)) at
  every position and mask size tried, and all nine logged masked tokens of `results/agent_features_2026-12-02.md` (less the 75 clocks the new LayerNorm saves)
  (`python3 model/engine_cost_model.py --check`, result in `inv01_model_check.json`).
- **Held-out check.** 11 tokens were used for the fit (positions 0, 1, 2, 3, 4 to 7, 64, 100, 127; masks of 512, 5 and
  264 allowed tokens; top-k of 2 and 8). 117 other tokens of the same run were held out: positions 8 to 126, top-k with
  k 2 to 8 (including k above the number of allowed tokens), masks of 1, 2, 3, 7, 9, 37, 100, 199, 266, 400 and 511
  allowed tokens, prefill and greedy. **Maximum error: 0 cycles on every token total and on every one of the 40 stages.**
- **Other weights.** A second run with different random weights (12 tokens) is also exact, so the counts do not depend on
  the weights (random weights only; trained weights were not run through this probe).
- The zero error says the structure was read correctly and that cycle counts are data-independent for these cases. It
  does not say anything about other sizes (next section) or about energy (the power figure is a tool estimate).

## Resizing: the RTL cannot be resized through `transformer_pkg.sv` alone

`scripts/inv01_resize_probe.py` copies the package, changes the size localparams, compiles the unchanged RTL against the
copy and runs six tokens with random small weights (`inv01_resize.json`). Only the cycle schedule can be checked, not
the outputs.

| Configuration | Compiles | Finishes | Cycles per token against the model |
|---|---|---|---|
| Built (d_model 64, 4 heads, d_ff 256) | yes | yes | exact |
| d_ff 128 | yes | yes | exact |
| d_model 32, 2 heads, d_ff 128 | yes, 2 width warnings | yes | exact after one correction (below) |

The cycle schedule scales with the loop bounds, but **function does not**: the engine is not resizable through the package
alone, so **size scaling is unvalidated until the generator phase (P4)**. Hard-sized items that would need to change:

- `token_engine.sv`: the embedding and LM-head addresses use a stride of 64 (`{token, 6'd...}`, `d_cnt[5:0]`,
  `j_cnt[5:0]`), `tok_raddr` is 15 bits and `pos_raddr` 13 bits (the compile warnings), `d_cnt` is 7 bits,
  `v_cnt` and `token_in` are 9 bits (vocabulary up to 512), `mask_addr` is 4 bits (16 mask words), `pos` is
  compared with 127 and the core takes `pos[6:0]` (context up to 128), the weight-load regions are fixed
  (`wl_addr[17:16]`, `0xA000` and `0xA040` for the final LayerNorm), and exactly two layers are instantiated
  (`cur_layer` is one bit).
- `transformer_decoder_top_stream.sv`: the weight address map is fixed hex (`BASE_WQ` 0x0000 to `BASE_B2` 0xC200 and the
  end 0xC240), written for d_model 64 and d_ff 256; `seq_pos` and the KV read positions are 7 bits.
- `layer_norm.sv`: the element indices are 6 bits (d_model up to 64); the square-root and divide step counts (27 and 34)
  are fixed.
- `multi_head_attention_stream.sv` and the KV cache: the score and probability arrays are sized by `MAX_SEQ_LEN` in
  registers, so growing the context grows the register count (the reason the two-instance engine did not fit).
- The golden model (`model/golden_engine.py`) and the trained weights are for the built size only, so a resized engine has
  no bit-exact check.
- The systolic array of the package (PE_ROWS, PE_COLS) is not instantiated by the engine; it has no effect on cycles. The
  `mac_lanes` parameter of the model is a modelled what-if, not an RTL option.

The d_model 32 run found one error in the model: the first form had the KV write (`kv_write`) as a constant 68 cycles per
layer; the stage run showed 36, so the stage is D + 4 (the K and V vectors are written one word per cycle). The model was
corrected and the run is now exact (0 cycles on all six tokens, all stages), but that agreement is no longer an
independent test, because the correction was made with it. The d_ff 128 run was exact without any correction. These
size checks cover the cycle schedule only, for three sizes, and say nothing about whether a resized engine computes
correctly. Heads, vocabulary, context and layer count have not been varied.

**After INV-14 (4 Dec 2026).** The engine's LayerNorm is now the agent's v2.3 block, which takes 247 clocks for exactly 64 elements (`VEC_LEN` 64 is the only legal value), so the model's LayerNorm term no longer scales with `d_model` (constant 3 x 64 plus a fitted 58). The three sizes were re-run on the new RTL and the model reproduces all of them with 0 cycles error (`inv01_resize.json`); the d_model 32 run uses the 64-element block, which is not a legal configuration of the block, so it checks the schedule only.

## Lever table (tiny traces)

The full table, with its method and sensitivity, is [inv01_lever_table.md](inv01_lever_table.md); the per-task numbers,
split by stage and by step type, are in [inv01_task_costs.json](inv01_task_costs.json).

Baseline: every step recomputes its whole context with full tokens. Wall time includes tool waits and KV transfer time.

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

Reading the table:

- **R2-measured mechanisms** (prefill mode, token mask): cycles are exact against R2 on every checked token; the task
  saving depends on the trace (prompt tokens against generated tokens) and, for the mask, on the assumed number of allowed
  tokens (40 of 512). On the tiny traces the mask saves little because most steps have few output tokens: 1% of task energy.
- **Prefix reuse over the board's UART is slower than recomputing.** A token's KV is 512 bytes; at 921,600 baud
  (92 kB/s) that is 5.6 ms, against 2.4 ms to process the token. A snapshot restore pays only over a faster link (DDR,
  assumed 200 MB/s: 17% less energy per task). Over the UART, wall time per task is worse than the baseline at every
  bandwidth tried (+45% at half the rate to +1% at double); energy per task is 4% lower at the nominal rate and ranges from
  9% higher to 10% lower across the same range, so the sign of the energy result is not established.
- **Keeping KV over tool waits is the largest single lever here** (-50% energy), because the baseline recomputes the whole
  context every step. It needs no new RTL on a single-session engine (the position counter already persists) but ties the
  engine to one session for the whole wait.
- **Idle power is an assumption** and sets how much the wait costs in energy; see the wait chart (right panel).
- **Stacked rows were run together**, not multiplied: the DDR stack (prefill, mask, prefix, swap) gives -70% energy, the
  keep-with-UART stack -57%, against single-lever values that do not add.
- **Verify-k** gives no gain on the engine as built (it reads each weight once per multiply-accumulate and cannot reuse it
  across the k+1 tokens); the gain in the table appears only under an assumed weight-reuse factor of 4.

## Charts (all R3-modelled)

- [inv01_energy_vs_prefix.png](inv01_energy_vs_prefix.png): energy per task against shared-prefix length, fixed work
  per task (3 steps), baseline against prefix snapshot (UART and DDR) and keep.
- [inv01_time_vs_wait.png](inv01_time_vs_wait.png): time and energy per task against the tool-wait share, for keep, swap
  (UART, DDR) and recompute (prefill mode, full tokens).
- [inv01_interactivity_vs_throughput.png](inv01_interactivity_vs_throughput.png): the engine's tokens/s/user against
  aggregate tokens/s for 1 to 8 sessions. A single engine gains no aggregate throughput once its multiply-accumulate unit is
  busy; extra sessions hide tool waits only up to that point, and swapping KV over the UART collapses throughput at N = 2.

## Limits

- Only the built size has been checked against RTL; every other size is a structural extrapolation.
- Random weights only; cycle counts do not depend on data in the cases run, but trained weights were not probed.
- Energy uses one vectorless power figure for every cycle; idle power is an assumption; no board measurement.
- Prefix reuse, park/resume (keep, swap), concurrency and verify-k are modelled only: no RTL exists for them, and the link
  bandwidths are assumptions (UART from the baud rate, DDR and BRAM assumed).
- The `tiny` traces are small and synthetic; they say nothing about real agent workloads (that is R4).
- `pytest model/` stops at the two older self-test scripts (`test_golden_engine.py`, `test_golden_w8a8.py`), which exit
  at import; they are run as scripts, and pytest is run with them ignored.

## Next steps

- **P2:** agent sessions in `Disaggregated_Inference_Sim` (tool waits, keep/swap/recompute, prefix reuse), driven by the
  `realistic` preset, with R3 at the overlapping points.
- **P3:** build prefix snapshot, park/resume and multi-session in RTL, measure them at R2 and check them against this model.
- **P4:** generator sizes with Verilator and Colab-trained weights, so size scaling can be validated.
- Replace the vectorless power with a SAIF-based figure and, later, the board's meter (REQ-PWR-5).
