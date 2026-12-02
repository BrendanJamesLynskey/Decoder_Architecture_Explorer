# LLM Token Engine verification plan

Approved with the specification on 1 Dec 2026, before the RTL it covers. It says how each requirement in
[specification.md](specification.md) is checked, by what, and what the check does and does not prove. Results are
recorded in the specification's traceability table, never here.

## 1. The oracle

**Golden model** (`model/golden.py`, Python, no floating point in the datapath):
- Reproduces the RTL's Q8.8 arithmetic bit for bit:
  - 32-bit accumulation and truncation on output;
  - the piecewise-linear exponential in softmax;
  - the 32-entry reciprocal-square-root table with one Newton-Raphson step in LayerNorm;
  - integer argmax and top-k with the hardware's pseudo-random generator (LFSR).
- Token in, token out, with the same register-level semantics as the hardware: position, reset and context-full.
- Exposes every intermediate (per-layer activations, attention scores, logits) so a mismatch is located, not just
  detected.

The golden model is itself checked in two ways:
- **Against the float reference model** (PyTorch, the trained checkpoint): agreement and perplexity measured for
  REQ-ACC-3. This proves the Q8.8 model is still the trained model.
- **Against the existing behavioural tests** inherited from the decoder RTL (`scripts/verify_behavioral.py`). This
  proves the arithmetic helpers match the block-level RTL.

**Update, 2 Dec 2026 (defects D7-D11, see `docs/defect_log.md`).** The arithmetic the oracle reproduces has changed
where the defects were fixed:
- the softmax exp is now an exact ROM (D8), not the piecewise-linear exponential;
- LayerNorm now uses an exact variance with an integer square root and divide (D7/D11), not the LUT and
  Newton-Raphson step;
- scores and x − max saturate (D9).

The engine-level golden model is `model/golden_engine.py`. Its pseudo-random generator is xorshift32, a member of the
linear-feedback family the plan names; see `model/ENGINE_NOTES.md`. The oracle's role and the pass rules are
unchanged. The LayerNorm unit bench (`tb/decoder/tb_layer_norm.sv`, driven by `scripts/ln_unit.py`) is a plain
SystemVerilog bench for now, not cocotb as §2 says; it will move to cocotb with the other L0 benches.

**What the oracle does not prove:** that Q8.8 is the best format, or that the trained model writes good text.
Those are reported as measurements (REQ-ACC-3), not verified.

**Update, 2 Dec 2026 (REQ-FUN-5, REQ-FUN-6).** The token mask and prefill mode are checked by `scripts/engine_vs_rtl.py
--agent` (SystemVerilog bench `tb/decoder/tb_engine_compare.sv`, like the rest of L2 for now; cocotb still to come).
Masked LM-head rows are skipped by the RTL, so only the logits of allowed tokens are compared.

## 2. Levels

| Level | Scope | Tool | Stimulus | Pass rule | Requirements |
|---|---|---|---|---|---|
| L0 unit | Each block: LayerNorm, attention (+KV cache), FFN, LM head, sampler, embedding, counters, register wrapper | cocotb on Icarus or Verilator | Directed corner cases + 10,000 random vectors per block | Bit-exact to the golden model's intermediate for that block | REQ-VER-1, REQ-FUN-2, REQ-IF-1 |
| L1 chain | Chains of blocks (list in §3) | cocotb | Random vectors through the chain | Bit-exact at every chain boundary | REQ-VER-6 (sim side) |
| L2 engine | Whole engine, token in/out | cocotb | 1,000 random prompts to position 127; random k and seed; resets mid-sequence; token masks (tight, fewer than k, half-full, empty, all) and prefill tokens | Every token and final logit bit-exact (for masked tokens, the logits of allowed tokens); counters sum to end-to-end cycles | REQ-ACC-1, REQ-FUN-1..6, REQ-PERF-2, REQ-PERF-4 |
| L3 system | Engine + register wrapper + BRV32P firmware (with the Arm lane) | Verilator | Weight load over the loader protocol, prompts via firmware | Same tokens as L2 for the same seeds; CRC read-back matches | REQ-IF-2, REQ-IF-3 |
| L4 board, blocks | On-board harness, one block or chain at a time | Board (Nexys A7) | Golden vectors held in block RAM, run at the design clock | Zero mismatches; cycles reported | REQ-VER-5, REQ-VER-6 |
| L5 board, system | Full engine on the board via the API | Board + host | ≥ 10,000 random prompts (soak) | Zero token mismatches against the golden model | REQ-ACC-2, REQ-API-1 |

**One test, two targets.** Board-level tests use the same client API and test files as simulation, selected by
`--target sim|board`. This follows the BRV32P harness method: one test, two targets, plus a table of permitted
differences (for example, wall-clock timing). A test that passes in simulation and fails on the board points at the
build, the clocking or the memories, not the logic.

## 3. Block chains for interface checks (L1 and L4)

1. LayerNorm → attention → residual add.
2. LayerNorm → FFN → residual add.
3. One full layer (both of the above).
4. Final LayerNorm → LM head → sampler.
5. Embedding lookup → layer 1 → layer 2 → LM head → sampler (the full engine, used as the L4-to-L5 bridge).

Each boundary checks the handshake (no lost or duplicated vector) and fixed-point scaling (bit-exact against the
golden intermediate at that boundary).

## 4. Coverage

Functional coverage is collected in the L0 to L2 benches and is a pass condition for REQ-VER-1:
- position: every value 0 to 127, plus the refused 128th token;
- sampler: k = 1 (greedy) to 8, at least 3 seeds each, ties in argmax;
- reset: at position 0, mid-sequence and at the context limit;
- arithmetic edges: saturation in residual adds, all-zero and constant inputs to LayerNorm (zero variance), maximum
  attention score spread (softmax underflow), all-zero ReLU output rows;
- interface: back-to-back tokens, a token issued while busy (must be refused or held), weight load during idle,
  attempted weight write during inference (must be blocked).

## 5. Formal properties (REQ-VER-2)

Written as SystemVerilog assertions and proved with SymbiYosys (Yosys formal). The tool and depth are recorded with
each result.

| Property | Block | Kind |
|---|---|---|
| KV-cache write and read addresses are below `layer × 128 + 128` | Attention / KV cache | Safety, unbounded (k-induction) where possible |
| Sampler output is less than 512 | Sampler | Safety |
| `valid` rises exactly once per accepted token; no output without an input | Engine control | Protocol |
| No write to any weight memory while busy | Register wrapper | Safety |
| Busy eventually clears after `start` (liveness, bounded to the worst-case cycle count + margin) | Engine control | Bounded liveness |

## 6. Mutation testing (REQ-VER-3)

At least 20 hand-picked RTL mutants: off-by-one in KV addressing, swapped heads, wrong shift in fixed-point scaling,
dropped residual, stuck sampler bit, inverted `valid`, and similar. Each mutant must fail the regression. Any survivor
means a new test or coverage point is added before the result is reported.

## 7. Continuous integration (REQ-VER-4)

GitHub Actions on every push runs lint (Verilator `--lint-only`), the L0 and L1 benches, a reduced L2 run (50
prompts), the formal properties, and the spec-consistency check (every requirement has one rationale). Full L2
(1,000 prompts) and mutation runs are nightly or on demand, and their logs are committed with the commit they tested.

## 8. Power and energy verification (REQ-PWR-1..7)

Power is analysed, not tested. The method is part of what is verified:
1. Route the design. Run a post-route functional simulation of a 128-token generation and, separately, a
   10,000-cycle idle window. Write SAIF for each.
2. `report_power` with each SAIF, at the stated clock. Record total, dynamic and static power, and per-hierarchy
   power.
3. Energy per token = average power over the generation window × measured cycles per token ÷ clock. Report the
   engine-only dynamic share and the whole-device figure separately.
4. Repeat the vectorless report on the same netlist and publish both, so the difference is visible.
5. For each low-power technique (REQ-PWR-4), run steps 1 to 3 with the technique on and off at the same commit
   otherwise. Keep it only if L2 still passes.
6. ASIC estimates (REQ-PWR-7, stretch): the same RTL through Yosys and OpenSTA on sky130 and ASAP7, with VCD/SAIF
   activity from the same token simulation, memories as SRAM macros. Labelled tool estimates.

**What this does not prove:** actual board power. That is REQ-PWR-5, with a meter, later.

## 9. Agent-built block (REQ-AGT-1)

The LayerNorm sub-specification (`spec/layer_norm/`) is written and approved by a person. It contains:
- the spec;
- port and budget YAML;
- a bit-exact Python reference;
- test vectors.

FPGA Force's agent writes the RTL and its own tests from it. Acceptance is decided here, not by the agent:
1. this repository's L0 LayerNorm bench, bit-exact on 10,000 random vectors and every directed edge case;
2. 50 MHz post-route on xc7a100t;
3. its power budget;
4. L1 chains 1 and 2 still pass with it in place.

The hand-written pipelined version follows the same acceptance and is the fallback.

## 10. What a "Met" needs

A requirement is marked Met only when the traceability row names a log, proof or report in this repository. That
evidence must come from a commit whose CI run is green. Board evidence also needs the bitstream hash. Anything less
is Partly met or Pending.
