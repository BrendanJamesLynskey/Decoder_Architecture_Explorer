# Site plan (owner direction, 1 Dec 2026)

A standalone Vercel site in the pattern of the BRV32P and FPGA Force sites:
- every number is read from a data file in this repo, and a check script fails on drift;
- why-drawers carry the detail;
- dark, plain styling, with no glow and no blueprint theme;
- an absolute og:image URL;
- the lead text in the static HTML.

Protected until the owner releases the project; the owner runs production deploys.

## Main page
1. **What is shown, and what proves it.** Measured results first, each labelled simulation, tool estimate or board.
2. **The pipeline.** One diagram: model and numerics → trade-off space → hardware → silicon estimates → agents. Each
   stage links to its section.
3. **The engine, animated.** A token flows through embedding, layers, LM head and sampler, timed by recorded cycle
   counts.
4. **Specification.** The requirements table with status, and a why-drawer per requirement.
5. **Verification.** Golden model, levels, formal, mutation, the on-board block harness, the soak.
6. **Energy.** Energy per token, a before/after row per technique, idle vs active, ASIC estimates.
7. **Trade-off space.** Interactive 3D plot (area × tokens/s × energy per token), the three 2D projections, Pareto
   front. Every point labelled "built and measured" or "model estimate" (REQ-DSE-1).
7a. **From block to rack (projection).** How the trade-off space shifts as the system grows (owner direction,
   2 Dec 2026; REQ-SCALE-1). A step control walks through the scale tiers, redrawing the 3D plot at each:
   1. block as measured on the Artix-7 (built and measured);
   2. the engine at realistic model sizes on one FPGA or AWS F2 (fitted trend, checked by one measured F2 point);
   3. the same RTL as an ASIC (sky130 / ASAP7 tool estimates, REQ-PWR-7);
   4. one accelerator device running a realistic model (projection);
   5. a server and a rack of such devices (projection, through the Hardware System Design Explorer).
   Each tier names its evidence type, and the point where measurement stops and projection begins is drawn on the
   control, with the reason: only the smaller components can be built and verified here. Each tier from 4 up links
   to the Hardware System Design Explorer (https://hw-system-design-explorer.vercel.app/) with a deep link
   (`#d=<example>,<field>:<value>,...`) that loads the projected device in the explorer's LLM examples (`llmdc`,
   `llmserve`, `nvl72`), so a reader can change the system around it: memory, fabric, rack power, users. The
   explorer stays the system-level model; this site supplies the per-device figures it is fed with.
8. **Agents.** An agent calling the board through the API; the agent-built LayerNorm.
9. **Built for agents.** The token mask for constrained decoding (REQ-FUN-5) and the prefill mode (REQ-FUN-6): what
   each does, why agent workloads need it, the interface, the exact rules, measured cycles, verification, cost in area
   and timing, limits and next steps. Full copy in `docs/site_agent_features.md`; numbers from
   `results/agent_features_2026-12-02.json`. Lead on the main page with three tiles; the full text on its own
   sub-page, linked from the requirements table rows REQ-FUN-5 and REQ-FUN-6.

## Variant sub-pages: one per variant (REQ-ALG-1)
Each variant gets its own page with a fixed structure:
1. **The idea:** what changes and why, with links to the matching explainer chapter.
2. **Model quality:** the GPU sweep result (perplexity and agreement with the float model).
3. **Hardware or hybrid mapping:** which part runs in fabric, and which in software on BRV32P with its DSP extension.
4. **Cost:** cycles, energy per token and area, labelled by provenance.
5. **Verdict:** where it sits on the trade-off front.

Depth tiers keep the project basically successful:

| Tier | Which variants | Evidence |
|---|---|---|
| A | Every variant in the sweep | GPU quality + model cost estimates |
| B | Shortlist (1 to 3, owner-approved) | RTL or hybrid HW/SW, bit-exact simulation, out-of-context build with switching-activity power |
| C | Baseline + the best variant | On the board, soak, measured cycles |

| Variant page | Explainer link (public sites only; never interview-prep material) |
|---|---|
| Precision per tensor (weights, activations, accumulators) | numerics-explained: 01 bits to numbers, 03 accumulation, 04 formats zoo, 05 quantisation basics, 06 outliers |
| KV-cache precision | numerics-explained: 09 KV cache; llm-inference-explained (KV cache, roofline) |
| Multi-query / grouped-query attention | llm-architectures-explained: 01 attention |
| Sliding-window and linear attention | llm-architectures-explained: 01 attention, 06 long context |
| Position schemes | llm-architectures-explained: 02 positional encoding |
| LayerNorm vs RMSNorm (and the agent-built block) | llm-architectures-explained: 03 normalisation |
| FFN width, ReLU sparsity, zero-skip | llm-architectures-explained: 05 depth and width |
| Multiply array and dataflow | systolic-arrays-explained: 02 weight stationary, 05 tiling, 06 inside a PE |
| Concurrency and batching | llm-inference-explained (batching); inference-tradeoffs-explained |
| Where it sits among accelerators | ai-accelerators-explained |
| The model itself | transformer-explainer (decoder) |

The explainer sites could link back to the matching variant page once this site is public. That would be
coordinated with whichever session owns each explainer, and is the owner's call.
