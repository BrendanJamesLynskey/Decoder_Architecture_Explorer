# Site copy: "Built for agents" (main-page section 9 and its sub-page)

Source text for the site's agent-features section (see `docs/site_plan.md`). Every number here is read by the site
from `results/agent_features_2026-12-04.json` (and the PPA summary for area and timing). The check script must fail
if this copy and the data file disagree. Provenance labels as on the rest of the site.

---

## Lead (static HTML, main page)

**Built for agents: constrained decoding and a fast prefill path in the hardware.**
An agent's step reads a lot (a tool result, a file) and writes a little (a tool call that a program will parse).
Two engine features target exactly that: a **token mask** makes every generated token a valid one and skips the
work for the tokens it rules out, and a **prefill mode** reads prompt tokens without paying for a prediction nobody
uses. Both are bit-exact against the golden model (120 tokens, 0 mismatches, simulation, 4 Dec 2026) and run in CI.

Three headline tiles (simulation, cycle counts from the RTL):
- **28% fewer cycles per prompt token.** 86,096 instead of 119,626 at position 0 (prefill mode; R2, RTL simulation).
- **Masked tokens cost 1 cycle instead of 65 in the LM head.** With 5 allowed tokens a generated token takes
  87,178 cycles instead of 119,626 (R2, RTL simulation).
- **Every output allowed by the grammar.** Greedy and top-k can only return tokens the mask allows.

---

## Sub-page: "Built for agents"

### 1. What agent workloads ask of a decoder

| Agent workload trait | What it asks of the hardware | Feature |
|---|---|---|
| Outputs are parsed by programs (tool calls, JSON, enumerated choices) | Never emit a token the format forbids | Token mask (REQ-FUN-5) |
| Each step appends a long tool result, then writes a short reply | Cheap prompt tokens; short wait for the first output token | Prefill mode (REQ-FUN-6) |
| Steps run one after another, and runs must be debuggable | Exact replay | Seeded, bit-exact sampler (REQ-FUN-2, already built) |
| Turns and agents share the same opening prompt | Keep its KV cache instead of recomputing it | KV snapshot and fork (planned) |
| Replies often copy text from the context | Guess several tokens, check them in one pass | Speculative decoding by prompt lookup (planned) |

Drawer, *why "useful tokens"*: a token that breaks a tool call costs the whole retry, not one token. Counting
energy or time per *valid* token, the mask turns retries into zero-cost rejections inside the LM head.

### 2. The token mask

**What it does.** A 512-bit register says which tokens may come next. Greedy returns the best *allowed* token
(ties to the lowest ID). Top-k takes the k best allowed tokens; if fewer than k are allowed, it samples among those.
A request with an empty mask is refused and nothing changes.

**Where it sits.** Between the LM head and the sampler, plus a skip in the LM head itself:

```
             allow[511:0]
                  |
 final LN --> LM head row v --(allow[v]?)--> argmax / top-k insertion --> softmax over k --> draw --> token
                  |  masked row: skipped in 1 cycle (no 64 multiplies)
```

**Interface.** `mask_wr`, `mask_addr[3:0]`, `mask_data[31:0]` write one 32-bit word (bit b of word w is token
32w + b); `mask_all` allows every token. The mask is all ones after reset and survives a sequence reset, so a host can
set it once for a whole reply or update it every token.

**Cost in cycles.** Every masked token saves exactly 64 cycles:
`cycles = 119,626 + 304 × position − 64 × (512 − allowed)` (greedy; fits every logged greedy, prefill and masked token exactly; a top-k token adds its k-way softmax and draw, 21 to 51 cycles).

| Allowed tokens | Position | Cycles (masked) | Cycles (no mask) | Saving |
|---|---|---|---|---|
| 5 | 0 | 87,178 | 119,626 | 27.1% |
| 9 | 23 | 94,426 | 126,618 | 25.4% |
| 264 | 22 | 110,442 | 126,314 | 12.6% |

Drawer, *what it does not do yet*: the mask is an input. Something must compute it from a grammar: the host, BRV32P
firmware, or a small on-chip automaton (next step). Sent from the host over the 921,600-baud UART, 16 words per token
would add about 0.7 ms, over a quarter of a token's time at 50 MHz (2.4 ms), so per-token masks belong on BRV32P or in the fabric.

Drawer, *the 512-token vocabulary*: the demo model is a 512-token TinyStories model, so the demonstration is "output
always inside the allowed set" rather than realistic JSON tool calls. The mechanism is the same at any vocabulary
size; the register and the skip scale linearly.

### 3. Prefill mode

**What it does.** A prompt token whose prediction will be thrown away runs the embedding and both layers (so the KV
caches are filled exactly as before) and stops there: no final LayerNorm, no 32,768-multiply LM head, no sampler, no
change to the random state.

**Cost in cycles.** A constant 33,530 cycles saved per prompt token:

| Position | Full token | Prefill token | Saving |
|---|---|---|---|
| 0 | 119,626 | 86,096 | 28.0% |
| 127 | 158,234 | 124,704 | 21.2% |

A 100-token tool result at 50 MHz: about 67 ms less before the first reply token (100 × 33,530 cycles).

Drawer, *does it change the answer*: no, for greedy decoding. The golden model checks that prefilled and fully stepped
prompts give the same next token and the same logits. For top-k, full steps on prompt tokens would also draw random
numbers, so the sampled text differs by design, and prefill is the defined behaviour.

Drawer, *the next saving*: for a prefill token, layer 1's attention output and FFN are not needed either; only its K
and V reach the cache. Skipping them would save most of a further layer's cost per prompt token.

### 4. How it is verified

- Golden model (`model/golden_engine.py`): `set_mask`, `prefill`; 15 new self-checks in CI.
- RTL against golden model, bit for bit (`scripts/engine_vs_rtl.py --agent`): random command lists mixing greedy,
  top-k, seeds, resets, prefill tokens and mask changes: tight masks of 1 to 12 tokens (often fewer than k), half-full
  masks, an empty mask (must be refused) and allow-all. Compared per token: refusal, output, embedding, both layer
  outputs, final LayerNorm, the logits of allowed tokens, top-k candidates, probabilities and the draw.
  **120 tokens, 0 mismatches** (simulation, 4 Dec 2026, with the agent-built LayerNorm wired in; 80 tokens on 2 Dec with the hand-written one). A 12-token case runs on every push.

### 5. Cost in area and timing

Read from the out-of-context build data (`results/ooc_token_engine_20.0ns_summary.txt`, PPA table). Labelled
"Vivado 2025.2 out-of-context post-route, xc7a100tcsg324-1".

| | Before | With mask and prefill | Change |
|---|---|---|---|
| LUT | 28,539 (45.0%) | 29,352 (46.3%) | +813 |
| FF | 61,932 (48.8%) | 62,446 (49.2%) | +514 (512 are the mask) |
| Block RAM | 84.5 | 84.5 | 0 |
| DSP | 32 | 32 | 0 |
| Worst setup slack at 20 ns | +0.070 ns | +0.201 ns | still meets 50 MHz |
| On-chip power (vectorless estimate) | 0.416 W | 0.418 W | +0.002 W |

The slack change is placement variation, not an improvement from the features.

### 6. What comes next

1. Mask generation on chip or on BRV32P from a small grammar (JSON tool-call schema), so the host sends nothing per
   token.
2. KV snapshot and fork for a shared opening prompt (with the BRV32P build and external memory).
3. Skip layer 1's attention output and FFN in prefill mode.
4. Speculative decoding by prompt lookup.
