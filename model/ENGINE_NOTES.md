# Golden engine notes

`model/golden_engine.py` is the bit-exact model of the whole token engine: token ID and position in, next token ID
out (REQ-FUN-1). It chains the proven layer model (`model/golden.py`, bit-exact against the RTL), so the layers
are already pinned down. The embedding, final LayerNorm, LM head and sampler are specified by this model. Their RTL is
`rtl/decoder/token_engine.sv` (2 Dec 2026), checked bit for bit by `scripts/engine_vs_rtl.py` (REQ-ACC-1).

## Arithmetic choices (proposals; the owner reviews them with the requirements)

| Stage | Choice | Why |
|---|---|---|
| Embedding | `sat(tok[id] + pos[p])`, Q8.8 saturating add | Same adder as the residuals; no wrap |
| Layers | 2 × `GoldenDecoderLayer`, one KV cache each | Already bit-exact against the RTL |
| Final LayerNorm | Proven `layer_norm` (same unit as LN1 and LN2) | Reuses the agent-built LayerNorm |
| LM head | Tied embedding; `logit[v] = sat16((f · tok[v]) >> 8)`, 40-bit accumulator | 64 int16 products fit in 37 bits, so the accumulator never wraps; saturation rather than a wrap, as D9 |
| Greedy | Argmax; ties to the lowest token ID | A strict `>` scan from ID 0, so it is cheap and exactly defined |
| Top-k (k = 2..8) | Top k by a sorted insertion register (ties to the lower ID); probabilities from the decoder's own `softmax_unit` over the k logits | Reuses the softmax hardware; no new exp unit |
| Random source | xorshift32 (13, 17, 5); a seed of 0 becomes `0x2545F491`; one step per top-k token, none for greedy or k = 1 | 32 flip-flops and three XOR stages; deterministic per seed (REQ-FUN-2) |
| Draw | `r = ((state >> 16) × total) >> 16`, where total is the sum of the k probabilities; pick the first candidate whose running sum exceeds r | One 16 × 16 multiply; exact integer result |
| Context | Positions 0..127; after position 127 the status is "context full" and the next token is refused | REQ-FUN-3 |
| Token mask (REQ-FUN-5) | 512-bit allow register, all ones after reset and after "allow all"; written as 16 words of 32 bits (bit b of word w = token 32w + b); a sequence reset leaves it alone. Greedy is the argmax over allowed tokens (ties to the lowest ID); top-k takes the top min(k, allowed) and still draws once when only one is left. A token request with an empty mask is refused. Masked LM-head rows are skipped (1 cycle each), so their logits are not computed | Cheapest exact rule: a filter in front of the existing argmax and insertion register; refusing an empty mask avoids an arbitrary answer |
| Prefill mode (REQ-FUN-6) | Embedding and both layers run (KV caches filled); final LayerNorm, LM head and sampler skipped; token_out keeps its old value; the random state does not move | The work that a discarded prediction would cost is not done; greedy text is unchanged (checked) |
| Reset | Position 0, context full cleared; the model clears the KV caches; the seed register loads only if a seed is given | REQ-FUN-4: old entries are never read (the RTL can do this by masking, as D2 already does) |

## Checks

- `python3 model/test_golden_engine.py` runs 39 self-checks (24 core, 15 for the token mask and prefill mode): ties, top-k order, the xorshift sequence, sampling range, LM-head saturation, determinism, back-to-back prompts, seeds, k = 1, and the context-full positions 0, 1, 63, 126 and 127 plus the refused 129th token. Runs in CI.
- `.venv/bin/python scripts/engine_vs_float.py` gives the REQ-ACC-3 measure (Q8.8 engine against the float model,
  teacher-forced on held-out windows): the greedy agreement and the perplexity rise. The baseline before QAT is in
  `results/engine_vs_float_float_s1.json`.

## Not modelled yet

- The cycle-level schedule (REQ-PERF-2 and REQ-PERF-4). The model gives results, not timing.
- Variants from the architecture catalogue (REQ-ARCH-5). Each one will get its own layer model.
