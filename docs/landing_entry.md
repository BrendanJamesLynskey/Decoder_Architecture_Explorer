# Landing-site entry (portfolio card on brendanlynskey.com)

For the landing site's portfolio cards. The lead and short lines appear verbatim in the served HTML of this project's
site (`site/src/index.html`: the hero lead and the h1), so the landing site's quote check can match them.

| Field | Value |
|---|---|
| Title | LLM Token Engine |
| Kicker | Hardware × agents · showcase |
| Lead (190 characters) | A two-layer decoder-only model on an Artix-7, token in and token out, with every stage on the chip. Bit-exact against its golden model in simulation; meets 50 MHz in an out-of-context build. |
| Short (50 characters) | A language model that runs entirely in FPGA fabric |
| Site | https://decoder-explorer.vercel.app (planned address; not deployed yet) |
| Code | https://github.com/BrendanJamesLynskey/Decoder_Architecture_Explorer (private until the owner releases it) |
| og:image | https://decoder-explorer.vercel.app/og.png (1200 x 630, dark, text only; from `site/og.html`) |
| Status | Built and bit-exact in simulation; meets 50 MHz out of context; board measurements next |
| Numbers as of | 3 Dec 2026, commit given in the hand-over message |

Conditions behind the lead's numbers: two decoder layers, d_model 64; bit-exact = the engine RTL against the golden
engine, every intermediate and all 512 logits, 242 tokens, simulation (`results/engine_ppa_2026-12-02.md`); 50 MHz =
Vivado 2025.2 out-of-context post-route on xc7a100tcsg324-1, a tool result, not a board result.

Before the card can go up:
1. The owner deploys the site (`site/public/`, Vercel project for decoder-explorer.vercel.app).
2. The owner decides whether the repository goes public; until then the card links the site only.
