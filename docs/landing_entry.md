# Landing-site entry (portfolio card on brendanlynskey.com)

For the landing site's portfolio cards. The lead and short lines appear verbatim in the served HTML of this project's
site (`site/src/index.html`: the hero lead and the h1), so the landing site's quote check can match them.

| Field | Value |
|---|---|
| Title | Exploration of hardware options for LLM decoders |
| Kicker | Hardware × agents · showcase |
| Lead (223 characters) | Number formats, LayerNorm designs and features for agents, tried on a two-layer decoder-only model on an Artix-7 FPGA. Each choice is measured; the ones taken are built as RTL and checked bit for bit against a Python model. |
| Short (45 characters) | Exploring hardware choices for an LLM decoder |
| Site | https://decoder-explorer.vercel.app (live since 3 Dec 2026, deployment at commit 04ea45a) |
| Code | https://github.com/BrendanJamesLynskey/Decoder_Architecture_Explorer (public since 3 Dec 2026) |
| og:image | https://decoder-explorer.vercel.app/og.png (1200 x 630, dark, text only; from `site/og.html`; new text 3 Dec 2026) |
| Status | Engine built and bit-exact in simulation; precision sweep, LayerNorm and agent features explored; board measurements next |
| Numbers as of | 3 Dec 2026, commit given in the hand-over message |

Conditions behind the lead: number formats = the precision sweep (11 configurations, simulation of the numerics,
`results/precision_sweep/`); LayerNorm designs = the hand-written block against the agent-built one (Vivado 2025.2 and
2026.1, `results/ln_power/`); features for agents = token mask and prefill mode (`results/agent_features_2026-12-02.md`);
bit for bit = RTL against the golden model in simulation (`results/engine_ppa_2026-12-02.md`, `results/ln_acceptance/`).

Changed on 3 Dec 2026 at the owner's request: the card now says what the project is, an exploration of hardware
choices for an LLM decoder. The first card (title "LLM Token Engine", short "A language model that runs entirely in
FPGA fabric") described only the testbed.

Released by the owner on 3 Dec 2026: site deployed and repository made public.
