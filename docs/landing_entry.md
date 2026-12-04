# Landing-site entry (portfolio card on brendanlynskey.com)

For the landing site's portfolio cards. The lead and short lines appear verbatim in the served HTML of this project's
site (`site/src/home.html`: the hero lead and the h1 of the home page), so the landing site's quote check can match
them. The home-card blurb is the lead's first sentence, "Which levers make agentic inference faster and cheaper, and by
how much?", kept byte for byte in the hero lead.

| Field | Value |
|---|---|
| Title | Inference Architecture Lab |
| Kicker | Hardware × agents · investigation |
| Lead (236 characters) | Which levers make agentic inference faster and cheaper, and by how much? Each is measured on a ladder: an FPGA board, cycle-exact RTL simulation, a calibrated engine model and a system simulator, each rung checked against the one below. |
| Short (41 characters) | Optimising hardware for agentic inference |
| Site | https://inference-architecture-lab.vercel.app (the old address https://decoder-explorer.vercel.app redirects to it once the planner has moved the Vercel domain) |
| Code | https://github.com/BrendanJamesLynskey/Inference_Architecture_Lab (renamed from Decoder_Architecture_Explorer; GitHub redirects the old name) |
| og:image | https://inference-architecture-lab.vercel.app/og.png (1200 x 630, dark, text only; from `site/og.html`; new text 4 Dec 2026) |
| Status | Investigation under way: evidence ladder R2 and R3 in place (engine model calibrated, 0 cycles of held-out error), first lever table on agent traces; board (R1) and system simulation (R4) results next |
| Numbers as of | 4 Dec 2026, commit given in the hand-over message |

Conditions behind the lead: an FPGA board = the Nexys A7-100T (R1, not yet run); cycle-exact RTL simulation = the
token engine in iverilog and Vivado, bit-exact against its golden model (R2, `results/engine_ppa_2026-12-02.md`,
`results/investigation/inv01_probe_stages.json`); a calibrated engine model = `model/engine_cost_model.py` (R3,
`results/investigation/README.md`); a system simulator = Disaggregated_Inference_Sim with agent sessions (R4, phase P2,
in progress); each rung checked against the one below = `docs/investigation.md`, "Evidence ladder".

Changed on 4 Dec 2026 at the owner's request (decision of 3 Dec 2026): the project is now **Inference Architecture
Lab**, an investigation into optimising a system for agentic inference, and the decoder engine is its measuring
instrument. The card before this one (title "Exploring LLM decoder hardware", short "Exploring hardware choices for an
LLM decoder") described the engine as the subject. The first card (title "LLM Token Engine", short "A language model
that runs entirely in FPGA fabric") described only the testbed.

Released by the owner on 3 Dec 2026: site deployed and repository made public.
