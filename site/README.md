# site/: the showcase website

Single long page, built from the repository's documents. Python standard library and PyYAML only; no npm build step.

| Path | Contents |
|------|----------|
| `build.py` | Builds `public/`; `--check` exits 1 if `public/` is stale, a `{{fact:key}}` figure is not in its document, an evidence path is missing, a visible number is in no source file or `numbers_allow.txt`, or a forbidden word appears (employer names, first-person words, "added later" labels) |
| `facts.py` | Figures quoted in prose: text shown, document, text that must be in it |
| `sections.py`, `mdlite.py`, `charts.py` | Section builders, a small Markdown reader, SVG charts |
| `src/index.html` | The page template |
| `style.css`, `app.js`, `favicon.svg` | House style (as the BRV32P site), theme toggle, nav highlight, drawers |
| `numbers_allow.txt` | Structural numbers, each with a reason |
| `check.js` | puppeteer + axe: serious/critical clean, no sideways scroll at 375 px, 44 px targets, drawers, deep links, reduced motion |
| `vercel.json` | `cleanUrls`, no trailing slash; also copied into `public/`, the deploy root |
| `og.html` | Source of `public/og.png` (render with puppeteer at 1200x630); TODO: replace with a designed card |
| `public/` | Generated output; commit it. Deployed by `tools/deploy_site.sh` (owner-run) to https://decoder-explorer.vercel.app |

Rebuild: `python3 site/build.py`. Check: `python3 site/build.py --check`.
Browser check: `NODE_PATH=<dir with puppeteer> node site/check.js` (set `AXE` to an `axe.min.js`).

Results hook: when `results/precision_sweep/summary.json` exists, the Number formats section renders its table.

Tile text for the portfolio: "Decoder Architecture Explorer: a two-layer language model running entirely in FPGA fabric (Artix-7), bit-exact against a golden model, meeting 50 MHz out of context, with every decision, investigation and bug recorded and every figure linked to its evidence."
