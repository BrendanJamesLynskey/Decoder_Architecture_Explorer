# site/: the Inference Architecture Lab website

Several pages, built from the repository's documents, results and the R3 engine model. Python standard library and
PyYAML only; no npm build step.

| Page | Built from |
|------|------------|
| `/` home | `src/home.html`, in story order: the question, the workload (INV-03 charts and table), the screen (INV-06 marginal-value and ranking tables from `results/investigation/inv06_screening.md`, with the INV-02 findings in a drawer), verified on GPUs (the committed predictions in `inv06_gpu_predictions.json`, labelled "prediction, not yet measured"), where the hardware design matters (the INV-06 hardware candidates), the lever grid, and links to the method and test-engine pages. `screen.py` builds the screen and GPU parts |
| `/levers/<slug>` | One page per lever, all in the same order: what it is (plain words, maths beside a hero diagram), why agentic workloads care, what the system simulation and GPUs say (the INV-06 row, marginal value and GPU prediction), then on the test engine (stepped animation, trend chart, calculator, with its scale limit stated first), the evidence by rung (R4 first), further reading. Full pages: `src/levers/<slug>.html`; the others are generated from `docs/levers.yaml` with the what, why, screen, evidence and reading sections written and the test-engine section marked "not yet" |
| `/method` | `src/method.html`: how to read a figure, metrics, workload, the ladder, levers by rung, system simulation (R4), the screen (INV-06) and device calibration (INV-07), calibration of the engine model, limits, research questions (`docs/investigation.md`), phases and toolset, and the glossary (`glossary.yaml`) |
| `/instrument` | `src/instrument.html`, the test-engine page (URL unchanged): first results on the engine (INV-01), then its full record (pipeline, engine, agent features, specification, verification, bugs, power, LayerNorm, LayerNorm acceptance and top-k timing (INV-14, DEC-15), number formats, next) |
| `/decisions` | `src/decisions.html`: the decision and investigation log (`docs/decisions.yaml`) |

| Path | Contents |
|------|----------|
| `build.py` | Builds `public/`; `--check` exits 1 if `public/` or `tests/expected.json` is stale, a `{{fact:key}}` figure is not in its document, an evidence path or an internal link target is missing, a visible number is in no source file or `numbers_allow.txt`, or a forbidden word appears (employer names, first-person words, "added later" labels, the banned assistant phrase); also fails if the h1, the hero lead's first sentence (quoted on the landing card, checked byte for byte) or `og:description` differs |
| `lab.py` | The investigation pages: ladder and hero diagrams (hand-placed SVG), charts, lever table and pages, method page; exports the R3 model's coefficients (`public/r3.json`, also embedded in each full lever page) after checking them against the model at every position; writes `tests/expected.json` (Python reference values for the browser tests) |
| `lab.js` | Animations and calculators on the lever pages. `runTask()` mirrors `scripts/inv01_task_costs.py` `Runner.run_task`; every coefficient comes from the exported JSON. Controls: play/pause, step, scrub, speed, reset, keyboard; reduced motion starts paused; off-screen animations pause |
| `screen.py` | The INV-06 screen: marginal-value, ranking, stack, sensitivity and by-system tables from `inv06_screening.md`; the GPU prediction table from `inv06_gpu_predictions.json` (percentages computed here are registered as derived numbers); each lever page's screen section |
| `r4.py` | The R4 content (INV-02 system-simulation results, INV-05 node-energy table): the home page's Findings so far and interactivity-against-throughput chart, each lever's R4 evidence rows and charts, the method page's System simulation (R4) and node-energy sections. Computed from `inv02_agentic.json` and `inv05_node_energy.json`; the build fails if a percentage it prints is not in `inv02_system_levers.md` |
| `arch.py` | "What an architect needs to know": the home page's 14 decisions rendered from `results/investigation/design_decisions.json` (confidence counts computed and asserted), the Tool calls (INV-09) and Memory hierarchy (INV-08) evidence sections, the two pages `/levers/tool-calls` and `/levers/memory-hierarchy` (listed under `families:` in `docs/levers.yaml`), and the method subsections. `build.py` fails if a number in these blocks is in none of `design_decisions.json`, `inv08_*.json`, `inv09_*.json`, is not computed from them, and is not in `arch_allow.txt` with a reason |
| `crossover.py` | "Speed-first or capacity-first" (INV-15): the home page's section and `/levers/speed-vs-capacity` (third entry under `families:` in `docs/levers.yaml`). The crossover maps, time-split bars and limits diagram are drawn from `results/investigation/inv15_speed_vs_capacity.json`; `check_map()` re-reads each SVG and asserts every cell's winner and ratio and every measured workload's position equal the JSON; its numbers join `arch.py`'s trace (the JSON is in `arch.JSONS`) |
| `arch_allow.txt` | Structural numbers of the architect blocks, each with a reason (currently empty: every number traces to the four files) |
| `drawers.py` | The drawer layout, applied by `build.py` to every page after the placeholders are filled (numbers inside drawers are still traced). `drawerise()`: a `.finding` keeps its h3 and first paragraph and moves its method line and caveat into a drawer; a `li.find` keeps its bold title; the "Corrected 5 Dec 2026" note becomes one line with its own drawer (`#corrected`); in each section the first figure, or the first table, stays visible and every further figure or table goes into a drawer named after its caption or heading. `fold_sections()` (method and test-engine pages): a long section keeps its heading and first paragraph, and the rest sits in one drawer `#d-<section id>`; Specification and Verification stay open. `answers()` builds the home page's answer panel from the generated findings (never reworded). To hide something by hand, write `<details class="drawer" id="..."><summary>...</summary>...</details>` in `src/*.html`: content stays in the page, links to any id inside open the drawer (`app.js`), and drawers open for print |
| `facts.py` | Figures quoted in prose: text shown, document, text that must be in it |
| `sections.py`, `mdlite.py`, `charts.py` | Section builders for the instrument and decisions pages, a small Markdown reader, SVG charts |
| `glossary.yaml` | Every term the lever pages link to; the build fails if a lever names a missing term |
| `src/layout.html` | Shared header, navigation (Specification, Verification and Decisions stay prominent) and footer |
| `style.css`, `app.js`, `favicon.svg` | House style (as the BRV32P site), theme toggle, nav highlight, drawers |
| `numbers_allow.txt` | Structural numbers, each with a reason |
| `check.js` | puppeteer + axe on every page, light and dark, 375 and 1280 px: serious/critical clean, no sideways scroll, 44 px targets, drawers, deep links across pages, reduced motion. Lever pages: each animation plays, steps, scrubs and resets with no console errors, its key frames equal the Python model's, and each calculator equals the Python model at three or more points |
| `tests/expected.json` | Generated by `build.py` from the Python model; read by `check.js` |
| `vercel.json` | `cleanUrls`, no trailing slash; also copied into `public/`, the deploy root |
| `og.html` | Source of `public/og.png` (render with puppeteer at 1200x630) |
| `public/` | Generated output; commit it. Deployed by `tools/deploy_site.sh` (owner-run) to https://inference-architecture-lab.vercel.app |

Rebuild: `python3 site/build.py`. Check: `python3 site/build.py --check`.
Browser check (a heavy job: take a slot): `NODE_PATH=<dir with puppeteer> node site/check.js` (set `AXE` to an `axe.min.js`).

Adding a lever page: add the lever to `docs/levers.yaml` (`page: stub` gives the generated page); for a full page, set
`page: full`, write `src/levers/<slug>.html` in the same seven sections, add its scenario to `lab.SCEN` and its reference
values to `lab.expected()`, and its animation and calculator to `lab.js`.

Results hook: when `results/precision_sweep/summary.json` exists, the Number formats section renders its table.

Tile text for the portfolio: "Inference Architecture Lab: Which improvements make agent workloads faster and cheaper, and where does each stop paying? Each is screened in a system simulation driven by real agent traces, checked on real GPUs against predictions committed in advance, and, where the hardware design decides the answer, measured as a mechanism on a test engine."
