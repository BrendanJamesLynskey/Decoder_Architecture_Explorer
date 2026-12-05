"""The INV-06 screen (system simulation, R4) and the GPU predictions, for the home page and the lever pages.

Reads results/investigation/inv06_screening.md (the ranking, marginal-value, sensitivity and by-system tables) and
results/investigation/inv06_gpu_predictions.json. Every figure shown is the source's own text, or a percentage computed
here from the predictions file and registered as derived.
"""
import json
import re
from html import escape

import lab
import r4
from mdlite import ROOT, blob_url, inline, read, sections, table_html, tables

INV = "results/investigation"
SCREEN_MD = f"{INV}/inv06_screening.md"
PRED = f"{INV}/inv06_gpu_predictions.json"
PRED_COMMIT = "941fe21"
PRED_WHEN = "4 December 2026 at 08:41 UTC"

# the simulator's code name -> (plain name, lever page slug)
CODE = {
    "prefix": ("Prefix caching", "prefix-reuse"),
    "keep": ("Keep KV pinned over tool waits", "park-resume"),
    "swap": ("Swap KV to host over tool waits", "park-resume"),
    "adaptive": ("Adaptive KV policy over tool waits", "park-resume"),
    "chunked": ("Chunked prefill", "disaggregation"),
    "spec": ("Speculative decoding", "speculative"),
    "kv-fp8": ("FP8 KV cache", "kv-precision"),
    "kv-int4": ("INT4 KV cache", "kv-precision"),
    "disagg": ("Disaggregated prefill and decode", "disaggregation"),
    "idle-gate": ("Idle gating (saving assumed)", "idle-power"),
    "lm-head-last": ("LM head only where a token is sampled", "prefill-mode"),
    "structured": ("Structured output (token mask)", "token-mask"),
    "all": ("All levers", None),
    "all-int4": ("All levers, INT4 KV", None),
}
LEVER_CODES = {
    "prefix-reuse": ["prefix"], "park-resume": ["adaptive", "swap", "keep"], "token-mask": ["structured"], "prefill-mode": ["lm-head-last"],
    "kv-precision": ["kv-fp8", "kv-int4"], "speculative": ["spec"], "idle-power": ["idle-gate"], "disaggregation": ["disagg", "chunked"],
    "concurrency": [], "precision": [], "parallelism": [], "weights-placement": [],
}
LEVER_GPU = {"prefix-reuse": ["prefix_cache"], "token-mask": ["structured"], "kv-precision": ["kv_fp8"], "speculative": ["spec_ngram"], "disaggregation": ["chunked_prefill"]}
WHERE = [("GPU (R1-GPU, INV-04 harness on vLLM)", "GPU (INV-04 harness on vLLM)"), ("RTL or board (R2/R1)", "test engine (R2) or board (R1)"),
         ("simulation only", "simulation only (R4)")]
ASSUME_NOTE = "idle gating's saving is an assumption with no source"


def md():
    return read(SCREEN_MD)


def _tbl(head_start, hdr0=None):
    for head, hdr, rows in tables(md()):
        if head.startswith(head_start) and (hdr0 is None or hdr[0] == hdr0):
            return hdr, rows
    raise SystemExit(f"screen.py: no table under {head_start!r} in {SCREEN_MD}")


def minus(s):
    return re.sub(r"(?<![\w.])-(?=\d)", "−", s)


def codes_of(cell):
    return [c.strip("`") for c in re.findall(r"`[^`]+`", cell)]


def stack_name(code):
    if code in CODE:
        return CODE[code][0]
    return " + ".join(CODE[c][0] if c in CODE else c for c in code.split("+"))


def name_cell(code, link=True):
    code = code.strip("`")
    base = re.split(r" \(", code)[0]
    slug = CODE.get(base, (None, None))[1]
    nm = stack_name(base)
    if base == "spec" and "(" in code:
        nm += " (FP8 KV already on)"
    return f'<a href="/levers/{slug}">{escape(nm)}</a>' if (slug and link) else escape(nm)


def where_cell(s):
    for a, b in WHERE:
        s = s.replace(a, b)
    return escape(s[0].upper() + s[1:])


def robust_cell(s):
    if s == "yes":
        return "Yes: same sign in every cell and every moved input"
    s = re.sub(r"^no: ", "No: ", s)
    return escape(minus(s))


def depends_cell(s):
    return escape(s[0].upper() + s[1:])


def ranking_table(which):
    hdr, rows = _tbl("Ranking and routing" if False else which, "Rank")
    out = [f'<div class="tw" tabindex="0" role="region" aria-label="INV-06 ranking of {escape(which.lower())}, scrolls sideways"><table class="screen"><thead><tr>'
           '<th scope="col">Rank</th><th scope="col">Lever</th><th scope="col">Energy per task</th><th scope="col">Task latency (median)</th><th scope="col">Cost per successful task</th>'
           '<th scope="col">Robust?</th><th scope="col">Depends on</th><th scope="col">Input it is most sensitive to</th><th scope="col">Where it is verified</th></tr></thead><tbody>']
    for r in rows:
        rank, lever, lat, en, cost, rob, dep, lim, rung = r
        c = lever.strip("`")
        note = ""
        if "idle-gate" in c:
            note = ' <span class="asm">saving assumed: no source</span>'
        out.append(f'<tr><td>{escape(rank)}</td><th scope="row">{name_cell(lever)}{note}</th><td>{escape(minus(en))}</td><td>{escape(minus(lat))}</td><td>{escape(minus(cost))}</td>'
                   f'<td>{robust_cell(rob)}</td><td>{depends_cell(dep)}</td><td>{escape(lim)}</td><td>{where_cell(rung)}</td></tr>')
    out.append("</tbody></table></div>")
    return "".join(out)


def marginal_table():
    hdr, rows = _tbl("Marginal value inside a stack")
    out = ['<div class="tw" tabindex="0" role="region" aria-label="What each lever adds, scrolls sideways"><table class="screen"><thead><tr>'
           '<th scope="col">Lever added</th><th scope="col">To a stack of</th><th scope="col">Energy per task</th><th scope="col">Task latency (median)</th><th scope="col">Cost per successful task</th></tr></thead><tbody>']
    for lever, to, lat, en, cost in rows:
        note = ' <span class="asm">saving assumed: no source</span>' if "idle-gate" in lever else ""
        out.append(f'<tr><th scope="row">{name_cell(lever)}{note}</th><td>{escape(stack_name(to.strip("`")))}</td><td>{escape(minus(en))}</td><td>{escape(minus(lat))}</td><td>{escape(minus(cost))}</td></tr>')
    out.append("</tbody></table></div>")
    return "".join(out)


def plain_table(head_start, label, hdr0):
    hdr, rows = _tbl(head_start, hdr0)
    rows = [[(name_cell(c) if i == 0 else c) for i, c in enumerate(r)] for r in rows]
    h = [f'<div class="tw" tabindex="0" role="region" aria-label="{escape(label)}, scrolls sideways"><table class="screen"><thead><tr>']
    h += [f'<th scope="col">{escape(c) if i else "Lever"}</th>' for i, c in enumerate(hdr)]
    h.append("</tr></thead><tbody>")
    for r in rows:
        h.append("<tr>" + f'<th scope="row">{r[0]}</th>' + "".join(f"<td>{escape(minus(c))}</td>" for c in r[1:]) + "</tr>")
    h.append("</tbody></table></div>")
    return "".join(h)


def meta():
    return json.load(open(f"{ROOT}/{INV}/inv06_screening.json"))["meta"]


def method_line():
    return lab.mtag("R4") + " " + method_text()


def method_text():
    m = meta()
    src = f'<a href="{blob_url(SCREEN_MD)}"><code>{SCREEN_MD}</code></a>'
    return (f'Disaggregated_Inference_Sim at commit <code>{m["simulator_commit"]}</code>, sweep of 4 December 2026: {m["jobs"]:,} simulated runs, nothing measured on hardware. '
            f'Twelve cells: Llama-3-8B and Llama-3-70B on an H100, a B200 and the illustrative SRAM chip, each under the assumed agent trace (<code>agent</code>, INV-01) and the measured one '
            f'(<code>agent-measured</code>, INV-03). Two instances at {m["reference_rate_sessions_per_s"]} sessions per second, seed {m["seed"]}. A gain is the change from the baseline of the same scenario '
            f'(paged KV, KV freed at every tool wait, no cache), positive better, shown as the median [lowest, highest] over the twelve cells. <b>Robust</b> means better by more than 0.5% in every cell and in every '
            f'one-at-a-time move of an uncertain input. A screen, not a full factorial: two inputs moved together are not measured. Source: {src}.')


def caveat_html():
    return ('<p class="callout"><b>Read the gains against the baseline with care.</b> The baseline frees a session\'s KV at every tool wait and has no cache, so every lever that stops that recomputation looks large '
            'against it, and the same saving is counted again for each such lever. Several cells are also saturated at the reference load: queueing dominates task latency there, so a latency gain is partly a queueing gain. '
            'The first table, <i>what each lever adds</i>, removes the double count; the second shows the gain against the bare baseline.</p>')


def readings():
    """Plain-headline readings of the screen. Each figure is the screen's own text."""
    st = {r[1].strip("`"): r for r in _tbl("Stacks", "Rank")[1]}
    s = {r[1].strip("`"): r for r in _tbl("Single levers", "Rank")[1]}
    mg = {(r[0].strip("`"), r[1].strip("`")): r for r in _tbl("Marginal value inside a stack")[1]}
    byc = {r[0].strip("`"): r for r in _tbl("Energy-per-task gain by system")[1]}
    m = minus
    en = lambda c: m(s[c][3])
    items = [
        ("Prefix caching and the tool-wait KV policies are one saving, not two.",
         f'Against the bare baseline prefix caching gives {en("prefix")} energy per task and the adaptive KV policy {en("adaptive")}. Once a prefix cache exists the adaptive policy adds {m(mg[("adaptive", "prefix")][3])} '
         f'energy per task and keeping the KV pinned adds {m(mg[("keep", "prefix")][3])}; swapping to host memory changes task latency by {m(mg[("swap", "prefix")][2])}, a loss. '
         f'Of the three, only the adaptive policy is robust.'),
        ("Prefix caching is large and robust, and a GPU can check it.",
         f'Energy per task {en("prefix")}, task latency {m(s["prefix"][2])}, cost per successful task {m(s["prefix"][4])}, with the same sign in every cell and every moved input. '
         f'The input it is most sensitive to is the shared-prefix length. It is the first lever checked on GPUs (below).'),
        ("Speculative decoding adds the most after the cache levers, and rests on an assumed acceptance rate.",
         f'Added to prefix caching, the adaptive policy, chunked prefill and FP8 KV it adds {m(mg[("spec (and fp8 KV already on)", "prefix+adaptive+chunked+kv-fp8")][2])} task latency and '
         f'{m(mg[("spec (and fp8 KV already on)", "prefix+adaptive+chunked+kv-fp8")][3])} energy per task. Alone, its energy gain ({en("spec")}) changes sign across the moved inputs, '
         f'and the acceptance rate (0.7 assumed in the screen, 0.5 and 0.9 tried) is an assumption.'),
        ("Idle gating is never worse, and small on GPUs.",
         f'Energy per task {en("idle-gate")} over the twelve cells; by system, {m(byc["idle-gate"][1])} on the H100, {m(byc["idle-gate"][2])} on the B200 and {m(byc["idle-gate"][3])} on the illustrative SRAM chip. '
         f'<b>The saving it rests on, 50% of static power while a device is not executing a step (25% to 75% tried), is an assumption with no source</b>; wake-up latency and entry thresholds are not modelled. '
         f'The sweep exists to show how much the assumption matters.'),
        ("Disaggregating prefill and decode loses on its own, and it is not robust with a cache.",
         f'Alone it gives {m(s["disagg"][2])} task latency and {m(s["disagg"][3])} energy per task, and its sign changes across the moved inputs. A prefix cache added to it adds {m(mg[("prefix", "disagg")][3])} energy per task. '
         f'The negative result is kept.'),
        ("Chunked prefill, the LM-head skip and structured output are near zero at system level.",
         f'Median energy per task {en("chunked")}, {en("lm-head-last")} and {en("structured")}. The LM-head skip is already in serving stacks; structured output matters for validity, and its figure rests on an assumed parse-failure probability.'),
        ("Everything stacked removes most of the energy and cost of the bare baseline, and says little about what each lever adds.",
         f'All levers together give {m(st["all"][3])} energy per task and {m(st["all"][4])} cost per successful task against the bare baseline, robust. It is a ceiling on what the levers together remove, not a sum of their gains.'),
    ]
    return ('<ol class="finds">' + "".join(f"<li class=\"find\"><b>{h}</b><p>{b}</p></li>" for h, b in items) + "</ol>")


# ======================================================================================================================
# GPU predictions
# ======================================================================================================================
def preds():
    return json.load(open(f"{ROOT}/{PRED}"))


GPUS = [("t4", "T4"), ("l4", "L4"), ("a100-40g", "A100 40 GB"), ("h100", "H100")]
CONF = [("prefix_cache", "Prefix caching"), ("kv_fp8", "FP8 KV cache"), ("chunked_prefill", "Chunked prefill"), ("spec_ngram", "Speculative decoding (n-gram)"),
        ("structured", "Structured output"), ("all_on", "All levers together")]


def _rows(preset="colab", conc=8):
    d = preds()
    out = {}
    for r in d["rows"]:
        if r["sweep_preset"] != preset or r["concurrency"] != conc:
            continue
        out.setdefault((r["gpu"], r["config"]), []).append(r)
    return out


def _cell(rows, alpha_range=False):
    if not rows:
        return "not predicted"
    r0 = rows[0]
    if "skipped" in r0:
        return "not run on this GPU: needs compute capability 8.0 or later"
    if r0["config"] in ("spec_ngram", "all_on"):
        by = {r["alpha_assumption"]: r for r in rows}
        j = [by[a]["delta_pct"]["j_per_task"] for a in sorted(by)]
        l = [by[a]["delta_pct"]["task_latency_p50_s"] for a in sorted(by)]
        pj = lab.pct(by[0.5]["delta_pct"]["j_per_task"], 0, "GPU prediction, committed 2026-12-04 (inv06_gpu_predictions.json), rounded")
        pl = lab.pct(by[0.5]["delta_pct"]["task_latency_p50_s"], 0, "GPU prediction, committed 2026-12-04 (inv06_gpu_predictions.json), rounded")
        rj = f'[{lab.pct(min(j), 0, "GPU prediction range, rounded")}, {lab.pct(max(j), 0, "GPU prediction range, rounded")}]'
        rl = f'[{lab.pct(min(l), 0, "GPU prediction range, rounded")}, {lab.pct(max(l), 0, "GPU prediction range, rounded")}]'
        return f'energy {pj} {rj}, latency {pl} {rl}'
    p = r0["delta_pct"]
    if r0["config"] == "structured":
        return "no change predicted (no model of it in the simulator)"
    return (f'energy {lab.pct(p["j_per_task"], 0, "GPU prediction, rounded")}, latency {lab.pct(p["task_latency_p50_s"], 0, "GPU prediction, rounded")}')


def gpu_table(configs=None, caption=True):
    rows = _rows()
    configs = configs or [c for c, _ in CONF]
    names = dict(CONF)
    h = ['<div class="tw" tabindex="0" role="region" aria-label="GPU predictions, not yet measured, scrolls sideways"><table class="screen pred"><thead><tr><th scope="col">Lever</th>']
    h += [f'<th scope="col">{n}</th>' for _, n in GPUS]
    h.append('<th scope="col">Status</th></tr></thead><tbody>')
    for c in configs:
        h.append(f'<tr><th scope="row">{names[c]}</th>' + "".join(f"<td>{_cell(rows.get((g, c)))}</td>" for g, _ in GPUS)
                 + '<td><span class="badge pending">prediction, not yet measured</span></td></tr>')
    h.append("</tbody></table></div>")
    return "".join(h)


def gpu_method_html():
    d = preds()
    return (f'<p class="src">{lab.mtag("R4", "")} Predictions of the simulator (commit <code>{d["simulator_commit"]}</code>) on datasheet device presets, uncalibrated, committed in '
            f'<a href="https://github.com/BrendanJamesLynskey/Inference_Architecture_Lab/commit/{PRED_COMMIT}"><code>{PRED_COMMIT}</code></a> on {PRED_WHEN}, before any GPU run. '
            f'Closed-loop interactive sessions, 8 concurrent, the Colab sweep preset; Llama-3.2-1B on the T4 and L4, Llama-3.1-8B on the A100 and H100; change from the same GPU\'s baseline (no lever). '
            f'One repeat, no run-to-run spread predicted. Source: <a href="{blob_url(PRED)}"><code>{PRED}</code></a>.</p>')


def gpu_assumptions_html():
    return ('<ul><li>Speculative decoding: the n-gram acceptance rate (0.5 per drafted token, 0.3 to 0.7 shown as the bracket) is an assumption, and the simulator\'s one-layer draft head stands in for a near-free n-gram drafter.</li>'
            '<li>Structured output has no model in the simulator: its prediction is no change, and a measured change would be new information.</li>'
            '<li>The power figures of the device presets are illustrative, the T4 and L4 ones most of all; no warm-up phase, network or tokenisation time is modelled, and tool waits are the capped means the harness replays.</li>'
            '<li>FP8 KV needs compute capability 8.0 or later, so it is not run on the T4.</li></ul>')


# ======================================================================================================================
# Lever pages
# ======================================================================================================================
def _single(code):
    for r in _tbl("Single levers", "Rank")[1]:
        if r[1].strip("`") == code:
            return r
    return None


def _marginals(code):
    return [r for r in _tbl("Marginal value inside a stack")[1] if r[0].strip("`").split(" (")[0] == code]


def lever_screen(slug):
    codes = LEVER_CODES.get(slug, [])
    out = []
    if slug == "concurrency":
        _, items = sections(md(), 3)
        body = [b for t, b in items if t.startswith("Concurrency")]
        if body:
            out.append(f'<p>{inline(body[0].replace(chr(10), " "))}</p><p class="src">{method_line()}</p>')
    rows = [_single(c) for c in codes if _single(c)]
    if rows:
        h = ['<div class="tw" tabindex="0" role="region" aria-label="This lever in the INV-06 screen, scrolls sideways"><table class="screen"><thead><tr><th scope="col">Lever</th><th scope="col">Energy per task</th>'
             '<th scope="col">Task latency (median)</th><th scope="col">Cost per successful task</th><th scope="col">Robust?</th><th scope="col">Input it is most sensitive to</th><th scope="col">Where it is verified</th></tr></thead><tbody>']
        for rank, lever, lat, en, cost, rob, dep, lim, rung in rows:
            note = ' <span class="asm">saving assumed: no source</span>' if "idle-gate" in lever else ""
            h.append(f'<tr><th scope="row">{name_cell(lever, False)}{note}</th><td>{escape(minus(en))}</td><td>{escape(minus(lat))}</td><td>{escape(minus(cost))}</td><td>{robust_cell(rob)}</td><td>{escape(lim)}</td><td>{where_cell(rung)}</td></tr>')
        h.append("</tbody></table></div>")
        out.append("".join(h))
        mg = [m for c in codes for m in _marginals(c)]
        if mg:
            h = ['<p><b>What it adds once other levers are in place</b> (median [lowest, highest] over the twelve cells):</p>'
                 '<div class="tw" tabindex="0" role="region" aria-label="Marginal value, scrolls sideways"><table class="screen"><thead><tr><th scope="col">Lever added</th><th scope="col">To a stack of</th><th scope="col">Energy per task</th>'
                 '<th scope="col">Task latency (median)</th><th scope="col">Cost per successful task</th></tr></thead><tbody>']
            for lever, to, lat, en, cost in mg:
                h.append(f'<tr><th scope="row">{name_cell(lever, False)}</th><td>{escape(stack_name(to.strip("`")))}</td><td>{escape(minus(en))}</td><td>{escape(minus(lat))}</td><td>{escape(minus(cost))}</td></tr>')
            h.append("</tbody></table></div>")
            out.append("".join(h))
        else:
            out.append('<p class="src">The screen has no stack in which this lever is added to others, so no marginal value is listed.</p>')
        out.append(f'<p class="src">{method_line()}</p>')
        if any("idle-gate" in c for c in codes):
            out.append('<p class="callout"><b>The saving behind this row is an assumption with no source.</b> The screen assumes 50% of static power is saved while a device is not executing a step (25% to 75% tried). '
                       'Wake-up latency and gating entry thresholds are not modelled. The test engine is where the saving and the wake cost can be measured.</p>')
    elif slug != "concurrency":
        out.append('<p class="nym">Not in the INV-06 screen: the simulator has no model of this lever.</p>')
    cfgs = LEVER_GPU.get(slug)
    if cfgs:
        out.append(f'<h3>On real GPUs: prediction, committed first</h3><p>The predictions below were committed before the first GPU run; that run is set against them in the <a href="https://github.com/BrendanJamesLynskey/Inference_Architecture_Lab/blob/main/results/investigation/inv04_gpu_energy_l4.md">INV-04 write-up</a>.</p>{gpu_table(cfgs)}{gpu_method_html()}')
    elif slug == "concurrency":
        out.append('<h3>On real GPUs</h3><p>Concurrency is an axis of the GPU harness (1, 2, 8 and 32 concurrent sessions in the predictions); tokens per second per GPU against latency is the first thing a real GPU shows. '
                   'Every predicted change in the <a href="/#gpus">GPU section</a> is for a given concurrency.</p>')
    return "".join(out)


def evidence_rows(slug):
    out = []
    for c in LEVER_CODES.get(slug, []):
        r = _single(c)
        if not r:
            continue
        rank, lever, lat, en, cost, rob, dep, lim, rung = r
        extra = "; the saving is an assumption with no source (50% of static power, 25% to 75% tried)" if c == "idle-gate" else ""
        out.append((f'{escape(stack_name(c))}: energy per task {escape(minus(en))}, task latency {escape(minus(lat))}, cost per successful task {escape(minus(cost))}, against the bare baseline (median [lowest, highest] over twelve cells)',
                    "INV-06 screen: " + method_text().split(" Source:")[0],
                    f'{robust_cell(rob)}; most sensitive to {escape(lim)}{extra}', f'<a href="{blob_url(SCREEN_MD)}">source</a>'))
    return out


# ======================================================================================================================
# Home page parts
# ======================================================================================================================
def hw_cells():
    s = {r[1].strip("`"): r for r in _tbl("Single levers", "Rank")[1]}
    mg = {(r[0].strip("`"), r[1].strip("`")): r for r in _tbl("Marginal value inside a stack")[1]}
    byc = {r[0].strip("`"): r for r in _tbl("Energy-per-task gain by system")[1]}
    m = minus
    pf = meta()
    idle = (f'Energy per task {m(s["idle-gate"][3])} over the twelve cells (median [lowest, highest]); by system {m(byc["idle-gate"][1])} on the H100, {m(byc["idle-gate"][2])} on the B200 and '
            f'{m(byc["idle-gate"][3])} on the illustrative SRAM chip, growing with the tool-wait fraction. Never worse than the baseline. '
            f'<b>The saving it rests on, 50% of static power while idle (25% to 75% tried), is an assumption with no source.</b>')
    park = (f'Against the bare baseline: adaptive policy {m(s["adaptive"][3])} energy per task, swap {m(s["swap"][3])}, keep {m(s["keep"][3])}. Once a prefix cache exists, the adaptive policy adds {m(mg[("adaptive", "prefix")][3])} '
            f'and keep {m(mg[("keep", "prefix")][3])}; swap changes task latency by {m(mg[("swap", "prefix")][2])}, a loss, and is worse than discarding on the SRAM chip. A candidate mostly where device memory is short.')
    mask = (f'Structured output: energy per task {m(s["structured"][3])}, task latency {m(s["structured"][2])}: a few per cent at most, set by an assumed parse-failure probability '
            f'({pf["parse_failure_assumed"]}, range {pf["parse_failure_range"][0]} to {pf["parse_failure_range"][1]}). Its cycle cost is what the engine adds.')
    return {"hwidle": idle, "hwpark": park, "hwmask": mask}


def home_parts():
    m = meta()
    src = f'<a href="{blob_url(SCREEN_MD)}"><code>{SCREEN_MD}</code></a>'
    return {"screennruns": f'{m["jobs"]:,}', "screencaveat": caveat_html(), "screenreadings": readings(), "screenmethod": method_line(),
            "screenmarginal": marginal_table(), "screensingle": ranking_table("Single levers"),
            "screenstacks": ranking_table("Stacks"), "screensens": plain_table("Sensitivity", "Sensitivity of each gain", "Lever"),
            "screensys": plain_table("Energy-per-task gain by system", "Gain by system", "Lever"),
            "predwhen": f'{PRED_WHEN} (commit <a href="https://github.com/BrendanJamesLynskey/Inference_Architecture_Lab/commit/{PRED_COMMIT}"><code>{PRED_COMMIT}</code></a>)',
            "gputable": gpu_table(), "gpumethod": gpu_method_html(), "gpuassume": gpu_assumptions_html(),
            "screenmethodshort": f'INV-06, {lab.mtag("R4")} median [lowest, highest] over twelve cells, simulator commit <code>{m["simulator_commit"]}</code>, sweep of 4 December 2026. Source: {src}.', **hw_cells()}
