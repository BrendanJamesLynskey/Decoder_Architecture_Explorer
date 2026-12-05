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
VS = f"{INV}/inv04_gpu_vs_prediction.json"
WRITEUP = f"{INV}/inv04_gpu_energy_l4.md"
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
            f'Twelve cells: Llama-3-8B and Llama-3-70B on an H100, a B200 and the new entrant\'s illustrative SRAM chip design (simulated, not a product), each under the assumed agent trace (<code>agent</code>, INV-01) and the measured one '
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
    h = ['<div class="tw" tabindex="0" role="region" aria-label="GPU predictions on four GPUs, scrolls sideways"><table class="screen pred"><thead><tr><th scope="col">Lever</th>']
    h += [f'<th scope="col">{n}</th>' for _, n in GPUS]
    h.append('<th scope="col">Status</th></tr></thead><tbody>')
    for c in configs:
        h.append(f'<tr><th scope="row">{names[c]}</th>' + "".join(f"<td>{_cell(rows.get((g, c)))}</td>" for g, _ in GPUS)
                 + '<td><span class="badge pending">L4 measured above; the other three not yet measured</span></td></tr>')
    h.append("</tbody></table></div>")
    return "".join(h)


# ----------------------------------------------------------------------------------------------------------------------
# The first measured GPU run against the committed predictions (INV-04b), from inv04_gpu_vs_prediction.json
# ----------------------------------------------------------------------------------------------------------------------
TAG_MEAS = '<span class="mtag rn">R1-GPU measured</span>'
TAG_PRED = '<span class="mtag r4">R4 prediction</span>'
VS_WHY = "GPU run against its committed prediction (inv04_gpu_vs_prediction.json), rounded"
READING_TEXT = {"like for like": "Like for like", "different mechanism": "Different mechanism: the prediction used a draft head that costs compute, the run n-gram lookup that costs none",
                "workload changed": "Workload changed: the task asked for less output", "contaminated": "Contaminated: contains structured output, so the task asked for less output"}


def vs():
    return json.load(open(f"{ROOT}/{VS}"))


def _vs_rows(configs=None):
    return [r for r in vs()["rows"] if configs is None or r["config"] in configs]


def _p(v, why=VS_WHY):
    return lab.pct(v, 1, why)


def _pp(v):
    return _p(v) if v else "no change"


def _pred_cell(r):
    t = _p(r["j_per_task_predicted_pct"]) if r["j_per_task_predicted_pct"] else "No change (no model of it in the simulator)"
    rg = r["j_per_task_predicted_range_pct"]
    if rg:
        t += f' <span class="asm">[{_p(rg[0])}, {_p(rg[1])} for acceptance 0.7 to 0.3]</span>'
    return t


def _out_cell(r):
    o = r["output_tokens_per_task_vs_baseline_pct"]
    return "Same as the baseline" if abs(o) < 0.05 else f'{_p(o)} against the baseline'


def _sign_cell(r):
    if r["sign"] == "differs":
        return '<span class="badge neg">differs</span>'
    return {"agrees": "Agrees", "not compared": "Not compared"}[r["sign"]]


def _reading_cell(r):
    t = READING_TEXT[r["reading"]]
    return escape(t + ("; harness artefact suspected, re-run pending" if r["rerun_pending"] else ""))


def gpu_vs_table(configs=None):
    names = dict(CONF)
    h = ['<div class="tw" tabindex="0" role="region" aria-label="First GPU run against its committed predictions, scrolls sideways"><table class="screen pred"><thead><tr>'
         f'<th scope="col">Lever</th><th scope="col">Concurrent sessions</th><th scope="col">Predicted, energy per task {TAG_PRED}</th><th scope="col">Measured, energy per task {TAG_MEAS}</th>'
         '<th scope="col">Sign</th><th scope="col">Output tokens per task</th><th scope="col">Reading</th></tr></thead><tbody>']
    for r in _vs_rows(configs):
        nm = escape(names[r["config"]])
        h.append(f'<tr><th scope="row">{nm}</th><td>{r["concurrency"]}</td><td>{_pred_cell(r)}</td><td>{_p(r["j_per_task_measured_pct"])}</td><td>{_sign_cell(r)}</td>'
                 f'<td>{_out_cell(r)}</td><td>{_reading_cell(r)}</td></tr>')
    h.append("</tbody></table></div>")
    return "".join(h)


def gpu_vs_lead():
    """The one-sentence reading that opens the GPU section."""
    d = vs()
    s = d["summary"]
    rows = {(r["config"], r["concurrency"]): r for r in d["rows"]}
    sp2, sp8 = rows[("spec_ngram", 2)], rows[("spec_ngram", 8)]
    assert s["sign_differs"] == ["spec_ngram@2", "spec_ngram@8"]
    num = lambda v: lab.fnum(v, 0, VS_WHY)
    return (f'{TAG_MEAS} against {TAG_PRED}: on the first GPU run the sign of the change in energy per task agreed with the prediction in {s["sign_agrees"]} of {s["sign_compared"]} comparable rows. '
            f'The two that differed are the n-gram speculation rows: the run measured a saving of {lab.fnum(abs(sp2["j_per_task_measured_pct"]), 1, VS_WHY)}% at 2 concurrent sessions and {lab.fnum(abs(sp8["j_per_task_measured_pct"]), 1, VS_WHY)}% at 8, '
            f'and the prediction was a rise of {lab.fnum(sp2["j_per_task_predicted_pct"], 1, VS_WHY)}% and {lab.fnum(sp8["j_per_task_predicted_pct"], 1, VS_WHY)}%.')


def gpu_vs_read():
    d = vs()
    s = d["summary"]
    rows = {(r["config"], r["concurrency"]): r for r in d["rows"]}
    pc2, pc8 = rows[("prefix_cache", 2)], rows[("prefix_cache", 8)]
    return (f'<p>Prefix caching is the one lever the run confirms: measured {_p(pc2["j_per_task_measured_pct"])} and {_p(pc8["j_per_task_measured_pct"])} against {_p(pc2["j_per_task_predicted_pct"])} and {_p(pc8["j_per_task_predicted_pct"])} predicted, '
            f'with the same output as the baseline. FP8 KV cache and chunked prefill agree in sign at changes too small for one repeat to separate from noise. Structured output and the all-levers row changed the task itself, so they are not a clean test. '
            f'Median error of the prediction: {lab.fnum(s["median_abs_error_pp_clean_rows"], 1, VS_WHY)} percentage points over the {s["clean_rows"]} prefix-cache, FP8 and chunked-prefill rows, '
            f'{lab.fnum(s["median_abs_error_pp_all_rows"], 1, VS_WHY)} over all {s["rows"]} rows.</p>')


def gpu_vs_method_html():
    d = vs()
    return (f'<p class="src">{TAG_MEAS} {TAG_PRED} Predicted: the simulator on the datasheet L4 preset, committed before the run (<code>{PRED}</code>, commit '
            f'<a href="https://github.com/BrendanJamesLynskey/Inference_Architecture_Lab/commit/{PRED_COMMIT}"><code>{PRED_COMMIT}</code></a>, {PRED_WHEN}); n-gram speculation and the all-levers row at an assumed acceptance of 0.5, with the bracket for 0.7 to 0.3. '
            f'Measured: {escape(d["model"].split("/")[-1])} in bfloat16 under vLLM on one {escape(d["device"])}, 4 December 2026, closed-loop sessions of the interactive class of INV-03 scaled to a tenth, 6 sessions at 2 concurrent and 24 at 8, '
            f'energy from the GPU\'s cumulative counter (board power only), one repeat per point. Change in joules per task from the baseline at the same concurrency; a sign is compared only when both changes are at least 0.5% in size. '
            f'Sources: <a href="{blob_url(VS)}"><code>{VS}</code></a>, generated by <code>scripts/gpu_power/vs_prediction.py</code> from the run\'s analysis; write-up <a href="{blob_url(WRITEUP)}"><code>{WRITEUP}</code></a>.</p>')


def gpu_vs_idle_html():
    s = vs()["summary"]
    f = lambda v, nd=1: lab.fnum(v, nd, VS_WHY)
    return (f'<p>Idle power: the L4 drew {f(s["idle_power_w_min"])} to {f(s["idle_power_w_max"])} W with the model loaded and no request, against a power limit of {f(s["power_limit_w"], 0)} W, measured for 60 s in each run. '
            f'Energy per task counts the whole window, tool waits included (capped at 5 s), so a large share of it is idle power; the share, and what it means for idle gating, are in the <a href="{blob_url(WRITEUP)}">write-up</a>. '
            f'Idle power was measured with no request in flight, not between the steps of a busy session.</p>')


def gpu_vs_caveats_html():
    d = vs()
    s = d["summary"]
    rows = {(r["config"], r["concurrency"]): r for r in d["rows"]}
    f = lambda v, nd=1: lab.fnum(v, nd, VS_WHY)
    return ('<ul><li>One repeat per configuration and concurrency, so there is no spread; changes of a few per cent cannot be told from noise.</li>'
            '<li>A 1B-parameter model on one L4, an inference part with a low idle power; a larger model or a larger part would behave differently, and so would a real agent session (the workload is synthetic, fitted to INV-03, with tool waits capped at 5 s).</li>'
            f'<li>Structured output changes the workload: the model stops when the JSON is complete, so output tokens per task fell by {f(abs(rows[("structured", 2)]["output_tokens_per_task_vs_baseline_pct"]))}% at 2 sessions and {f(abs(rows[("structured", 8)]["output_tokens_per_task_vs_baseline_pct"]))}% at 8. Its energy per task is a different task, not a speed-up, and whether its output was valid JSON was not checked. '
            'The all-levers row contains it.</li>'
            f'<li>N-gram speculation: the run measured acceptance of {f(100 * s["ngram_acceptance_measured"])}% of drafted tokens, inside the range assumed for the prediction, so the sign miss is mostly a prediction-model gap (a draft head that costs compute against a lookup that costs none). '
            'The prompt text of the run repeats more than typical source code, which can raise acceptance; a re-run with less repetitive prompts is pending, and so is a re-run of structured output.</li>'
            '<li>Negative results are kept: both n-gram speculation rows differ in sign, and the structured prediction of no change missed the change of workload.</li></ul>')


# ======================================================================================================================
# INV-22: the n-gram (prompt-lookup) drafter, calibrated on the first GPU run
# ======================================================================================================================
NG = f"{INV}/inv22_ngram_drafter.json"
NG_MD = f"{INV}/inv22_ngram_drafter.md"
NG_PRED = f"{INV}/inv22_respec_prediction_2026-12-05.json"
NG_WHY = "INV-22 prompt-lookup drafter (inv22_ngram_drafter.json), rounded"
TAG_CAL = '<span class="mtag r4">R4 calibrated on the run</span>'


def ng():
    return json.load(open(f"{ROOT}/{NG}"))


def _ng(v, nd=1):
    return lab.pct(v, nd, NG_WHY)


def _ngn(v, nd=1):
    return lab.fnum(v, nd, NG_WHY)


def ngram_lead():
    """The home GPU section's paragraph on the two n-gram rows: why they missed, in the run's own words."""
    l4 = ng()["l4_check"]
    c2, c8 = l4
    return (f'<p>{TAG_CAL} Why the n-gram rows differed: the prediction modelled a draft head that costs compute, at an assumed acceptance of 0.5; vLLM\'s n-gram method runs no model, it looks '
            f'for the last few tokens earlier in the same request and proposes what followed. A simulator drafter of that kind, with its acceptance taken from the run\'s own server log, gives '
            f'{_ng(c2["variants"]["lookup"]["j_per_task_pct"])} and {_ng(c8["variants"]["lookup"]["j_per_task_pct"])} in energy per task against the measured {_ng(c2["measured"]["j_per_task_pct"])} and {_ng(c8["measured"]["j_per_task_pct"])}. '
            f'That is a consistency check on the same run, not a prediction; the committed prediction stands unchanged. Speed is overstated, most at 8 concurrent sessions. '
            f'<a href="/levers/speculative#ngram">The speculative decoding page</a> has the comparison of both drafters on the screen\'s cells.</p>')


def ngram_block():
    """Speculative lever page: why the first GPU run missed, the two drafters at scale, the next run's prediction."""
    o = ng()
    l4, sc = o["l4_check"], o["scale"]
    cen = "%g" % sc["central_share"]
    cells = sc["cells"]
    t = ['<div class="tw" tabindex="0" role="region" aria-label="N-gram speculation on the first L4 run: committed prediction, calibrated simulator drafter, measured, scrolls sideways"><table class="screen pred"><thead><tr>'
         '<th scope="col">Quantity</th><th scope="col">Concurrent sessions</th><th scope="col">Committed prediction, draft head</th><th scope="col">Simulator, prompt lookup, calibrated on this run</th>'
         '<th scope="col">Measured</th><th scope="col">Lookup minus measured, points</th></tr></thead><tbody>']
    for r in l4:
        v, m = r["variants"], r["measured"]
        for lab_, k in (("Energy per task", "j_per_task_pct"), ("Tokens per second per user", "tokens_per_s_per_user_pct"), ("Task latency, median", "task_latency_p50_pct")):
            e = {"j_per_task_pct": r["error_pp"]["j_per_task"], "tokens_per_s_per_user_pct": r["error_pp"]["tokens_per_s_per_user"],
                 "task_latency_p50_pct": r["error_pp"]["task_latency_p50"]}[k]
            t.append(f'<tr><th scope="row">{lab_}</th><td>{r["concurrency"]}</td><td>{_ng(v["head_alpha_0.5"][k])}</td><td>{_ng(v["lookup"][k])}</td><td>{_ng(m[k])}</td><td>{("+" if e >= 0 else "−") + _ngn(abs(e))}</td></tr>')
    t.append("</tbody></table></div>")
    gap = f'The energy gap that the committed prediction showed closes to {_ngn(abs(l4[0]["error_pp"]["j_per_task"]))} and {_ngn(abs(l4[1]["error_pp"]["j_per_task"]))} percentage points.'
    lookup_beats = sum(1 for c in cells if c["lookup"]["power"][cen]["energy_j_p50"] < c["head"]["energy_j_p50"])
    en = lambda cv: [c["lookup"][cv][cen]["energy_j_p50"] for c in cells]
    rg = lambda xs: f"{_ng(min(xs))} to {_ng(max(xs))}"
    x10 = {cv: sum(1 for c in cells if c["lookup_cost"][cv]["x10"]["energy_j_p50"] > 0) for cv in sc["curves"]}
    top = (f'<h3 id="ngram">Two drafters: why the first GPU run missed, and where each pays</h3>'
           f'<p>{TAG_CAL} The committed prediction modelled n-gram speculation as a one-layer draft head that costs compute, at an assumed acceptance of 0.5 per drafted token. '
           f'vLLM\'s n-gram method runs no model: it searches the request\'s own earlier tokens for the last few and proposes the tokens that followed. '
           f'The simulator now has a drafter of that kind (no draft compute, a small CPU search, acceptance a function of how much of the context repeats), calibrated on the first run\'s server log and the repeated text of its prompts. {gap}</p>'
           f'{"".join(t)}'
           f'<p>This is a consistency check, not a prediction: the acceptance comes from the same run. Speed is overstated, most at 8 concurrent sessions; the energy agreement does not carry over to speed.</p>'
           f'<p>{TAG_CAL} At scale, on the screen\'s twelve cells, one seed: at a repeated-4-gram share of {cen} the prompt-lookup drafter changes energy per task by {rg(en("power"))} (calibrated curve) or {rg(en("linear"))} (proportional curve), '
           f'the draft head by {rg([c["head"]["energy_j_p50"] for c in cells])}; the lookup is ahead of the head in {lookup_beats} of {len(cells)} cells on the calibrated curve. With nothing repeating it costs energy in every cell. '
           f'The share was not measured on any agent trace, so it is an axis. The assumed CPU search cost decides the outcome on the fastest chip: at ten times it the lookup costs energy in {x10["power"]} of {len(cells)} cells.</p>')
    mrows = [("Mechanism", "vLLM\'s n-gram method: the last 2 to 4 tokens are searched for earlier in the same request, the tokens that followed are the draft, the target verifies them in one pass. CPU only, no draft model (vLLM speculative decoding documentation; prompt lookup decoding, Saxena 2023; LLMA, Yang et al., arXiv:2304.04487)."),
             ("Simulator option", "<code>Speculative(drafter=\"lookup\")</code> in Disaggregated_Inference_Sim; the draft head stays the default and every earlier number is bit-identical (golden digests)."),
             ("Acceptance", f'The chance that at least j drafted tokens are accepted, as a power of the share of 4-token windows that repeat an earlier window, one exponent per position, fitted to one run (position rates {", ".join(_ngn(q, 3) for q in o["calibration"]["pooled"]["rates"])}; share {_ngn(o["calibration"]["share"]["share_output_token_weighted"], 3)}). A second curve, proportional to the share, brackets it below that share.'),
             ("Cost of the lookup", f'A CPU search of {o["assumptions"]["lookup_cost_s_per_token"]:.0e} seconds per context token per row per step, an assumption; ten times and a tenth are run.'),
             ("Check", f'Energy per task on the datasheet L4 preset, the harness\'s sessions, 4 drafted tokens; the baseline equals the committed prediction\'s baseline.'),
             ("Source", f'<a href="{blob_url(NG_MD)}"><code>{NG_MD}</code></a>, generated by <code>scripts/inv22_ngram_drafter.py</code>.')]
    meth = ('<div class="tw" tabindex="0" role="region" aria-label="Method of the prompt-lookup drafter, scrolls sideways"><table class="screen"><thead><tr><th scope="col">Item</th><th scope="col">How</th></tr></thead><tbody>'
            + "".join(f'<tr><th scope="row">{a}</th><td>{b}</td></tr>' for a, b in mrows) + '</tbody></table></div>')
    big = ['<div class="tw" tabindex="0" role="region" aria-label="Draft head against prompt lookup on the twelve cells of the screen, scrolls sideways"><table class="screen"><thead><tr>'
           f'<th scope="col">Model</th><th scope="col">System</th><th scope="col">Trace</th><th scope="col">Draft head, energy</th><th scope="col">Lookup, calibrated curve, energy</th><th scope="col">Lookup, proportional curve, energy</th>'
           '<th scope="col">Draft head, latency</th><th scope="col">Lookup, calibrated, latency</th><th scope="col">Lookup, calibrated, cost</th></tr></thead><tbody>']
    for c in cells:
        h, k, li = c["head"], c["lookup"]["power"][cen], c["lookup"]["linear"][cen]
        big.append(f'<tr><th scope="row">{escape(c["model"])}</th><td>{escape(c["system"])}</td><td>{escape(c["preset"])}</td><td>{_ng(h["energy_j_p50"])}</td><td>{_ng(k["energy_j_p50"])}</td><td>{_ng(li["energy_j_p50"])}</td>'
                   f'<td>{_ng(h["latency_s_p50"])}</td><td>{_ng(k["latency_s_p50"])}</td><td>{_ng(k["usd_per_successful_task"])}</td></tr>')
    big.append("</tbody></table></div>")
    big_p = (f'<p class="src">{TAG_CAL} Change from the same cell\'s baseline (no speculation, no other lever), median per task, one seed, share {cen}; the draft head is the screen\'s lever (gamma 3, acceptance 0.7). '
             f'The rows of the full write-up add the share axis (0 to 0.63), the CPU cost at a tenth and ten times, and each drafter on top of the four other levers.</p>')
    pr = o["respec_prediction"]
    pt = ['<div class="tw" tabindex="0" role="region" aria-label="Prediction for the next GPU run, scrolls sideways"><table class="screen pred"><thead><tr>'
          '<th scope="col">GPU</th><th scope="col">Energy per task, from the proportional to the calibrated curve</th><th scope="col">Mean acceptance length</th></tr></thead><tbody>']
    for g, v in pr.items():
        m = v["mean"]
        pt.append(f'<tr><th scope="row">{escape(g)}</th><td>{_ng(m["linear"]["j_per_task_pct"])} to {_ng(m["lookup"]["j_per_task_pct"])}</td>'
                  f'<td>{_ngn(m["linear"]["mean_acceptance_length"], 2)} to {_ngn(m["lookup"]["mean_acceptance_length"], 2)}</td></tr>')
    pt.append("</tbody></table></div>")
    pred_p = (f'<p class="src">{TAG_PRED} Committed before the next run (<code>{NG_PRED}</code>, <a href="{blob_url(NG_PRED)}">file</a>): concurrency 8, 3 repeats, the version-2 prompts, whose repeated-4-gram share is about '
              f'{_ngn(sum(r["share"] for r in pr["l4"]["repeats"].values()) / len(pr["l4"]["repeats"]), 2)}. The range is the two acceptance curves; the truth may lie outside it. '
              f'The earlier predictions are untouched.</p>')
    lim = ('<ul><li>One run, one repeat, a 1B model on an L4 fixes the acceptance at one share; neither curve is tested at another.</li>'
           '<li>The share of the run\'s prompts leaves out the model\'s own output, which a lookup also matches against, and the output length was forced.</li>'
           '<li>No repeated-n-gram share was measured on real agent context: the traces carry token counts, not text.</li>'
           '<li>The CPU search cost has no measurement behind it; a lookup that overlaps the GPU step removes its effect.</li>'
           '<li>Speed (tokens per second per user, task latency) is overstated at 8 concurrent sessions.</li></ul>')
    return (top + drawer_("Method, as labelled rows", meth) + drawer_("Draft head against prompt lookup on the twelve cells", "".join(big) + big_p)
            + drawer_("Prediction for the next GPU run", "".join(pt) + pred_p) + drawer_("Limits of this comparison", lim))


def gpu_vs_block(configs):
    """Lever page: the measured value beside the prediction for the configurations of this lever, then the full prediction table in a drawer."""
    d = vs()
    names = dict(CONF)
    by = {}
    for r in _vs_rows(configs):
        by.setdefault(r["config"], []).append(r)
    out = []
    for c, rs in by.items():
        ph = {"agrees": "agrees", "differs": "differs", "not compared": "not compared"}
        sg = f'{ph[rs[0]["sign"]]} at both' if rs[0]["sign"] == rs[1]["sign"] else " and ".join(f'{ph[r["sign"]]} at {r["concurrency"]}' for r in rs)
        pr = ("no predicted change" if not (rs[0]["j_per_task_predicted_pct"] or rs[1]["j_per_task_predicted_pct"])
              else f'{_pp(rs[0]["j_per_task_predicted_pct"])} and {_pp(rs[1]["j_per_task_predicted_pct"])} predicted')
        out.append(f'<li><b>{escape(names[c])}:</b> measured {_p(rs[0]["j_per_task_measured_pct"])} at 2 concurrent sessions and {_p(rs[1]["j_per_task_measured_pct"])} at 8, against {pr}; sign {sg}. '
                   f'{escape(rs[0]["reading_note"])}</li>')
    return (f'<h3>On real GPUs: predicted against measured</h3><ul>{"".join(out)}</ul>'
            f'{drawer_("Predicted against measured: the table for 2 and 8 concurrent sessions", gpu_vs_table(configs) + gpu_vs_method_html())}'
            f'<details class="drawer"><summary>Predictions for all four GPUs, committed before the run</summary>{gpu_table(configs)}{gpu_method_html()}</details>')


def gpu_answer():
    """One plain line for the answer panel."""
    d = vs()
    s = d["summary"]
    assert s["sign_differs"] == ["spec_ngram@2", "spec_ngram@8"]
    return (f'On the first GPU run (a 1B model on one L4), the sign of the change in energy per task agreed with the prediction in {s["sign_agrees"]} of {s["sign_compared"]} comparable rows; '
            f'the two that differed are the n-gram speculation rows. <a href="{blob_url(WRITEUP)}">INV-04 write-up</a>.')


NO_GPU_RUN = {
    "park-resume": "Not measured on a GPU. A run would switch KV offload to host memory on and off in vLLM at the same concurrency, over the tool waits the harness replays; the first run did not have it. The test engine measures the mechanism.",
    "prefill-mode": "Not measured on a GPU. Serving stacks already compute the LM head only where a token is sampled (see the screen above), so a run would need a build with the skip switched off. The test engine measures the cycle cost.",
    "precision": "Not measured on a GPU. A run would serve the same model at two weight precisions at the same concurrency; the first run changed only the precision of the KV cache.",
    "parallelism": "Not measured on a GPU. A run would serve the same model on one GPU and on two with tensor parallelism, which needs a rented machine with more than one GPU; the first run used one L4.",
    "weights-placement": "Not measured on a GPU. A run would serve the same model with part of its weights offloaded to host memory and without, at the same concurrency; the first run kept all weights on the GPU.",
}


def gpu_idle_block():
    s = vs()["summary"]
    f = lambda v, nd=1: lab.fnum(v, nd, VS_WHY)
    return (f'<h3>On real GPUs: idle power measured, gating not</h3><p>{TAG_MEAS} The first GPU run measured the quantity the saving multiplies, not the saving: the L4 drew {f(s["idle_power_w_min"])} to {f(s["idle_power_w_max"])} W '
            f'with the model loaded and no request, against a power limit of {f(s["power_limit_w"], 0)} W. No clock or power gating was applied, and a GPU\'s idle state already reflects whatever gating the vendor built in. '
            f'The run that would measure the waits themselves samples idle power in the gaps between a session\'s steps while other sessions run, from the existing power log; it has not been run. '
            f'Detail: <a href="{blob_url(WRITEUP)}">INV-04 write-up</a>.</p>')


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


def drawer_(title, inner):
    return f'<details class="drawer"><summary>{escape(title)}</summary>{inner}</details>'


def first_sentence(t):
    t = " ".join(t.split())
    m = re.search(r"\.(\s|$)", t)
    return t[:m.start() + 1] if m else t


def _gpu_line(slug):
    cfgs = LEVER_GPU.get(slug)
    names = dict(CONF)
    if cfgs:
        by = {}
        for r in _vs_rows(cfgs):
            by.setdefault(r["config"], []).append(r)
        out = []
        for c, rs in by.items():
            sg = rs[0]["sign"] if rs[0]["sign"] == rs[1]["sign"] else " and ".join(f'{r["sign"]} at {r["concurrency"]}' for r in rs)
            sg = {"agrees": "sign agrees", "differs": "sign differs", "not compared": "sign not compared"}.get(sg, "sign " + sg)
            pr = ("no change predicted" if not (rs[0]["j_per_task_predicted_pct"] or rs[1]["j_per_task_predicted_pct"])
                  else f'{_pp(rs[0]["j_per_task_predicted_pct"])} and {_pp(rs[1]["j_per_task_predicted_pct"])} predicted')
            out.append(f'Energy per task measured {_p(rs[0]["j_per_task_measured_pct"])} at 2 concurrent sessions and {_p(rs[1]["j_per_task_measured_pct"])} at 8 on one L4, against {pr}; {sg}.')
        return TAG_MEAS, " ".join(out)
    if slug == "idle-power":
        sm = vs()["summary"]
        f = lambda v, nd=1: lab.fnum(v, nd, VS_WHY)
        return TAG_MEAS, f'Idle power measured ({f(sm["idle_power_w_min"])} to {f(sm["idle_power_w_max"])} W on the L4); the gating saving was not.'
    if slug == "concurrency":
        return TAG_MEAS, "Measured at 2 and 8 concurrent sessions on one L4; every row of the GPU section is for one of them."
    return '<span class="mtag rn">R1-GPU</span>', "Not measured on a GPU yet."


def lever_summary(slug, lv, doc):
    """The short summary box that opens every lever page: what it is, the screen verdict, the GPU result, the test-engine result,
    each with its rung tag. Every figure is a string the page shows again below (tables, bullets, evidence rows)."""
    rows = []
    rows.append(("What is it?", "", escape(first_sentence(lv["what"]))))
    codes = LEVER_CODES.get(slug, [])
    sr = [_single(c) for c in codes if _single(c)]
    if sr:
        lines = []
        for rank, lever, lat, en, cost, rob, dep, lim, rung in sr:
            lines.append(f'{name_cell(lever, False)}: energy per task {escape(minus(en))}, task latency {escape(minus(lat))}, cost per successful task {escape(minus(cost))}; '
                         + ("robust." if rob == "yes" else "not robust."))
        rows.append(("Does it pay in simulation?", lab.mtag("R4"), "<br>".join(lines)))
    else:
        rows.append(("Does it pay in simulation?", lab.mtag("R4"), "Not in the screen: the simulator has no model of this lever."))
    tg, tx = _gpu_line(slug)
    rows.append(("Does it hold on a real GPU?", tg, escape(tx) if "<" not in tx else tx))
    eng = []
    for e in doc.get("evidence", {}).get(slug, []):
        if e["rung"] == "R2":
            eng.append((lab.mtag("R2"), inline(e["result"])))
    tc, irows = lab.inv01_rows()
    r3 = [irows[i - 1] for i in doc["inv01_rows"].get(slug, [])]
    if r3:
        eng.append((lab.mtag("R3"), "<br>".join(f'{escape(n)}: energy per task {lab.pct(r["d_energy_pct"])} against no levers (tiny agent traces).' for n, r in r3)))
    if not eng:
        eng.append((lab.mtag("R2"), "Not yet measured on the test engine."))
    for tag, tx in eng:
        rows.append(("What does it cost on the test engine?", tag, tx))
    dl = "".join(f'<div><dt>{k}</dt><dd>{t} {x}</dd></div>' for k, t, x in rows)
    return f'<section class="lsum" id="summary"><div class="wrap"><h2 class="h-sm">In brief</h2><dl class="sumbox">{dl}</dl></div></section>'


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
        out.append(drawer_("This lever in the INV-06 screen: energy, latency, cost, robustness, where it is verified", "".join(h)))
        mg = [m for c in codes for m in _marginals(c)]
        if mg:
            h = ['<p><b>What it adds once other levers are in place</b> (median [lowest, highest] over the twelve cells):</p>'
                 '<div class="tw" tabindex="0" role="region" aria-label="Marginal value, scrolls sideways"><table class="screen"><thead><tr><th scope="col">Lever added</th><th scope="col">To a stack of</th><th scope="col">Energy per task</th>'
                 '<th scope="col">Task latency (median)</th><th scope="col">Cost per successful task</th></tr></thead><tbody>']
            for lever, to, lat, en, cost in mg:
                h.append(f'<tr><th scope="row">{name_cell(lever, False)}</th><td>{escape(stack_name(to.strip("`")))}</td><td>{escape(minus(en))}</td><td>{escape(minus(lat))}</td><td>{escape(minus(cost))}</td></tr>')
            h.append("</tbody></table></div>")
            out.append(drawer_("What it adds once other levers are in place (marginal value)", "".join(h)))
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
        out.append(gpu_vs_block(cfgs))
        if slug == "speculative":
            out.append(ngram_block())
    elif slug == "concurrency":
        out.append('<h3>On real GPUs</h3><p>Concurrency is an axis of the GPU harness: the first run measured 2 and 8 concurrent sessions on one L4, and every row in the <a href="/#gpus">GPU section</a> is for one of them. '
                   'The predictions also cover 1 and 32; those points were not run. Tokens per second per GPU against latency is the first thing a real GPU shows.</p>')
    elif slug == "idle-power":
        out.append(gpu_idle_block())
    elif slug in NO_GPU_RUN:
        out.append(f'<h3>On real GPUs</h3><p>{escape(NO_GPU_RUN[slug])}</p>')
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
            "predwhendate": PRED_WHEN,
            "gputable": gpu_table(), "gpumethod": gpu_method_html(), "gpuassume": gpu_assumptions_html(),
            "gpuvslead": gpu_vs_lead(), "gpuvsngram": ngram_lead(), "gpuvstable": gpu_vs_table(), "gpuvsread": gpu_vs_read(), "gpuvsmethod": gpu_vs_method_html(), "gpuvsidle": gpu_vs_idle_html(), "gpuvscaveats": gpu_vs_caveats_html(),
            "screenmethodshort": f'INV-06, {lab.mtag("R4")} median [lowest, highest] over twelve cells, simulator commit <code>{m["simulator_commit"]}</code>, sweep of 4 December 2026. Source: {src}.', **hw_cells()}
