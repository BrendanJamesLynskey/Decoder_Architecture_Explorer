"""Techniques (site-13b): how each answer on the site is obtained, one card per technique, and one graphic of how they fit.

Every figure is read from the lab's result files by this module, or is a sentence quoted word for word (`quote()` fails
the build if the sentence is not in the file it names). Two small graphics are drawn from data:

  the bracketing probe, replayed on INV-19's recorded ladder (results/investigation/inv19_probe_audit.md, section 1)
  the committed prediction against the measured run, from results/investigation/inv22b_respec_score.json

  entry()   the page as build.py's `bodies` expects it: (title, description, body, script flag)

techniques.js only reveals what is already drawn (play, step, show all; replay). Python standard library only.
"""
import re
from html import escape

from arch import J, blob, calc, tag
from facts import FACTS
from mdlite import blob_url, read

INV = "results/investigation"
MD3 = f"{INV}/inv03_real_traces.md"
MD11 = f"{INV}/inv11_public_traces.md"
MD23 = f"{INV}/inv23_timed_public_traces.md"
MD2 = f"{INV}/inv02_system_levers.md"
MD4 = f"{INV}/inv04_gpu_energy_l4.md"
MD6 = f"{INV}/inv06_screening.md"
MD13 = f"{INV}/inv13_three_workloads.md"
MD17 = f"{INV}/inv17_value_of_latency.md"
MD19 = f"{INV}/inv19_probe_audit.md"
MD20 = f"{INV}/inv20_corrected_crossover.md"
MD22 = f"{INV}/inv22_ngram_drafter.md"
MD22B = f"{INV}/inv22b_respec_score.md"
MD22C = f"{INV}/inv22c_lookup_real_text.md"
MD24 = f"{INV}/inv24_usage_mix.md"
J22B = f"{INV}/inv22b_respec_score.json"
CAL = f"{INV}/inv01_model_check.json"
DOC = "docs/investigation.md"

INV_FILES = {"INV-02": MD2, "INV-03": MD3, "INV-04": MD4, "INV-06": MD6, "INV-11": MD11, "INV-13": MD13, "INV-17": MD17,
             "INV-19": MD19, "INV-20": MD20, "INV-22": MD22, "INV-22b": MD22B, "INV-22c": MD22C, "INV-23": MD23, "INV-24": MD24}


def quote(path, text):
    """A sentence printed word for word: the build fails if it is not in the file (or the page source) it names."""
    if text not in read(path):
        raise SystemExit(f"techniques.py: {text!r} is not in {path}")
    return calc(text, path) if re.search(r"\d", text) else text


def fact(key):
    disp, doc, needle = FACTS[key]
    if needle not in read(doc):
        raise SystemExit(f"techniques.py: fact '{key}': {needle!r} is not in {doc}")
    return f'<a class="fact" href="{blob_url(doc)}" title="source: {doc}">{escape(disp)}</a>'


def inv(*ids):
    """INV numbers linked to their results files."""
    return ", ".join(blob(INV_FILES[i], i) for i in ids)


def ul(items):
    return "<ul>" + "".join(f"<li>{i}</li>" for i in items) + "</ul>"


# ----------------------------------------------------------------------------------------------------------------------
# Graphic 1: the bracketing probe, replayed on the recorded ladder
# ----------------------------------------------------------------------------------------------------------------------
def ladder():
    """[(sessions, share of calls in target, passes)] for native KV, read from INV-19's table of the whole ladder."""
    sec = read(MD19).split("The whole ladder, both KV modes", 1)[1].split("Five seeds at 40 sessions", 1)[0]
    rows = [(int(m.group(1)), float(m.group(2)), m.group(3) is None) for m in re.finditer(r"^\| (\d+) \| ([\d.]+)% (\(miss\))?", sec, re.M)]
    if len(rows) != 11:
        raise SystemExit(f"techniques.py: {len(rows)} ladder rows in {MD19}, expected 11")
    return rows


def probes(rows):
    """The search: start at 40, halve on a miss, then take the ladder point nearest the middle until the passing and failing
    counts are one ladder step apart. Returns [(sessions, share, passes, lo, hi)] after each probe."""
    by = {s: (sh, ok) for s, sh, ok in rows}
    order = sorted(by)
    out, lo, hi, cur = [], None, None, 40
    while len(out) < 9:
        sh, ok = by[cur]
        if ok:
            lo = cur
        else:
            hi = cur
        out.append((cur, sh, ok, lo, hi))
        if lo is not None and hi is not None:
            if order.index(hi) - order.index(lo) <= 1:
                return out
            mid = (lo + hi) / 2
            cur = min((s for s in order if lo < s < hi), key=lambda s: (abs(s - mid), -s))
        elif hi is not None:
            cur = max(s for s in order if s <= cur // 2)
        else:
            cur = min(order[-1], cur * 2)
    raise SystemExit("techniques.py: the bracketing replay did not end")


BW, BH, BL, BR, BT, BB = 380, 232, 46, 12, 14, 80


def bx(s):
    return BL + (s - 8) / 40 * (BW - BL - BR)


def by_(v):
    return BT + (100 - v) / 20 * (BH - BT - BB)


def bracket_svg():
    rows = ladder()
    pr = probes(rows)
    s = [f'<svg class="chart tqsvg" id="tq-br" viewBox="0 0 {BW} {BH}" role="img" aria-label="The share of calls that meet the latency target at each number of sessions, and the {len(pr)} probes that find the largest passing number">']
    for v in (80, 85, 90, 95, 100):
        s.append(f'<line class="grid" x1="{BL}" y1="{by_(v):.1f}" x2="{BW - BR}" y2="{by_(v):.1f}"/><text x="{BL - 6}" y="{by_(v) + 4:.1f}" text-anchor="end">{v}</text>')
    s.append(f'<line class="tgt" x1="{BL}" y1="{by_(90):.1f}" x2="{BW - BR}" y2="{by_(90):.1f}"/><text class="val" x="{BW - BR}" y="{by_(90) - 5:.1f}" text-anchor="end">target 90%</text>')
    for t in (8, 16, 24, 32, 40, 48):
        s.append(f'<text x="{bx(t):.1f}" y="{BH - BB + 14}" text-anchor="middle">{t}</text>')
    s.append(f'<text x="{(BL + BW - BR) / 2:.0f}" y="{BH - BB + 29}" text-anchor="middle">sessions at once (native KV, seed 1)</text>')
    s.append(f'<text x="11" y="{(BT + BH - BB) / 2:.0f}" text-anchor="middle" transform="rotate(-90 11 {(BT + BH - BB) / 2:.0f})">calls inside the target, %</text>')
    for sess, sh, ok in rows:
        s.append(f'<circle class="ld" cx="{bx(sess):.1f}" cy="{by_(sh):.1f}" r="3"/>')
    yb = BH - 14
    for k, (sess, sh, ok, lo, hi) in enumerate(pr, 1):
        a = bx(lo) if lo is not None else bx(8)
        b = bx(hi) if hi is not None else bx(48)
        s.append(f'<g class="stp" data-n="{k}" data-only="1"><rect class="rng" x="{a:.1f}" y="{yb - 5}" width="{max(b - a, 2):.1f}" height="10" rx="2"/>'
                 f'<text class="val" x="{(a + b) / 2:.1f}" y="{yb - 9}" text-anchor="middle">answer is in this range</text></g>')
    for k, (sess, sh, ok, lo, hi) in enumerate(pr, 1):
        cx, cy = bx(sess), by_(sh)
        s.append(f'<g class="stp" data-n="{k}"><circle class="pb {"pass" if ok else "miss"}" cx="{cx:.1f}" cy="{cy:.1f}" r="9"/>'
                 f'<text class="pn" x="{cx:.1f}" y="{cy + 4:.1f}" text-anchor="middle">{k}</text></g>')
    s.append("</svg>")
    return "".join(s), pr


def bracket_figure():
    svg, pr = bracket_svg()
    steps = []
    for k, (sess, sh, ok, lo, hi) in enumerate(pr, 1):
        share = calc(f"{sh:.1f}", "share of calls in target, " + MD19)
        n = calc(str(sess), "sessions, " + MD19)
        if ok:
            nxt = f"passes, so the answer is at least {n}"
        else:
            nxt = f"misses, so the answer is below {n}" + (" and the next probe halves it" if k == 1 else "")
        last = " The passing and failing counts are one step apart, so the search stops." if k == len(pr) else ""
        steps.append(f'<li data-n="{k}"><b>Probe {k}, {n} sessions:</b> {share}% of calls inside the target; {nxt}.{last}</li>')
    return (f'<div class="fig tqfig" id="tq-bracket"><p class="figtitle"><b>Bracketing, replayed on one recorded ladder</b></p>'
            f'<div class="controls" role="group" aria-label="Bracketing replay controls"><button type="button" class="play" id="tq-br-play" aria-pressed="false">Play</button>'
            f'<button type="button" id="tq-br-step">Step</button><button type="button" id="tq-br-all">Show all</button><span class="fcount" id="tq-br-count">{len(pr)} of {len(pr)} probes shown</span></div>'
            f'<div class="tw chartwrap" tabindex="0" role="region" aria-label="Bracketing replay, scrolls sideways on a narrow screen">{svg}</div>'
            f'<ol class="tqsteps" id="tq-br-steps">{"".join(steps)}</ol>'
            f'<p class="src">{tag("R4")} the recorded ladder of INV-19 (70B, four-stack chip, workload <code>agent</code>). Grey dots are recorded runs; numbered circles are the probes the search would run. '
            f'The simulator takes any session count; this replay uses the ladder\'s steps of 4.</p></div>')


# ----------------------------------------------------------------------------------------------------------------------
# Graphic 2: prediction band against the measured run
# ----------------------------------------------------------------------------------------------------------------------
def respec_rows():
    m = J(J22B)["mean"]
    mt, ac = m["metrics"], m["acceptance"]
    pct = lambda v: f"{v:+.1f}%"
    rows = []
    for name, key, ax in (("Energy per task", "j_per_task_pct", (-40, 0)), ("Task latency p50", "task_latency_p50_pct", (-40, 0)), ("Tokens/s per user", "tokens_per_s_per_user_pct", (0, 160))):
        r = mt[key]
        rows.append(dict(name=name, lo=r["predicted_low_pct"], hi=r["predicted_high_pct"], got=r["measured_pct"], pos=r["position"], ax=ax, fmt=pct))
    rows.append(dict(name="Tokens accepted per step", lo=ac["predicted_low"], hi=ac["predicted_high"], got=ac["mean_acceptance_length"], pos=ac["position"], ax=(1, 4), fmt=lambda v: f"{v:.2f}"))
    return rows


def respec_svg(rows):
    W, L, R, RH = 380, 14, 14, 76
    s = [f'<svg class="chart tqsvg" id="tq-rs" viewBox="0 0 {W} {RH * len(rows) + 6}" role="img" aria-label="Predicted range against measured value for four results of one GPU run: energy per task and tokens per second per user outside the range, task latency inside, and tokens accepted per step above it">']
    for i, r in enumerate(rows):
        y0 = i * RH + 4
        a, b = r["ax"]
        X = lambda v, a=a, b=b: L + (v - a) / (b - a) * (W - L - R)
        ay = y0 + 30
        lo, hi = sorted((r["lo"], r["hi"]))
        why = {"below": "below the range", "above": "above the range", "inside": "inside the range"}[r["pos"]]
        s.append(f'<text class="glab" x="{L}" y="{y0 + 12}">{escape(r["name"])}: {why}</text>')
        s.append(f'<line class="grid" x1="{L}" y1="{ay}" x2="{W - R}" y2="{ay}"/>')
        s.append(f'<rect class="band tqband" x="{X(lo):.1f}" y="{ay - 9}" width="{X(hi) - X(lo):.1f}" height="18" rx="3"/>')
        s.append(f'<g class="tqdot {r["pos"]}"><circle cx="{X(r["got"]):.1f}" cy="{ay}" r="6"/></g>')
        s.append(f'<text x="{L}" y="{ay + 16}">{r["fmt"](a)}</text><text x="{W - R}" y="{ay + 16}" text-anchor="end">{r["fmt"](b)}</text>')
        s.append(f'<text class="val" x="{W / 2:.0f}" y="{ay + 32}" text-anchor="middle">predicted {r["fmt"](lo)} to {r["fmt"](hi)}; measured {r["fmt"](r["got"])}</text>')
    s.append("</svg>")
    return "".join(s)


def respec_figure():
    rows = respec_rows()
    for r in rows:
        for v in (r["lo"], r["hi"], r["got"], r["ax"][0], r["ax"][1]):
            calc(r["fmt"](v), "inv22b_respec_score.json, mean of the repeats (or an axis end)")
    return (f'<div class="fig tqfig tq-anim" id="tq-respec"><p class="figtitle"><b>A committed prediction scored against the run</b></p>'
            f'<div class="controls"><button type="button" id="tq-rs-play">Replay</button></div>'
            f'<div class="tw chartwrap" tabindex="0" role="region" aria-label="Prediction against measurement, scrolls sideways on a narrow screen">{respec_svg(rows)}</div>'
            f'<p class="src">{tag("GPU")} INV-22b: one Colab L4, Llama-3.2-1B-Instruct, vLLM 0.34.0, 3 repeats, scored against the R4 prediction of INV-22. '
            f'The blue band is the range between the prediction\'s two acceptance curves; the dot is the mean of the repeats ({blob(J22B, "<code>inv22b_respec_score.json</code>")}). Three of the four results are outside the band, and they stay on the record.</p></div>')


# ----------------------------------------------------------------------------------------------------------------------
# The cards
# ----------------------------------------------------------------------------------------------------------------------
def cal_numbers():
    h = J(CAL)["runs"]["long_w1"]["heldout"]
    return h["tokens"], h["max_total_err"]


def cards():
    held_tokens, held_err = cal_numbers()
    method_src = "site/src/method.html"
    inst_src = "site/src/instrument.html"
    dec_src = "site/src/decisions.html"
    return [
        dict(slug="traces", title="Counting what real agent sessions do", rung=tag("trace"),
             what="Token counts, timestamps and tool names are counted from recorded agent sessions; no message text is read.",
             can="Shows the shape of the workload: how much input is reused, how long tools run. It cannot show what a chip would do with it.",
             used=[("the measured workload", "/what-pays#workload"), ("method: workload", "/method#workload")],
             short="Three sources are counted the same way: the author's own sessions on one provider, three published datasets of coding-agent trajectories, and a published corpus of timed sessions. Each result states which source it rests on.",
             how=[quote(MD3, "Every histogram bin holds at least 5 sessions (bins merged otherwise)") + "; only aggregates leave the extractor.",
                  "Sources: the author's sessions (INV-03), public trajectories (INV-11), and TraceLab (INV-23, a public timed corpus, CC BY 4.0).",
                  "The model-matched split compares calls of one model across modes. " + quote(MD23, "The 3.2 s against 4.8 s call-time gap in the author's traces is the model, not the task") + "."],
             inputs="Recorded sessions of a coding agent: token counts, timestamps, tool-family names and step order.",
             limits=[quote(MD11, "none of the three datasets has a timestamp") + ", so INV-11 cannot test tool waits.",
                     "INV-03 is one author on one provider. TraceLab's unattended class " + quote(MD23, "cannot be separated into sub-agents and headless runs") + "."],
             used_inv=("INV-03", "INV-11", "INV-23"),
             src=["model/trace_stats.py", "model/public_trace_stats.py", "model/tracelab_stats.py"]),
        dict(slug="presets", title="Turning traces into workload presets", rung=tag("trace") + " " + tag("R4"),
             what="A fitted block of numbers (steps per task, tokens per step, tool waits) that the simulator replays as many synthetic sessions.",
             can="Lets one measured workload drive many what-if runs. It cannot add behaviour the traces did not record.",
             used=[("the simulation study", "/what-pays"), ("method: workload", "/method#workload")],
             short="A preset is the trace statistics of one class of session, fitted once and replayed from a seed, so the same preset gives the same sessions every time.",
             how=["<code>fit_params</code> turns each class's aggregates into one preset block.",
                  quote(MD23, "each a `fit_params` block in the INV-03 schema with measured wait keys") + ".",
                  "The simulator draws sessions from a preset: the same seed and parameters give byte-identical traces.",
                  "INV-24 interleaves two presets in a stated ratio to make usage-mix scenarios, from 80% interactive to 80% unattended sessions, and runs each in the simulator."],
             inputs="The aggregates of the previous technique, and a seed.",
             limits=[quote(MD13, "the tool waits of `agent-public` are BORROWED (assumption)") + ", because the public data has no timestamps.",
                     "A preset replays what was recorded. A workload nobody recorded is an assumption, and is labelled one."],
             used_inv=("INV-03", "INV-13", "INV-23", "INV-24"),
             src=["model/trace_stats.py", "model/agent_traces.py", "model/tracelab_stats.py"]),
        dict(slug="r4", title="Running whole systems in a simulator", rung=tag("R4"),
             what="A discrete-event simulator plays agent sessions through a model of serving hardware and reports time, energy and cost per successful task.",
             can="Compares designs and levers under stated assumptions. It cannot show what a real chip does: nothing is measured on one.",
             used=[("the simulation study", "/what-pays"), ("approaches in the field", "/approaches"), ("speed-first or capacity-first", "/levers/speed-vs-capacity")],
             short="Each run is one seeded simulation of sessions arriving at a serving system. The result that matters is per task, because the task is what a user waits for and pays for.",
             how=["Sessions arrive at a set rate; each step queues, prefills and decodes, then waits for its tool while the devices idle.",
                  "Per task: " + quote(DOC, "latency split into model, queue and tool time; energy per task with static power shared by latency; cost per successful task from device-seconds and an assumed price per device-hour; success from an assumed parse-failure and retry model") + ".",
                  "Devices are rooflines for an H100 and a B200, plus an illustrative new-entrant SRAM chip, not a product."],
             inputs="A workload preset, a device model, the levers switched on, a seed and a session count.",
             limits=[quote(MD2, "each number is one simulated run with one seed") + ".",
                     "The price per device-hour, the idle-power saving and the SRAM chip are assumptions, named wherever they are used."],
             used_inv=("INV-02", "INV-06", "INV-20"),
             src=["README.md", "scripts/inv01_task_costs.py"],
             src_note="the simulator repository, <code>Disaggregated_Inference_Sim</code>, is linked from the README"),
        dict(slug="screening", title="Screening each lever, then stressing the result", rung=tag("R4"),
             what="Twelve levers are run alone and stacked in the same simulated cells, then re-run with each uncertain input moved one at a time.",
             can="Shows which gains keep their sign across cells and inputs. It cannot show interactions between two inputs moved together.",
             used=[("the simulation study", "/what-pays#screen"), ("one lever page: prefix reuse", "/levers/prefix-reuse")],
             short="A gain counts as robust only if its sign holds in every cell and under every moved input. Re-tests on other workloads then ask which findings survive.",
             how=[quote(MD6, "Screen, not factorial") + ": one-at-a-time and stacked runs at a reference point, then each lever re-run with one input moved.",
                  "A gain is robust when it " + quote(MD6, "is better by more than 0.5% in every one of the cells and in every one-at-a-time perturbation of an uncertain input") + ".",
                  "INV-13 re-runs the findings on three workloads: " + quote(MD13, "22 of 29 findings survive.")],
             inputs="Twelve cells (two model sizes, three systems, two workloads), the uncertain inputs and their ranges.",
             limits=[quote(MD13, "Surviving in sign is not surviving in size: read the values.")],
             used_inv=("INV-06", "INV-13"),
             src=["scripts/inv13_three_workloads.py", "scripts/inv08_design_decisions.py"]),
        dict(slug="bracketing", title="Finding capacity by bracketing", rung=tag("R4"),
             what="Capacity is the largest number of sessions in flight that still meets the latency target, found by searching with a run on each side.",
             can="Gives a measured capacity per design. It cannot say the cluster will be kept that full.",
             used=[("speed-first or capacity-first", "/levers/speed-vs-capacity"), ("approaches in the field", "/approaches")],
             short="The old probe stepped from 40 sessions to 16 with nothing in between, and a design's cost came out many times too high. The bracketing probe measures on both sides of the answer.",
             how=[quote(MD19, "finds the largest session count that meets the 90% target by doubling or halving from 40 and then bisecting to within 10%, so there is a measured run on each side of the answer") + ".",
                  "Why the old ladder misled: it returned " + quote(MD19, "a run at 40 sessions if it passes, else (b) a run at 16 with nothing in between") + ".",
                  quote(MD19, "bracketed by bisection it holds 500 to 1,700 sessions in progress at the target") + " (speed-first design)."],
             inputs="A design, a workload, a latency target (90% of calls inside it) and a seed.",
             limits=[quote(MD19, "the speed-first cost holds only if the cluster is kept at about 500 to 1,700 sessions in progress; six cells, not the map") + "."],
             used_inv=("INV-19", "INV-20"),
             src=["scripts/inv19_probe_audit.py", "scripts/inv20_corrected_crossover.py"],
             mini="bracket"),
        dict(slug="vstar", title="Pricing waiting time: the break-even value", rung=tag("R4"),
             what="The hourly value of a person's waiting time at which a faster design costs the same in total as a cheaper one.",
             can="Says whether speed pays for a given wage. It cannot say what a given user's time is worth.",
             used=[("speed-first or capacity-first", "/levers/speed-vs-capacity"), ("the design decisions", "/architect")],
             short="Below the break-even the cheaper design wins; above it the faster one does. It moved a lot once capacity was measured properly, which shows how much it leans on its inputs.",
             how=["The formula: " + quote(MD17, "v* = (cost_speed - cost_capacity) / (latency_capacity - latency_speed)") + ", in dollars per hour.",
                  quote(MD17, "Below v* the capacity-first design has the lower total; above it, the speed-first design."),
                  "After INV-19 the figure fell: " + quote(MD19, "the break-even value of time in these cells falls from $19 to $311 an hour to under $1 to $11") + "."],
             inputs="Cost per successful task and task latency p50 of the two designs, from the same simulated cells.",
             limits=[quote(MD17, "Caveat: the speed-first price is INV-08's assumed price rule, one seed, and the stage-fill reading is an assumed upper estimate.")],
             used_inv=("INV-17", "INV-19"),
             src=["scripts/inv17_value_of_latency.py", "scripts/test_inv17_value_of_latency.py"]),
        dict(slug="predictions", title="Committing predictions before measuring", rung=tag("R4") + " " + tag("GPU"),
             what="A prediction is written and committed before the run, the run is scored against it, and a miss is kept as a miss.",
             can="Shows how far the simulator can be trusted on one kind of question. It cannot turn a miss into a hit.",
             used=[("the GPU check", "/gpu-check"), ("decisions", "/decisions")],
             short="Three of the four results of the respec run fall outside the predicted band, and the page that scores it says so. The first run's miss had a cause, a different drafter, which was found and written down.",
             how=[quote(MD4, "the J/task sign agrees in 7 of 9 comparable rows") + " (INV-06's predictions against INV-04's first run).",
                  quote(MD22, "The committed prediction missed because it modelled a different drafter.") + " INV-22 re-modelled it and named its own result a consistency check.",
                  "INV-22b: a prediction file " + quote(MD22B, "committed before the run and not edited") + ", scored per repeat and as a mean.",
                  "INV-22c then replayed the same drafter on recorded agent text: " + quote(MD22C, "the mean acceptance length on drafting steps is 2.79") + ", " + quote(MD22C, "against the L4's 3.80 per verify step on synthetic text") + "; the L4's looping 1B model, not agent text, produced the higher figure."],
             inputs="A prediction file (committed first), the run's raw data, and the scoring script.",
             limits=[quote(MD22B, "The prompts do not explain the acceptance.") + " The acceptance curve stays unconfirmed; it is not re-fitted on two points.",
                     "A range between two curves is not a confidence interval."],
             used_inv=("INV-04", "INV-22", "INV-22b", "INV-22c"),
             src=["scripts/inv22_ngram_drafter.py", "scripts/inv22b_respec_score.py", "scripts/gpu_power/vs_prediction.py"],
             mini="respec"),
        dict(slug="gpu", title="Measuring energy on a real GPU", rung=tag("GPU"),
             what="A real GPU serves a real model under a synthetic agent workload while its energy counter is read.",
             can="Gives measured energy per task on one small model. It cannot show data-centre scale or a chip that does not exist yet.",
             used=[("the GPU check", "/gpu-check"), ("method: ladder", "/method#ladder")],
             short="A Colab L4, vLLM, the GPU's own energy counter with idle time included, and repeats so that the spread is visible.",
             how=["Device and software: " + quote(MD4, "NVIDIA L4 (22.49 GB, power limit 72 W)") + ", vLLM 0.34.0.",
                  "Energy: " + quote(MD4, "the GPU's cumulative energy counter (NVML), difference between the ends of the window") + ".",
                  "Per task: " + quote(DOC, "energy per task read from the GPU's energy counter, idle-inclusive, tool waits (capped at 5 s) inside the window") + ".",
                  "The respec run repeats each point 3 times; the first run did not."],
             inputs="A model, a vLLM configuration per lever, and a workload fitted from the traces and scaled to a small model.",
             limits=[quote(MD4, "One repeat per point, so no spread is available for any figure below.") + " (first run)",
                     "A 1B model on one L4 says nothing about 70B at scale."],
             used_inv=("INV-04", "INV-22b"),
             src=["scripts/gpu_power/"]),
        dict(slug="engine", title="Checking a mechanism in RTL, then extending it with a model", rung=tag("R2") + " " + tag("R3"),
             what="The test engine's RTL runs in a simulator and is compared with a golden model; a cost model fitted on that run extends the result.",
             can="Gives exact cycles and bit-exact output at the built size. Other sizes are structural extrapolations.",
             used=[("the test engine", "/instrument"), ("calibration of the model", "/method#calibration"), ("where hardware design matters", "/hardware")],
             short=f"The golden model and the RTL agree token for token ({fact('fbit')}). The R3 cost model's error against R2 is printed with each figure: the largest is {calc(str(held_err), 'held-out error, ' + CAL)} cycles on {calc(str(held_tokens), 'held-out tokens, ' + CAL)} held-out tokens.",
             how=["The RTL is simulated; a probe attributes every clock cycle of a token to a stage.",
                  "The R3 model's structure is read from the RTL's loops; one fixed overhead per stage is fitted, then checked on tokens the fit never saw.",
                  "Area, timing and power come from Vivado runs."],
             inputs="The RTL, a golden Python model, a set of test tokens, and Vivado out-of-context builds.",
             limits=[quote(method_src, "The RTL cannot yet be resized through its package alone") + ", so trends against model size are structural.",
                     "A zero error says the model reproduces the RTL it was fitted to. It does not say the model is right at other sizes."],
             used_inv=(),
             extra_used=[blob(CAL, "<code>inv01_model_check.json</code>")],
             src=["rtl/decoder", "model/golden_engine.py", "model/engine_cost_model.py", "scripts/engine_vs_rtl.py", "scripts/golden_vs_rtl.py"]),
        dict(slug="agents", title="Agents write the blocks, people write and validate the checks", rung="",
             what="Agents write RTL, benches and scripts. People write the requirements and the checks, and decide whether those are the right ones.",
             can="A block is accepted when it passes this repository's own checks. What the checks do not test is not claimed.",
             used=[("specification", "/instrument#spec"), ("verification plan", "/instrument#verification"), ("decisions", "/decisions")],
             short="Verification asks whether the engine meets its specification. Validation asks whether the specification, and the checks, serve the goal.",
             how=[quote(inst_src, "The human work is specification, verification and validation.") + " " + quote(inst_src, "They also validate: that the requirements serve the goals, including any an agent drafts, and that the checks are the right ones, since a passing test counts only if it tests what the engine is for."),
                  quote(dec_src, "The design agent rebuilt the block to v2.1. It passed the same acceptance checks again at both EPS_SHIFT values") + ".",
                  quote(inst_src, "The work goes round in short loops: specify, build, verify, validate, and each round's evidence sharpens the requirements and the checks for the next."),
                  "The decision log records who chose what."],
             inputs="The specification, the verification plan and the decision log.",
             limits=["Agent output is only as trustworthy as the checks it passes. A check that tests the wrong thing passes the wrong block."],
             used_inv=(),
             extra_used=[blob("docs/decisions.yaml", "<code>decisions.yaml</code>")],
             src=["docs/specification.md", "docs/verification_plan.md", "docs/decisions.yaml"]),
        dict(slug="checks", title="Checks on the site itself", rung="",
             what="The pages are generated from the result files, and the build stops if a number, link, word budget or wording rule fails.",
             can="Shows that every number on a page is in a source file. It does not show the number is the right one; a reviewer still reads each claim.",
             used=[("method", "/method"), ("decisions", "/decisions")],
             short="Generated pages cannot drift from the results. Failures are caught at build time, then in a browser run.",
             how=["Every number shown must be in a source file, be computed by the build from a source table, or be listed with a reason.",
                  "Every figure quoted in prose is checked to be in its document; every evidence path and internal link must exist.",
                  "Word budgets per page, paragraphs of 70 words or fewer, no open drawers, and the viewpoint line on every page.",
                  "The first-person and banned-phrase rules, and a guard that compares every public file with a list of names that must not appear. The list is committed as hashes only.",
                  "A browser run (puppeteer and axe) at 375 and 1280 px in light and dark: no console errors, no sideways scroll, 44 px targets."],
             inputs="The repository's documents and results, and the built site.",
             limits=["A passing build means the page matches its sources and rules. It does not review whether a conclusion follows."],
             used_inv=(),
             extra_used=[blob("site/build.py", "<code>site/build.py</code>")],
             src=["site/build.py", "site/flow.py", "site/check.js", "site/denylist.py"]),
        dict(slug="literature", title="Literature search: what published work says", rung=tag("literature search"),
             what="A search of published papers, open-source projects, datasets and benchmarks, run on 5 Dec 2026, whose findings are set beside the lab's results in the panels named \"What published work says\".",
             can="Shows where the lab agrees or disagrees with published numbers, and what the lab has not tested. It cannot show that a published number is right: most large gains are self-reported on the authors' own baselines, and several hardware results are simulation-only.",
             used=[("each question", "/questions"), ("hardware: bottlenecks", "/hardware#pw-hardware"), ("park and resume", "/levers/park-resume#pw-park-resume"), ("prefix reuse", "/levers/prefix-reuse#pw-prefix-reuse"),
                   ("idle power", "/levers/idle-power#pw-idle-power"), ("approaches", "/approaches#pw-approaches"), ("the reference list", "/references")],
             short="Four research strands, each searched and written up separately on 5 Dec 2026, then one synthesis that set the findings beside the lab's results. Where the search read only an abstract, the panel says so.",
             how=["Four strands: KV-cache management across tool waits and context reuse; scheduling, serving and disaggregation; memory, near-memory compute and idle power; and measured characterisations of agentic workloads.",
                  "A synthesis then compared the findings with the lab's results and listed where they agree, disagree or show a gap in the lab.",
                  "Only academic papers, open-source serving projects, published datasets and benchmarks, and GPU makers' own documentation as baselines are cited. Every arXiv identifier was checked at export.arxiv.org on 5 Dec 2026.",
                  "A tag on a finding marks a vendor self-report, a simulation-only result, a source read only at abstract level, a secondary source, or a figure not checked against the paper's tables."],
             inputs="Search results: abstracts, project blogs and documentation and, where a strand could open one, the paper itself.",
             limits=["A search finds what is indexed. An absence is not proof that nothing is published: for example, no proposal that gates power during tool waits was found.",
                     "Most headline multipliers are self-reported against the authors' own baselines, so a panel carries them as upper bounds. Memory and near-memory comparisons are analytical or simulated.",
                     "The search did not cover process-node or chip-cost models, and no source is a measurement of one of the lab's own designs."],
             used_inv=(),
             extra_used=[blob("site/references.yaml", "<code>site/references.yaml</code>"), blob("site/published_work.yaml", "<code>site/published_work.yaml</code>")],
             src=["site/refs.py", "site/references.yaml", "site/published_work.yaml"]),
    ]


def card_html(c):
    used = " · ".join(f'<a href="{h}">{escape(t)}</a>' for t, h in c["used"])
    rung = f'<p class="tqrung">{c["rung"]}</p>' if c["rung"] else ""
    used_files = ([inv(*c["used_inv"])] if c["used_inv"] else []) + c.get("extra_used", [])
    src = ", ".join(blob(p) for p in c["src"]) + (f" ({c['src_note']})" if c.get("src_note") else "")
    mini = {"bracket": bracket_figure, "respec": respec_figure}.get(c.get("mini"), lambda: "")()
    drawer = (f'<details class="drawer" id="t-{c["slug"]}"><summary>How it works, inputs, limits and sources</summary>'
              f'<p>{c["short"]}</p>'
              f'<dl class="rec"><dt>How it works</dt><dd>{ul(c["how"])}</dd><dt>Inputs</dt><dd>{c["inputs"]}</dd>'
              f'<dt>Limits</dt><dd>{ul(c["limits"])}</dd><dt>Where used</dt><dd>{", ".join(used_files)}</dd>'
              f'<dt>Source code</dt><dd>{src}</dd></dl></details>')
    return (f'<li class="lcard tqcard" id="card-{c["slug"]}"><h3>{escape(c["title"])}</h3>{rung}'
            f'<p class="tqwhat">{c["what"]}</p><p class="tqcan">{c["can"]}</p>{mini}'
            f'<p class="tqused"><b>See it used:</b> {used}</p>{drawer}</li>')


# ----------------------------------------------------------------------------------------------------------------------
# How the techniques fit together
# ----------------------------------------------------------------------------------------------------------------------
NW, NH = 160, 50
COLX = [10, 205, 400, 595]
ROWY = [14, 108, 202, 296]
NODES = [  # id, col, row, title, sub, rung class, card
    ("n-trace", 0, 0, "Trace statistics", "INV-03, INV-11, INV-23", "rn", "traces"),
    ("n-preset", 1, 0, "Workload presets", "fitted from the traces", "rn", "presets"),
    ("n-r4", 2, 0, "System simulation", "R4, seeded runs", "r4", "r4"),
    ("n-r2", 0, 1, "RTL test engine", "R2, bit-exact vs golden", "r2", "engine"),
    ("n-cap", 1, 1, "Capacity by bracketing", "INV-19", "r4", "bracketing"),
    ("n-screen", 2, 1, "Screening, re-tests", "INV-06, INV-13", "r4", "screening"),
    ("n-r3", 0, 2, "Engine cost model", "R3, error printed", "r3", "engine"),
    ("n-v", 1, 2, "Break-even value", "v*, INV-17", "r4", "vstar"),
    ("n-pred", 2, 2, "Committed prediction", "written, then committed", "r4", "predictions"),
    ("n-gpu", 2, 3, "GPU measurement", "R1-GPU: L4, vLLM", "r1", "gpu"),
    ("n-score", 3, 3, "Scored: hit or miss", "INV-04, INV-22b", "r1", "predictions"),
]
POS = {n[0]: (COLX[n[1]], ROWY[n[2]]) for n in NODES}


def node_box(n):
    nid, c, r, t, sub, cls, card = n
    x, y = COLX[c], ROWY[r]
    return (f'<a href="#t-{card}" aria-label="{escape(t)}: {escape(sub)}, details below"><g class="tqn" id="{nid}"><rect class="nbox" x="{x}" y="{y}" width="{NW}" height="{NH}" rx="6"/>'
            f'<rect class="nrung {cls}" x="{x}" y="{y}" width="6" height="{NH}" rx="3"/>'
            f'<text class="nt" x="{x + 14}" y="{y + 21}">{escape(t)}</text><text class="ns" x="{x + 14}" y="{y + 38}">{escape(sub)}</text></g></a>')


def edge(a, b, dashed=False, via=None):
    (ax, ay), (bx_, by2) = POS[a], POS[b]
    if via:
        d = via
    elif ay == by2:
        d = f"M{ax + NW} {ay + NH / 2} L{bx_ - 2} {by2 + NH / 2}"
    elif ax == bx_:
        d = f"M{ax + NW / 2} {ay + NH} L{bx_ + NW / 2} {by2 - 2}"
    else:
        d = f"M{ax + 20} {ay + NH} L{bx_ + NW - 30} {by2 - 2}"
    return f'<path class="edge{" dash" if dashed else ""}" d="{d}" marker-end="url(#fit-arr)"/>'


def fit_svg():
    s = ['<svg class="chart diagram tqfit" id="tq-fit" viewBox="0 0 770 376" role="group" aria-label="How the techniques fit together: trace statistics feed workload presets, which drive the system simulation; the simulation feeds screening, capacity and the break-even value; a committed prediction is scored against a GPU measurement, and a miss corrects the simulation. The RTL test engine feeds a cost model that is checked against it.">']
    s.append('<defs><marker id="fit-arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0 0 L10 5 L0 10 z" class="arrowhead"/></marker></defs>')
    for a, b in (("n-trace", "n-preset"), ("n-preset", "n-r4"), ("n-r4", "n-screen"), ("n-r4", "n-cap"), ("n-cap", "n-v"), ("n-screen", "n-pred"), ("n-pred", "n-gpu"), ("n-gpu", "n-score"), ("n-r2", "n-r3")):
        s.append(edge(a, b))
    xr = COLX[3] + NW / 2
    s.append(edge("n-score", "n-r4", dashed=True, via=f"M{xr} {ROWY[3]} L{xr} {ROWY[0] + NH / 2} L{COLX[2] + NW + 2} {ROWY[0] + NH / 2}"))
    s.append(f'<text class="el" x="{xr - 8}" y="{ROWY[1] + 20}" text-anchor="end">a miss corrects</text><text class="el" x="{xr - 8}" y="{ROWY[1] + 35}" text-anchor="end">the model</text>')
    s.append(f'<text class="el" x="{COLX[2] + NW - 24}" y="{ROWY[3] + NH + 16}" text-anchor="middle">scored here</text>')
    s.append(f'<text class="el" x="{COLX[0]}" y="{ROWY[3] + 24}">The R3 model is fitted on R2</text><text class="el" x="{COLX[0]}" y="{ROWY[3] + 40}">and agrees with R4 on structure.</text>')
    s.append(f'<text class="el" x="{COLX[1]}" y="{ROWY[3] + 24}">Every figure on the site carries</text><text class="el" x="{COLX[1]}" y="{ROWY[3] + 40}">its rung tag and its method line.</text>')
    s.extend(node_box(n) for n in NODES)
    s.append("</svg>")
    return "".join(s)


def fit_figure():
    return ('<figure class="fig tqfitfig"><figcaption><b>How the techniques fit together</b></figcaption>'
            f'<div class="tw chartwrap" tabindex="0" role="region" aria-label="How the techniques fit together, scrolls sideways on a narrow screen">{fit_svg()}</div>'
            '<p class="legend xleg"><span><span class="sw nr1"></span> R1 measured on a GPU</span><span><span class="sw nr2"></span> R2 RTL simulation</span><span><span class="sw nr3"></span> R3 model</span><span><span class="sw nr4"></span> R4 system simulation</span><span><span class="sw nrn"></span> trace statistics</span></p>'
            '<p class="src">Arrows show what feeds what. Each box links to its card. A prediction is scored where the GPU measurement meets it; a miss goes back to correct the simulation, and the miss stays on the record.</p></figure>')


# ----------------------------------------------------------------------------------------------------------------------
# The page
# ----------------------------------------------------------------------------------------------------------------------
def body():
    cs = cards()
    hero = ('<section class="hero lhero" id="top"><div class="wrap"><p class="kicker"><a href="/method">Method</a> · techniques</p>'
            '<h1>Techniques: how each answer is obtained</h1>'
            f'<p class="lead">{len(cs) - 1} techniques produce every answer on this site, and a twelfth card says how published work was searched and set beside them. Each card says what the technique is, what it can and cannot show, and where it is used. Open a card for how it works and its limits.</p>'
            '<nav class="lnav" aria-label="On this page"><a href="#cards">The techniques</a><a href="#fit">How they fit together →</a><a href="/questions">Questions for building a new agentic system →</a><a href="/proposals">Systems to build →</a><a href="/method">← Method and glossary</a></nav></div></section>')
    sec_cards = ('<section id="cards"><div class="wrap"><h2>1. The techniques, one card each</h2>'
                 '<p>The rung tag on a card tells how far to trust it: measured on a GPU, simulated in RTL, a fitted model, a system simulation, or counted from traces.</p>'
                 f'<ul class="lgrid tqgrid">{"".join(card_html(c) for c in cs)}</ul></div></section>')
    sec_fit = ('<section id="fit"><div class="wrap"><h2>2. How the techniques fit together</h2>'
               '<p>Traces set the workload, the simulator turns it into answers, and a GPU run is the check that scores them.</p>'
               f'{fit_figure()}</div></section>')
    return hero + sec_cards + sec_fit


def entry():
    return ("Techniques: how each answer is obtained: Inference Architecture Lab",
            "How each answer on this site is obtained: trace statistics, workload presets, system simulation, screening, capacity by bracketing, break-even value, committed predictions, GPU energy, the RTL engine and its model, and the checks on the site.",
            body(), False)
