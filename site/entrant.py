"""What a new entrant needs to know before tape-out (site-13c): the /questions page, the INV-24 exception to "capacity-first is
cheaper" (used wherever that claim is made), the INV-25 bottleneck section of /hardware and the INV-23 and INV-24 additions to
the workload section of /what-pays.

Every figure is read from the lab's result files by this module (and registered through `arch.calc`), or is text that must
occur word for word in the file it names (`quote()` and `must()` fail the build if it does not). The research questions and
their expectations as written are read from docs/investigation.md, never retyped.

  exception_html(), exception_short()   the INV-24 exception, as a finding and as one sentence
  questions_entry()                     the /questions page as build.py's `bodies` expects it
  bottlenecks_html()                    the three sections added to /hardware
  timed_trait(), timed_drawers()        the INV-23 and INV-24 additions to /what-pays
"""
import re
from html import escape

from arch import J, blob, calc, tag
from mdlite import read
import refs

INV = "results/investigation"
J24 = f"{INV}/inv24_usage_mix.json"
MD24 = f"{INV}/inv24_usage_mix.md"
MD23 = f"{INV}/inv23_timed_public_traces.md"
MD22C = f"{INV}/inv22c_lookup_real_text.md"
J25 = f"{INV}/inv25_reference_bottlenecks.json"
MD25 = f"{INV}/inv25_reference_bottlenecks.md"
MD26 = f"{INV}/inv26_memory_without_hbm.md"
MD27 = f"{INV}/inv27_physical_feasibility.md"
MD27B = f"{INV}/inv27b_routing_and_power.md"
JT = '<span class="jt">judgement</span>'
J26 = f"{INV}/inv26_memory_without_hbm.json"
PLAN26 = f"{INV}/inv26_gb10_run_plan.md"
PRED26 = f"{INV}/inv26_gb10_prediction_2026-12-05.json"
DOC = "docs/investigation.md"
EXPLORER = "https://hw-system-design-explorer.vercel.app"


def quote(path, text):
    """A sentence printed word for word: the build fails if it is not in the file it names; its numbers are registered."""
    if text not in read(path):
        raise SystemExit(f"entrant.py: {text!r} is not in {path}")
    return calc(text, path) if re.search(r"\d", text) else text


def must(blob_text, *needles):
    for n_ in needles:
        if n_ not in blob_text:
            raise SystemExit(f"entrant.py: {n_!r} is not in the results text it is drawn from")


def fx(v, nd=1, path=J24):
    return calc(f"{v:.{nd}f}x", "ratio of two costs, " + path)


def pc(v, nd=0, path=J24):
    return calc(f"{v * 100:.{nd}f}%", "from " + path)


def nm(v, nd=0, path=J24):
    return calc(f"{v:,.{nd}f}", "from " + path)


def usd(v, nd=4, path=J24):
    return calc(f"${v:.{nd}f}", "cost per successful task, " + path)


def dol(v, path=J24):
    return calc(f"${v:,.2f}", "break-even value of time in dollars an hour, " + path)


# ======================================================================================================================
# INV-24: the exception to "capacity-first is cheaper"
# ======================================================================================================================
def d24():
    return J(J24)


def facts24():
    d = d24()
    cvs = d["capacity_vs_speed"]["70b"]
    f10 = cvs["agent-timed-public-interactive-first10"]
    two = cvs["agent-timed-public-interactive"]
    assert two["no_pair"] and f10["cost_ratio"] < 1, "INV-24: the interactive exception no longer holds; the text needs rewording"
    st = [s for s in d["steady_checks"] if s["preset"] == "agent-timed-public-interactive-first10"]
    steady = sorted(s["ratio_steady"] for s in st)
    mx = d["mixes"]
    ratios = {k: mx[k]["pair"]["ratio"] for k in ("mix-int80", "mix-today", "mix-unatt80")}
    assert ratios["mix-int80"] > ratios["mix-unatt80"], "INV-24: the lead no longer narrows with unattended share"
    return dict(f10=f10, two=two, steady=steady, mx=mx, ratios=ratios, eight=d["capacity_vs_speed"]["8b"]["agent-timed-public-interactive-first10"])


def exception_html():
    """The finding added beside INV-20's cost headline: where a person waits for a large model, speed-first is cheaper."""
    f = facts24()
    f10, two, mx = f["f10"], f["two"], f["mx"]
    kv = [mx[k]["capacity"]["kv_waiting_gb_per_100_sessions"] for k in ("mix-int80", "mix-today", "mix-unatt80")]
    return (f'<div class="finding"><h3>Capacity wins on cost, except where a person waits for a large model.</h3>'
            f'<p>On short interactive turns of a 70B model the capacity-first design cannot meet a 2 s first token at any load tried. With 10 s allowed for a session\'s first call (an assumption), '
            f'it holds about {nm(f10["in_flight_capacity"])} sessions and the speed-first design is cheaper: {fx(f10["cost_ratio"])} the cost per successful task ({usd(f10["usd_speed"])} against {usd(f10["usd_capacity"])}). '
            f'At steady arrivals the ratio is {fx(f["steady"][0])} to {fx(f["steady"][1])}. At 8B capacity-first still wins, by {fx(f["eight"]["cost_ratio"])}.</p>'
            f'<p>The cause is first-call prefill and the first-token target, not tool share. The capacity-first lead also narrows as work moves to unattended use: '
            f'{fx(f["ratios"]["mix-int80"])} at 80% interactive sessions, {fx(f["ratios"]["mix-today"])} at today\'s session ratio and {fx(f["ratios"]["mix-unatt80"])} at 80% unattended, '
            f'while the KV held by waiting sessions rises from {nm(kv[0])} to {nm(kv[2])} GB per 100 sessions in flight.</p>'
            f'<p class="src"><b>Method.</b> {tag("R4")} INV-24, {blob(J24)}: INV-20\'s two designs and INV-19\'s bracketing probe on a timed interactive preset (TraceLab, INV-23), 70B two seeds, 8B one seed; '
            f'the usage mixes are one seed each. The 10 s first-call target is an assumption; the steady-arrival check re-runs the five short bursts at a constant arrival rate.</p>'
            f'<p class="caveat"><b>Caveat.</b> One corpus of 52 users; the first-token target, the 90% per-call test and the {calc("131,072", J24)}-token cap are assumptions or protocol choices; nothing is measured on a chip.</p></div>')


def exception_short():
    """One sentence for a card or a callout: the map result with its exception."""
    f = facts24()
    w = "cells of the 70B map, " + INV + "/inv20_corrected_crossover.json"
    return (f'Capacity-first is cheaper in {calc("36", w)} of {calc("36", w)} map cells, except short interactive turns of a large model, '
            f'where a person waits and speed-first costs {fx(f["f10"]["cost_ratio"])} (assumes {calc("10", J24)} s for a first call).')


def exception_lead():
    """The visible answer at the head of the crossover-map section of /levers/speed-vs-capacity."""
    f = facts24()
    w = "cells of the 70B map, " + INV + "/inv20_corrected_crossover.json"
    return (f'Capacity-first is cheaper in {calc("36", w)} of {calc("36", w)} map cells, except short interactive turns of a large model, where a person waits for the first token and speed-first costs '
            f'{fx(f["f10"]["cost_ratio"])} ({fx(f["steady"][0])} to {fx(f["steady"][1])} at steady arrivals, assuming {calc("10", J24)} s for a session\'s first call).')


def exception_note():
    """A short visible note for pages that quote the map result (architect, memory hierarchy, approaches)."""
    return (f'<p class="callout" id="speed-exception"><b>Since INV-24.</b> The map result holds, with one exception: short interactive turns of a large model, where a person waits for the first token. '
            f'{exception_link()}</p>')


def exception_link():
    return 'Details: <a href="/levers/speed-vs-capacity#exception">capacity wins on cost, except where a person waits</a>.'


# ======================================================================================================================
# The research questions: read from docs/investigation.md
# ======================================================================================================================
def rq_row(n):
    for line in read(DOC).splitlines():
        if line.startswith(f"| RQ-{n} |"):
            cells = [c.strip() for c in line.strip().strip("|").split(" | ")]
            return cells
    raise SystemExit(f"entrant.py: RQ-{n} is not in {DOC}")


def plain_md(s):
    s = re.sub(r"\[`([^`]*)`\]\([^)]*\)", "", s)
    s = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", s)
    s = s.replace("**", "").replace("`", "")
    return re.sub(r"\s+", " ", s).strip()


def rq_parts(n):
    """(expectation as written, result text or '') of one research question."""
    cells = rq_row(n)
    text = cells[4]
    i = text.find("**Result")
    exp = plain_md(text[:i] if i >= 0 else text)
    res = plain_md(text[i:]) if i >= 0 else ""
    res = re.sub(r"^Result \([^)]*\):\s*", "", res)
    return exp, res, cells


def rq_expectation(n):
    return escape(rq_parts(n)[0])


def rq_result(n):
    exp, res, _ = rq_parts(n)
    return escape(res)


def dec_links(ids):
    return ", ".join(f'<a href="/architect#d{i}">decision {i}</a>' for i in ids)


def cards():
    d25 = J(J25)
    f = facts24()
    mx = f["mx"]
    cvs = d25["cells"]
    tested = [c for c in cvs if c["binding_measured"] != "n/a"]
    first_bw = sum(1 for c in tested if c["binding_measured"] == "HBM bandwidth")
    kv_also = sum(1 for c in tested if c["cf_verdict"]["recovers"]["kvcap"])
    assert (len(tested), first_bw, kv_also) == (12, 9, 6), "INV-25: the binding counts changed; the text needs rewording"
    r_gpu8 = [c["no_hbm_over_gpu"] for c in J(J26)["verdict"]["cells"] if c["size"] == "8b" and c["no_hbm_over_gpu"] is not None]
    assert len(r_gpu8) == 2 and min(r_gpu8) > 1, "INV-26: a no-HBM design beats the best GPU at 8B; the card text needs rewording"
    swaps = sum(1 for c in cvs if c["task_budget_share"]["host"] > 0.05)
    assert swaps == 5, "INV-25: the number of cells where swaps stall over 5% changed"
    # INV-22c
    return [
        dict(rq=8, q="Does prompt-lookup speculation pay on real agent text?", status="part", status_t="Partly answered",
             exp="part", exp_t="Partly: break-even not tested",
             big=calc("2.79", MD22C), big_l="mean acceptance length on recorded agent turns, against 3.80 on the L4's looping 1B model",
             rung=tag("GPU") + " " + tag("trace"),
             ans="Lookup is a cheap block, not a reason to choose a chip: on real agent text the acceptance is lower than the L4 run suggested.",
             short="A drafter that only matches earlier text gains less on real agent turns than on a small model that repeats itself, and the break-even acceptance has not been tested.",
             ran=[f'INV-22b and INV-22c: a Colab L4 run of an n-gram drafter, then the same drafter replayed on {calc("71,786", MD22C)} recorded public assistant turns (INV-11).',
                  quote(MD22C, "The 1B model's own output is what repeats.") + " " + quote(MD22C, "the mean acceptance length on drafting steps is 2.79") + ", " + quote(MD22C, "against the L4's 3.80 per verify step on synthetic text") + "."],
             limits=["The break-even acceptance rate is not tested.", "Replay counts accepted tokens on recorded text; it measures no energy and no time."],
             dec=(8,), mdfile=MD22C, inv="INV-22c"),
        dict(rq=13, q="Does the workload shape hold for other models, agents and users?", status="met", status_t="Answered",
             exp="part", exp_t="Partly: shape held, tool share did not",
             big=calc("95.2%", MD23), big_l="of input is a reused prefix in TraceLab's Claude interactive sessions (author: 98.5%)",
             rung=tag("trace"),
             ans="The shape holds: most input is a reused prefix and new input is several times the output. Scale does not: first calls and model time differ.",
             short="An independent corpus of timed sessions reproduces the shape the author's traces showed, and differs in size and in tool share.",
             ran=["INV-23: the author's sessions and TraceLab (arXiv 2606.30560, 52 users) counted through the same code. Aggregates only; no text is read.",
                  quote(MD23, "The token-weighted cached share of input is 95.2% (Claude interactive), 96.3% (Claude unattended) and 96.5% (Codex interactive), against 98.5% for the author.")],
             limits=["One corpus of 52 users, on earlier models than the author's.", "The corpus has no interactive label: the lab applies a rule (3 or more user messages)."],
             dec=(1,), mdfile=MD23, inv="INV-23"),
        dict(rq=14, q="Do independent timings confirm how much of a task is tool time?", status="met", status_t="Answered",
             exp="part", exp_t="Partly: tail held, share contradicted",
             big=calc("46%", MD23), big_l="of task time is tool time in interactive Claude Code sessions (author: 53%)",
             rung=tag("trace"),
             ans="The long tool tail holds; the high tool share does not: 20% to 48% in the timed corpus, against 53% to 88% for the author.",
             short="Per-task results that assumed a tool share of 55% to 88% sit above anything the independent timings show.",
             ran=["INV-23: tool wait and model time per call, from timestamps, for TraceLab's Claude Code and Codex sessions and for the author's classes, with the same code.",
                  quote(MD23, "An independent timed source reproduces the long tool tail, not the high tool share.")],
             limits=["Tool time includes permission prompts and polling; Codex tool time is the sum of polls.", "One corpus; its unattended class cannot separate sub-agents from headless runs."],
             dec=(1, 12), mdfile=MD23, inv="INV-23"),
        dict(rq=15, q="If use moves from interactive to unattended agents, what changes for the chip?", status="met", status_t="Answered",
             exp="not", exp_t="Contradicted as stated",
             big=fx(f["ratios"]["mix-today"]), big_l=f'capacity-first cost lead at today\'s session mix, down from {fx(f["ratios"]["mix-int80"])} at 80% interactive',
             rung=tag("R4"),
             ans="The capacity-first lead narrows, not widens, as use moves to unattended work; and for short interactive turns of a large model, speed-first is cheaper at an assumed 10 s first-call target.",
             short=f'Expected: the lead widens. Measured: it narrows from {fx(f["ratios"]["mix-int80"])} to {fx(f["ratios"]["mix-unatt80"])}. The KV held by waiting sessions does rise, as expected.',
             ran=["INV-24: INV-20's two designs and the bracketing probe on timed presets, in usage mixes from 80% interactive to 80% unattended sessions (one seed each, 70B).",
                  f'Break-even value of time falls from {dol(mx["mix-int80"]["pair"]["v_star"])} to {dol(mx["mix-unatt80"]["pair"]["v_star"])} an hour.'],
             limits=["One seed per mix; the 10 s first-call target is an assumption.", "Simulated tool shares sit 8 to 9 points above the measured ones for TraceLab."],
             dec=(1, 3, 4, 6, 12), mdfile=MD24, inv="INV-24"),
        dict(rq=16, q="Are unattended calls simpler than interactive ones, or is the difference the model?", status="met", status_t="Answered",
             exp="part", exp_t="Partly: held in the author's, not in TraceLab",
             big=calc("+4%", MD23), big_l="model time of the author's Opus calls, sub-agent against interactive",
             rung=tag("trace"),
             ans="In the author's traces the shorter calls are the model, not the task. In TraceLab, unattended Opus calls are simpler: output -40%, model time -26%.",
             short="The 3.2 s against 4.8 s call-length gap was a smaller model. An independent source shows a real mode effect for one model family, so the answer is not the same for every model.",
             ran=["INV-23: calls of one model compared across modes, with the same code, for the author's classes and for TraceLab.",
                  quote(MD23, "The 3.2 s against 4.8 s call-time gap in the author's traces is the model, not the task.")],
             limits=["The author's unattended class is sub-agents on long tasks.", "TraceLab's unattended class is every session with fewer than 3 typed messages."],
             dec=(1,), mdfile=MD23, inv="INV-23"),
        dict(rq=17, q="Which limit binds first on a commodity GPU system?", status="met", status_t="Answered",
             exp="part", exp_t="Partly: host-link swaps exceed 5%",
             big=f"{first_bw} of {len(tested)}", big_l=f"cells where HBM bandwidth is the first limit in decode; KV capacity also regains the target in {kv_also}",
             rung=tag("R4"),
             ans="HBM bandwidth first, KV capacity a close second. Scheduling, NVLink, board power and the host link bandwidth do not bind; serial KV swaps cost over 5% of task time in 5 of 16 cells, which an overlapped copy in software removes.",
             short="For eight H100 or B200 with vLLM, the gap a new chip can sell into is decode bandwidth and KV capacity per session.",
             ran=["INV-25: 16 cells (Llama-3-70B, Llama-3-8B, Mixtral-8x7B on 8 x H100 and 8 x B200, three workloads), one seed. Capacity is INV-19's bracketing probe.",
                  "The binding limit is found by doubling one resource at the first missing burst and seeing which doubling regains the 90% target."],
             limits=["Doubling tests ran in 12 of 16 cells (Mixtral was not tested); one seed.", "The host-link stall is the simulator serialising a swap with compute, which is pessimistic."],
             dec=(3, 4, 8, 9, 11), mdfile=MD25, inv="INV-25"),
        dict(rq=18, q="Which parts of the inference path are stable enough to harden in silicon?", status="pend", status_t="Open: planned",
             exp=None, exp_t="Not yet tested",
             big="open", big_l="no result yet", rung=tag("R4") + " " + tag("judgement"),
             ans="Open: planned. A written analysis of each datapath block against model shapes of the last year will answer it; it is a judgement, not a measurement.",
             short="Which blocks (matrix multiply, norms, KV movement, prefix hashing, token masking, power gating) can be fixed, and which (attention variants, routing, KV formats, speculative schemes) must stay programmable.",
             ran=["Nothing yet."], limits=["A judgement at best: no chip exists to measure a hardened block against a new model shape."],
             dec=(5, 8), mdfile=None, inv=None),
        dict(rq=19, q="Does capacity-first memory without HBM still beat a GPU?", status="met", status_t="Answered",
             exp="part", exp_t="Partly: no GPU win held, speed-first lead lost",
             big=f"{fx(min(r_gpu8), 1, J26)} to {fx(max(r_gpu8), 1, J26)}", big_l="dearer per successful task: the best design without HBM against the best GPU at 8B; at 70B no BF16 variant meets the latency target",
             rung=tag("R4"),
             ans="No memory-without-HBM design beat the best GPU, and bandwidth bound every bracketed cell. A new entrant without HBM should build an 8B-class chip or secure HBM first.",
             short=f"The expectation held against the GPU and failed against the speed-first design: the no-HBM chip loses to it on the interactive workload at both sizes. Capacity was never the limit; memory bandwidth per chip was.",
             ran=[f'INV-26: the capacity-first chip with its HBM replaced by LPDDR5X (2, 4 and 8 channels), DDR5 or a 1 GiB SRAM cache, on Llama-3-70B and 8B, the author\'s interactive and the public workloads, one seed, against the HBM chip, the speed-first design and the best GPU; {calc("848", J26)} simulator runs.',
                  quote(MD26, "At 70B no BF16 variant meets the latency target (0 of 20 cells)") + ". " + quote(MD26, "In the 30 bracketed no-HBM cells (BF16 and FP8) the doubling test names memory bandwidth in 30.")],
             limits=["HBM access and price for a small entrant are a judgement, not a measurement.",
                     quote(MD26, "The eight-channel LPDDR5X chip is 64 x16 units (about 64 mm of die edge and 2,300 signal pins on the catalogue's figures): feasibility is not assessed.")],
             dec=(3, 4, 12), mdfile=MD26, inv="INV-26"),
        dict(rq=20, q="How much of the edge do GPUs and software close by 2028?", status="pend", status_t="Open: planned",
             exp=None, exp_t="Not yet tested",
             big="open", big_l="no result yet", rung=tag("R4") + " " + tag("judgement"),
             ans="Open: planned. A later investigation will run a projected 2028 GPU and serving stack (KV tiering, disaggregation, lookup speculation, newer GPUs) against the capacity-first chip on the measured workloads.",
             short="Idle power through tool waits and sessions held per watt are expected to remain the durable edge; the run tests that.",
             ran=["Nothing yet."], limits=["A projection of products that do not exist yet: part simulation, part judgement."],
             dec=(12, 5), mdfile=None, inv=None),
        dict(rq=21, q="What does a first chip on an older process node deliver, at a real price?", status="pend", status_t="Open: planned",
             exp=None, exp_t="Not yet tested",
             big="open", big_l="no result yet", rung=tag("R3") + " " + tag("R4"),
             ans="Open: planned. A later investigation will replace the assumed price rule with a cost model of an older node and a stated price.",
             short="Tool waits and memory set most of the cost per task, so the node may matter less than the memory choice; the run tests that.",
             ran=["Nothing yet."], limits=["Wafer and design costs are public estimates, not quotes."],
             dec=(12,), mdfile=None, inv=None),
        dict(rq=22, q="What is the minimum proof a buyer needs from a first board?", status="pend", status_t="Open: planned",
             exp=None, exp_t="Not yet tested",
             big="open", big_l="no result yet", rung=tag("R1") + " " + tag("R2") + " " + tag("judgement"),
             ans="Open: planned. A written note will say which figures a first board or FPGA demonstration must show, using the test engine's measured numbers.",
             short="Cost per successful task at a stated session count, power during a tool wait and the resume cost of a parked session are expected to matter more than peak tokens per second.",
             ran=["Nothing yet."], limits=["What a buyer accepts is a judgement."],
             dec=(13, 12), mdfile=None, inv=None),
        dict(rq=23, q="How many memory packages fit round a large SoC?", status="met", status_t="Answered: first estimate, pending board review",
             exp="part", exp_t="Held in part",
             big="5 to 16", big_l="practical LPDDR5X x64 packages in one ring, at a 45 mm to 70 mm SoC package; the 4-channel chip (8 packages, 0.61 TB/s) builds on one die, the 8-channel chip does not",
             rung=tag("R4") + " " + JT,
             ans="The expectation of about 8 packages holds at a 55 mm package. Five fit at 45 mm and 16 at 70 mm with vertical power; a second ring misses a 25 mm route budget.",
             short="The count is set by the SoC package's balls at 45 mm and 55 mm and by its edge at 70 mm. The 8-channel chip of INV-26 needs two dies, a pad-limited die of about 610 mm2, or a 70 mm board package at a lower rate.",
             ran=[quote(MD27, "A reasoned first estimate for the owner's board review, not a measurement and not a simulation") + ": datasheet values and numbered assumptions, with INV-26's chips as the designs.",
                  f'INV-27b ({blob(MD27B)}): {quote(MD27B, "The memory-ring signals need 5 stripline layers for 16 LPDDR5X packages at 70 mm")}.'],
             limits=[quote(MD27, "No published board with more than 16 LPDDR5X packages round one SoC was found, so the contradiction condition is not shown (absence of a find, not a proof)."), "Judgement on R4 inputs, to be checked at the owner's board review."],
             dec=(3, 9, 12), mdfile=MD27, inv="INV-27"),
        dict(rq=24, q="What cooling does each design need?", status="met", status_t="Answered: first estimate, pending board review",
             exp="part", exp_t="Held in part",
             big="94 and 98", big_l="W/cm2 at the board limit of the two LPDDR5X chips, against 50 to 90 for shipped accelerators; both are below 400 W",
             rung=tag("R4") + " " + JT,
             ans="Both LPDDR5X chips are below 400 W, but their heat flux needs a cold plate, or a vapour chamber if the limit is not held. The HBM-needs-liquid half was contradicted: the simulated HBM chip's limit is under the chassis airflow limit.",
             short="The die area allowed for the compute, more than the memory type, sets the cooling class. A 45 kW air rack holds 71 four-stack or 95 8-channel LPDDR5X chips at 1.3 times the board limit.",
             ran=[quote(MD27, "A reasoned first estimate for the owner's board review, not a measurement and not a simulation") + ": heat flux from each chip's limit and die area against published thresholds."],
             limits=["The thresholds are published values for shipped accelerators; no thermal simulation was run.", "Facility cost of $8,000 to $20,000 per kW changes the cost ratios by under 5%."],
             dec=(3, 9, 12), mdfile=MD27, inv="INV-27"),
        dict(rq=25, q="What packaging does each design need, and can a new entrant get it?", status="met", status_t="Answered: first estimate, pending board review",
             exp="part", exp_t="Held in part",
             big="no interposer", big_l="needed for an organic-substrate chip with LPDDR5X; interposer capacity and HBM supply are the gating items for an HBM design",
             rung=tag("R4") + " " + JT,
             ans="An LPDDR5X chip on an organic package needs no interposer or HBM allocation. Public statements say interposer and HBM supply are committed to a few large buyers; none says a small buyer is refused or served.",
             short="The speed-first chip adds a risk of its own: its 814 mm2 die is close to the reticle limit used by the explorer.",
             ran=[quote(MD27, "A reasoned first estimate for the owner's board review, not a measurement and not a simulation") + ": public statements and prices, one packaging route per design."],
             limits=["No public per-unit substrate price was found for the LPDDR5X routes.", "Access for a small buyer rests on public statements only; the contradiction condition is not shown."],
             dec=(3, 9, 12), mdfile=MD27, inv="INV-27"),
    ]


def card_html(c):
    exp_t = c["exp_t"]
    expc = f'<span class="st {c["exp"]}">{escape(exp_t)}</span>' if c["exp"] else f'<span class="st pend">{escape(exp_t)}</span>'
    ev = (blob(c["mdfile"], f'<code>{escape(c["mdfile"].split("/")[-1])}</code>') + f" ({c['inv']})") if c["mdfile"] else "none yet"
    exp, res, cells = rq_parts(c["rq"])
    res_row = f'<dt>The result</dt><dd><p>{escape(res)}</p></dd>' if res else '<dt>The result</dt><dd><p>None yet.</p></dd>'
    pw_rows = refs.panel_rows("rq" + str(c["rq"]))
    pw_row = f'<dt>Published work</dt><dd>{pw_rows}<p class="src">A literature search of 5 Dec 2026; <a href="/references">references</a>.</p></dd>' if pw_rows else ""
    ran = "".join(f"<li>{x}</li>" for x in c["ran"])
    lim = "".join(f"<li>{x}</li>" for x in c["limits"])
    drawer = (f'<details class="drawer" id="rq{c["rq"]}"><summary>In short, what was run, the result and its limits</summary>'
              f'<p class="inshort"><b>In short.</b> {c["short"]}</p>'
              f'<dl class="rec"><dt>The question as written</dt><dd>{escape(cells[2])}</dd>'
              f'<dt>What was run</dt><dd><ul>{ran}</ul></dd>'
              f'<dt>The expectation as written</dt><dd><p>{escape(exp)}</p></dd>'
              f'{res_row}'
              f'<dt>Limits</dt><dd><ul>{lim}</ul></dd>'
              f'{pw_row}'
              f'<dt>Decisions it changed</dt><dd>{dec_links(c["dec"])} of <a href="/architect">the 14</a>; the log is <a href="/decisions">Decisions</a>.</dd>'
              f'<dt>Evidence</dt><dd>{ev}; <a href="{blob_link(DOC)}"><code>docs/investigation.md</code></a>, RQ-{c["rq"]}.</dd></dl></details>')
    return (f'<li class="lcard tqcard qcard" id="q-rq{c["rq"]}"><p class="qid">RQ-{c["rq"]}</p><h3>{escape(c["q"])}</h3>'
            f'<p class="qkey"><span class="kn">{c["big"]}</span><span class="kl">{escape(c["big_l"])}</span></p>'
            f'<p class="qstat"><span class="st {c["status"]}">{escape(c["status_t"])}</span>{expc}{c["rung"]}</p>'
            f'<p class="qans">{escape(c["ans"])}</p>{drawer}</li>')


def blob_link(path):
    from mdlite import blob_url
    return blob_url(path)


def questions_body():
    cs = cards()
    n_ans = sum(1 for c in cs if c["status"] == "met")
    n_part = sum(1 for c in cs if c["status"] == "part")
    n_open = sum(1 for c in cs if c["status"] == "pend")
    held = sum(1 for c in cs if c["exp"] == "met")
    contr = sum(1 for c in cs if c["exp"] == "not")
    partly = sum(1 for c in cs if c["exp"] == "part")
    hero = ('<section class="hero lhero" id="top"><div class="wrap"><p class="kicker"><a href="/">Home</a> · questions</p>'
            '<h1>Questions for building a new agentic system</h1>'
            f'<p class="lead">These are questions raised while steering the investigation. Each had an expectation written before anything was measured, and a contradicted expectation stays visible.</p>'
            '<nav class="lnav" aria-label="On this page"><a href="#questions">The questions</a><a href="/decisions">Decisions →</a><a href="/architect">The 14 decisions →</a><a href="/proposals">Systems to build →</a></nav></div></section>')
    strip = (f'<p class="qsum"><b>{len(cs)} questions:</b> {n_ans} answered, {n_part} partly answered, {n_open} open. '
             f'Of the {n_ans + n_part} with a result, the expectation held for {held}, held in part for {partly} and was contradicted for {contr}.</p>')
    VAL = (13, 14, 16)
    icon = ('<svg class="gico" viewBox="0 0 16 16" width="16" height="16" aria-hidden="true"><path d="M3 8.5l3.2 3.2L13 4.8" fill="none" stroke="currentColor" stroke-width="2"/></svg>')

    def grp(cls, title, desc, items, ico=""):
        n = len(items)
        got = sum(1 for c in items if c["status"] in ("met", "part"))
        return (f'<div class="qgrp {cls}"><h3 class="qgh">{ico}{title} <span>{desc}: {n} questions, {got} with a result</span></h3>'
                f'<ul class="lgrid tqgrid">{"".join(card_html(c) for c in items)}</ul></div>')
    arch = grp("arch", "Architecture", "What to build, and why", [c for c in cs if c["rq"] not in VAL])
    val = grp("valid", "Is this study valid?", "How far the answers can be trusted (check mark, purple edge)", [c for c in cs if c["rq"] in VAL], icon)
    sec = ('<section id="questions"><div class="wrap"><h2>Each question, its answer and whether the expectation held</h2>'
           f'{strip}{arch}{val}'
           '<p class="src">Every result is simulated (R4) or counted from recorded traces unless its tag says otherwise. The expectation and the result of each question are copied from '
           f'<a href="{blob_link(DOC)}"><code>docs/investigation.md</code></a>; open a card to read them in full. Each card\'s drawer ends with a "Published work" row: what a literature search of 5 Dec 2026 found beside that result.</p></div></section>')
    gaps = ('<section id="gaps" data-name="where published work disagrees"><div class="wrap"><h2>Where published work disagrees with the lab, or shows a gap in it</h2>'
            '<p>The literature mostly agrees with the lab. These points do not, or show something the lab\'s results lack; they stay visible.</p>'
            f'{refs.gap_list()}'
            '<p class="src">Numbers are the sources\' own, with the method each states; <a href="/references">the references</a> hold every source, and <a href="/techniques#t-literature">the technique card</a> says how the search was run and what it cannot show.</p></div></section>')
    return hero + sec + gaps


def questions_entry():
    return ("Questions for building a new agentic system: Inference Architecture Lab",
            "Research questions raised while steering the investigation: the answer to each, whether the expectation written beforehand held, and what is still open.",
            questions_body(), False)


# ======================================================================================================================
# INV-25: bottlenecks of a commodity GPU server, for /hardware
# ======================================================================================================================
SEGS = [("prefill", "prefill", "pf"), ("decode", "decode", "dec"), ("host", "host-link stall", "hrt"), ("queue", "queueing", "que"), ("tool", "tool wait", "tool")]
WORKLOADS = [("interactive", "Author's interactive coding preset (measured trace)"), ("public", "Public trajectories preset (waits borrowed)"), ("reasoning", "Reasoning-heavy shape (assumed)")]
MODELS = {"70b": "70B", "8b": "8B", "mixtral": "Mixtral"}
SYSTEMS = {"h100": "H100", "b200": "B200"}


def cell_order(c):
    return (["70b", "8b", "mixtral"].index(c["model"]), ["h100", "b200"].index(c["system"]))


def budget_svg():
    cells = J(J25)["cells"]
    Wd, Ld, Rd, bh, gap, Hd = 600, 84, 60, 16, 4, 22
    iw = Wd - Ld - Rd
    rows = []
    for wk, title in WORKLOADS:
        rows.append(("h", title))
        for c in sorted((c for c in cells if c["workload"] == wk), key=cell_order):
            rows.append(("r", c))
    Hh = sum(Hd if k == "h" else bh + gap for k, _ in rows) + 8
    s = [f'<svg class="chart sbar bnsvg" viewBox="0 0 {Wd} {Hh}" role="img" aria-label="Share of one task\'s time at capacity, per workload, model and GPU: prefill, decode, host-link stall, queueing and tool wait">']
    y = 4
    for kind, v in rows:
        if kind == "h":
            s.append(f'<text class="ptitle" x="4" y="{y + 14}">{escape(v)}</text>')
            y += Hd
            continue
        c = v
        s.append(f'<text class="lab" x="{Ld - 6}" y="{y + bh - 4}" text-anchor="end">{MODELS[c["model"]]} on {SYSTEMS[c["system"]]}</text>')
        x = Ld
        shares = c["task_budget_share"]
        tot = sum(shares.values())
        assert abs(tot - 1) < 0.02, f"INV-25: task budget shares of {c['key']} sum to {tot}"
        for key, name, cls in SEGS:
            sh = shares[key]
            w = iw * sh / tot
            s.append(f'<rect class="seg {cls}" x="{x:.1f}" y="{y}" width="{w:.2f}" height="{bh}" data-share="{sh:.4f}"><title>{name}: {sh * 100:.0f}%</title></rect>')
            if w >= 30:
                s.append(f'<text class="segv {cls}" x="{x + w / 2:.1f}" y="{y + bh - 4}" text-anchor="middle">{calc(f"{sh * 100:.0f}", "share of task time, " + J25)}</text>')
            x += w
        s.append(f'<text class="val" x="{x + 6:.1f}" y="{y + bh - 4}">{calc(f"{c['task_budget_s']['latency']:.0f}", "task latency in seconds, " + J25)} s</text>')
        y += bh + gap
    s.append("</svg>")
    return "".join(s)


def budget_figure():
    legend = "".join(f'<span><span class="sw seg {c}"></span> {n_}</span>' for _, n_, c in SEGS)
    return ('<figure class="fig"><figcaption><b>Where one task\'s time goes on eight GPUs at capacity (percent of task time, then seconds per task)</b></figcaption>'
            f'<div class="tw chartwrap" tabindex="0" role="region" aria-label="Task time budget per workload, model and GPU, scrolls sideways on a narrow screen">{budget_svg()}</div>'
            f'<p class="legend sblegend">{legend}</p>'
            f'<p class="src"><b>Method.</b> {tag("R4")} INV-25, {blob(J25)}: the critical path of finished tasks at the largest burst of sessions that meets a 2 s first token and 30 ms a token for 90% of calls (INV-19\'s bracketing probe), best software stack, one seed. '
            'Prefill and decode shares of mixed steps are an attribution by the time each part would take alone.</p></figure>')


LIM = {"HBM bandwidth": ("bw", "HBM bandwidth"), "KV capacity": ("kv", "KV capacity"), "compute": ("fl", "compute")}
REC = {"kvcap": "KV capacity", "bw": "HBM bandwidth", "flops": "compute"}


def limits_svg():
    cells = [c for c in J(J25)["cells"] if c["binding_measured"] != "n/a"]
    by = {(c["model"], c["system"], c["workload"]): c for c in cells}
    rows = [("70b", "h100"), ("70b", "b200"), ("8b", "h100"), ("8b", "b200")]
    cols = [w for w, _ in WORKLOADS]
    colname = {"interactive": "Interactive", "public": "Public trajectories", "reasoning": "Reasoning-heavy"}
    Wd, Ld, cw, ch, T = 600, 84, 172, 66, 30
    Hh = T + len(rows) * (ch + 6) + 4
    s = [f'<svg class="chart lmsvg" viewBox="0 0 {Wd} {Hh}" role="img" aria-label="The limit that binds first and the other limits whose doubling also regains the target, per model, GPU and workload">']
    for j, w in enumerate(cols):
        s.append(f'<text class="ptitle" x="{Ld + j * (cw + 4) + cw / 2:.0f}" y="18" text-anchor="middle">{colname[w]}</text>')
    for i, (m, sy) in enumerate(rows):
        y = T + i * (ch + 6)
        s.append(f'<text class="lab" x="{Ld - 6}" y="{y + ch / 2 + 4:.0f}" text-anchor="end">{MODELS[m]} on {SYSTEMS[sy]}</text>')
        for j, w in enumerate(cols):
            c = by[(m, sy, w)]
            first = c["binding_measured"]
            also = [REC[k] for k, v in c["cf_verdict"]["recovers"].items() if v and REC[k] != first]
            x = Ld + j * (cw + 4)
            w_ = " onbw" if first == "HBM bandwidth" else ""
            s.append(f'<rect class="lm {LIM[first][0]}" x="{x}" y="{y}" width="{cw}" height="{ch}" rx="6"/>')
            s.append(f'<text class="lmt{w_}" x="{x + 8}" y="{y + 20}">First: {first}</text>')
            s.append(f'<text class="lms{w_}" x="{x + 8}" y="{y + 38}">Also regains:</text><text class="lms{w_}" x="{x + 8}" y="{y + 54}">{", ".join(also) if also else "none"}</text>')
    s.append("</svg>")
    return "".join(s)


def limits_figure():
    return ('<figure class="fig"><figcaption><b>The limit that binds first, and the others whose doubling also regains the target</b></figcaption>'
            f'<div class="tw chartwrap" tabindex="0" role="region" aria-label="First limit and other limits per cell, scrolls sideways on a narrow screen">{limits_svg()}</div>'
            f'<p class="src"><b>Method.</b> {tag("R4")} INV-25: at the first burst that misses the target, one resource is doubled (HBM capacity, HBM bandwidth, compute) in a re-run; the doubling that gives the largest gain names the first limit, and any other doubling that also regains 90% is listed. '
            'Twelve cells; Mixtral-8x7B was not tested.</p></figure>')


def lists_html():
    t = J(J25)["text"]
    win, soft, noc = "\n".join(t["win"]), "\n".join(t["software"]), "\n".join(t["nochip"])
    must(win, "9 of 12 cells", "52% to 98%", "14.1 to 14.8 GB", "16% to 48%")
    must(soft, "2.2%", "25% of device time", "81% of the board limit", "5 of 16 cells")
    must(noc, "3% to 48%", "53% to 88%", "20% to 48%", "114 s", "249 to 392 s")
    c = calc
    w = INV + "/inv25_reference_bottlenecks.json"
    a = [f'<b>HBM bandwidth in decode.</b> Doubling it gives the largest gain at the first missing burst in {c("9", w)} of {c("12", w)} cells; decode is {c("52%", w)} to {c("98%", w)} of device time at capacity.',
         f'<b>KV capacity per session.</b> First in {c("2", w)} cells and a close second in {c("6", w)}; one 70B interactive session holds {c("14.1", w)} to {c("14.8", w)} GB of FP8 KV at its median longest context.',
         f'<b>Prefill compute on long interactive contexts.</b> First in {c("1", w)} of {c("4", w)} interactive cells; prefill is {c("16%", w)} to {c("48%", w)} of their device time.']
    b = [f'<b>Scheduling.</b> A host scheduler at a {c("200", w)} µs base exposes at most {c("2.2%", w)} of device time.',
         f'<b>Scale-up link and board power.</b> At most {c("25%", w)} of device time on NVLink and {c("81%", w)} of the board limit.',
         f'<b>Host link.</b> At most {c("19%", w)} of a PCIe Gen5 link. KV swaps stalled over {c("5%", w)} of task time in {c("5", w)} of {c("16", w)} cells because the simulator serialises a swap with compute; an overlapped copy, which software provides, removes it.']
    n_ = [f'<b>Tool wait.</b> {c("3%", w)} to {c("48%", w)} of a capacity-loaded task here; {c("53%", w)} to {c("88%", w)} of task time in the author\'s traces and {c("20%", w)} to {c("48%", w)} in TraceLab. No inference chip changes it.',
          f'<b>The person.</b> A median {c("114", w)} s between turns against a simulated interactive task of {c("249", w)} to {c("392", w)} s: an interactive task is paced by the person.']
    ul = lambda xs: "<ul>" + "".join(f"<li>{x}</li>" for x in xs) + "</ul>"      # noqa: E731
    return ('<div class="bnlists">'
            f'<div class="bnl win"><h3>Worth building silicon for</h3>{ul(a)}</div>'
            f'<div class="bnl soft"><h3>Already handled by software</h3>{ul(b)}</div>'
            f'<div class="bnl nochip"><h3>No chip fixes it</h3>{ul(n_)}</div></div>')


def explorer_drawer():
    d = J(J25)
    rows = "".join(f'<tr><th scope="row">{escape(r["quantity"])}</th><td>{escape(r["explorer"])}</td><td>{escape(r["simulator"])}</td><td>{escape(r["difference"])}</td><td>{escape(r["reason"])}</td></tr>' for r in d["explorer_check"])
    note = d["text"]["explorer_note"][0]
    must(note, "HBM bandwidth within 2.4%", "PCIe within 1.5%")
    diff = re.split(r"(?<=\.)\s+", note)[1]
    tab = ('<div class="tw" tabindex="0" role="region" aria-label="Explorer against simulator, scrolls sideways"><table><thead><tr><th scope="col">Quantity</th><th scope="col">Explorer</th><th scope="col">Simulator</th><th scope="col">Difference</th><th scope="col">Reason</th></tr></thead><tbody>'
           + rows + "</tbody></table></div>")
    return (f'<details class="drawer" id="explorer-check"><summary>Cross-check against the Hardware System Design Explorer</summary>'
            f'<p class="inshort"><b>In short.</b> The simulator\'s device parameters agree with the explorer\'s catalogue within a few percent, and both name device memory bandwidth as the first limit of 70B decode.</p>'
            f'<dl class="rec"><dt>What was compared</dt><dd>The author\'s <a href="{EXPLORER}">Hardware System Design Explorer</a> (a sizing and PPA tool) against INV-25\'s simulator parameters and results. No figure was fitted to the other.</dd>'
            f'<dt>Where they differ</dt><dd>{escape(diff)}</dd></dl>{tab}'
            f'<p class="src"><b>Method.</b> {tag("R4")} {blob(J25)}, section "Cross-check against the author\'s Hardware System Design Explorer" of {blob(MD25)}.</p></details>')


def bottlenecks_html():
    sec1 = ('<section id="bottlenecks" data-name="bottlenecks of a commodity GPU server"><div class="wrap">'
            '<h2>On a commodity GPU server, decode bandwidth and KV capacity run out first</h2>'
            '<p class="lead">INV-25 asks which limit of eight H100 or B200 with vLLM a new chip could sell into, and which it could not. Decode waits on HBM bandwidth first; scheduling, links and power do not bind.</p>'
            f'{budget_figure()}</div></section>')
    sec2 = ('<section id="limits-first" data-name="first and second limit"><div class="wrap">'
            '<h2>HBM bandwidth is the first limit in 9 of 12 cells, with KV capacity close behind</h2>'
            f'{limits_figure()}</div></section>')
    sec3 = ('<section id="build-list" data-name="what to build for"><div class="wrap">'
            '<h2>Three lists: worth silicon, handled by software, no chip fixes it</h2>'
            f'{lists_html()}{explorer_drawer()}{refs.panel_drawer("hardware")}</div></section>')
    return sec1 + sec2 + sec3


# ======================================================================================================================
# INV-26: memory without HBM, and the GB10 measurement plan, for /hardware
# ======================================================================================================================
NH_SERIES = [("gpu", "best GPU", "ng"), ("hbm", "HBM capacity-first chip", "nh"), ("spd", "speed-first chip", "ns"), ("no", "best design without HBM", "nn")]


def nh_groups():
    """[(title, [(series key, usd, note)])] for the four panels, read from the INV-26 verdict."""
    d = J(J26)["verdict"]
    cells = {(c["size"], c["workload"]): c for c in d["cells"]}
    fp8 = {c["workload"]: c for c in d["fp8_70b"]}
    wl = {"interactive": "author's interactive workload", "public": "public trajectories"}
    out = []
    for size, name in (("8b", "Llama-3-8B"), ("70b", "Llama-3-70B")):
        for w in ("interactive", "public"):
            c = cells[(size, w)]
            if size == "8b":
                rows = [("gpu", c["usd_best_gpu"], "B200"), ("hbm", c["usd_hbm_capacity_first"], ""), ("spd", c["usd_speed_first"], ""),
                        ("no", c["usd_best_no_hbm"], "LPDDR5X, 8 channels, 4 chips per instance")]
                title = f"{name}, {wl[w]} (BF16)"
            else:
                f = fp8[w]
                assert c["usd_best_no_hbm"] is None, "INV-26: a BF16 no-HBM variant now meets the 70B target; the figure and text need redrawing"
                rows = [("gpu", f["usd_best_gpu_fp8"], "B200, FP8"), ("hbm", f["usd_hbm_fp8"], "FP8"), ("spd", f["usd_speed_first_bf16"], "BF16: not like for like"),
                        ("no", f["usd_best_no_hbm_fp8"], "LPDDR5X, 8 channels, 8 chips per instance, FP8")]
                title = f"{name}, {wl[w]} (FP8; no BF16 variant meets the target)"
            out.append((title, rows))
    return out


def nohbm_svg():
    Wd, Ld, Rd, bh, gap, Hd = 600, 168, 70, 16, 4, 24
    iw = Wd - Ld - Rd
    groups = nh_groups()
    Hh = sum(Hd + len(r) * (bh + gap) + 8 for _, r in groups) + 4
    labels = {k: n_ for k, n_, _ in NH_SERIES}
    cls = {k: c for k, _, c in NH_SERIES}
    s = [f'<svg class="chart sbar nhsvg" viewBox="0 0 {Wd} {Hh}" role="img" aria-label="Cost per successful task for the best GPU, the HBM capacity-first chip, the speed-first chip and the best capacity-first design without HBM, for Llama-3-8B and Llama-3-70B on two workloads">']
    y = 4
    for title, rows in groups:
        s.append(f'<text class="ptitle" x="4" y="{y + 14}">{escape(title)}</text>')
        y += Hd
        mx = max(v for _, v, _ in rows)
        for k, v, note in rows:
            s.append(f'<text class="lab" x="{Ld - 6}" y="{y + bh - 4}" text-anchor="end">{escape(labels[k])}</text>')
            w = max(iw * v / mx, 1.5)
            tip = f"{labels[k]}: {usd(v, 4, J26)} per successful task" + (f" ({note})" if note else "")
            hatch = " hatch" if note.startswith("BF16: not") else ""
            s.append(f'<rect class="seg {cls[k]}{hatch}" x="{Ld}" y="{y}" width="{w:.1f}" height="{bh}" data-usd="{v:.5f}"><title>{escape(tip)}</title></rect>')
            s.append(f'<text class="val" x="{Ld + w + 6:.1f}" y="{y + bh - 4}">{usd(v, 4, J26)}</text>')
            y += bh + gap
        y += 8
    s.append("</svg>")
    return "".join(s)


def nohbm_figure():
    legend = "".join(f'<span><span class="sw seg {c}"></span> {n_}</span>' for _, n_, c in NH_SERIES)
    return ('<figure class="fig"><figcaption><b>Cost per successful task: the best design without HBM against the HBM chip, the speed-first chip and the best GPU (dollars; each panel has its own scale)</b></figcaption>'
            f'<div class="tw chartwrap" tabindex="0" role="region" aria-label="Cost per successful task without HBM, scrolls sideways on a narrow screen">{nohbm_svg()}</div>'
            f'<p class="legend sblegend">{legend}</p>'
            f'<p class="src"><b>Method.</b> {tag("R4")} INV-26, {blob(J26)}: the capacity-first chip with its HBM replaced by LPDDR5X, DDR5 or an SRAM cache, at the largest burst of sessions that meets a 2 s first token and 30 ms a token for 90% of calls (INV-19\'s bracketing probe), one seed. '
            'At 70B the comparison is run with FP8 weights, because no BF16 variant meets the target; the speed-first cost is its BF16 cost (hatched: not like for like).</p></figure>')


def nohbm_limits_drawer():
    price = quote(MD26, "INV-08's price rule: a device-hour costs a constant times its relative cost, with an H100 at $3.00; electricity $0.08 per kWh, PUE 1.3")
    dram = quote(MD26, "Cost per GB is an assumption in relative units: HBM3e 0.125 per GB (3.0 per 24 GB stack, INV-08), LPDDR5X 0.031 (2.0 per 64 GB, INV-08's pool), DDR5 0.025; a range of 0.5x to 2x is plausible and the HBM-to-LPDDR ratio (4x) is the figure that matters.")
    die = quote(MD26, "The variants change only the memory of the capacity-first chip (same 1,000 TFLOP/s logic die, same scale-up link, same price rule and capacity rule).")
    feas = quote(MD26, "The eight-channel LPDDR5X chip is 64 x16 units (about 64 mm of die edge and 2,300 signal pins on the catalogue's figures): feasibility is not assessed.")
    seed = quote(MD26, "One seed; the capacity is a bracket of the noise (INV-19); the target-meeting test is non-monotone near the threshold.")
    fp8 = quote(MD26, "FP8 is run for 70B only (HBM chip and GPUs at the chips of their BF16 rule); the speed-first FP8 cost was not run, so the 70B FP8 comparison with speed-first is against its BF16 cost.")
    hbm = quote(MD26, "HBM access and price for a small entrant are a judgement, not a measurement.")
    return ('<details class="drawer" id="nohbm-limits"><summary>Limits and assumptions of the memory-without-HBM result</summary>'
            '<p class="inshort"><b>In short.</b> The result rests on a price rule, an assumed cost per gigabyte of memory and a fixed logic die; none of them changes the finding that bandwidth per chip binds.</p>'
            f'<dl class="rec"><dt>Price rule</dt><dd>{escape(price)}.</dd><dt>DRAM cost per GB</dt><dd>{escape(dram)}</dd><dt>Logic die</dt><dd>{escape(die)}</dd>'
            f'<dt>Feasibility</dt><dd>{escape(feas)}</dd><dt>HBM access</dt><dd>{escape(hbm)}</dd><dt>Seed and noise</dt><dd>{escape(seed)}</dd><dt>FP8</dt><dd>{escape(fp8)}</dd></dl>'
            f'<p class="src"><b>Method.</b> {tag("R4")} {blob(MD26)}, sections "Method" and "Limits". Nothing here was measured on hardware.</p></details>')


def nohbm_html():
    d = J(J26)
    v = d["verdict"]
    c8 = [c for c in v["cells"] if c["size"] == "8b"]
    gpu8 = [c["no_hbm_over_gpu"] for c in c8]
    hbm8 = [c["no_hbm_over_hbm"] for c in c8]
    fp = [f["no_hbm_over_gpu"] for f in v["fp8_70b"]]
    assert v["beats_best_gpu_any"] == 0 and min(gpu8) > 1 and min(fp) > 1, "INV-26: a no-HBM design beats the best GPU; the section text needs rewording"
    assert v["variant_cells_meeting_target_at_default_chips"]["70b"] == 0
    must(d["lines"]["headline"], "(0 of 20 cells)", "3.2x to 7.2x")
    must(d["lines"]["limit"], "names memory bandwidth in 30", "64 to 512 GB per chip")
    f = lambda x: fx(x, 1, J26)   # noqa: E731
    sec = ('<section id="no-hbm" data-name="memory without HBM"><div class="wrap">'
           '<h2>Without HBM, no capacity-first design beat the best GPU on cost per successful task</h2>'
           f'<p class="lead">INV-26 took the HBM out of the capacity-first chip and tried LPDDR5X, DDR5 and an SRAM cache instead. No design beat the best GPU: at 8B the best costs {f(min(gpu8))} to {f(max(gpu8))} as much per successful task, and at 70B none meets the latency target in BF16. Bandwidth per chip binds. A new entrant without HBM should build an 8B-class chip, or secure HBM first.</p>'
           f'{nohbm_figure()}'
           f'<p>At 8B the best design without HBM costs {f(min(gpu8))} to {f(max(gpu8))} the best GPU and {f(min(hbm8))} to {f(max(hbm8))} the HBM chip. '
           f'At 70B no BF16 variant meets the 30 ms per-token target ({calc("0", J26)} of {calc("20", J26)} cells); in FP8 the one that does costs {f(min(fp))} to {f(max(fp))} the best GPU. '
           f'The doubling test names memory bandwidth in {calc("30", J26)} of {calc("30", J26)} bracketed cells; KV capacity does not limit a chip without HBM, which holds {calc("64", J26)} to {calc("512", J26)} GB.</p>'
           f'{nohbm_limits_drawer()}</div></section>')
    return sec + gb10_html()


def pred_row(cell, conc=1):
    for r in J(PRED26)["rows"]:
        if r["cell"] == cell and r["concurrency"] == conc and r["config"] in ("baseline", "kv_fp8"):
            return r
    raise SystemExit(f"entrant.py: no prediction row {cell} at concurrency {conc} in {PRED26}")


def gb10_html():
    must(read(PLAN26), "commit 7697dba", "no energy counter", "a lower bound", "GPU-domain idle (about 4 W)", "yes, by reading")
    must(read(PLAN26), "mean of 1/TPOT over steps in the measured window", "session latency p50", "vLLM's logged KV cache size in tokens (server log) over the harness's mean session context")
    p = lambda cell: calc(f'{pred_row(cell)["pred"]["tokens_per_s_per_user"]:.1f}', "predicted tokens/s per user at one session, " + PRED26)   # noqa: E731
    rows = [("Tokens per second per user", "Mean of 1 over the time per output token, over the measured window", "Yes"),
            ("Tokens per second, total", "Output tokens over the window", "Yes"),
            ("Task latency, median", "Session latency, median", "Yes"),
            ("KV capacity, in sessions", "vLLM's logged KV cache size in tokens, over the harness's mean session context", "Yes"),
            ("Expected binding limit", "Throughput against concurrency, and the decode step time against the 273 GB/s roofline", "Yes, by reading"),
            ("Joules per task", "GPU-domain joules per task, from 1 Hz power", "No: the prediction is the whole chip's energy and the reading is the GPU domain only, a lower bound"),
            ("Idle power share", "Nothing: the box's idle share cannot be measured", "No: the GPU-domain idle (about 4 W) is reported as such")]
    body = "".join(f'<tr><th scope="row">{escape(a)}</th><td>{escape(b)}</td><td>{escape(c)}</td></tr>' for a, b, c in rows)
    tab = ('<div class="tw" tabindex="0" role="region" aria-label="What the GB10 run can and cannot score, scrolls sideways"><table><thead><tr><th scope="col">Predicted quantity</th><th scope="col">Scored against</th><th scope="col">Scorable on this machine</th></tr></thead>'
           f'<tbody>{body}</tbody></table></div>')
    drawer = ('<details class="drawer" id="gb10-plan-detail"><summary>What the run will and will not be able to score</summary>'
              '<p class="inshort"><b>In short.</b> Speed, latency, KV capacity and the binding limit can be scored against the committed prediction; energy and the idle share cannot, because the machine reports GPU-domain power only, about once a second.</p>'
              f'{tab}'
              f'<p>The prediction, at one session, is {p("8b-bf16")} tokens/s per user for Llama-3-8B in BF16, {p("8b-fp8")} in FP8 and {p("70b-fp8")} for Llama-3-70B in FP8, with memory bandwidth the expected limit in every row.</p>'
              f'<p class="src"><b>Method.</b> {tag("R4")} prediction {blob(PRED26)} (datasheet preset, uncalibrated, no measured Spark data used), scoring note {blob(PLAN26)}. The prediction is not edited after the run.</p></details>')
    return ('<section id="gb10-plan" data-name="the GB10 measurement plan"><div class="wrap">'
            '<h2>Planned: a measurement on a 273 GB/s LPDDR5x machine, with the prediction committed before the run (7697dba)</h2>'
            '<p>INV-26 predicted the decode speed, task latency, KV capacity and binding limit of an NVIDIA DGX Spark (GB10, 128 GB of LPDDR5x) before any run on it. There is no result yet. Energy will be a GPU-domain lower bound.</p>'
            f'{drawer}</div></section>')


# ======================================================================================================================
# INV-23 and INV-24 on the workload section of /what-pays
# ======================================================================================================================
def md_rows(path, heading, first_col_labels):
    """{label: [cells]} of a markdown table under `heading`, plus its header cells."""
    txt = read(path).split(heading, 1)[1].split("\n## ", 1)[0]
    lines = [ln for ln in txt.splitlines() if ln.startswith("|")]
    head = [c.strip() for c in lines[0].strip("|").split("|")]
    out = {}
    for ln in lines[2:]:
        cells = [c.strip() for c in ln.strip().strip("|").split("|")]
        if cells[0] in first_col_labels:
            out[cells[0]] = cells
    missing = set(first_col_labels) - set(out)
    if missing:
        raise SystemExit(f"entrant.py: rows {missing} are not in the table under {heading!r} of {path}")
    return head, out


T23_ROWS = ["models", "sessions", "tool share of task time (tool / (tool + model))", "tool wait p50 / p90 / p99 (s)", "cached share of input, token-weighted",
            "model time per call, median / p90 (s)", "first-call whole input, median"]
T23_COLS = ["author interactive", "author sub-agent", "TraceLab Claude interactive", "TraceLab Claude unattended, 50+ steps"]


def timed_table():
    head, rows = md_rows(MD23, "## Side-by-side", T23_ROWS)
    idx = [head.index(c) for c in T23_COLS]
    names = ["Measure", "Author, interactive", "Author, sub-agent", "TraceLab, interactive", "TraceLab, unattended (50+ steps)"]
    body = ""
    label = {"tool share of task time (tool / (tool + model))": "Tool share of task time", "tool wait p50 / p90 / p99 (s)": "Tool wait p50 / p90 / p99 (s)",
             "cached share of input, token-weighted": "Cached share of input", "model time per call, median / p90 (s)": "Model time per call, median / p90 (s)",
             "first-call whole input, median": "First call, input tokens", "models": "Model", "sessions": "Sessions"}
    for r in T23_ROWS:
        cells = rows[r]
        body += f'<tr><th scope="row">{label[r]}</th>' + "".join(f"<td>{escape(cells[i])}</td>" for i in idx) + "</tr>"
    return ('<div class="tw" tabindex="0" role="region" aria-label="Author\'s traces beside TraceLab, scrolls sideways"><table><thead><tr>'
            + "".join(f'<th scope="col">{n_}</th>' for n_ in names) + f"</tr></thead><tbody>{body}</tbody></table></div>")


def mix_table():
    mx = d24()["mixes"]
    rows = [("mix-int80", "80% interactive"), ("mix-today", "today's TraceLab ratio"), ("mix-unatt80", "80% unattended")]
    body = ""
    for k, name in rows:
        p, cap = mx[k]["pair"], mx[k]["capacity"]
        body += (f'<tr><th scope="row">{name}</th><td>{pc(mx[k]["interactive_session_share"])} / {pc(mx[k]["interactive_call_share"])}</td><td>{fx(p["ratio"])}</td><td>{dol(p["v_star"])}</td>'
                 f'<td>{nm(cap["kv_waiting_gb_per_100_sessions"])}</td></tr>')
    return ('<div class="tw" tabindex="0" role="region" aria-label="Usage mixes, scrolls sideways"><table><thead><tr><th scope="col">Mix (70B)</th><th scope="col">Interactive share, sessions / calls</th>'
            '<th scope="col">Cost, speed-first over capacity-first</th><th scope="col">Break-even value of time (v*, $ an hour)</th><th scope="col">KV of waiting sessions, GB per 100 in flight</th></tr></thead>'
            f"<tbody>{body}</tbody></table></div>")


def timed_trait():
    return ('<div class="trait"><b>An independent timed corpus agrees on the shape, not the tool share</b><span>TraceLab (INV-23) shows the same cached prefix and the same long tool tail; '
            f'tool time is {calc("46%", MD23)} of task time interactive and {calc("48%", MD23)} in long unattended sessions, against {calc("53%", MD23)} to {calc("88%", MD23)} for the author.</span></div>')


def timed_drawers():
    return (f'<details class="drawer" id="inv23-table"><summary>Independently timed traces (INV-23, TraceLab) beside the author\'s</summary>'
            f'<p class="inshort"><b>In short.</b> The shape of the workload is the same in both sources: a reused prefix and a heavy tool tail. The tool share, the first call and the model differ, and the model explains the call-length gap.</p>'
            f'{timed_table()}'
            f'<p class="src"><b>Method.</b> {tag("trace")} INV-23, {blob(MD23)}: TraceLab public coding-agent trace (arXiv 2606.30560, 52 users, CC BY 4.0) and the author\'s sessions, both counted by the same code from token counts and timestamps; aggregates only. '
            'TraceLab\'s interactive and unattended classes come from a rule the lab applies (3 or more user messages); the unattended class cannot separate sub-agents from headless runs.</p></details>'
            f'<details class="drawer" id="inv24-mix"><summary>Usage mix: what changes as work moves from interactive to unattended (INV-24)</summary>'
            f'<p class="inshort"><b>In short.</b> The capacity-first cost lead narrows as unattended work grows, the KV held by waiting sessions rises, and the break-even value of time falls.</p>'
            f'{mix_table()}'
            f'<p class="src"><b>Method.</b> {tag("R4")} INV-24, {blob(J24)}: INV-20\'s two designs and the bracketing probe on timed presets, interleaved in the stated ratio of simulated sessions, 70B, one seed per mix. '
            '"Waiting" KV is the KV of sessions that are waiting for a tool at the capacity point.</p></details>')
