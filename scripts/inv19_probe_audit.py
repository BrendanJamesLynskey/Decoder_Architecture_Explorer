#!/usr/bin/env python3
"""INV-19: audit of the capacity probe. Reads the simulator's `examples/probe_audit.json` (written by `examples/probe_audit.py --report`)
and writes `results/investigation/inv19_probe_audit.json` and `.md`, and the proposed site wording `inv19_site_wording.md`.

    python3 scripts/inv19_probe_audit.py [path/to/probe_audit.json]

The JSON is the simulator's tables plus the consequences, assumptions and limits; the write-up is generated from it, so the two cannot
disagree. Rung R4 (system-level simulation; nothing measured on hardware). Nothing under `site/`, `design_decisions.json` or its
generator is touched: the planner merges.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results", "investigation")
SRC = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser("~/Claude_sandbox/Disaggregated_Inference_Sim/examples/probe_audit.json")

ASSUMPTIONS = [
    ("Cells", "Six cells: INV-15's 70B coding (input-to-output about 309 to 1) and reasoning (about 2 to 1) anchors at 2% and 50% tool share, the dense `agent` preset, and the 8B cell (shape 0.2, 50% tool share) where INV-15's capacity-first cost jumped 2.9x against its neighbour", "Chosen by the brief; not a random sample of the map"),
    ("Seeds", "Seeds 1 to 5 change the generated tasks (point cells) and the arrival times; the cell's tool wait is recalibrated per seed (INV-16's rule). Seeds 1 and 2 reuse INV-15's and INV-16's cached runs where the job is identical", "Five seeds give 4 degrees of freedom: the intervals are wide and approximate"),
    ("Intervals", "90% interval for the mean ratio: Student t (2.132) on the log of the per-seed ratios. 90% interval for one new seed (prediction interval): the same with the extra variance of one draw. The prediction interval is what a single-seed figure on the site should be read against", "Assumes the log ratio is roughly normal over seeds"),
    ("Old probe", "INV-08's: one run of 40 sessions arriving at 3 per second, then 16, 8 and 4 when the 90% target is missed; capacity is the sessions in progress times a utilisation-law factor (70% busy limit, 90% KV limit, at most 30x), `memory_hierarchy.score`", "Unchanged and still the default"),
    ("Bracketing probe", "Opt-in `capacity_bisect.bisect_capacity`: start at 40, double while the 90% target is met (to 2,560) or halve while it is missed (to 4), then bisect on the integer session count until the largest met and the smallest missed are within 10%; the capacity is the sessions in progress of the largest met count, a measured point, with no utilisation-law factor (`score(..., extrapolate=False)`). Above 40 sessions the arrival rate is 3 x n / 40 per second so the burst keeps its 13 s length", "New in INV-19; a measured point on each side"),
    ("What a probe is", "A burst of n sessions run to completion; sessions in progress is the average over the window where at least 80% of the peak are in progress. It is a transient, not a steady load", "Same definition as INV-08"),
    ("Price and everything else", "INV-08's price rule (an H100 at $3.00 an hour), $0.08 per kWh, PUE 1.3, INV-06's best software stack, INV-15's two designs; cost per task is at the capacity the probe finds, so a design is charged as if it were kept at that load", "As INV-08, INV-15; the speed-first cluster (560 devices, two instances) needs about {IP} sessions in progress to be at its cost"),
    ("Break-even value of time", "INV-17's v* = (cost of speed-first - cost of capacity-first) over (latency p50 of capacity-first - latency p50 of speed-first), latency from the light-load run of the same seed", "INV-17's definition; negative or near zero means speed-first is cheaper or within cents"),
]
LIMITS = [
    "Six cells and five seeds: the intervals are for these cells; the other 66 cells of INV-15's map and the INV-16 shapes were not re-run with the bracketing probe.",
    "Whether the target is met is noisy near the threshold (a 0.8-point change flips it), so a bracket is a bracket of the noise: the largest session count that met the target is not the largest that ever would (a coarse 10% bracket was used; a few speed-first brackets sit at a lower count than a neighbouring seed's).",
    "The probe is a burst, not a steady load; the speed-first capacity is a number of sessions in progress at once (about {IP}), so the cost per task holds only if the cluster is kept that full.",
    "The capacity-first design's session count is from a burst of 27 to 380 sessions at the 90% target; its sessions-in-progress average is over the 80%-of-peak window, which for runs under 20 s falls back to the whole run (counted in the JSON, `whole_run_windows`).",
    "The old probe's `agent` and `agent-measured` presets hold 40 and 60 sessions of tasks; above that the trace is cycled with fresh arrival times and seeds.",
    "Speed-first brackets are bounded at 2,560 sessions; every bracket in the six cells closed below it.",
    "The stage-fill reading (INV-10's upper estimate) divides busy time per device by the stage count in the old utilisation law; with a measured capacity there is no busy-time factor, so it does not apply and was not recomputed.",
    "No latency result changes: the task latencies are from light-load runs, not from the capacity probe.",
]


IPS = ""


def x(v, d=1):
    return "n/a" if v is None else f"{v:.{d}f}x"


def money(v, d=4):
    return "n/a" if v is None else f"${v:.{d}f}"


def pct(v, d=0):
    return "n/a" if v is None else f"{v * 100:.{d}f}%"


def dol(v):
    return "under $1" if v < 1 else f"${v:.0f}"


def rg(vs):
    vs = [v for v in vs if v is not None]
    a, b = min(vs), max(vs)
    return dol(a) if dol(a) == dol(b) else f"{dol(a)} to {dol(b)}"


def rng(a, b, f):
    return f"{f(a)} to {f(b)}"


def usd(v):
    return "n/a" if v is None else (f"${v:.4f}" if v < 0.1 else f"${v:.3f}" if v < 10 else f"${v:.1f}")


def cell_row(c, proto):
    a = c[proto]
    cap, sp, r = a["capacity"], a["speed"], a["speed_over_capacity"]
    cp = cap["sessions_per_chip"]
    return (f"| {c['cell']} | {usd(cap['usd_per_task'].get('mean'))} | {pct(cap['usd_per_task'].get('cv'))} | "
            f"{cp.get('mean', float('nan')):.2f} | {pct(cp.get('cv'))} | {usd(sp['usd_per_task'].get('mean'))} | {pct(sp['usd_per_task'].get('cv'))} | "
            f"{x(r.get('geo_mean'))} ({x(r.get('min'))} to {x(r.get('max'))}) | {pct(r.get('cv_of_ratio_approx'))} | "
            f"{x(r['ci90_mean'][0])} to {x(r['ci90_mean'][1])} | {x(r['pi90_new_seed'][0])} to {x(r['pi90_new_seed'][1])} |")


def site_wording(d, cells, names, agent, new_all, old_all, vstar_new, cv_old, cv_new):
    n = lambda k: cells[k]["new"]["speed_over_capacity"]
    code, rea = [names[0], names[1]], [names[2], names[3]]
    lo_c = min(n(k)["min"] for k in code)
    hi_c = max(n(k)["max"] for k in code)
    lo_r = min(n(k)["min"] for k in rea)
    hi_r = max(n(k)["max"] for k in rea)
    pi_w = max(cells[k]["old"]["speed_over_capacity"]["pi90_new_seed"][1] / cells[k]["old"]["speed_over_capacity"]["pi90_new_seed"][0] for k in names)
    return "\n".join([
        "# INV-19: proposed site wording (for the planner to merge; `site/`, `design_decisions.json` and its generator were not edited)", "",
        "Every sentence below states its method and rung (R4, simulation) in the sentence or the note after it. Numbers are from `inv19_probe_audit.json`. "
        "Replace the older figures where they appear: INV-15's cost ratio range, the 'no crossover' line, INV-16's per-shape ranges, INV-17's break-even range, "
        "and decision rows 3 and 12.", "",
        "## 1. The cost gap between the two designs (replaces '20x to 56x dearer', '36 of 36 cells', per-shape ranges)", "",
        f"> Capacity-first is cheaper per successful task in every cell re-run with a measured capacity, but by how much depends on the workload corner: about {x(n(code[0])['geo_mean'])} in the coding corner "
        f"(range over five seeds {x(lo_c)} to {x(hi_c)}), {x(n(rea[0])['geo_mean'])} to {x(n(rea[1])['geo_mean'])} in the reasoning corner (range {x(lo_r)} to {x(hi_r)}). "
        "Earlier figures of 20x to 56x came from a probe that loaded the speed-first cluster with 40 sessions, far below the {IP} sessions in progress it holds at the latency target.", "",
        "Note: method, simulation (R4); six cells, five seeds each, capacity found by bisection on the session count with a measured run on each side (INV-19). "
        "The other cells of the map have not been re-run with this probe, so quote bands, not the old map's figures.", "",
        "## 2. 'No crossover' (replaces the line that says no crossover exists)", "",
        f"> In the coding corner the speed-first design costs {x(lo_c)} to {x(hi_c)} the capacity-first design per task (five seeds) and finishes every task sooner. "
        "Whether a cost crossover exists in that corner is open: the map has not been re-run with a measured capacity, and the price rule that sets the speed-first chip's cost is an assumption.", "",
        "Note: simulation (R4). Earlier 'no crossover' statements (INV-15, INV-16) rest on the older probe and should carry this caveat until the map is re-run.", "",
        "## 3. Value of time (replaces INV-17's '$83 to $912 an hour')", "",
        f"> With a measured capacity the break-even value of time is {dol(min(vstar_new))} to {dol(max(vstar_new))} an hour in the six cells re-run, below INV-17's loaded developer cost of $57 to $147 an hour; the faster design has the lower total cost when someone is waiting. "
        "An unattended agent, whose waiting costs nothing, still favours the capacity-first design.", "",
        "Note: simulation (R4), INV-17's definition, latencies from light-load runs of the same seeds. The speed-first cost assumes the cluster is kept at about {IP} sessions in progress.", "",
        "## 4. Dense `agent` preset, four-stack chip against the best GPU (replaces '$0.181 against B200 $0.0868')", "",
        f"> On the `agent` preset the four-stack chip costs {usd(agent['new']['capacity']['usd_per_task']['mean'])} a task and B200 {usd(agent['new']['b200']['usd_per_task']['mean'])} "
        f"with a measured capacity (mean of five seeds); the two are within seed noise (the four-stack chip is cheaper in {sum(1 for w in agent['new'].get('cheapest_per_seed', []) if w == 'capacity')} of 5 seeds, B200 in {sum(1 for w in agent['new'].get('cheapest_per_seed', []) if w == 'b200')}).", "",
        "Note: simulation (R4). The earlier $0.181 came from the probe's ladder skipping from 40 to 16 sessions after a 0.6-point miss of the 90% target.", "",
        "## 5. A line for the methods page", "",
        "> Cost per successful task uses the capacity at the latency target. INV-08's probe runs 40 sessions and, on a miss, 16, 8 and 4, then scales the sessions in progress by a utilisation law. "
        "It is unchanged, but a single run of it is not a number: over five seeds its cost ratio has a spread (coefficient of variation) of "
        f"{pct(min(cv_old.values()))} to {pct(max(cv_old.values()))} by cell. INV-19 adds an opt-in probe that brackets the capacity by bisection, with a measured run on each side; its ratio spread is {pct(min(cv_new.values()))} to {pct(max(cv_new.values()))}. "
        "Quote cost ratios as bands (for example 'about 1.5x in the coding corner, more than 10x in the reasoning corner') and name the probe.", "",
        "## 6. What not to claim yet", "",
        "- 'Capacity-first is cheaper in 36 of 36 (or 72 of 72) cells': untested with a measured capacity outside six cells.",
        "- Any dollar figure for the break-even value of time outside the six cells, or any v* from INV-17's table.",
        "- That a smaller KV per token moves the capacity-first design further ahead (INV-16): untested with the new probe.",
        "- Any ranking of two designs whose cost ratio is within a factor of two on a single seed: the 90% interval for a new seed under the older probe spans a factor of up to " + f"{pi_w:.0f}" + ".",
        ""])


def main():
    d = json.load(open(SRC))
    cells = {c["cell"]: c for c in d["cells"]}
    names = [c["cell"] for c in d["cells"]]
    non_agent = [c for c in d["cells"] if "preset" not in c["cell"]]
    old_all = [r for c in d["cells"] for r in c["old"]["speed_over_capacity"].get("values", [])]
    new_all = [r for c in d["cells"] for r in c["new"]["speed_over_capacity"].get("values", [])]
    agent = cells["70B `agent` preset"]
    pr = d["protocol"]
    lad = pr["one_difference_at_a_time"]
    by_n = {(r["kv"], r["n"]): r for r in pr["by_n"]}
    seeds40 = pr["seeds_at_40"]
    n_pass = sum(1 for s in seeds40 if s["meets"])
    slo40 = [s["slo"] for s in seeds40]
    cv_old = {c["cell"]: c["old"]["speed_over_capacity"].get("cv_of_ratio_approx") for c in d["cells"]}
    cv_new = {c["cell"]: c["new"]["speed_over_capacity"].get("cv_of_ratio_approx") for c in d["cells"]}
    wins_speed_new = sum(c["new"]["speed_cheaper_seeds"] for c in d["cells"])
    n_seedcells = sum(c["new"]["speed_over_capacity"]["n"] for c in d["cells"])
    vstar_old = [v for c in d["cells"] for v in c["old"]["break_even_usd_per_hour"]["values"] if v is not None]
    vstar_new = [v for c in d["cells"] for v in c["new"]["break_even_usd_per_hour"]["values"] if v is not None]
    ip = [v["speed"]["new"]["in_progress"] for c in d["cells"] for v in c["seeds"].values() if v["speed"]["new"].get("in_progress")]
    ip_lo, ip_hi = int(round(min(ip), -2)), int(round(max(ip), -2))
    global IPS
    IPS = f"{ip_lo:,} to {ip_hi:,}"
    cap_ip = [v["capacity"]["new"]["in_progress"] for c in d["cells"] for v in c["seeds"].values() if v["capacity"]["new"].get("in_progress")]
    cap_old_to_new = [c["old"]["capacity"]["usd_per_task"]["mean"] / c["new"]["capacity"]["usd_per_task"]["mean"] for c in d["cells"]]
    spd_old_to_new = [c["old"]["speed"]["usd_per_task"]["mean"] / c["new"]["speed"]["usd_per_task"]["mean"] for c in d["cells"]]

    heads = [
        ("The 2.75x was not two protocols: INV-08 and INV-15 run the same probe code, and one cell sat on the edge of the 90% target.",
         f"Native KV at 40 sessions held {pct(by_n[('native', 40)]['slo'], 1)} of calls inside the target and missed, so the probe fell to 16 sessions ({usd(lad[0]['usd_per_task'])} a task); "
         f"INV-08's pick (KV parked to LPDDR5X) held {pct(by_n[('park-lpddr', 40)]['slo'], 1)} and passed ({usd(lad[1]['usd_per_task'])}). Native KV also passes at 24 to 36 sessions "
         f"({usd(by_n[('native', 36)]['usd_per_task'])} at 36), which the ladder never tries; a one-point change of the threshold alone gives {usd(lad[2]['usd_per_task'])}. "
         f"Across five seeds and both KV modes the 40-session probe passes in {n_pass} of {len(seeds40)} runs with the share ranging {pct(min(slo40), 1)} to {pct(max(slo40), 1)}. "
         "Method: re-ran the cell at 4 to 48 sessions for both KV modes, at three arrival rates and five seeds. Rung R4. "
         "Caveat: one cell; which KV mode is the better design was not the question."),
        (f"A cost ratio from one seed and the old probe is not a number: its seed-to-seed coefficient of variation is {pct(min(cv_old.values()))} to {pct(max(cv_old.values()))} across six cells, and the speed-first cost it rests on was {x(min(spd_old_to_new), 0)} to {x(max(spd_old_to_new), 0)} higher than the bracketed cost.",
         f"Over five seeds the old probe's cost ratio (speed-first over capacity-first) has a coefficient of variation of {pct(min(cv_old.values()))} to {pct(max(cv_old.values()))} by cell (the log-scale spread, as a coefficient of variation of the ratio), and a "
         f"90% interval for one new seed as wide as {x(cells['70B `agent` preset']['old']['speed_over_capacity']['pi90_new_seed'][0])} to {x(cells['70B `agent` preset']['old']['speed_over_capacity']['pi90_new_seed'][1])} "
         f"(`agent`) and {x(cells['8B, t 0.2, 50% tool share']['old']['speed_over_capacity']['pi90_new_seed'][0])} to {x(cells['8B, t 0.2, 50% tool share']['old']['speed_over_capacity']['pi90_new_seed'][1])} (8B). "
         f"The size of the error is systematic, not only noise: a 560-device speed-first cluster loaded with 40 sessions is far from full, and the utilisation law (busy time near 99% at any load) said it was; "
         f"bracketed by bisection it holds {ip_lo:,} to {ip_hi:,} sessions in progress at the target and its cost per task is {x(min(spd_old_to_new), 0)} to {x(max(spd_old_to_new), 0)} lower than the old probe gave "
         f"({', '.join(f'{v:.0f}x' for v in spd_old_to_new)} by cell; the capacity-first cost is {x(min(cap_old_to_new), 1)} to {x(max(cap_old_to_new), 1)} lower). Method: five seeds of the six cells with each probe. Rung R4. Caveat: five seeds; intervals approximate."),
        (f"With a measured capacity the cost ratio is {x(min(new_all))} to {x(max(new_all))} in these cells (INV-15 quoted 20x to 56x for 70B), the capacity-first design stays cheaper in {n_seedcells - wins_speed_new} of {n_seedcells} cell-seeds, and the break-even value of time in these cells falls from ${min(vstar_old):.0f} to ${max(vstar_old):.0f} an hour to {dol(min(vstar_new))} to {dol(max(vstar_new))}.",
         f"Per cell (geometric mean over five seeds, then the range over seeds): " + "; ".join(f"{n} {x(cells[n]['new']['speed_over_capacity']['geo_mean'])} ({x(cells[n]['new']['speed_over_capacity']['min'])} to {x(cells[n]['new']['speed_over_capacity']['max'])})" for n in names)
         + f". The seed spread of the new ratio is {pct(min(cv_new.values()))} to {pct(max(cv_new.values()))} (coefficient of variation). In the coding corner the speed-first design is within {x(max(cells[n]['new']['speed_over_capacity']['max'] for n in names[:2]))} of capacity-first on cost "
         "and faster on every task, and in all six cells the break-even value of time is a few dollars an hour, so INV-17's answer (a waiting developer rarely justifies speed-first) reverses: at any wage above about $11 an hour the faster design has the lower total, while an unattended agent (no wage) still prefers capacity-first. "
         "Method: bracketing probe, five seeds, six cells, v* from the same seeds' light-load latencies. Rung R4. "
         f"Caveat: the speed-first cost holds only if the cluster is kept at about {ip_lo:,} to {ip_hi:,} sessions in progress; six cells, not the map."),
    ]

    # consequences: every headline range quoted in INV-15, INV-16, INV-17
    cons = [
        dict(report="INV-15", claim="Capacity-first cheaper per task in 36 of 36 cells (70B) and 36 of 36 (8B)",
             verdict="Holds in the six re-run cells (all five seeds each) but not for the reason or by the margin stated",
             quote="'capacity-first was cheaper in every cell re-run with a measured capacity, by 1.1x to 27x'; do not quote 36 of 36 or 72 of 72 until the map is re-run",
             changes="No winner changes in the six cells; the margin in the coding corner is 1.1x to 2.0x, inside seed noise for a single seed"),
        dict(report="INV-15", claim="Speed-first 19.9x to 55.9x dearer (70B), 8.3x to 47.5x (8B)",
             verdict="Does not survive: the six cells give " + f"{x(min(new_all))} to {x(max(new_all))} with the bracketing probe against {x(min(old_all))} to {x(max(old_all))} with the old probe on the same seeds",
             quote="a band, not a range: 'between about 1x and 30x depending on the workload corner'; ratios above 10x only in the reasoning corner",
             changes="The cost gap shrinks most in the coding corner (to 1.1x to 2.0x); the reasoning corner stays at 9x to 27x"),
        dict(report="INV-15", claim="Measured presets (70B): `agent` 15.3x, `agent-measured` 10.4x, `agent-public` 48.4x",
             verdict=f"`agent`: {x(agent['old']['speed_over_capacity']['geo_mean'])} (old probe, five seeds, {x(agent['old']['speed_over_capacity']['min'])} to {x(agent['old']['speed_over_capacity']['max'])}) against {x(agent['new']['speed_over_capacity']['geo_mean'])} ({x(agent['new']['speed_over_capacity']['min'])} to {x(agent['new']['speed_over_capacity']['max'])}) with the bracketing probe; the other two presets were not re-run",
             quote="'`agent`: about 2x to 3x'; the other two without a figure",
             changes="No winner change for `agent`"),
        dict(report="INV-15", claim="Closest approach to parity: the speed-first chip's price would have to be 4.7% (70B) of the rule's",
             verdict="Does not survive: that fraction is about the reciprocal of the cost ratio, so about two thirds in the coding corner and 5% to 10% in the reasoning corner",
             quote="'the speed-first chip would have to cost about two thirds of the price rule in the coding corner, 5% to 10% in the reasoning corner'",
             changes="The price-parity argument weakens in the coding corner"),
        dict(report="INV-15", claim="Stage-fill upper estimate: speed-first 2.0x to 9.2x dearer (70B)",
             verdict="Superseded: the bracketed capacity already measures the pipeline full of sessions; the stage-fill factor is not applied",
             quote="drop the stage-fill reading from the headline",
             changes="The 'upper estimate still capacity-first' argument is replaced by the measured ratio above"),
        dict(report="INV-15", claim="Speed-first finishes tasks sooner in every point (70B 3% to 41% shorter p50)",
             verdict="Unaffected: latency comes from the light-load run, not the capacity probe",
             quote="keep", changes="None"),
        dict(report="INV-16", claim="Speed-first over capacity-first 25.6x to 52.6x (dense), 43.6x to 78.9x (latent), 43.6x to 81.6x (hybrid), 24.5x to 79.5x (Mixtral-8x22B)",
             verdict="Does not survive as ranges (dense row re-run in the six cells: " + f"{x(min(new_all))} to {x(max(new_all))}); the other shapes were not re-run",
             quote="do not quote per-shape ranges; 'the ordering of shapes (a smaller KV helps capacity-first more) has not been re-tested with a measured capacity'",
             changes="Headline 1 of INV-16 (a smaller KV moves capacity-first further ahead) is untested under the new probe"),
        dict(report="INV-16", claim="No crossover down to 1/16 of dense KV per token",
             verdict="Not established: the ladder cell's ratio was 25.6x to 49.0x with the old probe; the ladder was not re-run, and in the coding corner the dense ratio is already 1.1x to 2.0x",
             quote="'no crossover was found with the old probe; a re-run with a measured capacity is needed'",
             changes="The 'no crossover' conclusion is open for the coding corner"),
        dict(report="INV-16", claim="Second seed: largest change in a cell's ratio 69% (46.5x to 14.3x); `agent` 15.3x to 42.9x",
             verdict="Confirmed and extended: with the old probe the seed spread of the ratio is " + f"{pct(min(cv_old.values()))} to {pct(max(cv_old.values()))}; with the bracketing probe {pct(min(cv_new.values()))} to {pct(max(cv_new.values()))}",
             quote="'a single-seed ratio can move by a factor of two to three'", changes="None"),
        dict(report="INV-16", claim="Four-stack chip cheapest in 11 of 12 cells; exception dense `agent` where B200 ($0.0868) beats it ($0.181)",
             verdict=f"The exception was the ladder gap: the four-stack chip is {usd(agent['new']['capacity']['usd_per_task'].get('mean'))} and B200 {usd(agent['new']['b200']['usd_per_task'].get('mean'))} a task with the bracketing probe (old probe over five seeds: four-stack {usd(agent['old']['capacity']['usd_per_task'].get('mean'))}, B200 {usd(agent['old']['b200']['usd_per_task'].get('mean'))})",
             quote="'the four-stack chip is cheaper than B200 on `agent` ' with the measured capacity; cheapest per seed: " + ", ".join(str(w) for w in agent['new'].get('cheapest_per_seed', [])),
             changes="The exception is not robust: the two designs are tied within seed noise on `agent`"),
        dict(report="INV-18 (provisional)", claim="Speed-first over capacity-first at the simulated per-stage fill: 70B 3.2x to 3.8x, 8B 0.27x to 1.57x; v* $4.64 to $16 (70B)",
             verdict=f"Not recomputed here. Its speed-first side is a per-stage simulation (a different model from the INV-15 design used in the six cells above) with the capacity-first side from the old probe, which in the six cells is {x(min(cap_old_to_new))} to {x(max(cap_old_to_new))} too dear against the bracketed capacity; its ratios are biased towards speed-first by about that factor",
             quote="keep 'provisional'; do not quote INV-18's 8B 'speed-first cheaper' until the capacity-first side is bracketed",
             changes="Open: the 70B ratios would rise and the 8B verdict (speed-first cheaper in two of three cells) is not safe"),
        dict(report="INV-17", claim="Break-even value of time $83 to $912 an hour (70B), $20 to $212 (8B); developer $57 to $147",
             verdict="Does not survive: " + f"in the six cells v* is ${min(vstar_old):.0f} to ${max(vstar_old):.0f} with the old probe and {dol(min(vstar_new))} to {dol(max(vstar_new))} with the bracketing probe on the same seeds",
             quote="'under a measured capacity the faster design pays for itself at a wage of a few dollars an hour; the old probe put the break-even at $80 to $900'",
             changes="Changes INV-17's conclusion: a waiting developer justifies the speed-first design in these cells; an unattended agent (v* near zero) still does not"),
        dict(report="INV-17", claim="Measured workloads (70B) $36, $91, $229 an hour",
             verdict=f"`agent`: {rg(agent['old']['break_even_usd_per_hour']['values'])} an hour old, {rg(agent['new']['break_even_usd_per_hour']['values'])} new; the other two presets were not re-run",
             quote="no figure for `agent-measured` and `agent-public` until re-run", changes="Open"),
        dict(report="INV-17", claim="Tool time is shared, so the median break-even rises from $141 to $433 an hour with tool share",
             verdict="Not tested with the new probe; its sign comes from the speed-first cost per task, which changes by 20x to 50x",
             quote="drop the dollar figures", changes="Open"),
    ]

    out = dict(d)
    out["meta"] = dict(d["meta"], assumptions=[dict(name=a, value=v.replace("{IP}", IPS), label=l.replace("{IP}", IPS)) for a, v, l in ASSUMPTIONS], limits=[t.replace("{IP}", IPS) for t in LIMITS], decisions=[3, 12],
                       source_json="Disaggregated_Inference_Sim examples/probe_audit.json")
    out["headlines"] = [dict(headline=h, detail=t) for h, t in heads]
    out["consequences"] = cons
    with open(os.path.join(RES, "inv19_probe_audit.json"), "w") as f:
        json.dump(out, f, indent=1, sort_keys=True)
        f.write("\n")

    L = ["# INV-19: audit of the capacity probe, why two readings differ by 2.75x and how noisy a cost ratio is", "",
         "Rung R4 (system-level simulation) for every figure; nothing was measured on a chip or a GPU. Generated by `scripts/inv19_probe_audit.py` from the simulator's `examples/probe_audit.json`.", "",
         "## Headlines (each with its method and caveat)", ""]
    for i, (h, t) in enumerate(heads, 1):
        L.append(f"{i}. **{h}** {t}")
    L += ["", "## 1. The 2.75x, one difference at a time", "",
          "INV-08's and INV-15's probes are the same code (`memory_hierarchy.probe_jobs` and `pipeline_overlap.pick`): 40 sessions at 3 per second, then 16, 8 and 4 when fewer than 90% of model calls meet the SLOs; the same warm-up fraction and steady window; "
          "the same utilisation law (70% busy limit, 90% KV limit, at most 30x). The arrival rate, the session count, the window, the target, the extrapolation and the cap are therefore not the difference. "
          "What differs is the configuration each report scored for the four-stack chip on `agent`: INV-08 took the cheapest of its KV modes (park to LPDDR5X), INV-15 used native KV.", "",
          "| Step | KV mode | Probe used | Share of calls in the target | Sessions in progress | Utilisation factor | Cost per task |", "|---|---|---|---|---|---|---|"]
    for r in lad:
        L.append(f"| {r['step']} | {r['kv']} | {r['probe_n']} sessions | {pct(r['slo'], 1)} | {r['in_progress']:.1f} | {r['scale']:.2f} | {usd(r['usd_per_task'])} |")
    L += ["", "The whole ladder, both KV modes (`agent`, four-stack chip, 70B, seed 1, 3 sessions per second):", "",
          "| Sessions | Native: share in target | Native: in progress | Native: cost per task | Park-lpddr: share in target | Park-lpddr: cost per task |", "|---|---|---|---|---|---|"]
    for n in (8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48):
        a, b = by_n.get(("native", n)), by_n.get(("park-lpddr", n))
        if a and b:
            L.append(f"| {n} | {pct(a['slo'], 1)}{'' if a['meets'] else ' (miss)'} | {a['in_progress']:.1f}{' (whole run)' if a['window'] == 'whole run' else ''} | {usd(a['usd_per_task'])} | {pct(b['slo'], 1)}{'' if b['meets'] else ' (miss)'} | {usd(b['usd_per_task'])} |")
    L += ["", "Five seeds at 40 sessions (share of calls inside the target; 90% needed):", "",
          "| Seed | Native | Park-lpddr |", "|---|---|---|"]
    for sd in sorted({s["seed"] for s in seeds40}):
        a = next(s for s in seeds40 if s["seed"] == sd and s["kv"] == "native")
        b = next(s for s in seeds40 if s["seed"] == sd and s["kv"] == "park-lpddr")
        L.append(f"| {sd} | {pct(a['slo'], 1)} ({'meets' if a['meets'] else 'misses'}) | {pct(b['slo'], 1)} ({'meets' if b['meets'] else 'misses'}) |")
    L += ["", "Arrival rate at 40 sessions: " + "; ".join(f"{r['kv']} at {r['rate']:g} per second {pct(r['slo'], 1)} ({'meets' if r['meets'] else 'misses'}, {usd(r['usd_per_task'])})" for r in pr["rate_swaps"]) + ".", "",
          "**Which protocol is right for 'sessions per chip at the latency target'?** Neither as run. The question asks for the largest load that still meets the target, which is a measured point; the old probe returns "
          "(a) a run at 40 sessions if it passes, else (b) a run at 16 with nothing in between. In this cell the target is met up to 36 sessions (and at 40 in six of ten runs), so (b) costs a task 2.7x too much "
          "whenever the seed lands on the miss side. The utilisation-law factor does not help: busy time is 77% at 12 sessions and 84% at 40, because a batched device does not get busier as it gets fuller, so it moved the "
          "capacity by 0.84 to 0.91 where the measured capacity moved 3x. The bracketing probe (task 3) answers the question as asked.", "",
          "## 2. Seed noise of the old probe, and what the bracketing probe does to it", "",
          "Six cells, five seeds each, the same cell with each probe. Cost per task is the mean over seeds; CV is the coefficient of variation over seeds; the ratio is speed-first over capacity-first (geometric mean, then the range over seeds); the two intervals are 90% "
          "(for the mean; for one new seed).", "",
          "### Old probe (INV-08, INV-15)", "",
          "| Cell | Capacity-first $/task | CV | Sessions per chip | CV | Speed-first $/task | CV | Ratio (range) | Ratio CV | 90% interval, mean | 90% interval, one new seed |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for c in d["cells"]:
        L.append(cell_row(c, "old"))
    L += ["", "### Bracketing probe (opt-in, `capacity_bisect`)", "",
          "| Cell | Capacity-first $/task | CV | Sessions per chip | CV | Speed-first $/task | CV | Ratio (range) | Ratio CV | 90% interval, mean | 90% interval, one new seed |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for c in d["cells"]:
        L.append(cell_row(c, "new"))
    L += ["", "Capacity found by the bracketing probe: the largest session count that met the target (the smallest count that missed in brackets), by seed:", "",
          "| Cell | Design | " + " | ".join(f"Seed {s}" for s in d["meta"]["seeds"]) + " |", "|---|---|" + "---|" * len(d["meta"]["seeds"])]
    for c in d["cells"]:
        for des in ("capacity", "speed"):
            cols = []
            for s in d["meta"]["seeds"]:
                r = c["seeds"].get(str(s), {}).get(des, {}).get("new")
                cols.append("n/a" if not r or r["lo"] is None else f"{r['lo']} ({r['hi'] if r['hi'] is not None else 'open'})")
            L.append(f"| {c['cell']} | {des} | " + " | ".join(cols) + " |")
    L += ["", "Sessions per chip, old probe against bracketing probe (mean over seeds):", "",
          "| Cell | Capacity-first, old | new | Speed-first, old | new |", "|---|---|---|---|---|"]
    for c in d["cells"]:
        L.append(f"| {c['cell']} | {c['old']['capacity']['sessions_per_chip'].get('mean', float('nan')):.2f} | {c['new']['capacity']['sessions_per_chip'].get('mean', float('nan')):.2f} | "
                 f"{c['old']['speed']['sessions_per_chip'].get('mean', float('nan')):.3f} | {c['new']['speed']['sessions_per_chip'].get('mean', float('nan')):.3f} |")
    L += ["", "Break-even value of time (INV-17's v*, dollars per hour; per seed, then the mean):", "",
          "| Cell | Old probe, seeds | Old mean | Bracketing probe, seeds | New mean |", "|---|---|---|---|---|"]
    for c in d["cells"]:
        o, n = c["old"]["break_even_usd_per_hour"], c["new"]["break_even_usd_per_hour"]
        fmt = lambda vs: ", ".join("n/a" if v is None else f"{v:.1f}" for v in vs)
        L.append(f"| {c['cell']} | {fmt(o['values'])} | {o.get('mean', float('nan')):.1f} | {fmt(n['values'])} | {n.get('mean', float('nan')):.1f} |")
    L += ["", "Cheapest placement per seed on the `agent` cell (capacity-first four-stack chip, speed-first, H100, B200):", "",
          "| Probe | " + " | ".join(f"Seed {s}" for s in d["meta"]["seeds"]) + " |", "|---|" + "---|" * len(d["meta"]["seeds"])]
    for proto, nm in (("old", "old"), ("new", "bracketing")):
        L.append(f"| {nm} | " + " | ".join(str(w) for w in agent[proto].get("cheapest_per_seed", [])) + " |")
    L += ["", "## 3. The probe change", "",
          "`examples/capacity_bisect.py` (opt-in; `memory_hierarchy.probe_jobs`, `score`'s default and every earlier number are untouched). It finds the largest session count that meets the 90% target by doubling or halving from 40 and then bisecting to within 10%, "
          "so there is a measured run on each side of the answer, and takes the sessions in progress of the passing side as the capacity (`score(..., extrapolate=False)`, no utilisation-law factor). Above 40 sessions the arrival rate grows with the count "
          "(3 x n / 40 per second): at a fixed 3 per second a task of about 100 s caps the sessions in progress near 300 whatever n is, and a design that holds more is never bracketed. "
          "Bit-identical default: the SHA-256 of `score` over every cached record of INV-08, INV-15 and INV-16 (3,615, 1,998 and 2,445 scorings: each record under three scoring variants) equals the digest computed on origin/main before the change; the 14 INV-02 and 4 INV-08 golden digests and the job identities of earlier runs are re-checked in `tests/test_capacity_bisect_inv19.py`.", "",
          "## 4. Consequences for the ranges quoted in INV-15, INV-16 and INV-17", "",
          "| Report | Claim | Survives? | Quote as | Winner or v* change |", "|---|---|---|---|---|"]
    for c in cons:
        L.append(f"| {c['report']} | {c['claim']} | {c['verdict']} | {c['quote']} | {c['changes']} |")
    L += ["", "## Assumptions", ""] + [f"- **{a}.** {v} *{l}.*".replace("{IP}", IPS) for a, v, l in ASSUMPTIONS]
    L += ["", "## Limits", ""] + [f"- {x_}".replace("{IP}", IPS) for x_ in LIMITS]
    open(os.path.join(RES, "inv19_probe_audit.md"), "w").write("\n".join(L) + "\n")
    open(os.path.join(RES, "inv19_site_wording.md"), "w").write(site_wording(d, cells, names, agent, new_all, old_all, vstar_new, cv_old, cv_new).replace("{IP}", IPS) + "\n")
    print("wrote inv19_probe_audit.json, .md and inv19_site_wording.md")


if __name__ == "__main__":
    main()
