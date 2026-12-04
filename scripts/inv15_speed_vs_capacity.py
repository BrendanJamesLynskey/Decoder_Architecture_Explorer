#!/usr/bin/env python3
"""INV-15: speed-first or capacity-first. Reads the simulator's `examples/speed_vs_capacity.json` (written by
`examples/speed_vs_capacity.py --report`) and writes `results/investigation/inv15_speed_vs_capacity.json` and `.md`.

    python3 scripts/inv15_speed_vs_capacity.py [path/to/speed_vs_capacity.json]

The JSON is the simulator's map plus the assumptions, the published figures the reasoning-heavy range rests on and the limits;
the write-up is generated from it, so the two cannot disagree. Rung R4 (system-level simulation; nothing measured on hardware).
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results", "investigation")
SRC = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser("~/Claude_sandbox/Disaggregated_Inference_Sim/examples/speed_vs_capacity.json")

ASSUMPTIONS = [
    ("Reasoning-heavy workload shape", "Six shapes from a coding-agent shape (60 steps a task, 10,000-token shared prefix, 800 new input tokens a step, 160 output tokens a step) to a reasoning-heavy one (3 steps, 300-token prefix, 150 new input tokens, 4,500 output tokens), interpolated in log space",
     "ASSUMPTION: constructed, not measured; the output range is checked against the published figures in meta.published_output_lengths"),
    ("Input-to-output ratio", "Whole prompts (cached prefix included) over outputs, summed over a 48-task trace, as the earlier presets' input_to_output; the measured presets are 178, 108 and 86 to 1",
     "Definition; the generated shapes land at about 309, 99, 30, 11, 6 and 2 to 1"),
    ("Tool share axis", "Median tool wait set per shape so the capacity-first design at light load spends the stated share of task time in tools (one calibration run per shape at a 1 s median, share = wait / (wait + model time)); the same wait is used for the speed-first design and the GPUs; waits lognormal with log-sigma 1.0",
     "ASSUMPTION: the realised share on each design is in the JSON"),
    ("Capacity-first design", "INV-08's four-HBM3e-stack chip (96 GB, 4.8 TB/s), tensor parallel as the capacity rule gives, KV in device memory", "As INV-08 (assumed price rule, die area, static power)"),
    ("Speed-first design", "INV-08's SRAM-plus-HBM placement (1 GiB SRAM per chip holds weights, attached HBM holds KV), INV-10's micro-batch pipelining at M equal to the stage count (40 for 70B, 4 for 8B)", "As INV-08 and INV-10; the stage-fill reading is an assumed upper estimate"),
    ("Software stack", "INV-06's best stack on every design: prefix caching, adaptive tool-wait KV policy, chunked prefill, FP8 KV; no speculation", "As INV-08"),
    ("Latency target", "90% of model calls within 2 s to first token and 30 ms per token (15 ms and 60 ms in the sensitivity)", "ASSUMPTION, as every agent preset"),
    ("Capacity and cost", "A light-load run (0.1 sessions per second, 12 sessions) and a capacity probe (40 sessions at 3 per second; 16, 8 and 4 when the target is missed) per design per point; cost as INV-08's score (utilisation-law extrapolation of one probe, 70% busy limit, price rule with an H100 at $3.00 per hour, $0.08 per kWh, PUE 1.3)", "As INV-08: an extrapolation from one probe"),
    ("Seed", "One seed (1) per point", "Limit"),
]
PUBLISHED = [
    {"figure": 3268, "what": "average thinking tokens a sample on MATH500 of s1-32B (training sequence length 32,768)", "source": "Muennighoff et al., s1: Simple test-time scaling, arXiv:2501.19393, Table 8"},
    {"figure": 3568, "what": "average thinking tokens a sample on GPQA, same model", "source": "arXiv:2501.19393, Table 8"},
    {"figure": 6984, "what": "average thinking tokens a sample on AIME24, same model", "source": "arXiv:2501.19393, Table 8"},
    {"figure": 8263, "what": "highest average thinking tokens on AIME24 over five token-conditional settings, no intervention", "source": "arXiv:2501.19393, Table 12"},
    {"figure": 287, "what": "average length of the first solution of QwQ-32B-Preview on ASDIV, 38.7% of the whole response", "source": "Chen et al., Do NOT Think That Much for 2+3=?, arXiv:2412.21187, section 2"},
]
LIMITS = [
    "The reasoning-heavy shapes and the tool-share axis are constructed; no reasoning agent's tool share has been measured in this repository.",
    "One seed; one probe per design per point, extrapolated by the utilisation law; the latency target is not re-checked at the extrapolated load.",
    "The speed-first design is one placement of one generic chip family (INV-08); a design with more SRAM per chip or a different layout is not run.",
    "The simulator runs one step at a time per pipeline instance; the stage-fill reading is an assumed upper estimate, not a result.",
    "Per-token target sensitivity uses the probes that exist: a design with no probe meeting the target has no result at that target.",
    "Cost of speed is not priced: no figure here converts seconds saved into money.",
]


def pct(x, d=0):
    return f"{x * 100:.{d}f}%"


def main():
    d = json.load(open(SRC))
    d["meta"]["assumptions"] = [dict(name=a, value=v, label=l) for a, v, l in ASSUMPTIONS]
    d["meta"]["published_output_lengths"] = PUBLISHED
    d["meta"]["limits"] = LIMITS
    d["meta"]["decisions"] = [1, 3, 12]
    d["meta"]["source_json"] = "Disaggregated_Inference_Sim examples/speed_vs_capacity.json"
    out = os.path.join(RES, "inv15_speed_vs_capacity.json")
    json.dump(d, open(out, "w"), indent=1, sort_keys=True)
    open(out, "a").write("\n")
    s70, s8 = d["sizes"]["70b"], d["sizes"]["8b"]
    L = ["# INV-15: speed-first or capacity-first, a crossover map", "",
         "Rung R4 (system-level simulation) for every figure; nothing was measured on a chip or a GPU. Generated by `scripts/inv15_speed_vs_capacity.py` from the simulator's `examples/speed_vs_capacity.json`.", "",
         "## Question", "",
         "Where does a speed-first SRAM design beat a capacity-first HBM design on cost per successful task and on task latency, as an agent's input-to-output token ratio and tool share of task time change? Workload analysis only.", "",
         "## Result (Llama-3-70B)", ""]
    for k, v in (("70b", s70), ("8b", s8)):
        s = v["summary"]
        L += [f"- {k.upper()}: {s['cells']} points; capacity-first cheaper in {s['cost_capacity_wins']}, speed-first cheaper in {s['cost_speed_wins']}; "
              f"speed-first cost over capacity-first {s['cost_ratio_min']:.1f}x to {s['cost_ratio_max']:.1f}x (stage-fill upper estimate {s['cost_ratio_stage_fill_min']:.1f}x to {s['cost_ratio_stage_fill_max']:.1f}x); "
              f"speed-first faster in {s['latency_speed_wins']} (task latency {pct(1 - s['latency_ratio_max'])} to {pct(1 - s['latency_ratio_min'])} shorter)." if s["cost_ratio_min"] else f"- {k.upper()}: see the JSON."]
    L += ["", "## Measured workloads on the map (70B)", "", "| Workload | Input to output | Tool share on the capacity-first design | Cost winner | Speed-first cost over capacity-first | Latency: speed-first over capacity-first |", "|---|---|---|---|---|---|"]
    for k, p in s70["presets"].items():
        c, l = p["cost"], p["latency"]
        L.append(f"| {k} | {p['ratio']:.0f} to 1 | {pct(p['designs']['capacity']['tool_share'])} | {c.get('winner')} | {c.get('speed_over_capacity', float('nan')):.1f}x | {l.get('speed_over_capacity', float('nan')):.2f} |")
    L += ["", "## Sensitivity (70B)", "", "| Case | Cost ratio range | Stage-fill range | Speed-first cheaper in | Speed-first faster in |", "|---|---|---|---|---|"]
    for name, s in [("reference", s70["summary"])] + [(k, v["summary"]) for k, v in s70["variants"].items()]:
        if s["cost_ratio_min"] is None:
            L.append(f"| {name} | capacity-first meets no tested concurrency | n/a | n/a | {s['latency_speed_wins']} of {s['cells']} |")
        else:
            L.append(f"| {name} | {s['cost_ratio_min']:.1f}x to {s['cost_ratio_max']:.1f}x | {s['cost_ratio_stage_fill_min']:.1f}x to {s['cost_ratio_stage_fill_max']:.1f}x | {s['cost_speed_wins']} of {s['cells']} | {s['latency_speed_wins']} of {s['cells']} |")
    L += ["", "## Published figures the reasoning-heavy range rests on (checked against the papers, not from memory)", ""]
    L += [f"- {p['figure']:,}: {p['what']} ({p['source']})" for p in PUBLISHED]
    L += ["", "## Assumptions", ""] + [f"- **{a}.** {v} *{l}.*" for a, v, l in ASSUMPTIONS]
    L += ["", "## Limits", ""] + [f"- {x}" for x in LIMITS]
    open(os.path.join(RES, "inv15_speed_vs_capacity.md"), "w").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
