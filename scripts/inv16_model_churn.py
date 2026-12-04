#!/usr/bin/env python3
"""INV-16: model churn. Reads the simulator's `examples/model_churn.json` (written by `examples/model_churn.py --report`) and writes
`results/investigation/inv16_model_churn.json` and `.md`.

    python3 scripts/inv16_model_churn.py [path/to/model_churn.json]

The JSON is the simulator's tables plus the assumptions, the sources and the limits; the write-up is generated from it, so the two
cannot disagree. Rung R4 (system-level simulation; nothing measured on hardware).
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results", "investigation")
SRC = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser("~/Claude_sandbox/Disaggregated_Inference_Sim/examples/model_churn.json")

ASSUMPTIONS = [
    ("KV option", "A multiple of the dense GQA KV bytes per token (`ModelSpec.kv_scale`, 1.0 = off); each published design is the multiple that reproduces its KV size. Attention compute and attention weights are NOT changed by it", "ASSUMPTION: real latent attention changes both"),
    ("Latent attention shape", "The Llama-3-70B body with 576 cached values per token per layer (kv_lora_rank 512 + qk_rope_head_dim 64, DeepSeek-V3 config.json)", "Config read 2026-12-04"),
    ("Sliding-window hybrid shape", "The 70B body with Gemma 3's layer pattern (one global layer in six, 1,024-token windows); a capped layer is not a multiple of context, so the multiple (0.19) is the trace-weighted average over the `agent` preset", "ASSUMPTION; 0.177 to 0.204 over the three measured presets"),
    ("Mixture of experts", "Mixtral-8x22B (config.json: 56 layers, 8 experts top-2, 8 KV heads; 141B parameters, 39B active); the nearest open mixture of experts to a 70B-class active compute the simulator expresses (none of about 70B active was found); expert imbalance and expert-touch rule as INV-08", "Approximation"),
    ("DeepSeek-V3 shape", "256 routed experts top-8 plus one shared, MLA KV, FP8 weights, every layer an MoE layer (the real model's first three are dense), attention parameters matched by choice of heads (704B parameters against 671B)", "Approximation; unresolved (see limits)"),
    ("Grid and designs", "INV-15's axes at 3 x 3 (input-to-output shape 0, 0.6, 1; tool share 2%, 30%, 90%), INV-15's two designs (four-stack HBM chip; SRAM-plus-HBM placement with pipeline overlap at M = pp) and INV-06's best stack; the winner check adds INV-08's one-stack and SRAM-only placements, H100 and B200, at the three measured presets", "As INV-15"),
    ("Cost and capacity", "INV-08's `score`: a utilisation-law extrapolation of one probe, 70% busy limit, price rule with an H100 at $3.00 an hour, $0.08 per kWh, PUE 1.3", "As INV-08, INV-15"),
    ("Seeds", "Seed 1; INV-15's 70B map (36 cells and 3 presets) re-run with seed 2 for the workload generator and the sessions", "Second seed for one map only"),
]
LIMITS = [
    "One seed for every shape; the second seed covers INV-15's 70B map only.",
    "The cost ratio is noisy between seeds (a cell's ratio changed by up to 69%); a ratio within a factor of about two is not a ranking.",
    "kv_scale changes KV bytes only: attention FLOPs, the attention weights of a latent-attention model and the expert-touch rule are not re-derived.",
    "The DeepSeek-V3 shape did not complete: its speed-first design needs over 640 chips, and the four-stack chip with 61 pipeline stages and no overlap misses the latency target; no cost comparison exists for it.",
    "The dense `agent` cell's four-stack cost under INV-15's probe protocol ($0.181) is not INV-08's ($0.0658); the difference was not investigated.",
    "Sparse attention is not run: no shape was added for it (its KV per token is the same quantity, covered by the multiplier ladder).",
    "No model's accuracy is simulated; shapes are used for their memory and compute footprint only.",
]
SOURCES = [
    "arXiv:2405.04434 (DeepSeek-V2: multi-head latent attention, 93.3% smaller KV cache against its dense 67B predecessor)",
    "arXiv:2412.19437 (DeepSeek-V3: 671B parameters, 37B active; config.json read 2026-12-04)",
    "arXiv:2503.19786 (Gemma 3 Technical Report: 5:1 local to global layers, short local span; config.json sliding_window 1024, sliding_window_pattern 6)",
    "Mixtral-8x22B-v0.1 config.json (56 layers, d_model 6144, 8 experts, top-2, 8 KV heads, expert width 16,384); arXiv:2401.04088 for the Mixtral design",
]


def x(v, d=1):
    return "n/a" if v is None else f"{v:.{d}f}x"


def pct(v, d=0):
    return f"{v * 100:.{d}f}%"


def main():
    d = json.load(open(SRC))
    d["meta"]["assumptions"] = [dict(name=a, value=v, label=l) for a, v, l in ASSUMPTIONS]
    d["meta"]["limits"] = LIMITS
    d["meta"]["sources"] = SOURCES
    d["meta"]["decisions"] = [3, 4, 10]
    d["meta"]["source_json"] = "Disaggregated_Inference_Sim examples/model_churn.json"
    with open(os.path.join(RES, "inv16_model_churn.json"), "w") as f:
        json.dump(d, f, indent=1, sort_keys=True)
        f.write("\n")
    sh, lad, s2 = d["shapes"], d["scale_ladder"], d["second_seed"]
    L = ["# INV-16: model churn, does a smaller KV per token or a mixture of experts move the memory answers?", "",
         "Rung R4 (system-level simulation) for every figure; nothing was measured on a chip or a GPU. Generated by `scripts/inv16_model_churn.py` from the simulator's `examples/model_churn.json`.", "",
         "## Headlines (each with its method and caveat)", "",
         "1. **A smaller KV per token does not bring the speed-first SRAM design closer; it moves the capacity-first HBM design further ahead.** Method: INV-15's 3 x 3 map per shape, cost per successful task (INV-08's score). "
         "The capacity-first chip is limited by KV capacity for dense GQA and by busy time once KV is a quarter of dense or less; the speed-first chip is limited by busy time throughout. Caveat: attention compute and attention weights are not changed by the option.",
         "2. **No crossover exists down to 1/16 of dense GQA's KV per token, and the mixture of experts tested does not change it.** Method: multiplier ladder at the cell nearest a crossover, plus Mixtral-8x22B. Caveat: one cell for the ladder; the price rule is an assumption; no open model of about 70B active parameters was found, so the mixture of experts is 39B active.",
         "3. **The second seed of INV-15's 70B map changes no winner, but the cost ratio is noisy: the largest change in a cell's ratio is "
         f"{pct(s2['max_abs_cost_ratio_change'])}.** Method: all 36 cells and the three measured presets re-run with seed 2. Caveat: a ratio within a factor of about two is not a ranking; the winner is.", "",
         "## The shapes", "", "| Shape | KV bytes per token (BF16) | Against dense | Arithmetic | Source |", "|---|---|---|---|---|"]
    for k, v in sh.items():
        L.append(f"| {v['label']} | {v['kv_bytes_per_token_bf16']:,.0f} | {v['kv_vs_dense_gqa']:.3f}x | {v['kv_values_arithmetic']} (x 2 bytes) | {v['source']} |")
    L += ["", "At FP8 KV (INV-06's stack) every figure halves.", "",
          "## 3 x 3 maps and chips per instance", "",
          "| Shape | Cells | Capacity-first cheaper | Speed-first faster | Speed-first cost over capacity-first | Stage-fill upper estimate | Parity price (largest, share of the price rule) | Chips per instance: capacity-first / speed-first |",
          "|---|---|---|---|---|---|---|---|"]
    for k, v in sh.items():
        s = v["grid"]["summary"]
        c0 = v["grid"]["cells"][0]["designs"]
        un = s["cost_ratio_min"] is None          # the DeepSeek-V3 shape: no cost result for either design
        L.append(f"| {v['label']} | {s['cells']} | {'unresolved' if un else s['cost_capacity_wins']} | {'unresolved' if un else s['latency_speed_wins']} | {x(s['cost_ratio_min'])} to {x(s['cost_ratio_max'])} | "
                 f"{x(s['cost_ratio_stage_fill_min'])} to {x(s['cost_ratio_stage_fill_max'])} | {pct(s['parity_price_fraction_max'], 1) if s['parity_price_fraction_max'] else 'n/a'} | "
                 f"{c0['capacity'].get('chips_per_instance')} / {c0['speed'].get('chips_per_instance') or 'over 640'} |")
    L += ["", "## Measured workloads and the placement winner check (cost per successful task)", "",
          "| Shape | Workload | Cheapest placement | Others over the cheapest | Speed-first over capacity-first |", "|---|---|---|---|---|"]
    for k, v in sh.items():
        for p, r in v["presets"].items():
            w = r["winner_check"]
            others = ", ".join(f"{n} {m:.2f}x" for n, m in w["ratio_to_winner"].items() if m != 1.0)
            L.append(f"| {v['label']} | {p} | {w['winner'] or 'none ran'} | {others or 'n/a'} | {x(r.get('cost', {}).get('speed_over_capacity'))} |")
    L += ["", "## KV multiplier ladder (dense 70B body, cell: coding shape, 90% tool share)", "",
          "| KV per token (BF16) | Against dense | Speed-first over capacity-first | Parity price | Capacity-first sessions per chip (limit) | Speed-first sessions per chip (limit) |", "|---|---|---|---|---|---|"]
    for r in lad["rows"]:
        L.append(f"| {r['kv_bytes_per_token_bf16']:,.0f} | {r['kv_scale']:g}x | {x(r['cost']['speed_over_capacity'])} | {pct(r['parity_price_fraction'], 1)} | "
                 f"{r['capacity_sessions_per_chip']:.1f} ({r['capacity_limit']}) | {r['speed_sessions_per_chip']:.2f} ({r['speed_limit']}) |")
    L += ["", f"Crossover in range: {'yes' if lad['crossover_in_range'] else 'no'}; lowest ratio {x(lad['lowest_ratio'])}.", "",
          "## Second seed of INV-15's 70B map", "",
          f"{s2['n_cells']} cells. Cost winner changes: {s2['cost_winner_changes']}; latency winner changes: {s2['latency_winner_changes']}. Cost ratio range {x(s2['cost_ratio_range_seed1'][0])} to {x(s2['cost_ratio_range_seed1'][1])} (seed 1), "
          f"{x(s2['cost_ratio_range_seed2'][0])} to {x(s2['cost_ratio_range_seed2'][1])} (seed 2). Largest change in a cell's cost ratio {pct(s2['max_abs_cost_ratio_change'])}; in a capacity-first cost {pct(s2['max_abs_capacity_cost_change'])}; in a latency ratio {pct(s2['max_abs_latency_ratio_change'], 1)}.", "",
          "| Workload | Cost ratio, seed 1 | seed 2 | Change |", "|---|---|---|---|"]
    for p, r in s2["presets"].items():
        L.append(f"| {p} | {x(r['cost_ratio_seed1'])} | {x(r['cost_ratio_seed2'])} | {pct(r['cost_ratio_change'])} |")
    L += ["", "## Sources (config files and abstracts read for this brief)", ""] + [f"- {s}" for s in SOURCES]
    L += ["", "## Assumptions", ""] + [f"- **{a}.** {v} *{l}.*" for a, v, l in ASSUMPTIONS]
    L += ["", "## Limits", ""] + [f"- {x_}" for x_ in LIMITS]
    open(os.path.join(RES, "inv16_model_churn.md"), "w").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
