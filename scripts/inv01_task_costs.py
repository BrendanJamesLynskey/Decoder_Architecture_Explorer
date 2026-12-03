#!/usr/bin/env python3
"""Task-level costs of the tiny agent traces on the R3 engine model, with each lever on and off (INV-01).

    python3 scripts/inv01_task_costs.py            # writes results/investigation/inv01_task_costs.json, lever table, PNGs

Workload: model/agent_traces.py preset "tiny" (seed 1, 40 tasks); sensitivity sweeps use other seeds.
Engine: model/engine_cost_model.py (R3; 50 MHz; power per Power.source). One engine runs one sequence at a time.

Per step (call): the engine processes `new_input_tokens` input tokens (all but the last in prefill mode when that lever
is on) and `output_tokens` generated tokens (one pass each; the last input token's pass yields output 1). Which KV is
already in the engine at the start of a step depends on the park option:
  recompute  the whole context is processed again (baseline)
  keep       the KV stays in the engine over the tool wait (position counter kept)
  swap       KV is moved out and back over a link of stated bandwidth (modelled)
Step 0 of a task also depends on the prefix-reuse lever: the shared prefix (system prompt and tool definitions; for a
sub-agent the parent's context at the fork) is restored from a KV snapshot over the link instead of processed
(modelled). A masked output (structured tool call) uses a token mask allowing MASK_ALLOWED of the 512 tokens
(ASSUMPTION: the size of a tool-call vocabulary). Wall time = engine cycles + link time + tool waits. Energy = active
power x engine time + idle power x (tool waits + link time); idle power is an assumption (engine_cost_model.Power).
Rungs: prefill mode and mask are built in RTL (cycles R2-measured, model checked against R2); everything involving
the link, keep/swap, snapshots, concurrency and verify-k is R3-modelled.
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(ROOT, "model"))
import agent_traces as at  # noqa: E402
from engine_cost_model import EngineModel, EngineConfig, Power, BANDWIDTH, BUILT  # noqa: E402

OUT = os.path.join(ROOT, "results", "investigation")
MASK_ALLOWED = 40          # ASSUMPTION
SEED, N_TASKS = 1, 40


class Levers:
    def __init__(self, prefill=False, mask=False, prefix_reuse=False, park="recompute", link="uart", lanes=1):
        self.prefill, self.mask, self.prefix_reuse, self.park, self.link, self.lanes = (
            prefill, mask, prefix_reuse, park, link, lanes)

    def label(self):
        parts = []
        if self.prefill: parts.append("prefill")
        if self.mask: parts.append("mask")
        if self.prefix_reuse: parts.append("prefix")
        if self.park != "recompute": parts.append("park-" + self.park + ("-" + self.link if self.park == "swap" else ""))
        if self.lanes != 1: parts.append("lanes%d" % self.lanes)
        return "+".join(parts) or "baseline"


class Runner:
    def __init__(self, lev, wait_scale=1.0, bw_scale=1.0):
        cfg = EngineConfig(mac_lanes=lev.lanes)
        self.m, self.lev, self.wait_scale = EngineModel(cfg), lev, wait_scale
        self.bw = BANDWIDTH[lev.link] * bw_scale
        self.cache = {}

    def cyc(self, pos, mode, n_allowed=None):
        key = (pos, mode, n_allowed)
        if key not in self.cache:
            self.cache[key] = self.m.stage_cycles(pos, mode, n_allowed)
        return self.cache[key]

    def run_task(self, task):
        L, m = self.lev, self.m
        acc = {"cycles": 0, "link_s": 0.0, "wait_s": 0.0, "groups": {}, "types": {}, "tokens": 0}

        def add(stages, typ):
            for s, v in stages.items():
                g = m.group(s)
                acc["groups"][g] = acc["groups"].get(g, 0) + v
            tot = sum(stages.values())
            acc["cycles"] += tot
            acc["types"][typ] = acc["types"].get(typ, 0) + tot
            acc["tokens"] += 1

        kv_in = 0          # tokens whose KV is in the engine
        pending = 0        # generated tokens of the previous step not yet processed
        for si, s in enumerate(task["steps"]):
            ctx = s["prefix_reused_tokens"]
            new = s["new_input_tokens"]
            if si == 0:
                if L.prefix_reuse:
                    acc["link_s"] += m.kv_bytes(ctx) / self.bw        # restore the snapshot
                    kv_in = ctx
                else:
                    kv_in = 0
            else:
                if L.park == "keep":
                    kv_in = ctx - pending
                elif L.park == "swap":
                    b = m.kv_bytes(ctx - pending)
                    acc["link_s"] += 2 * b / self.bw                  # out and back
                    kv_in = ctx - pending
                else:
                    kv_in = 0
            todo = (ctx - kv_in) + new            # tokens to process, in position order (ctx includes pending)
            pos = kv_in
            for j in range(todo):
                last = j == todo - 1
                mode = "full" if last or not L.prefill else "prefill"
                if mode == "prefill":
                    st = self.cyc(pos, "prefill")
                else:
                    na = MASK_ALLOWED if (last and L.mask and s["structured"]) else None
                    st = self.cyc(pos, "full", na)
                add(st, "prompt")
                pos += 1
            for o in range(s["output_tokens"] - 1):
                na = MASK_ALLOWED if (L.mask and s["structured"]) else None
                add(self.cyc(pos, "full", na), "decode_structured" if s["structured"] else "decode_free")
                pos += 1
            pending = 1
            kv_in = pos
            acc["wait_s"] += s["tool_wait_ms"] * 1e-3 * self.wait_scale
        # first output token is produced by the last input pass: counted in "prompt"
        t_eng = m.seconds(acc["cycles"])
        wall = t_eng + acc["link_s"] + acc["wait_s"]
        e = m.energy_active_j(acc["cycles"]) + m.energy_idle_j(acc["wait_s"] + acc["link_s"])
        return {"task": task["task"], "steps": len(task["steps"]), "cycles": acc["cycles"], "engine_s": t_eng,
                "link_s": acc["link_s"], "wait_s": acc["wait_s"], "wall_s": wall, "energy_j": e,
                "tokens_passes": acc["tokens"], "by_group": acc["groups"], "by_step_type": acc["types"]}

    def run(self, tasks):
        res = [self.run_task(t) for t in tasks]
        n = len(res)
        tot = {k: sum(r[k] for r in res) for k in ("cycles", "engine_s", "link_s", "wait_s", "wall_s", "energy_j")}
        return {"label": self.lev.label(), "per_task": res, "mean": {k: v / n for k, v in tot.items()}}


def summarise(tasks, lev, **kw):
    return Runner(lev, **kw).run(tasks)["mean"]


def concurrency_curve(tasks, nmax=8, link="uart", banks=1):
    # banks: KV banks in the engine; banks >= N means every session has its own KV memory (hypothetical: the built
    # engine has one bank and 62.6% of the block RAM used)
    """Modelled: N sessions share the engine. Per session cycle: engine busy time B (mean task engine time per step,
    keep policy), tool wait W (mean per step). With banks < N each switch swaps KV out and back (link time).
    tokens/s/user = tokens per session cycle / cycle wall time; aggregate = N x that."""
    r = Runner(Levers(prefill=True, mask=True, prefix_reuse=True, park="keep"))
    res = r.run(tasks)["per_task"]
    steps = sum(x["steps"] for x in res)
    busy = sum(x["engine_s"] for x in res) / steps
    wait = sum(x["wait_s"] for x in res) / steps
    out_tok = sum(s["output_tokens"] for t in tasks for s in t["steps"]) / steps
    ctx = sum(s["prefix_reused_tokens"] for t in tasks for s in t["steps"]) / steps
    sw = 2 * r.m.kv_bytes(ctx) / BANDWIDTH[link]
    rows = []
    for n in range(1, nmax + 1):
        sw_n = sw if n > banks else 0.0
        step_cost = busy + sw_n
        wall = max(busy + wait + sw_n * (1 if n > 1 else 0), n * step_cost)
        rows.append({"n": n, "per_user_tps": out_tok / wall, "aggregate_tps": n * out_tok / wall,
                     "step_busy_s": busy, "step_wait_s": wait, "switch_s": sw_n})
    return rows


def verify_k_table(model, pos=40, accept=(0.5, 0.7, 0.9), ks=(2, 4, 8), reuse=(1, 4)):
    """Modelled: the engine verifies k drafted tokens in one pass. Output tokens per second against single steps.
    `reuse` = tokens sharing one weight read (1 = as built: k separate passes; 4 = ASSUMED batched weight reuse)."""
    base = model.token_cycles(pos, "full")
    rows = []
    for a in accept:
        for k in ks:
            for ru in reuse:
                exp_tok = (1 - a ** (k + 1)) / (1 - a)              # expected tokens per verify (k drafts + 1)
                cost = sum(model.token_cycles(pos + i, "full") for i in range(k + 1)) / min(ru, k + 1)
                rows.append({"accept": a, "k": k, "weight_reuse": ru, "speedup_vs_single": exp_tok * base / cost})
    return rows


def lever_rows(tasks):
    base = summarise(tasks, Levers())
    defs = [
        ("Prefill mode (skip LM head on prompt tokens)", Levers(prefill=True), "R2-measured mechanism", "cycles"),
        ("Token mask on structured outputs (%d of 512 allowed, assumption)" % MASK_ALLOWED, Levers(mask=True),
         "R2-measured mechanism", "cycles"),
        ("Prefix reuse: snapshot restore of the shared prefix, UART link", Levers(prefix_reuse=True), "R3-modelled",
         "link"),
        ("Prefix reuse, DDR link (assumed 200 MB/s)", Levers(prefix_reuse=True, link="ddr"), "R3-modelled", "link"),
        ("Keep KV over tool waits", Levers(park="keep"), "R3-modelled", "idle"),
        ("Swap KV over tool waits, UART link", Levers(park="swap", link="uart"), "R3-modelled", "link"),
        ("Swap KV over tool waits, DDR link", Levers(park="swap", link="ddr"), "R3-modelled", "link"),
        ("4 multiply-accumulate lanes (what-if)", Levers(lanes=4), "R3-modelled, size unvalidated", "size"),
        ("Stack: prefill + mask + prefix (UART) + keep",
         Levers(prefill=True, mask=True, prefix_reuse=True, park="keep"), "R3-modelled", "link"),
        ("Stack: prefill + mask + prefix (DDR) + swap (DDR)",
         Levers(prefill=True, mask=True, prefix_reuse=True, park="swap", link="ddr"), "R3-modelled", "link"),
    ]
    rows = []
    for name, lev, rung, kind in defs:
        s = summarise(tasks, lev)
        lo = hi = None
        if kind == "link":     # sensitivity: link bandwidth x0.5 and x2
            a = summarise(tasks, lev, bw_scale=0.5)
            b = summarise(tasks, lev, bw_scale=2.0)
            lo, hi = a, b
        rows.append({"lever": name, "label": lev.label(), "rung": rung, "mean": s, "base": base,
                     "d_wall_pct": 100 * (s["wall_s"] / base["wall_s"] - 1),
                     "d_energy_pct": 100 * (s["energy_j"] / base["energy_j"] - 1),
                     "d_engine_pct": 100 * (s["engine_s"] / base["engine_s"] - 1),
                     "sens_wall_pct": None if lo is None else [100 * (x["wall_s"] / base["wall_s"] - 1) for x in (lo, hi)],
                     "sens_energy_pct": None if lo is None else
                     [100 * (x["energy_j"] / base["energy_j"] - 1) for x in (lo, hi)]})
    return base, rows


def sweep_prefix(seeds=(1, 2, 3)):
    """Energy per task against shared-prefix length (tool defs + system prompt), tiny traces re-generated per length."""
    out = []
    for pre in (8, 16, 24, 32, 48, 64, 80):
        # fixed work per task (3 steps, short structured replies) so that only the prefix length changes
        p = at.replace(at.PRESETS["tiny"], system_tokens=pre // 2, tool_def_tokens=pre - pre // 2, fanout_prob=0.0,
                       steps_mean=1000.0, steps_max=3, p_short=1.0, short_out=(4, 4), growth_mean=5.0,
                       growth_sigma=0.01, user_tokens=8)
        tasks = [t for s in seeds for t in at.generate(p, 30, s)]
        assert all(len(t["steps"]) == 3 for t in tasks)
        row = {"prefix": pre, "tasks": len(tasks)}
        for lab, lev in (("baseline", Levers()), ("prefix_uart", Levers(prefix_reuse=True)),
                         ("prefix_ddr", Levers(prefix_reuse=True, link="ddr")),
                         ("prefix_uart_keep", Levers(prefix_reuse=True, park="keep")),
                         ("keep", Levers(park="keep"))):
            row[lab] = summarise(tasks, lev)["energy_j"]
        out.append(row)
    return out


def sweep_wait(tasks):
    """Wall time and energy per task against the tool-wait fraction (wait share of wall time with keep)."""
    keep = Runner(Levers(prefill=True, mask=True, park="keep"))
    base = keep.run(tasks)["mean"]
    out = []
    for frac in (0.0, 0.2, 0.4, 0.6, 0.8, 0.9, 0.95):
        # choose wait_scale so wait / wall(keep) = frac
        eng_link = base["engine_s"] + base["link_s"]
        raw_wait = base["wait_s"]
        scale = 0.0 if frac == 0 else (frac / (1 - frac)) * eng_link / raw_wait
        row = {"wait_fraction": frac, "wait_scale": scale}
        for lab, lev in (("keep", Levers(prefill=True, mask=True, park="keep")),
                         ("swap_uart", Levers(prefill=True, mask=True, park="swap", link="uart")),
                         ("swap_ddr", Levers(prefill=True, mask=True, park="swap", link="ddr")),
                         ("recompute_prefill", Levers(prefill=True, mask=True, park="recompute")),
                         ("recompute_full", Levers(mask=True, park="recompute"))):
            s = summarise(tasks, lev, wait_scale=scale)
            row[lab] = {"wall_s": s["wall_s"], "energy_j": s["energy_j"]}
        out.append(row)
    return out


def fmt(x, nd=1):
    return ("%+." + str(nd) + "f%%") % x


def write_table(base, rows, extra, cal_info, path):
    L = []
    L.append("# Lever table: tiny agent traces on the R3 engine model (INV-01)\n")
    L.append("Workload: `model/agent_traces.py` preset tiny, seed %d, %d tasks (%d steps). Engine: R3 model, 50 MHz, %s. "
             "Baseline: every step recomputes its whole context with full tokens (no levers): %.1f ms engine time, "
             "%.1f ms wall time, %.2f mJ per task (mean). Wall time includes tool waits (assumed lognormal, median "
             "100 ms) and link time; idle power is an assumption (0.144 W).\n" % (
                 SEED, N_TASKS, extra["steps"], EngineModel().power.source, base["engine_s"] * 1e3,
                 base["wall_s"] * 1e3, base["energy_j"] * 1e3))
    L.append("Error column: for R2-measured mechanisms the R3 model equals the R2 cycles on every checked token "
             "(%s), so the cycle part carries that error; for R3-modelled levers the link bandwidths, the idle power "
             "and the mask size are assumptions, so no calibration error exists; the range shown is the change when "
             "the link bandwidth is halved or doubled.\n" % cal_info)
    L.append("| Lever | Rung | Engine time per task | Wall time per task | Energy per task | Error or sensitivity |")
    L.append("|---|---|---|---|---|---|")
    for r in rows:
        if r["sens_wall_pct"]:
            err = "link bandwidth x0.5 to x2: wall %s to %s, energy %s to %s" % (
                fmt(r["sens_wall_pct"][0]), fmt(r["sens_wall_pct"][1]), fmt(r["sens_energy_pct"][0]),
                fmt(r["sens_energy_pct"][1]))
        elif r["rung"].startswith("R2"):
            err = cal_info
        else:
            err = "assumptions only (idle power, lanes); no R2 check at other sizes"
        L.append("| %s | %s | %s | %s | %s | %s |" % (r["lever"], r["rung"], fmt(r["d_engine_pct"]),
                                                       fmt(r["d_wall_pct"]), fmt(r["d_energy_pct"]), err))
    L.append("")
    L.append("Stacked rows are run together on the same traces; they are not products of the single-lever rows.\n")
    L.append("## Speculative verify-k (modelled, position 40, greedy)\n")
    L.append("| Acceptance rate | k drafted | weight reuse across the k+1 tokens | Output tokens per second against single steps |")
    L.append("|---|---|---|---|")
    for v in extra["verify"]:
        L.append("| %.1f | %d | %d | %.2fx |" % (v["accept"], v["k"], v["weight_reuse"], v["speedup_vs_single"]))
    L.append("\nAs built the engine reads each weight once per multiply-accumulate and has no reuse across tokens, so "
             "verifying k+1 tokens costs k+1 token passes: no gain (below 1x because rejected drafts are wasted). The "
             "weight-reuse 4 rows are an ASSUMPTION about hardware that is not built.\n")
    open(path, "w").write("\n".join(L))


def plots(prefix, wait, conc):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    col = {"a": "#1b6ca8", "b": "#d95f02", "c": "#4d9a3f", "d": "#7a4fa3", "e": "#555555"}
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    # 1 energy vs prefix length
    fig, ax = plt.subplots(figsize=(6.4, 4))
    x = [r["prefix"] for r in prefix]
    for key, lab, c in (("baseline", "No levers (recompute every step)", "e"), ("keep", "Keep KV over waits", "d"),
                        ("prefix_uart", "Prefix snapshot, UART link", "a"), ("prefix_ddr", "Prefix snapshot, DDR link", "b"),
                        ("prefix_uart_keep", "Snapshot (UART) + keep", "c")):
        ax.plot(x, [r[key] * 1e3 for r in prefix], marker="o", label=lab, color=col[c])
    ax.set_xlabel("Shared prefix (system prompt + tool definitions), tokens")
    ax.set_ylabel("Energy per task (mJ)")
    ax.set_title("Energy per task against shared-prefix length (R3-modelled)", fontsize=10)
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "inv01_energy_vs_prefix.png"), dpi=150); plt.close(fig)
    # 2 time vs wait fraction
    fig, axs = plt.subplots(1, 2, figsize=(10, 4))
    x = [r["wait_fraction"] * 100 for r in wait]
    for key, lab, c in (("keep", "Keep", "d"), ("swap_uart", "Swap, UART", "a"), ("swap_ddr", "Swap, DDR", "b"),
                        ("recompute_prefill", "Recompute (prefill mode)", "c"), ("recompute_full", "Recompute (full tokens)", "e")):
        ls = "--" if key == "keep" else "-"
        axs[0].plot(x, [r[key]["wall_s"] * 1e3 for r in wait], marker="o", label=lab, color=col[c], ls=ls)
        axs[1].plot(x, [r[key]["energy_j"] * 1e3 for r in wait], marker="o", label=lab, color=col[c], ls=ls)
    axs[0].set_ylabel("Wall time per task (ms)"); axs[1].set_ylabel("Energy per task (mJ)")
    for a in axs:
        a.set_xlabel("Tool-wait share of wall time (keep policy), %")
    axs[0].legend(fontsize=8, frameon=False)
    axs[0].set_title("Time per task, park/resume options (R3-modelled)", fontsize=10)
    axs[1].set_title("Energy per task (idle power assumed 0.144 W)", fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "inv01_time_vs_wait.png"), dpi=150); plt.close(fig)
    # 3 interactivity vs throughput
    fig, ax = plt.subplots(figsize=(9, 4))
    for key, lab, c in (("banks_nowait", "One KV bank per session, no tool waits", "e"),
                        ("banks", "One KV bank per session, tool waits as generated", "a"),
                        ("swap_ddr", "One KV bank, swap over DDR (assumed)", "b"),
                        ("swap_uart", "One KV bank, swap over UART", "c")):
        rows = conc[key]
        ax.plot([r["aggregate_tps"] for r in rows], [r["per_user_tps"] for r in rows], marker="o", label=lab, color=col[c])
        for r in rows:
            if r["n"] in (1, 8) and key in ("banks_nowait", "swap_uart"):
                ax.annotate("N=%d" % r["n"], (r["aggregate_tps"], r["per_user_tps"]), textcoords="offset points",
                            xytext=(4, 4), fontsize=7)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("Aggregate output tokens/s (engine)")
    ax.set_ylabel("Output tokens/s per user")
    ax.set_title("Engine interactivity against throughput, N = 1..8 sessions (modelled)", fontsize=10)
    ax.legend(fontsize=7, frameon=False, loc="center left", bbox_to_anchor=(1.02, 0.5))
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "inv01_interactivity_vs_throughput.png"), dpi=150); plt.close(fig)


def main():
    argparse.ArgumentParser().parse_args()
    os.makedirs(OUT, exist_ok=True)
    tasks = at.generate(at.PRESETS["tiny"], N_TASKS, SEED)
    base, rows = lever_rows(tasks)
    steps = sum(len(t["steps"]) for t in tasks)
    m = EngineModel()
    verify = verify_k_table(m)
    cal = json.load(open(os.path.join(OUT, "inv01_calibration.json"))) if os.path.exists(
        os.path.join(OUT, "inv01_calibration.json")) else {}
    cal_info = "see README, calibration"
    rep = os.path.join(OUT, "inv01_model_check.json")
    if os.path.exists(rep):
        c = json.load(open(rep))
        cal_info = "max held-out error %d cycles" % c["max_heldout_total_err_cycles"]
    prefix = sweep_prefix()
    wait = sweep_wait(tasks)
    nowait = [dict(t, steps=[dict(s, tool_wait_ms=0.0) for s in t["steps"]]) for t in tasks]
    conc = {"banks_nowait": concurrency_curve(nowait, banks=8), "banks": concurrency_curve(tasks, banks=8),
            "swap_ddr": concurrency_curve(tasks, link="ddr"), "swap_uart": concurrency_curve(tasks, link="uart")}
    out = {"workload": {"preset": "tiny", "seed": SEED, "tasks": N_TASKS, "steps": steps, "mask_allowed": MASK_ALLOWED},
           "engine": {"clock_mhz": BUILT.clock_mhz, "power_source": m.power.source, "active_w": m.power.active_w,
                      "idle_w_assumption": m.power.idle_w},
           "bandwidth_bytes_per_s": BANDWIDTH, "baseline": base["mean"] if "mean" in base else base,
           "levers": [{k: v for k, v in r.items() if k not in ("base",)} for r in rows],
           "verify_k": verify, "sweeps": {"prefix_energy": prefix, "wait": wait}, "concurrency": conc,
           "per_task": {r["label"]: Runner(Levers()).run(tasks)["per_task"] if r["label"] == "baseline" else None
                        for r in rows[:1]}}
    # full per-task detail for baseline and the full stack
    out["per_task"] = {
        "baseline": Runner(Levers()).run(tasks)["per_task"],
        "prefill+mask+prefix+park-keep": Runner(Levers(prefill=True, mask=True, prefix_reuse=True,
                                                         park="keep")).run(tasks)["per_task"]}
    json.dump(out, open(os.path.join(OUT, "inv01_task_costs.json"), "w"), indent=1)
    write_table(base, rows, {"steps": steps, "verify": verify}, cal_info, os.path.join(OUT, "inv01_lever_table.md"))
    plots(prefix, wait, conc)
    print(open(os.path.join(OUT, "inv01_lever_table.md")).read())


if __name__ == "__main__":
    main()
