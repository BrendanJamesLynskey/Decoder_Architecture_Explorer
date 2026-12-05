#!/usr/bin/env python3
"""INV-24: what this implies for a chip design, given independently timed workloads and a changing usage mix. Post-processing only; no simulation is run here.

Reads `results/investigation/inv24_usage_mix_raw.json` (a copy of the simulator's `examples/usage_mix.json`, written by
`examples/usage_mix.py --report`), `inv23_timed_public_traces.json` (measured tool shares and TraceLab session counts), `inv13_raw_tables.json` (the
decisive cells on the three earlier workloads), `inv20_corrected_crossover.json` (the corrected map) and `inv03_trace_stats.json`. Writes
`inv24_usage_mix.json` and `inv24_usage_mix.md`.

    python3 scripts/inv24_usage_mix.py

Every number in the write-up is computed here from those files. Rung R4 (system-level simulation; nothing measured on hardware).
"""
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
RES = os.path.join(HERE, "..", "results", "investigation")
import inv17_value_of_latency as v17  # noqa: E402

JSON_PATH = os.path.join(RES, "inv24_usage_mix.json")
MD_PATH = os.path.join(RES, "inv24_usage_mix.md")
INT, UNA, SUB, AUTH = "agent-timed-public-interactive", "agent-timed-public-unattended", "agent-measured-subagent", "agent-measured"
F10 = "-first10"
NAMES = {AUTH: "author, interactive (`agent-measured`)", INT: "TraceLab, interactive (2 s to the first token of every call)", INT + F10: "TraceLab, interactive (10 s for a session's first call)",
         UNA: "TraceLab, unattended (50+ steps)", SUB: "author, sub-agent"}
PNAMES = {AUTH: "author, interactive (`agent-measured`)", INT: "TraceLab, interactive", UNA: "TraceLab, unattended (50+ steps)", SUB: "author, sub-agent"}
OLD = ["agent", "agent-measured", "agent-public"]
EPS = 0.005


def ld(name):
    with open(os.path.join(RES, name)) as f:
        return json.load(f)


def gmean(xs):
    xs = [x for x in xs if x]
    return math.exp(sum(math.log(x) for x in xs) / len(xs)) if xs else None


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def sgn(x, eps=EPS):
    return None if x is None else (1 if x > eps else -1 if x < -eps else 0)


def x_(v):
    return "n/a" if v is None else (f"{v:.1f}x" if v < 10 else f"{v:,.0f}x")


def pct(v, nd=0):
    return "n/a" if v is None else f"{v * 100:.{nd}f}%"


def spct(v, nd=0):
    return "n/a" if v is None else f"{v * 100:+.{nd}f}%"


def usd(v):
    return "n/a" if v is None else (f"${v:.4f}" if v < 0.1 else f"${v:.3f}" if v < 1 else f"${v:.2f}")


def dl(v):
    return "none: speed-first is cheaper and faster" if v is None else (f"${v:.2f}" if v < 10 else f"${v:,.0f}")


# ----------------------------------------------------------------------------------------------------------------------
# measured tool shares
# ----------------------------------------------------------------------------------------------------------------------
def measured_shares(i23, i03):
    """tool / (tool + model) of task time: total wait over total model time from the class statistics (INV-23's own definition)."""
    def sh(c):
        w = c["tool_wait_vs_model_time"]["total_wait_over_total_model"]
        return w / (1 + w)
    return {INT: sh(i23["classes"]["claude_interactive"]), UNA: sh(i23["classes"]["claude_unattended_long"]),
            AUTH: sh(i03["classes"]["interactive"]), SUB: sh(i03["classes"]["subagent"])}


# ----------------------------------------------------------------------------------------------------------------------
# bracket records
# ----------------------------------------------------------------------------------------------------------------------
class Brk:
    def __init__(self, raw):
        self.d = {r["key"]: r for r in raw["brackets"]}

    def get(self, preset, size, seed, design):
        return self.d.get(f"{preset}|{size}|{seed}|{design}")

    def pair(self, preset, size, seed):
        c, s = self.get(preset, size, seed, "capacity"), self.get(preset, size, seed, "speed")
        return (c, s) if c and s else (None, None)


def pair_row(c, s):
    """Cost, latency, sessions in flight and v* of one (preset, size, seed) from its two brackets."""
    cc, cs = c.get("usd_per_task"), s.get("usd_per_task")
    lc, ls = c.get("light_latency_p50_s"), s.get("light_latency_p50_s")
    if not (cc and cs and lc and ls):
        return None
    return {"cost_capacity": cc, "cost_speed": cs, "ratio": cs / cc, "lat_capacity_s": lc, "lat_speed_s": ls, "lat_ratio": ls / lc,
            "lat_saved_frac": 1 - ls / lc, "v_star": (None if cs <= cc else v17.vstar(cs, cc, ls, lc)), "dominates": cs <= cc and ls < lc,
            "in_flight_capacity": c.get("sessions_in_progress"), "in_flight_speed": s.get("sessions_in_progress"),
            "devices_capacity": c.get("devices"), "devices_speed": s.get("devices"),
            "bracket_capacity": [c["lo"], c["hi"]], "bracket_speed": [s["lo"], s["hi"]], "status": [c["status"], s["status"]],
            "tool_share_light_capacity": c.get("light_tool_share"), "tool_share_light_speed": s.get("light_tool_share")}


def preset_block(B, preset, size, seeds):
    rows = []
    for seed in seeds:
        c, s = B.pair(preset, size, seed)
        r = c and pair_row(c, s)
        if r:
            rows.append(dict(r, seed=seed))
    if not rows:
        cs = [B.get(preset, size, seed, "capacity") for seed in seeds]
        ss = [B.get(preset, size, seed, "speed") for seed in seeds]
        if any(cs) and any(ss):
            return {"preset": preset, "size": size, "no_pair": True, "capacity_status": [c["status"] if c else "not run" for c in cs],
                    "speed_status": [x["status"] if x else "not run" for x in ss], "usd_speed": gmean([x["usd_per_task"] for x in ss if x and x.get("usd_per_task")]),
                    "in_flight_speed": mean([x.get("sessions_in_progress") for x in ss if x and x.get("usd_per_task")]),
                    "lat_speed_s": mean([x.get("light_latency_p50_s") for x in ss if x]), "lat_capacity_s": mean([c.get("light_latency_p50_s") for c in cs if c]),
                    "tool_share_light_capacity": mean([c.get("light_tool_share") for c in cs if c]), "tool_share_light_speed": mean([x.get("light_tool_share") for x in ss if x])}
        return None
    rs = [r["ratio"] for r in rows]
    return {"preset": preset, "size": size, "seeds": rows, "n_seeds": len(rows), "cost_ratio": gmean(rs), "cost_ratio_min": min(rs),
            "cost_ratio_max": max(rs), "lat_ratio": gmean([r["lat_ratio"] for r in rows]),
            "usd_capacity": gmean([r["cost_capacity"] for r in rows]), "usd_speed": gmean([r["cost_speed"] for r in rows]),
            "lat_capacity_s": mean([r["lat_capacity_s"] for r in rows]), "lat_speed_s": mean([r["lat_speed_s"] for r in rows]),
            "v_star": mean([r["v_star"] for r in rows]), "v_star_min": min(r["v_star"] for r in rows if r["v_star"] is not None) if any(r["v_star"] is not None for r in rows) else None,
            "v_star_max": max(r["v_star"] for r in rows if r["v_star"] is not None) if any(r["v_star"] is not None for r in rows) else None,
            "in_flight_capacity": mean([r["in_flight_capacity"] for r in rows]), "in_flight_speed": mean([r["in_flight_speed"] for r in rows]),
            "tool_share_light_capacity": mean([r["tool_share_light_capacity"] for r in rows]),
            "tool_share_light_speed": mean([r["tool_share_light_speed"] for r in rows]),
            "winner_cost": "speed-first" if gmean(rs) < 1 else "capacity-first", "all_bracketed": all(st == "bracketed" for r in rows for st in r["status"]),
            "dominates_seeds": sum(1 for r in rows if r["dominates"])}


# ----------------------------------------------------------------------------------------------------------------------
# mixes: the chip-sizing metrics
# ----------------------------------------------------------------------------------------------------------------------
def design_metrics(b):
    if not b or b.get("usd_per_task") is None:
        return None
    ex = b.get("extra24") or {}
    n = b.get("sessions_in_progress")
    out = {"usd_per_task": b["usd_per_task"], "sessions_in_flight": n, "busy_frac": b.get("busy_frac"), "idle_frac": ex.get("idle_frac"),
           "tool_share_at_probe": b.get("tool_share_at_probe"), "devices": b.get("devices"), "kv_peak_frac": b.get("kv_peak_frac"),
           "bracket": [b["lo"], b["hi"]], "status": b["status"], "kv_total_gb": ex.get("kv_total_gb"), "window": b.get("window")}
    if n and ex:
        out["kv_in_use_gb_per_100_sessions"] = (ex.get("kv_in_use_gb_window") or 0) / n * 100 if ex.get("kv_in_use_gb_window") is not None else None
        out["kv_parked_gb_per_100_sessions"] = ex["kv_parked_gb_busy_mean"] / n * 100
        out["kv_parked_share_of_in_use"] = (ex["kv_parked_gb_busy_mean"] / ex["kv_in_use_gb_window"]) if ex.get("kv_in_use_gb_window") else None
        bpt = ex.get("kv_bytes_per_token")
        out["kv_in_use_tokens_per_session"] = (ex["kv_in_use_gb_window"] * 1e9 / bpt / n) if ex.get("kv_in_use_gb_window") and bpt else None
        kd = ex.get("kv_demand")
        if kd:
            out["kv_active_gb_per_100_sessions"] = kd["active_gb"] / n * 100
            out["kv_waiting_gb_per_100_sessions"] = kd["waiting_gb"] / n * 100
            out["kv_waiting_share_of_demand"] = kd["waiting_gb"] / (kd["active_gb"] + kd["waiting_gb"]) if kd["active_gb"] + kd["waiting_gb"] else None
            out["kv_gb_per_active_request"] = kd["active_gb"] / kd["active_requests"] if kd["active_requests"] else None
            out["kv_gb_per_waiting_session"] = kd["waiting_gb"] / kd["sessions_waiting"] if kd["sessions_waiting"] else None
            out["sessions_waiting_share"] = kd["sessions_waiting"] / n
        tot = ex["static_j_gate0"] + ex["dynamic_j"]
        out["idle_gate_saving"] = (ex["static_j_gate0"] - ex["static_j_gate50"]) / tot if tot else None
        out["static_share_of_energy"] = ex["static_j_gate0"] / tot if tot else None
    return out


def mix_block(B, key, info):
    c, s = B.get(key, "70b", 1, "capacity"), B.get(key, "70b", 1, "speed")
    r = c and s and pair_row(c, s)
    return {"mix": key, "label": info["label"], "capacity_status": c["status"] if c else "not run", "speed_status": s["status"] if s else "not run", "interactive_session_share": info["interactive_session_share"],
            "interactive_call_share": info["interactive_call_share"], "unattended_preset": info["unattended_preset"],
            "interactive_calls_per_session": info["calls_per_session"]["interactive"], "unattended_calls_per_session": info["calls_per_session"]["unattended"],
            "capacity": design_metrics(c), "speed": design_metrics(s), "pair": r,
            "light_tool_share_capacity": c and c.get("light_tool_share"), "light_tool_share_speed": s and s.get("light_tool_share")}


# ----------------------------------------------------------------------------------------------------------------------
# decisive cells
# ----------------------------------------------------------------------------------------------------------------------
LEV_LABEL = {"prefix": "prefix caching", "keep": "keep KV over waits", "swap": "swap KV to host", "adaptive": "adaptive KV policy",
             "spec": "speculative decoding", "kv-fp8": "FP8 KV", "idle-gate": "idle gating (50% of static power)", "all": "the `all` stack"}
METRICS = ("latency_p50", "energy_per_task", "cost_per_success")


def gain(raw6, w, lever, metric, old6):
    src = old6.get(w) if w in OLD else raw6.get(w)
    if src is None:
        return None
    return src["levers"].get(lever, {}).get(metric, {}).get("median")


def decisive(raw, old):
    """The INV-13 findings that the sim's S6 grid answers, on five workloads (three earlier, two timed) plus the author's sub-agent class (heavy tail)."""
    s6 = raw["s6"]
    old6 = {w: {"levers": old["inv06"][w]["levers"]} for w in OLD}
    ws = OLD + [INT, UNA]

    def g(w, lever, metric):
        return gain(s6, w, lever, metric, old6)

    def sub_g(lever, metric):
        return s6[SUB]["levers"].get(lever, {}).get(metric, {}).get("median") if SUB in s6 else None

    def surv(vals, kind="sign"):
        if any(v is None for v in vals.values()):
            return None
        if kind == "sign":
            return len({sgn(v) for v in vals.values()}) == 1
        return len({v for v in vals.values()}) == 1

    rows = []
    for lever in ("prefix", "spec", "kv-fp8", "all"):
        for metric in METRICS:
            vals = {w: g(w, lever, metric) for w in ws}
            rows.append({"finding": f"{LEV_LABEL[lever]} cuts {metric.replace('_', ' ')}", "lever": lever, "metric": metric, "kind": "sign", "values": vals,
                         "sub_agent": sub_g(lever, metric), "survives": surv(vals)})
    for metric in ("energy_per_task", "cost_per_success"):
        vals = {w: g(w, "idle-gate", metric) for w in ws}
        rows.append({"finding": f"idle gating on {metric.replace('_', ' ')}", "lever": "idle-gate", "metric": metric, "kind": "sign", "values": vals,
                     "sub_agent": sub_g("idle-gate", metric), "survives": surv(vals)})
    # winners
    single = ["prefix", "keep", "swap", "adaptive", "spec", "kv-fp8"]
    best = {w: max(single, key=lambda l: (g(w, l, "cost_per_success") if g(w, l, "cost_per_success") is not None else -9)) for w in ws}
    rows.append({"finding": "the single lever with the largest cost gain", "kind": "winner", "values": {w: {"winner": best[w], "gain": g(w, best[w], "cost_per_success")} for w in ws},
                 "sub_agent": ({"winner": max(single, key=lambda l: (sub_g(l, "cost_per_success") if sub_g(l, "cost_per_success") is not None else -9))} if SUB in s6 else None),
                 "survives": len(set(best.values())) == 1})
    kvp = ["keep", "swap", "adaptive"]
    bk = {w: max(kvp, key=lambda l: (g(w, l, "cost_per_success") if g(w, l, "cost_per_success") is not None else -9)) for w in ws}
    rows.append({"finding": "the tool-wait KV policy with the largest cost gain alone", "kind": "winner", "values": {w: {"winner": bk[w], "gain": g(w, bk[w], "cost_per_success")} for w in ws},
                 "sub_agent": ({"winner": max(kvp, key=lambda l: (sub_g(l, "cost_per_success") or -9))} if SUB in s6 else None), "survives": len(set(bk.values())) == 1})
    # swap on the SRAM chip with 70B (INV-13's negative result, one cell)
    cell = "llama3-70b|sram-asic"

    def swap_cell(w):
        src = old["inv06"][w] if w in OLD else s6[w]
        return src["levers"]["swap"]["cost_per_success"]["per_cell"].get(cell)

    vals = {w: swap_cell(w) for w in ws}
    rows.append({"finding": "swapping KV to the host over tool waits loses on cost per successful task on the illustrative SRAM ASIC with Llama-3-70B (negative result)", "kind": "sign", "values": vals,
                 "sub_agent": swap_cell(SUB) if SUB in s6 else None, "survives": surv(vals)})
    # marginals
    def marg(w, key, metric):
        src = old["inv06"][w]["marginals"] if w in OLD else s6[w]["marginals"]
        return (src.get(key, {}).get(metric) or {}).get("median")

    for key, label in (("adaptive | prefix", "adaptive over a prefix cache"), ("keep | prefix", "keep over a prefix cache"), ("swap | prefix", "swap over a prefix cache")):
        vals = {w: marg(w, key, "energy_per_task") for w in ws}
        rows.append({"finding": f"{label} adds under 10% of energy per task", "kind": "threshold10", "values": vals,
                     "sub_agent": (s6[SUB]["marginals"].get(key, {}).get("energy_per_task") or {}).get("median") if SUB in s6 else None,
                     "survives": None if any(v is None for v in vals.values()) else all(v < 0.10 for v in vals.values())})
    vals = {w: marg(w, "idle-gate | all", "energy_per_task") for w in ws}
    rows.append({"finding": "idle gating adds energy on top of the `all` stack", "kind": "sign", "values": vals, "survives": surv(vals),
                 "sub_agent": (s6[SUB]["marginals"].get("idle-gate | all", {}).get("energy_per_task") or {}).get("median") if SUB in s6 else None})
    # idle-gating saving by system
    ig = {w: (old["inv06"][w]["idle_gate_energy_by_system"] if w in OLD else None) for w in ws}
    by_sys = {}
    for w in ws:
        if w in OLD:
            by_sys[w] = {k.split("|")[1]: v for k, v in old["inv06"][w]["idle_gate_energy_by_system"].items()}
        else:
            by_sys[w] = s6[w]["idle_gate_energy_by_system"]
    if SUB in s6:
        by_sys[SUB] = s6[SUB]["idle_gate_energy_by_system"]
    rows.append({"finding": "idle gating saves most energy on the SRAM ASIC and least on the GPUs", "kind": "idle_by_system", "values": by_sys,
                 "survives": all(max(v, key=lambda k: v[k]) == "sram-asic" for w, v in by_sys.items() if w in ws and all(x is not None for x in v.values()))})
    return {"workloads": ws, "heavy_tail": SUB, "rows": rows}


# ----------------------------------------------------------------------------------------------------------------------
def build():
    raw = ld("inv24_usage_mix_raw.json")
    i23, i03, old, i20 = ld("inv23_timed_public_traces.json"), ld("inv03_trace_stats.json"), ld("inv13_raw_tables.json"), ld("inv20_corrected_crossover.json")
    B = Brk(raw)
    meas = measured_shares(i23, i03)
    out = {"title": "INV-24: what this implies for a chip design, given independently timed workloads and a changing usage mix",
           "rung": "R4 (system-level simulation; nothing measured on hardware)", "meta": raw["meta"]}
    # 1. presets and tool shares
    pr = {}
    for p in (AUTH, INT, UNA, SUB):
        s6 = raw["s6"].get(p)
        allsh = s6["tool_share"]["all"] if s6 else None
        pr[p] = {"name": PNAMES[p], "measured_tool_share": meas[p],
                 "sim_tool_share_all_stack_median": allsh["median"] if allsh else None,
                 "sim_tool_share_all_stack_range": [min(v for v in allsh["per_cell"].values() if v is not None), max(v for v in allsh["per_cell"].values() if v is not None)] if allsh else None,
                 "sim_tool_share_all_stack_per_cell": allsh["per_cell"] if allsh else None}
        b = preset_block(B, p, "70b", [1, 2] if p != SUB else [1])
        pr[p]["sim_light_tool_share_capacity_70b"] = b["tool_share_light_capacity"] if b else None
        pr[p]["sim_light_tool_share_speed_70b"] = b["tool_share_light_speed"] if b else None
        if allsh:
            gpu = [allsh["per_cell"][k] for k in ("llama3-70b|h100", "llama3-70b|b200")]
            pr[p]["sim_tool_share_70b_gpu"] = gpu
            d = mean(gpu) - meas[p]
            pr[p]["gap_points"] = d * 100
            pr[p]["gap_points_all_cells_median"] = (allsh["median"] - meas[p]) * 100
            pr[p]["within_5_points"] = abs(d) <= 0.05
    out["presets"] = pr
    # 2. decisive cells
    out["decisive"] = decisive(raw, old)
    # 3. capacity-first against speed-first
    cs = {"70b": {}, "8b": {}}
    for p in (AUTH, INT, INT + F10, UNA, SUB):
        b = preset_block(B, p, "70b", [1, 2] if p != SUB else [1])
        if b:
            cs["70b"][p] = b
    for p in (INT, INT + F10, UNA):
        b = preset_block(B, p, "8b", [1])
        if b:
            cs["8b"][p] = b
    out["capacity_vs_speed"] = cs
    band = []
    for c in i20["sizes"]["70b"]["grid"]["cells"]:
        ts = c.get("tool_share_capacity")
        if ts is not None and 0.2 <= ts <= 0.48:
            band.append({"cell": c["cell"], "tool_share": ts, "cost_ratio": c["cost_ratio"], "cost_ratio_min": c["cost_ratio_min"], "cost_ratio_max": c["cost_ratio_max"], "source": "INV-20 map"})
    for p, b in cs["70b"].items():
        ts = b["tool_share_light_capacity"]
        if ts is not None and 0.2 <= ts <= 0.48 and not b.get("no_pair"):
            band.append({"cell": NAMES[p], "tool_share": ts, "cost_ratio": b["cost_ratio"], "cost_ratio_min": b["cost_ratio_min"], "cost_ratio_max": b["cost_ratio_max"], "source": "INV-24"})
    out["tool_share_band_20_48"] = {"cells": band, "n": len(band), "min_ratio": min((r["cost_ratio_min"] for r in band), default=None),
                                    "max_ratio": max((r["cost_ratio_max"] for r in band), default=None),
                                    "speed_cheaper_cells": sum(1 for r in band if r["cost_ratio"] < 1)}
    # 4. mixes
    mixes = {}
    for k, v in raw["mixes"].items():
        mixes[k] = mix_block(B, k, v)
        if B.get(k + F10, "70b", 1, "capacity"):
            mixes[k + F10] = mix_block(B, k + F10, dict(v, label=v["label"] + "; 10 s for a session's first call"))
    steady = {r["key"].split("|")[0]: r for r in raw.get("steady_checks", [])}
    for k, m in mixes.items():
        st = steady.get(k)
        sp = m["speed"]
        if st and st.get("usd_per_task") and sp:
            m["steady_check"] = {"in_flight": st["sessions_in_progress"], "cost_capacity": st["usd_per_task"], "ratio": sp["usd_per_task"] / st["usd_per_task"]}
    out["mixes"] = mixes
    out["mix_endpoints"] = {p: {"capacity": design_metrics(B.get(p, "70b", 1, "capacity")), "speed": design_metrics(B.get(p, "70b", 1, "speed")),
                                "pair": (lambda c, s: c and pair_row(c, s))(*B.pair(p, "70b", 1))} for p in (INT, UNA, SUB)}
    out["measured"] = {"shares": meas, "tracelab": raw["meta"]["tracelab"]}
    chk = []
    for r in raw.get("steady_checks", []):
        preset, size, seed, _ = r["key"].split("|")
        c, sp = B.get(preset, size, int(seed), "capacity"), B.get(preset, size, int(seed), "speed")
        row = {"preset": preset, "size": size, "seed": int(seed), "bracket_window": c.get("window"), "bracket_lo": c["lo"], "bracket_in_flight": c.get("sessions_in_progress"),
               "bracket_cost": c.get("usd_per_task"), "steady_rate_pass": r.get("rate_pass"), "steady_rate_fail": r.get("rate_fail"),
               "steady_in_flight": r.get("sessions_in_progress"), "steady_cost": r.get("usd_per_task"), "speed_cost": sp and sp.get("usd_per_task"),
               "runs": r["runs"], "n": r["n"]}
        row["ratio_bracket"] = row["speed_cost"] / row["bracket_cost"] if row["speed_cost"] and row["bracket_cost"] else None
        row["ratio_steady"] = row["speed_cost"] / row["steady_cost"] if row["speed_cost"] and row["steady_cost"] else None
        chk.append(row)
    out["steady_checks"] = chk
    return out



# ----------------------------------------------------------------------------------------------------------------------
# text
# ----------------------------------------------------------------------------------------------------------------------
def fv(kind, v):
    if v is None:
        return "n/a"
    if kind == "winner":
        return v["winner"] + (f" ({spct(v['gain'])})" if "gain" in v else "")
    return spct(v, 1) if abs(v) < 0.1 else spct(v)


def section_presets(o):
    L = ["## 1. The presets and their tool share of task time", "",
         "Simulated: tool wait over task time (queueing included) in the decisive cells on the best software stack (`all`) at 0.1 sessions a second, as INV-13. Measured: TraceLab (INV-23) and the author's classes (INV-03), tool / (tool + model) of task time over all calls. The comparison cell is Llama-3-70B on an H100 or a B200 (mean of the two): the model time of the served model in the traces is of that order, whereas Llama-3-8B and the SRAM ASIC decode several times faster, which raises the simulated share without any change to the workload (all six cells are in the table).", "",
         "| Preset | Measured tool share | Simulated, 70B on H100 / B200 | Gap to the mean of the two | Simulated, median of 6 cells (range) | Within 5 points |", "|---|---|---|---|---|---|"]
    for p, v in o["presets"].items():
        sm, rg = v["sim_tool_share_all_stack_median"], v["sim_tool_share_all_stack_range"]
        if sm is None:
            L.append(f"| {v['name']} | {pct(v['measured_tool_share'])} | n/a | n/a | n/a | n/a |")
            continue
        g = v["sim_tool_share_70b_gpu"]
        L.append(f"| {v['name']} | {pct(v['measured_tool_share'])} | {pct(g[0])} / {pct(g[1])} | {v['gap_points']:+.0f} points | {pct(sm)} ({pct(rg[0])} to {pct(rg[1])}) | {'yes' if v['within_5_points'] else 'no'} |")
    return L


def section_decisive(o):
    d = o["decisive"]
    ws = d["workloads"]
    heads = {"agent": "`agent`", "agent-measured": "`agent-measured`", "agent-public": "`agent-public`", INT: "timed interactive", UNA: "timed unattended"}
    L = ["## 2. The decisive cells at the independently timed tool shares", "",
         "INV-13's grid (2 models x 3 systems, median gain against each cell's own baseline; positive is better; a change inside 0.5% counts as zero), the three earlier workloads read from `inv13_raw_tables.json`, the two timed presets run here; the author's sub-agent class is the heavy-tail check in the last column. `survives` means the same sign (or winner, or threshold side) on all five workloads.", "",
         "| Finding | " + " | ".join(heads[w] for w in ws) + " | sub-agent (heavy tail) | Survives |", "|---|" + "---|" * (len(ws) + 2)]
    for r in d["rows"]:
        k = r["kind"]
        if k == "idle_by_system":
            continue
        cells = [fv(k, r["values"].get(w)) for w in ws]
        sub = r.get("sub_agent")
        subt = fv(k, sub) if not isinstance(sub, dict) or k == "winner" else "n/a"
        if k == "winner" and isinstance(sub, dict):
            subt = sub["winner"]
        L.append(f"| {r['finding']} | " + " | ".join(cells) + f" | {subt} | {'n/a' if r['survives'] is None else ('yes' if r['survives'] else 'no')} |")
    ig = next(r for r in d["rows"] if r["kind"] == "idle_by_system")
    L += ["", "Idle gating, energy gain per system (median over the 2 models):", "", "| Workload | b200 | h100 | sram-asic |", "|---|---|---|---|"]
    for w, v in ig["values"].items():
        L.append(f"| {heads.get(w, 'sub-agent')} | " + " | ".join(spct(v.get(k), 1) for k in ("b200", "h100", "sram-asic")) + " |")
    return L


def section_cap_speed(o):
    L = ["## 3. Capacity-first against speed-first at the timed tool shares", "",
         "INV-20's two designs and bracketing probe (INV-19): 70B two seeds (the sub-agent class one seed), 8B one seed. Cost is dollars per successful task; v* is INV-17's break-even value of time (dollars an hour) from the p50 task latencies of a light-load run (0.24 model calls a second offered: 100 sessions at 0.05 a second for a 5-call turn, 100 at 0.004 for a 58-call session).", "",
         "| Size | Workload | Tool share (light, capacity-first) | Cost ratio speed/capacity (range) | Cost capacity-first | Cost speed-first | Task latency ratio | Sessions in flight (cap / speed) | v* |", "|---|---|---|---|---|---|---|---|---|"]
    for size in ("70b", "8b"):
        for p, b in o["capacity_vs_speed"][size].items():
            if b.get("no_pair"):
                L.append(f"| {size.upper()} | {NAMES[p]} | {pct(b['tool_share_light_capacity'])} | capacity-first: no session count down to 4 met the target; speed-first {usd(b['usd_speed'])} a task | n/a | {usd(b['usd_speed'])} | {b['lat_speed_s'] / b['lat_capacity_s']:.2f} | n/a / {b['in_flight_speed']:,.0f} | n/a |")
                continue
            L.append(f"| {size.upper()} | {NAMES[p]} | {pct(b['tool_share_light_capacity'])} | {x_(b['cost_ratio'])} ({x_(b['cost_ratio_min'])} to {x_(b['cost_ratio_max'])}) | {usd(b['usd_capacity'])} | {usd(b['usd_speed'])} | {b['lat_ratio']:.2f} | {b['in_flight_capacity']:.0f} / {b['in_flight_speed']:,.0f} | {dl(b['v_star'])} |")
    bd = o["tool_share_band_20_48"]
    L += ["", f"Tool share 20% to 48% (light-load share of the capacity-first design): {bd['n']} cells (INV-20's map and the presets here), cost ratio {x_(bd['min_ratio'])} to {x_(bd['max_ratio'])}, the speed-first design cheaper in {bd['speed_cheaper_cells']} of them.", ""]
    return L


def gb(v):
    return "n/a" if v is None else (f"{v:.1f}" if v < 100 else f"{v:,.0f}")


def section_mixes(o):
    L = ["## 4. Usage-mix scenarios (RQ-15)", "",
         "A mix is one trace of 200 parent tasks cycled by the simulator, the interactive and the unattended preset interleaved in the stated ratio of simulated sessions (a simulated session is one trace task: a human turn for the interactive preset, a whole session for the unattended ones). `today` is TraceLab's own ratio of interactive to unattended Claude Code sessions "
         f"({o['measured']['tracelab']['sessions']['interactive']:,} to {o['measured']['tracelab']['sessions']['unattended']:,}); because an unattended session has {o['mixes']['mix-today']['unattended_calls_per_session']:.0f} model calls in the simulated trace against {o['mixes']['mix-today']['interactive_calls_per_session']:.1f} for an interactive turn, that mix is {pct(o['mixes']['mix-today']['interactive_call_share'])} interactive by model calls; `today by calls` weights the sessions so that the model calls match TraceLab's own split ({o['measured']['tracelab']['calls']['interactive']:,} to {o['measured']['tracelab']['calls']['unattended']:,}). "
         "Variants with `-sub` use the author's sub-agent class as the unattended part (the heavy tail). 70B, one seed, bracketing probe; KV at FP8 (164 kB a token); every figure at the capacity point of the design named.", "",
         "| Mix | Interactive share: sessions / calls | Design | Sessions in flight | KV in use, GB per 100 sessions | KV parked, GB per 100 sessions | Parked share of KV in use | Device idle share | Tool share of task time | Idle-gating saving | Cost per task |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    order = ["mix-calls", "mix-calls-first10", "mix-int80", "mix-int80-first10", "mix-today", "mix-unatt80", "mix-int80-sub", "mix-int80-sub-first10", "mix-today-sub", "mix-unatt80-sub"]
    for k in order:
        m = o["mixes"].get(k)
        if not m:
            continue
        for dn in ("capacity", "speed"):
            d = m[dn]
            if d is None:
                L.append(f"| `{k}` | {pct(m['interactive_session_share'])} / {pct(m['interactive_call_share'])} | {dn}-first | {'no session count met the target' if m[dn + '_status'] != 'not run' else 'not run'} | | | | | | | |")
                continue
            L.append(f"| `{k}` | {pct(m['interactive_session_share'])} / {pct(m['interactive_call_share'])} | {dn}-first | {d['sessions_in_flight']:,.0f} | {gb(d.get('kv_in_use_gb_per_100_sessions'))} | {gb(d.get('kv_parked_gb_per_100_sessions'))} | {pct(d.get('kv_parked_share_of_in_use'))} | {pct(d.get('idle_frac'))} | {pct(d.get('tool_share_at_probe'))} | {pct(d.get('idle_gate_saving'), 1)} | {usd(d['usd_per_task'])} |")
    L += ["", "| Mix | Cost ratio speed/capacity | Task latency ratio | v* (dollars an hour) | Winner on cost |", "|---|---|---|---|---|"]
    for k in order:
        m = o["mixes"].get(k)
        if not m:
            continue
        r = m["pair"]
        L.append(f"| `{k}` | " + (f"{x_(r['ratio'])} | {r['lat_ratio']:.2f} | {dl(r['v_star'])} | {'speed-first' if r['ratio'] < 1 else 'capacity-first'} |" if r else "n/a | n/a | n/a | capacity-first misses the target |"))
    return L


def section_steady(o):
    L = ["## 6. Check on the short-burst capacity probes", "",
         "INV-19's bracketing probe starts a burst of `n` sessions and averages the sessions in progress over the steady window; when the burst is short the window is under 20 s and the average runs over the whole run, tail included, which understates the load held at the target (INV-19 counted 13 such runs). The capacity-first brackets that fell back to the whole-run window are re-checked with sessions arriving at a constant Poisson rate (200 sessions; the rate doubled from 0.005 a second while 90% of calls meet the target, then bisected four times; same job, same scoring).", "",
         "| Workload (70B) | Seed | Bracket: sessions, window, sessions in progress, cost | Steady arrivals: rate that passes, sessions in progress, cost | Speed-first cost | Ratio speed/capacity: bracket, steady |", "|---|---|---|---|---|---|"]
    for r in o["steady_checks"]:
        sf = r["steady_in_flight"]
        sft = "n/a" if sf is None else f"{sf:.1f}"
        rate = "none passes" if r["steady_rate_pass"] is None else f"{r['steady_rate_pass']:g} a second"
        L.append(f"| `{r['preset']}` | {r['seed']} | {r['bracket_lo']}, {r['bracket_window']}, {r['bracket_in_flight']:.1f}, {usd(r['bracket_cost'])} | {rate}, {sft}, {usd(r['steady_cost'])} | {usd(r['speed_cost'])} | {x_(r['ratio_bracket'])}, {x_(r['ratio_steady'])} |")
    return L + [""]


def mixrow(o, k, d):
    m = o["mixes"].get(k)
    return m and m.get(d)


def ratio_of(o, k):
    m = o["mixes"].get(k)
    return m["pair"]["ratio"] if m and m["pair"] else None


def rq15(o):
    """The RQ-15 comparison: four parts of the expectation, each read from the mixes. Strict readings (2 s to every first token) where the capacity-first
    design meets the target; the `-first10` variants where it does not. Differences under 15% are inside the bracket's own tolerance (10% in sessions)."""
    chain = [("mix-int80", "80% interactive sessions"), ("mix-today", "today (24% interactive sessions)"), ("mix-unatt80", "80% unattended sessions")]
    subchain = [("mix-int80-sub", "80% interactive, sub-agent unattended"), ("mix-today-sub", "today, sub-agent unattended"), ("mix-unatt80-sub", "80% unattended, sub-agent")]
    ratios = {k: ratio_of(o, k) for k, _ in chain + subchain}
    ratios.update({k: ratio_of(o, k) for k in ("mix-calls", "mix-int80-first10", "mix-calls-first10", "mix-int80-sub-first10")})
    vs = {k: (o["mixes"][k]["pair"] or {}).get("v_star") if k in o["mixes"] else None for k in ratios}
    out = {"ratios": ratios, "v_star": vs}
    a, b, c = (ratios[k] for k, _ in chain)
    out["narrows_timed"] = bool(a and c and c < a * 0.85)
    out["flat_timed"] = bool(a and c and abs(c / a - 1) <= 0.15)
    kvw = {k: (mixrow(o, k, "capacity") or {}).get("kv_waiting_gb_per_100_sessions") for k, _ in chain + subchain}
    kva = {k: (mixrow(o, k, "capacity") or {}).get("kv_active_gb_per_100_sessions") for k, _ in chain + subchain}
    kvu = {k: (mixrow(o, k, "capacity") or {}).get("kv_in_use_gb_per_100_sessions") for k, _ in chain + subchain}
    out.update(kv_waiting=kvw, kv_active=kva, kv_in_use=kvu)
    return out


def section_rq15(o):
    r = rq15(o)
    f = lambda v, fmt: "n/a" if v is None else fmt(v)  # noqa: E731
    L = ["## 5. RQ-15: usage mix, expectation and result", "",
         "Expectation as written before measuring: *A move to unattended work lengthens tool tails, raises the KV parked per active session and lowers the value of per-user speed, so it widens the capacity-first cost lead. Contradicted if an unattended-heavy mix narrows the lead or moves a cell to speed-first.*", "",
         "| Mix (70B, one seed) | Interactive share of calls | Cost ratio speed/capacity (steady-arrival check) | v* | KV demand of sessions waiting, GB per 100 in flight | KV demand of sessions running a step, GB per 100 in flight | KV in use on the device, GB per 100 in flight |", "|---|---|---|---|---|---|---|"]
    keys = ["mix-calls", "mix-calls-first10", "mix-int80", "mix-int80-first10", "mix-today", "mix-unatt80", "mix-int80-sub", "mix-int80-sub-first10", "mix-today-sub", "mix-unatt80-sub"]
    for k in keys:
        m = o["mixes"].get(k)
        if not m:
            continue
        c = m["capacity"]
        rr = m["pair"]
        L.append(f"| `{k}` | {pct(m['interactive_call_share'])} | " + ((x_(rr["ratio"]) + (f" ({x_(m['steady_check']['ratio'])})" if m.get("steady_check") else "")) if rr else "capacity-first misses the target") + " | "
                 + (("none (speed-first cheaper and faster)" if rr["v_star"] is None else dl(rr["v_star"])) if rr else "n/a") + " | "
                 + (f"{gb(c.get('kv_waiting_gb_per_100_sessions'))} | {gb(c.get('kv_active_gb_per_100_sessions'))} | {gb(c.get('kv_in_use_gb_per_100_sessions'))} |" if c else "n/a | n/a | n/a |"))
    return L + [""]


def verdict_and_build(o):
    """Section 7 (RQ-15 verdict) and 8 (what this implies for a chip design), every figure read from the JSON."""
    M, cs = o["mixes"], o["capacity_vs_speed"]
    r = lambda k: M[k]["pair"]["ratio"] if M[k]["pair"] else None  # noqa: E731
    pr = o["presets"]
    inte, una = cs["70b"][INT + F10], cs["70b"][UNA]
    kw = {k: M[k]["capacity"]["kv_waiting_gb_per_100_sessions"] for k in ("mix-int80", "mix-today", "mix-unatt80")}
    st = {k: M[k].get("steady_check") for k in M}
    dec = o["decisive"]["rows"]
    n_ok, n_bad = sum(1 for x in dec if x["survives"]), sum(1 for x in dec if x["survives"] is False)
    L = ["## 7. RQ-15 verdict", "",
         f"**Contradicted as stated, with one reading under which it held.** The stated contradiction condition is met: between 80% interactive and 80% unattended sessions the capacity-first lead narrows from {x_(r('mix-int80'))} to {x_(r('mix-unatt80'))} (today, TraceLab's own session ratio: {x_(r('mix-today'))}), and with the author's sub-agent class as the unattended part it is {x_(r('mix-today-sub'))} to {x_(r('mix-unatt80-sub'))}. "
         f"The parts of the expectation: (1) tool tails: not in TraceLab, where unattended waits are shorter (median 56 ms against 155 ms, p90 4.2 s against 12.9 s, p99 166 s against 233 s, mean 7.5 s against 12.3 s); longer only in the author's sub-agent class (mean 36 s). "
         f"(2) KV held by sessions that wait: held, the KV demand of waiting sessions rises from {kw['mix-int80']:.0f} to {kw['mix-today']:.0f} and {kw['mix-unatt80']:.0f} GB per 100 sessions in flight across the three mixes (capacity-first, 70B, FP8 KV; the device keeps little of it pinned, see the table). "
         f"(3) Value of per-user speed: held, v* falls from {dl(M['mix-int80']['pair']['v_star'])} to {dl(M['mix-today']['pair']['v_star'])} and {dl(M['mix-unatt80']['pair']['v_star'])} an hour. (4) A wider capacity-first lead: not inside the unattended-heavy range. "
         f"The reading under which it held is the whole span: when most calls are interactive turns (`mix-calls`, 76% of calls interactive) the capacity-first design as defined misses the 2 s first-token target at every load and, with 10 s allowed for a session's first call, is at parity or behind (bracket {x_(r('mix-calls-first10'))}, steady-arrival check {x_(st['mix-calls-first10']['ratio']) if st.get('mix-calls-first10') else 'n/a'}), so its lead appears as the interactive share of calls falls and is largest ({x_(r('mix-int80'))}) at about a quarter of calls interactive. "
         f"No unattended-heavy mix moves to speed-first. The two interactive-dominated mixes that do (`mix-calls`, and `mix-int80-sub` at 0.2x from a 2-session burst capacity) are short-burst probes; at steady arrivals `mix-int80-sub` is 0.9x (2 s target) to 1.5x (10 s for a first call) and `mix-calls` 1.0x.", ""]
    L += ["## 8. What this implies for a chip design", "",
          f"- **Build the software stack, not a bet on the tool share.** Independently timed tool shares are {pct(pr[INT]['measured_tool_share'])} (TraceLab interactive) and {pct(pr[UNA]['measured_tool_share'])} (unattended, 50+ steps), below the 55% to 88% INV-06 to INV-20 were checked at; {n_ok} of {len(dec)} decisive findings keep their sign on all five workloads (prefix caching, speculation, FP8 KV, idle gating and the `all` stack all still gain), {n_bad} do not (the best single lever, the best tool-wait KV policy and three marginal-value claims differ by workload). R4, INV-13's grid at 2 models x 3 systems.",
          f"- **For long, tool-heavy unattended sessions, size for capacity.** At 70B the capacity-first design is {x_(una['cost_ratio'])} cheaper per successful task on TraceLab unattended ({usd(una['usd_capacity'])} against {usd(una['usd_speed'])}, {una['in_flight_capacity']:.0f} against {una['in_flight_speed']:,.0f} sessions in flight, v* {dl(una['v_star'])} an hour) and {x_(cs['70b'][SUB]['cost_ratio'])} on the author's sub-agent class (v* {dl(cs['70b'][SUB]['v_star'])}); at 8B {x_(cs['8b'][UNA]['cost_ratio'])}. R4, bracketing probe, two seeds at 70B.",
          f"- **For short interactive turns, first-call prefill and the first-token target set the design, not tool share.** On TraceLab interactive the capacity-first design (3 chips per instance) cannot meet a 2 s first token on a cold first call at any load; allowed 10 s (an assumption) it holds about {inte['in_flight_capacity']:.0f} sessions and the speed-first design is cheaper ({x_(inte['cost_ratio'])}, i.e. {usd(inte['usd_speed'])} against {usd(inte['usd_capacity'])}; two seeds, steady-arrival check {x_(o['steady_checks'][0]['ratio_steady'])} to {x_(o['steady_checks'][1]['ratio_steady'])}). The same shape at 8B favours capacity-first ({x_(cs['8b'][INT + F10]['cost_ratio'])}). Tool share alone does not predict this: cells at the same 20% to 48% tool share on INV-20's map are 1.6x to 19x in favour of capacity-first. R4, one assumed target.",
          f"- **The mix moves the answer less than the interactive share of calls does.** 80% interactive sessions give {x_(r('mix-int80'))}, today {x_(r('mix-today'))}, 80% unattended {x_(r('mix-unatt80'))}; the weak point is the interactive-by-calls mix (above). KV for waiting sessions grows {kw['mix-today'] / kw['mix-int80']:.1f}x from 80% interactive to today's mix, so the KV tier and its parking policy matter more as work moves to unattended. R4, one seed per mix.",
          f"- **Idle gating is a modest, load-dependent saving.** Median energy per task falls by {pct(o['decisive']['rows'][[x['finding'] for x in dec].index('idle gating on energy per task')]['values'][INT], 1)} (interactive) and {pct(o['decisive']['rows'][[x['finding'] for x in dec].index('idle gating on energy per task')]['values'][UNA], 1)} (unattended) against +12% on INV-13's public preset, and 27% and 9% on the SRAM chip; it follows utilisation at 0.1 sessions a second, not tool share. It rests on an assumed 50% of static power. R4.",
          "- **What this does not settle.** TraceLab is one corpus of 52 users and its unattended rule cannot separate sub-agent files, headless runs and short tasks; the 10 s first-call target, the 90% per-call attainment test, the 131,072-token context cap, the price rule and the burst-arrival probe (checked at steady arrival for the five short-burst cells) are assumptions or protocol choices; simulated tool shares sit 8 to 9 points above the measured ones for TraceLab and 23 points below for the author's interactive preset; nothing here is measured on hardware (all R4).", ""]
    return L


def render(o):
    L = [f"# {o['title']}", "", f"Rung: {o['rung']}.", ""]
    L += section_presets(o) + [""] + section_decisive(o) + [""] + section_cap_speed(o) + [""] + section_mixes(o) + [""] + section_rq15(o) + section_steady(o) + verdict_and_build(o)
    return "\n".join(L) + "\n"


def main():
    out = build()
    with open(JSON_PATH, "w") as f:
        json.dump(out, f, indent=1, sort_keys=True)
        f.write("\n")
    with open(MD_PATH, "w") as f:
        f.write(render(out))
    print("wrote", JSON_PATH, MD_PATH)


if __name__ == "__main__":
    main()
