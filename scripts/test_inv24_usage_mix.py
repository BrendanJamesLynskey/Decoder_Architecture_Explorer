#!/usr/bin/env python3
"""Test for scripts/inv24_usage_mix.py: the arithmetic on synthetic brackets, then the generated JSON against its input.

    python3 scripts/test_inv24_usage_mix.py
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import inv24_usage_mix as m

RES = os.path.join(HERE, "..", "results", "investigation")


def brk(preset, size, seed, design, usd, lat, flight, extra=None, status="bracketed"):
    return {"key": f"{preset}|{size}|{seed}|{design}", "preset": preset, "size": size, "seed": seed, "design": design, "status": status, "lo": 10, "hi": 11,
            "usd_per_task": usd, "light_latency_p50_s": lat, "sessions_in_progress": flight, "light_tool_share": 0.4, "busy_frac": 0.9, "devices": 6,
            "tool_share_at_probe": 0.5, "extra24": extra}


def main():
    # pair_row: ratio, latency ratio, v* = extra dollars per hour saved; a faster and cheaper design has no break-even
    c, s = brk("p", "70b", 1, "capacity", 0.10, 100.0, 20), brk("p", "70b", 1, "speed", 0.30, 64.0, 800)
    r = m.pair_row(c, s)
    assert abs(r["ratio"] - 3.0) < 1e-12 and abs(r["lat_ratio"] - 0.64) < 1e-12
    assert abs(r["v_star"] - 0.20 / (36.0 / 3600)) < 1e-9 and not r["dominates"]
    r2 = m.pair_row(brk("p", "70b", 1, "capacity", 0.10, 100.0, 20), brk("p", "70b", 1, "speed", 0.08, 64.0, 800))
    assert r2["dominates"] and r2["v_star"] is None
    assert m.pair_row(brk("p", "70b", 1, "capacity", None, 100.0, 20, status="no-pass"), s) is None
    # preset_block: geometric mean over seeds
    B = m.Brk({"brackets": [brk("p", "70b", 1, "capacity", 0.10, 100.0, 20), brk("p", "70b", 1, "speed", 0.20, 50.0, 800),
                            brk("p", "70b", 2, "capacity", 0.10, 100.0, 20), brk("p", "70b", 2, "speed", 0.40, 50.0, 800)]})
    pb = m.preset_block(B, "p", "70b", [1, 2])
    assert abs(pb["cost_ratio"] - (2.0 * 4.0) ** 0.5) < 1e-12 and pb["cost_ratio_min"] == 2.0 and pb["cost_ratio_max"] == 4.0 and pb["winner_cost"] == "capacity-first"
    # design_metrics: KV per 100 sessions, idle-gating saving from the static and dynamic energy
    ex = {"kv_total_gb": 236.0, "kv_in_use_gb_window": 100.0, "kv_parked_gb_busy_mean": 4.0, "kv_bytes_per_token": 163840.0, "idle_frac": 0.1,
          "static_j_gate0": 600.0, "static_j_gate50": 570.0, "dynamic_j": 1400.0}
    d = m.design_metrics(brk("p", "70b", 1, "capacity", 0.10, 100.0, 20, ex))
    assert abs(d["kv_in_use_gb_per_100_sessions"] - 500.0) < 1e-9 and abs(d["kv_parked_gb_per_100_sessions"] - 20.0) < 1e-9
    assert abs(d["idle_gate_saving"] - 30.0 / 2000.0) < 1e-12 and abs(d["kv_parked_share_of_in_use"] - 0.04) < 1e-12
    assert m.design_metrics(brk("p", "70b", 1, "capacity", None, 1.0, 0, status="no-pass")) is None
    # sign rule: inside half a percent counts as zero
    assert m.sgn(0.004) == 0 and m.sgn(-0.004) == 0 and m.sgn(0.006) == 1 and m.sgn(-0.1) == -1 and m.sgn(None) is None
    # the generated files are what the generator makes from the raw file today
    out = json.load(open(os.path.join(RES, "inv24_usage_mix.json")))
    again = m.build()
    assert json.dumps(out, sort_keys=True) == json.dumps(again, sort_keys=True), "inv24_usage_mix.json differs from a fresh build"
    assert open(os.path.join(RES, "inv24_usage_mix.md")).read() == m.render(again), "inv24_usage_mix.md differs from a fresh render"
    # every mix reports both designs or says that one did not pass
    for k, mx in out["mixes"].items():
        assert mx["pair"] is not None or mx["capacity"] is None or mx["speed"] is None, k
    # the tool-share comparison states the gap it prints
    for p, v in out["presets"].items():
        if "gap_points" in v:
            assert abs(v["gap_points"] - (sum(v["sim_tool_share_70b_gpu"]) / 2 - v["measured_tool_share"]) * 100) < 1e-9
    print("test_inv24_usage_mix: ok")


if __name__ == "__main__":
    main()
