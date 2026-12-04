"""Tests of the INV-07 device-calibration suite. No GPU, no torch, no vLLM: a synthetic backend draws from KNOWN curves plus
noise (synth.py); fit.py must recover them. Nothing here is a measurement. Run: python3 -m pytest scripts/device_bench -q"""
import copy
import json
import os
import subprocess
import sys
import zipfile

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bench  # noqa: E402
import device_common as common  # noqa: E402
import fit  # noqa: E402
import synth  # noqa: E402

SIM = fit.find_sim(None)


@pytest.fixture(scope="module")
def zip_full(tmp_path_factory):
    return synth.make_zip(str(tmp_path_factory.mktemp("full")), "full", seed=0, noise=0.02)


@pytest.fixture(scope="module")
def fitted(zip_full):
    env, recs = fit.load_zip(zip_full)
    return fit.run_fit(env, recs, env["peaks"], "h100", 0, 0.2, "saturating", "synthetic.zip", SIM)


# ------------------------------------------------------------------------------------------------ plan and arguments
def test_plan_covers_the_stated_shapes():
    pts = common.plan_points("full")
    ms = {p["params"]["m"] for p in pts if p["bench"] == "matmul"}
    assert min(ms) == 1 and max(ms) == 8192                        # decode and prefill shapes
    assert {p["params"]["dtype"] for p in pts if p["bench"] == "matmul"} == {"bf16", "fp8"}
    assert {p["params"]["pattern"] for p in pts if p["bench"] == "membw_gather"} == {"random", "sequential"}
    assert {p["params"]["block_bytes"] for p in pts if p["bench"] == "membw_gather"} == {64 * 1024}   # 16 tokens, Llama-3.1-8B, one layer
    host = [p["params"] for p in pts if p["bench"] == "host_copy"]
    assert {(h["direction"], h["pinned"]) for h in host} == set(common.HOST_DIRS)
    assert min(h["bytes"] for h in host) <= 2 ** 16 and max(h["bytes"] for h in host) >= 2 ** 30
    eng = common.engine_points("full")
    assert min(p["params"]["batch"] for p in eng) == 1 and max(p["params"]["batch"] for p in eng) == 256
    assert all(p["params"]["batch"] * p["params"]["ctx"] <= common.ENGINE_TOKEN_CAP for p in eng)


def test_full_estimate_is_the_stated_60_to_75_minutes_and_quick_is_short():
    assert 60.0 <= common.plan_summary("full")[1] <= 75.0
    assert common.plan_summary("quick")[1] < 12.0
    assert common.MODES["full"]["idle_s"] == 60.0                  # idle at 60 s with nothing loaded


def test_argument_parsing_quick_and_full():
    q, f = bench.parse_args(["--quick"]), bench.parse_args(["--full", "--out", "x", "--gpu", "1", "--hz", "10", "--skip", "engine"])
    assert (q.mode, f.mode) == ("quick", "full") and f.out == "x" and f.gpu == 1 and f.hz == 10.0 and f.skip == ["engine"]
    assert q.hz == 20.0 and q.tiny_model and not q.plan and not q.allow_mig
    assert bench.parse_args(["--plan", "--full"]).plan
    with pytest.raises(SystemExit):
        bench.parse_args([])                                       # one of --quick / --full is required
    with pytest.raises(SystemExit):
        bench.parse_args(["--quick", "--full"])
    with pytest.raises(SystemExit):
        bench.parse_args(["--quick", "--hz", "50"])               # 10 to 20 Hz


def test_plan_command_starts_nothing(capsys):
    assert bench.main(["--plan", "--full"]) == 0
    out = capsys.readouterr().out
    assert "planning estimate" in out and "total" in out and "matmul" in out


# ------------------------------------------------------------------------------------------------ the zip
def test_zip_has_the_documented_format_and_flags_synthetic(zip_full):
    with zipfile.ZipFile(zip_full) as z:
        assert set(z.namelist()) == {"env.json", "points.jsonl"}
    env, recs = fit.load_zip(zip_full)
    assert env["schema"] == "device_bench_v1" and env["synthetic"] is True and env["name"].startswith("SYNTHETIC")
    assert {"bench", "params", "rep", "time_s", "iters", "bytes", "flops", "power_w", "energy_j"} <= set(recs[0])
    assert {r["bench"] for r in recs} == {"membw_stream", "membw_gather", "matmul", "attn_decode", "attn_prefill", "host_copy",
                                          "power_idle", "power_util", "engine_step"}
    # fp8 at M < 16 cannot run (torch._scaled_mm): recorded as skipped, not dropped silently
    assert any("scaled_mm" in s["reason"] for s in env["skipped"])
    reps = [r for r in recs if r["bench"] == "matmul" and r["params"] == {"m": 64, "n": 4096, "k": 4096, "dtype": "bf16"}]
    assert len(reps) == common.MODES["full"]["repeats"]


def test_quick_mode_runs_end_to_end_and_fits(tmp_path):
    z = synth.make_zip(str(tmp_path), "quick", seed=1)
    env, recs = fit.load_zip(z)
    out = fit.run_fit(env, recs, env["peaks"], "h100", 0, 0.2, "saturating", "q.zip", None)
    assert out["curves"]["matmul_bf16"]["quality"]["holdout"]["mape"] < 0.1
    assert out["fit"]["synthetic"] is True and out["engine_check"]["status"].startswith("not run")


# ------------------------------------------------------------------------------------------------ fit recovers the curves
def _close(a, b, tol):
    return abs(a - b) <= tol * abs(b)


def test_fit_recovers_the_known_curves(fitted):
    """The fitted curve against the true one over the measured range (a parameter far outside the data, such as the N K scale of
    a matmul whose smallest shape is already well above it, is not identifiable and is not compared)."""
    grids = {"mem_stream": [(2.0 ** k,) for k in range(13, 34)], "mem_gather": [(2.0 ** k * 65536 * 2,) for k in range(0, 15)],
             "host_h2d_pinned": [(2.0 ** k,) for k in range(16, 31)], "host_d2h_pageable": [(2.0 ** k,) for k in range(16, 31)],
             "matmul_bf16": [(m, nk) for m in common.M_GRID for nk in (1024 * 1024, 4096 * 4096, 28672 * 8192)],
             "matmul_fp8": [(m, nk) for m in common.M_GRID[4:] for nk in (4096 * 4096, 8192 * 8192)],
             "attn_decode": [(c, b) for c in (128, 2048, 32768) for b in (1, 16, 256)],
             "attn_prefill": [(s, b) for s in (128, 2048, 32768) for b in (1, 4)]}
    for name, grid in grids.items():
        got, true = fitted["curves"][name], synth.TRUE[name]
        assert got["form"] == true["form"]
        worst = max(abs(common.eval_curve(got, *g) - common.eval_curve(true, *g)) / common.eval_curve(true, *g) for g in grid)
        assert worst < 0.06, (name, worst)
    for name in ("mem_stream", "host_h2d_pinned"):                  # one-dimensional curves: the parameters themselves
        for k, v in synth.TRUE[name]["params"].items():
            assert _close(fitted["curves"][name]["params"][k], v, 0.06), (name, k)


def test_held_out_error_is_small_and_reported(fitted):
    for name, c in fitted["curves"].items():
        ho = c["quality"]["holdout"]
        assert ho["n"] >= 1 and ho["mape"] < 0.05, (name, ho)       # 2% noise: curve error well under 5%
        assert c["quality"]["train"]["r2"] > 0.98
    assert fitted["power"]["quality"]["holdout"]["mape"] < 0.03


def test_holdout_is_about_20_percent_stratified_and_reproducible(zip_full):
    env, recs = fit.load_zip(zip_full)
    ds = fit.datasets(fit.median_points(recs), env["peaks"])
    s1 = fit.split({k: len(v) for k, v in ds.items()}, 0, 0.2)
    assert s1 == fit.split({k: len(v) for k, v in ds.items()}, 0, 0.2)          # a recorded seed reproduces it
    assert s1 != fit.split({k: len(v) for k, v in ds.items()}, 1, 0.2)
    for name, idx in s1.items():
        n = len(ds[name])
        assert len(idx) >= 1 and abs(len(idx) - 0.2 * n) <= 1, (name, len(idx), n)     # every benchmark is represented
    out = fit.run_fit(env, recs, env["peaks"], "h100", 0, 0.2, "saturating", "z", None)
    assert out["fit"]["seed"] == 0 and out["fit"]["holdout_fraction"] == 0.2
    assert out["fit"]["n_holdout"] == sum(len(v) for v in s1.values())
    assert set(out["holdout"]["points"]) == set(out["curves"])


def test_power_idle_and_overhead_are_recovered(fitted):
    p = fitted["power"]
    assert _close(p["idle_w"], synth.TRUE_POWER["idle_w"], 0.03) and p["loaded_idle_source"] == "engine_loaded"
    assert _close(p["loaded_idle_w"], synth.TRUE_POWER["engine_idle_w"], 0.03)
    assert _close(p["pj_per_flop"], synth.TRUE_POWER["pj_per_flop"], 0.08) and _close(p["pj_per_byte"], synth.TRUE_POWER["pj_per_byte"], 0.08)
    assert p["n_windows_at_board_limit_excluded"] > 0              # fp8 matmul at the synthetic board limit is left out
    assert _close(fitted["overhead"]["step_s"], synth.TRUE_OVERHEAD_S, 0.12)


def test_pwl_form_is_available_and_reports_the_other_form(zip_full):
    env, recs = fit.load_zip(zip_full)
    out = fit.run_fit(env, recs, env["peaks"], "h100", 0, 0.2, "pwl", "z", None)
    c = out["curves"]["mem_stream"]
    assert c["form"] == "pwl" and len(c["params"]["x"]) == len(c["params"]["y"]) > 10
    assert c["quality"]["holdout_other_form"]["form"] == "saturating"
    assert out["curves"]["matmul_bf16"]["form"] == "sat2"           # 2-D curves are always the product form


def test_missing_parts_are_refused_not_guessed(tmp_path):
    env, recs = fit.load_zip(synth.make_zip(str(tmp_path), "quick"))
    no_idle = [r for r in recs if r["bench"] != "power_idle"]
    with pytest.raises(SystemExit, match="idle"):
        fit.run_fit(env, no_idle, env["peaks"], "h100", 0, 0.2, "saturating", "z", None)
    no_oh = [r for r in recs if r["params"].get("role") != "overhead"]
    with pytest.raises(SystemExit, match="overhead"):
        fit.run_fit(env, no_oh, env["peaks"], "h100", 0, 0.2, "saturating", "z", None)


# ------------------------------------------------------------------------------------------------ files and the simulator
def test_main_writes_json_and_md_and_the_simulator_reads_it(zip_full, tmp_path):
    out = str(tmp_path)
    assert fit.main([zip_full, "--peaks", "flops=989e12,bw=3.35e12,mem=80e9,tdp=700,fp8=2", "--out-dir", out, "--name", "synthetic"]) == 0
    j = json.load(open(os.path.join(out, "inv07_device_synthetic.json")))
    assert j["schema"] == "device_fit_v1" and j["fit"]["synthetic"] and j["preset"] == "h100"
    md = open(os.path.join(out, "inv07_device_synthetic.md")).read()
    assert "SYNTHETIC DATA" in md and "Held-out MAPE" in md and "## Power" in md
    if SIM is None:
        pytest.skip("simulator checkout not found")
    # the simulator loads the file and prices a decode step with it
    q = [{"model": "llama3-8b", "batch": 8, "ctx": 2048}]
    qp = os.path.join(out, "q.json")
    json.dump(q, open(qp, "w"))
    try:
        pred = fit.sim_cmd(SIM, "predict", os.path.join(out, "inv07_device_synthetic.json"), qp)
    except RuntimeError as e:
        pytest.skip("simulator without the fitted model: %s" % e)
    assert _close(pred[0], synth.true_engine_step(8, 2048), 0.05)


def test_engine_check_against_the_simulator(fitted):
    ec = fitted["engine_check"]
    if ec["status"] != "ok":
        pytest.skip(ec["status"])
    assert ec["n"] == len(common.engine_points("full")) and ec["mape"] < 0.05


def test_check_mode_accepts_a_repeat_and_flags_a_changed_device(zip_full, fitted, tmp_path, monkeypatch):
    env, recs = fit.load_zip(zip_full)
    same = fit.check(fitted, env, recs, env["peaks"], None)
    assert not same["refit_needed"] and all(r["new_mape"] < 0.06 for r in same["curves"])
    # a device whose matmul efficiency is 40% lower: the confirmation must miss
    t = copy.deepcopy(synth.TRUE)
    t["matmul_bf16"]["params"]["e_max"] = 0.47
    monkeypatch.setattr(synth, "TRUE", t)
    z2 = synth.make_zip(str(tmp_path), "full", seed=5)
    env2, recs2 = fit.load_zip(z2)
    bad = fit.check(fitted, env2, recs2, env2["peaks"], None)
    assert bad["refit_needed"] and [r["curve"] for r in bad["curves"] if r["miss"]] == ["matmul_bf16"]
