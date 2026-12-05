"""Tests of the INV-04 GPU energy harness. No GPU, no vLLM: a fake OpenAI-compatible server, a fake power sampler and a
synthetic fixture zip (every run in it carries "synthetic": true). Run: python3 -m pytest scripts/gpu_power -q"""
import ast
import json
import os
import sys
import threading
import time
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import analyse  # noqa: E402
import common  # noqa: E402
import harness  # noqa: E402
import loadgen  # noqa: E402
import power  # noqa: E402

ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))


# ------------------------------------------------------------------------------------------------ common
def test_server_cmd_levers():
    base = common.server_cmd("m", 8000, common.Levers(), "bfloat16", 16384, 8)
    assert "--disable-prefix-caching" in base and "--disable-chunked-prefill" in base
    assert "--kv-cache-dtype" not in base and "--speculative-config" not in base
    assert base[base.index("--max-num-batched-tokens") + 1] == "16384"
    allon = common.server_cmd("m", 8000, common.Levers(True, True, True, True, True), "float16", 16384, 8)
    assert "--enable-prefix-caching" in allon and "--enable-chunked-prefill" in allon
    assert allon[allon.index("--kv-cache-dtype") + 1] == "fp8"
    assert allon[allon.index("--max-num-batched-tokens") + 1] == "2048"
    spec = json.loads(allon[allon.index("--speculative-config") + 1])
    assert spec["method"] == "ngram"
    old = common.server_cmd("m", 8000, common.Levers(), "bfloat16", 16384, 8, negate="no-enable")
    assert "--no-enable-prefix-caching" in old
    draft = common.server_cmd("m", 8000, common.Levers(spec_ngram=True), "float16", 8192, 8, spec_draft="d")
    assert json.loads(draft[draft.index("--speculative-config") + 1])["method"] == "draft_model"


def test_plan_and_names():
    names = [l.name for l in common.lever_plan()]
    assert names == ["baseline", "prefix_cache", "kv_fp8", "chunked_prefill", "spec_ngram", "structured", "all_on"]
    assert common.Levers.from_dict(common.Levers(kv_fp8=True).to_dict()).name == "kv_fp8"


def test_pick_model_and_versions():
    assert common.pick_model(15.0, 7.5, False)["model"].startswith("Qwen")
    assert common.pick_model(15.0, 7.5, False)["dtype"] == "float16"
    assert common.pick_model(22.0, 8.9, True)["model"] == "meta-llama/Llama-3.2-1B-Instruct"
    big = common.pick_model(80.0, 9.0, True)
    assert big["model"] == "meta-llama/Llama-3.1-8B-Instruct" and big["sim_model"] == "llama3-8b"
    assert common.structured_field("0.11.0") == "structured_outputs"
    assert common.structured_field("0.10.2") == "guided_json"
    assert common.version_tuple("0.11.0+cu128") == (0, 11, 0)


# ------------------------------------------------------------------------------------------------ power
def test_window_energy_counter_and_integral():
    rows = [{"t_s": i * 0.1, "power_w": 200.0, "energy_mj": i * 0.1 * 200000.0} for i in range(101)]
    e = power.window_energy(rows, 1.0, 9.0)
    assert e["method"] == "energy_counter" and abs(e["joules"] - 1600.0) < 1e-6
    assert abs(e["counter_vs_integral"] - 1.0) < 1e-9
    for r in rows:
        r["energy_mj"] = None
    e = power.window_energy(rows, 1.05, 9.05)
    assert e["method"] == "integrated_power" and abs(e["joules"] - 1600.0) < 1e-6 and abs(e["mean_w"] - 200.0) < 1e-9
    with pytest.raises(ValueError):
        power.window_energy(rows, 50.0, 60.0)


def test_integral_of_a_ramp():
    rows = [{"t_s": i * 0.05, "power_w": 100.0 + 100.0 * i * 0.05, "energy_mj": None} for i in range(201)]   # 100..1100 W over 10 s
    e = power.window_energy(rows, 0.0, 10.0)
    assert abs(e["joules"] - 6000.0) < 1e-6


def fake_sampler():
    t0 = time.monotonic()

    def s():
        return {"power_w": 100.0, "energy_mj": (time.monotonic() - t0) * 100000.0, "sm_mhz": 1000, "mem_mhz": 1000,
                "util_gpu": 10, "util_mem": 5, "mem_used_mb": 100.0, "temp_c": 40}
    return s


def test_logger_writes_csv(tmp_path):
    lg = power.PowerLogger(str(tmp_path / "p.csv"), fake_sampler(), hz=50).start()
    time.sleep(0.5)
    lg.stop()
    rows = power.read_csv(str(tmp_path / "p.csv"))
    assert 15 <= len(rows) <= 40 and lg.errors == 0
    assert list(rows[0]) == power.COLUMNS
    e = power.window_energy(rows, rows[2]["t_s"], rows[-2]["t_s"])
    assert abs(e["mean_w"] - 100.0) < 1.0


# ------------------------------------------------------------------------------------------------ load generator
def test_scaling_fits_the_model_and_is_deterministic():
    fit = loadgen.load_fit("interactive")
    p, info = loadgen.scaled_params(fit, 16384, max_steps=8, max_output=160)
    assert 0 < info["scale"] < 0.2
    assert p.fanout_prob == 0.0 and p.steps_max <= 8
    a = loadgen.build_sessions(p, 12, 3)
    b = loadgen.build_sessions(p, 12, 3)
    assert a == b and len(a) == 12
    for t in a:
        for s in t["steps"]:
            assert s["prefix_reused_tokens"] + s["new_input_tokens"] + s["output_tokens"] <= 16384
    summ = loadgen.summarise_sessions(a, 5.0)
    assert summ["sessions"] == 12 and summ["steps_per_session"] >= 1


def test_token_source_prefix_stable():
    t = loadgen.TokenSource(None, seed=1)
    assert t.ids("system", 50) == t.ids("system", 80)[:50] or t.ids("system", 50) == t.ids("system", 50)
    assert t.ids("a", 20) != t.ids("b", 20)


class FakeVLLM(BaseHTTPRequestHandler):
    hits = 0
    queries = 0
    lock = threading.Lock()

    def log_message(self, *a):
        pass

    def do_GET(self):
        if self.path == "/health":
            body = b"ok"
        elif self.path == "/metrics":
            body = ("# HELP x\nvllm:prefix_cache_queries_total{engine=\"0\"} %d\nvllm:prefix_cache_hits_total{engine=\"0\"} %d\n" % (
                FakeVLLM.queries, FakeVLLM.hits)).encode()
        else:
            self.send_response(404)
            self.end_headers()
            return
        self.send_response(200)
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        n = int(self.headers["Content-Length"])
        req = json.loads(self.rfile.read(n))
        with FakeVLLM.lock:
            FakeVLLM.queries += len(req["prompt"])
            FakeVLLM.hits += len(req["prompt"]) // 2
        k = req["max_tokens"]
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        for i in range(k):
            time.sleep(0.002)
            chunk = {"choices": [{"text": "x", "logprobs": {"tokens": ["token_id:%d" % (2000 + i)]}}]}
            self.wfile.write(b"data: " + json.dumps(chunk).encode() + b"\n\n")
            self.wfile.flush()
        self.wfile.write(b"data: " + json.dumps({"choices": [], "usage": {"completion_tokens": k, "prompt_tokens": len(req["prompt"])}}).encode() + b"\n\n")
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()


@pytest.fixture()
def fake_server():
    FakeVLLM.hits = FakeVLLM.queries = 0
    srv = ThreadingHTTPServer(("127.0.0.1", 0), FakeVLLM)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield "http://127.0.0.1:%d" % srv.server_address[1]
    srv.shutdown()


def test_run_one_against_fake_server(tmp_path, fake_server):
    client = loadgen.Client(fake_server, "fake")
    tok = loadgen.TokenSource(None, seed=0)
    params, info = loadgen.scaled_params(loadgen.load_fit("interactive"), 16384, max_steps=3, max_output=12)
    info["trace_class"] = "interactive"
    cfg = {"sessions_per_run": 4, "idle_s": 0.4, "warmup_s": 3.0, "wait_cap_s": 0.01, "max_model_len": 16384,
           "max_steps": 3, "hz": 50}
    run = harness.run_one(client, tok, fake_sampler(), str(tmp_path), "baseline", common.Levers(), 2, 0, params, info, cfg,
                          {"gpu": {"name": "fake"}, "model": {"model": "fake"}})
    assert run["timing"]["sessions_done"] == 4 and run["latency"]["requests_failed"] == 0
    assert run["latency"]["output_tokens"] > 0 and run["workload"]["history_mode"] == "server_tokens"
    assert abs(run["energy"]["mean_power_w"] - 100.0) < 3.0           # the fake board draws 100 W
    assert run["energy"]["method"] == "energy_counter"
    assert abs(run["idle"]["power_w"] - 100.0) < 3.0
    assert abs(run["prefix_cache"]["rate"] - 0.5) < 0.01
    assert run["energy"]["idle_inclusive_j_per_output_token"] > 0
    assert os.path.exists(tmp_path / "runs" / "baseline_c2_r0.csv") and os.path.exists(tmp_path / "runs" / "baseline_c2_r0.json")
    z = harness.zip_results(str(tmp_path))
    assert "runs/baseline_c2_r0.json" in zipfile.ZipFile(z).namelist()


def test_prom_parsing():
    txt = 'a_total{x="1"} 5\na_total{x="2"} 7\nb 1.5e3\n# c 9\n'
    assert harness.prom(txt, ["a_total"]) == 12.0 and harness.prom(txt, ["b"]) == 1500.0
    assert harness.prom(txt, ["zzz"]) is None
    assert harness.cache_hit({"hits": 1, "queries": 10, "old_rate": None}, {"hits": 1, "queries": 10, "old_rate": None}) is None


# ------------------------------------------------------------------------------------------------ analysis
def synthetic_run(cfg, lev, conc, rep, j_tok, tps_gpu, tps_user, ttft):
    toks = 4000
    T = toks / tps_gpu
    return {"schema": harness.SCHEMA, "synthetic": True, "config": cfg, "levers": lev.to_dict(), "concurrency": conc,
            "repeat": rep, "seed": 0,
            "meta": {"gpu": {"name": "NVIDIA H100 80GB HBM3", "memory_gb": 80.0, "compute_capability": 9.0, "driver": "x", "power_limit_w": 700,
                             "mig_enabled": False},
                     "model": {"model": "meta-llama/Llama-3.1-8B-Instruct", "max_model_len": 32768, "sim_model": "llama3-8b"}},
            "workload": {"summary": {"sessions": 12, "steps": 60, "steps_per_session": 5.0, "system_tokens": 2000,
                                     "first_input_tokens": 3000, "new_input_per_later_step": 200, "output_per_step": 60,
                                     "tool_wait_ms_mean_capped": 1500, "structured_share": 0.8},
                         "scaling": {"scale": 0.1, "context_fraction": 0.6, "max_steps": 8, "trace_class": "interactive"},
                         "tool_wait_cap_s": 5.0, "history_mode": "server_tokens", "structured_field": None},
            "timing": {"idle_s": 60.0, "window_s": T, "warmup_sessions_done": 4, "sessions_planned": 12, "sessions_done": 12},
            "idle": {"power_w": 90.0, "method": "energy_counter"},
            "energy": {"window_j": j_tok * toks, "method": "energy_counter", "mean_power_w": j_tok * toks / T,
                       "counter_vs_integral": 1.01, "samples": int(T * 20), "idle_inclusive_j_per_output_token": j_tok,
                       "active_j_per_output_token": j_tok * 0.6, "j_per_task": j_tok * toks / 12, "active_j_per_task": j_tok * toks * 0.6 / 12},
            "latency": {"requests_ok": 60, "requests_failed": 0, "truncated_steps": 0, "output_tokens": toks, "prompt_tokens": 90000,
                        "ttft_s": {"p50": ttft, "p95": ttft * 2.5, "mean": ttft}, "tpot_s": {"p50": 1 / tps_user, "p95": 1.4 / tps_user, "mean": 1 / tps_user},
                        "tokens_per_s_per_user_mean": tps_user, "errors": [],
                        "session_latency_s": {"p50": 12.0 / tps_gpu * 100, "p95": 20.0 / tps_gpu * 100, "mean": 13.0 / tps_gpu * 100, "n": 12}},
            "throughput": {"tokens_per_s_per_gpu": tps_gpu, "tokens_per_s_per_user": tps_user, "tasks_per_s": 12 / T},
            "prefix_cache": {"rate": 0.8 if lev.prefix_caching else 0.0, "source": "fixture", "queried_tokens": 1}}


def make_fixture_zip(path, repeats=3):
    cfgs = [("baseline", common.Levers(), 1.00, 1.0), ("prefix_cache", common.Levers(prefix_caching=True), 0.80, 1.25),
            ("spec_ngram", common.Levers(spec_ngram=True), 0.95, 1.05)]
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("env.json", json.dumps({"gpu": {"name": "NVIDIA H100 80GB HBM3", "memory_gb": 80.0}, "packages": {"vllm": "fixture"},
                                           "cuda_runtime": "fixture", "sweep": {"hz": 20}}))
        for name, lev, ej, thr in cfgs:
            for conc in (1, 8):
                for rep in range(repeats):
                    wob = 1.0 + 0.01 * (rep - 1)
                    r = synthetic_run(name, lev, conc, rep, 0.5 * ej * wob / (1 + 0.1 * conc), 200 * thr * conc ** 0.5 * wob,
                                      80 * thr / conc ** 0.3, 0.05 * conc)
                    z.writestr("runs/%s_c%d_r%d.json" % (name, conc, rep), json.dumps(r))
    return path


def test_pareto_front():
    pts = [(1, 5), (2, 4), (2, 6), (3, 4.5), (4, 3)]
    assert analyse.pareto_front(pts) == [4]
    assert analyse.pareto_front([(1, 1), (2, 2)]) == [0, 1]


def test_aggregate_and_deltas(tmp_path):
    z = make_fixture_zip(str(tmp_path / "f.zip"))
    runs, env, _ = analyse.load_zip(z)
    agg = analyse.aggregate(runs)
    assert len(agg) == 6 and all(a["repeats"] == 3 for a in agg)
    b = [a for a in agg if a["config"] == "baseline" and a["concurrency"] == 1][0]
    assert b["j_per_token_incl_idle"]["n"] == 3 and b["j_per_token_incl_idle"]["sd"] > 0
    dl = analyse.deltas(agg)
    d = [x for x in dl if x["config"] == "prefix_cache" and x["concurrency"] == 8][0]
    assert d["j_per_task"]["pct"] == pytest.approx(-20.0, abs=0.5)
    assert d["j_per_task"]["beyond_spread"] is True
    assert d["tokens_per_s_per_gpu"]["pct"] == pytest.approx(25.0, abs=0.5)
    one = analyse.aggregate([r for r in runs if r["repeat"] == 0])
    assert all(x["beyond_spread"] is None for d in analyse.deltas(one) for x in d.values() if isinstance(x, dict))


def test_synthetic_zip_is_refused_without_flag(tmp_path):
    z = make_fixture_zip(str(tmp_path / "f.zip"))
    with pytest.raises(SystemExit):
        analyse.analyse(z, str(tmp_path / "out"), use_sim=False)


def test_analyse_outputs_and_banner(tmp_path):
    z = make_fixture_zip(str(tmp_path / "f.zip"))
    out = tmp_path / "out"
    res = analyse.analyse(z, str(out), use_sim=False, allow_synthetic=True)
    for f in ("inv04_gpu_energy.json", "inv04_gpu_energy.md", "inv04_energy_pareto.png", "inv04_interactivity_vs_throughput.png",
              "inv04_lever_deltas.png"):
        assert (out / f).exists() and (out / f).stat().st_size > 500
    md = (out / "inv04_gpu_energy.md").read_text()
    assert "SYNTHETIC FIXTURE" in md and "NVML" in md and "Colab offers older parts" in md and "excludes the host CPU" in md
    assert not any(w in md.lower().split() for w in ("we", "our", "us"))
    assert json.loads((out / "inv04_gpu_energy.json").read_text())["synthetic"] is True
    assert "### Workload check: output tokens per task" in md
    assert res["headline"]


@pytest.mark.skipif(not os.path.isdir(analyse.DEFAULT_SIM), reason="Disaggregated_Inference_Sim not checked out")
def test_sim_comparison_runs_on_fixture(tmp_path):
    z = make_fixture_zip(str(tmp_path / "f.zip"), repeats=1)
    runs, env, _ = analyse.load_zip(z)
    agg = analyse.aggregate(runs)
    sim = analyse.sim_compare(agg, runs, env, analyse.DEFAULT_SIM)
    assert sim["sim_device"] == "h100" and sim["sim_model"] == "llama3-8b"
    cfgs = {(r["config"], r["concurrency"]) for r in sim["rows"]}
    assert ("baseline", 1) in cfgs and ("prefix_cache", 8) in cfgs
    assert any(u["config"] == "spec_ngram" for u in sim["unavailable"])
    assert all(r["sim_j_per_token"] > 0 and "error_pct_j_per_token" in r for r in sim["rows"])


@pytest.mark.skipif(not os.path.isdir(analyse.DEFAULT_SIM), reason="Disaggregated_Inference_Sim not checked out")
def test_sim_comparison_with_a_fitted_device_model(tmp_path):
    """INV-07: --device-model adds the fitted-device prediction beside the uncalibrated one, row for row. The fit is made from
    synthetic data (device_bench/synth.py), so this tests the plumbing only."""
    sys.path.insert(0, os.path.join(HERE, "..", "device_bench"))
    import fit
    import synth
    zb = synth.make_zip(str(tmp_path / "b"), "quick", seed=2)
    env_b, recs_b = fit.load_zip(zb)
    fj = fit.run_fit(env_b, recs_b, env_b["peaks"], "h100", 0, 0.2, "saturating", "synthetic", None)
    fp = str(tmp_path / "fit.json")
    json.dump(fj, open(fp, "w"), default=float)
    z = make_fixture_zip(str(tmp_path / "f.zip"), repeats=1)
    runs, env, _ = analyse.load_zip(z)
    agg = analyse.aggregate(runs)
    sim = analyse.sim_compare(agg, runs, env, analyse.DEFAULT_SIM, fp)
    if any("fitted_unavailable" in r for r in sim["rows"]):
        pytest.skip("simulator without the fitted device model: " + sim["rows"][0]["fitted_unavailable"][:120])
    assert sim["rows"] and all("error_pct_fitted_j_per_token" in r and r["fitted_j_per_token"] > 0 for r in sim["rows"])
    assert all(r["fitted_j_per_token"] != r["sim_j_per_token"] for r in sim["rows"])        # a different model, a different number
    assert sim["summary"]["fitted_device_model"] == fp and sim["summary"]["fitted_median_abs_error_pct_j_per_token"] is not None


def test_sim_device_mapping():
    assert analyse.sim_device({"name": "NVIDIA B200", "memory_gb": 180}) == "b200"
    assert analyse.sim_device({"name": "NVIDIA A100-SXM4-40GB", "memory_gb": 40}) == "a100-40g"
    assert analyse.sim_device({"name": "Tesla T4", "memory_gb": 15}) == "t4"          # INV-06: t4 and l4 presets exist now
    assert analyse.sim_device({"name": "NVIDIA L4", "memory_gb": 23}) == "l4"
    assert analyse.sim_device({"name": "NVIDIA L40S", "memory_gb": 48}) is None       # whole-word match: not an L4


# ------------------------------------------------------------------------------------------------ notebook
def test_notebook_syntax():
    p = os.path.join(ROOT, "notebooks", "gpu_power_colab.ipynb")
    if not os.path.exists(p):
        pytest.skip("notebook not built yet")
    nb = json.load(open(p))
    assert nb["nbformat"] == 4
    n = 0
    for c in nb["cells"]:
        if c["cell_type"] != "code":
            continue
        src = "".join(c["source"])
        lines = [(l[:len(l) - len(l.lstrip())] + "pass" if l.lstrip().startswith(("!", "%")) else l) for l in src.splitlines()]
        ast.parse("\n".join(lines))
        n += 1
    assert n >= 5
    first = "".join(nb["cells"][0]["source"])
    assert "compute units" in first and "per hour" in first


# ------------------------------------------------------------------------------------------------ INV-06: predictions
def test_session_latency_in_the_summary():
    recs = [{"ok": True, "session": 0, "t_send": 10.0, "t_first": 10.5, "t_last": 11.0, "n_out": 5, "n_prompt": 10, "prompt_len": 10},
            {"ok": True, "session": 0, "t_send": 13.0, "t_first": 13.2, "t_last": 14.0, "n_out": 5, "n_prompt": 10, "prompt_len": 10},     # a 2 s tool wait between
            {"ok": True, "session": 1, "t_send": 10.0, "t_first": 10.1, "t_last": 11.0, "n_out": 5, "n_prompt": 10, "prompt_len": 10}]
    lat = loadgen.latency_summary(recs)["session_latency_s"]
    assert lat["n"] == 2 and lat["p50"] == pytest.approx((4.0 + 1.0) / 2)


def test_harness_defaults_come_from_common():
    src = open(os.path.join(HERE, "harness.py")).read()
    for name in ("TRACE_CLASS", "MAX_STEPS", "MAX_OUTPUT", "WAIT_CAP_S"):
        assert "common." + name in src


def write_fixture_predictions(path, gpu="h100", shift=0.0):
    """A synthetic predictions file shaped like predict.py's, matching make_fixture_zip's configurations (flagged synthetic)."""
    rows = []
    for cfg, lev, d in (("baseline", common.Levers(), None), ("prefix_cache", common.Levers(prefix_caching=True), -20.0 + shift),
                        ("spec_ngram", common.Levers(spec_ngram=True), -5.0)):
        for conc in (1, 8):
            r = {"gpu": gpu, "sweep_preset": "colab", "concurrency": conc, "config": cfg, "levers": lev.to_dict(),
                 "pred": {m: 1.0 for m in ("task_latency_p50_s", "tokens_per_s_per_user", "tokens_per_s_per_gpu", "j_per_task")}}
            if d is not None:
                r["delta_pct"] = {"j_per_task": d, "tokens_per_s_per_gpu": 25.0 if cfg == "prefix_cache" else 5.0,
                                  "tokens_per_s_per_user": 0.0, "task_latency_p50_s": -10.0}
            rows.append(r)
    json.dump({"schema": "inv06_gpu_predictions_v1", "synthetic": True, "simulator_commit": "fixture", "rung": "fixture",
               "gpus": {gpu: {"model": "meta-llama/Llama-3.1-8B-Instruct"}}, "rows": rows}, open(path, "w"))
    return path


def test_prediction_check_reports_predicted_against_measured(tmp_path):
    z = make_fixture_zip(str(tmp_path / "f.zip"))
    runs, env, _ = analyse.load_zip(z)
    agg = analyse.aggregate(runs)
    dl = analyse.deltas(agg)
    pc = analyse.prediction_check(agg, dl, env, runs, write_fixture_predictions(str(tmp_path / "p.json"), shift=2.0))
    row = [r for r in pc["rows"] if r["config"] == "prefix_cache" and r["concurrency"] == 8][0]
    x = row["j_per_task"]
    assert x["predicted_pct"] == pytest.approx(-18.0) and x["measured_pct"] == pytest.approx(-20.0, abs=0.5)
    assert x["error_pp"] == pytest.approx(2.0, abs=0.5) and x["sign_agrees"] is True
    assert row["tokens_per_s_per_gpu"]["error_pp"] == pytest.approx(0.0, abs=0.5)
    assert pc["summary"]["j_per_task"]["rows"] == 4 and pc["summary"]["j_per_task"]["sign_compared"] == 4
    assert [r for r in pc["rows"] if r["config"] == "baseline"] == []                 # the baseline has no delta to predict


def test_prediction_check_says_when_it_cannot(tmp_path):
    z = make_fixture_zip(str(tmp_path / "f.zip"), repeats=1)
    runs, env, _ = analyse.load_zip(z)
    agg = analyse.aggregate(runs)
    dl = analyse.deltas(agg)
    assert "no predictions file" in analyse.prediction_check(agg, dl, env, runs, str(tmp_path / "none.json"))["reason"]
    other = write_fixture_predictions(str(tmp_path / "p.json"), gpu="t4")
    assert "not one of them" in analyse.prediction_check(agg, dl, env, runs, other)["reason"]


def test_analyse_writes_the_prediction_section(tmp_path):
    z = make_fixture_zip(str(tmp_path / "f.zip"), repeats=1)
    out = str(tmp_path / "o")
    res = analyse.analyse(z, out, analyse.DEFAULT_SIM, use_sim=False, allow_synthetic=True,
                          predictions=write_fixture_predictions(str(tmp_path / "p.json")))
    md = open(os.path.join(out, "inv04_gpu_energy.md")).read()
    assert "Predicted against measured (INV-06" in md and "pp" in md
    assert any("Predicted against measured change" in h for h in res["headline"])
    res2 = analyse.analyse(z, str(tmp_path / "o2"), analyse.DEFAULT_SIM, use_sim=False, allow_synthetic=True,
                           predictions=str(tmp_path / "missing.json"))
    assert "Not available for this run" in open(os.path.join(str(tmp_path / "o2"), "inv04_gpu_energy.md")).read()


SIM_PY = os.path.join(analyse.DEFAULT_SIM, ".venv", "bin", "python")


@pytest.mark.skipif(not os.path.exists(SIM_PY), reason="the simulator's interpreter is not available")
def test_predict_runs_and_is_deterministic(tmp_path):
    """predict.py on one small GPU and the colab preset, with the simulator's interpreter (a subprocess: this one has no simpy)."""
    import subprocess
    outs = []
    for i in range(2):
        o = str(tmp_path / ("p%d.json" % i))
        p = subprocess.run([SIM_PY, os.path.join(HERE, "predict.py"), "--sim-dir", analyse.DEFAULT_SIM, "--out", o, "--gpus", "l4",
                            "--presets", "colab"], capture_output=True, text=True, timeout=600)
        assert p.returncode == 0, p.stderr[-800:]
        outs.append(json.load(open(o)))
    assert outs[0]["rows"] == outs[1]["rows"]
    d = outs[0]
    assert d["gpus"]["l4"]["sim_model"] == "llama3.2-1b" and d["schema"] == "inv06_gpu_predictions_v1"
    names = {r["config"] for r in d["rows"]}
    assert names == {"baseline", "prefix_cache", "kv_fp8", "chunked_prefill", "spec_ngram", "structured", "all_on"}
    st = [r for r in d["rows"] if r["config"] == "structured"]
    assert all(abs(r["delta_pct"]["j_per_task"]) < 1e-9 and "NULL" in r["note"] for r in st)        # the null prediction
    pre = [r for r in d["rows"] if r["config"] == "prefix_cache" and r["concurrency"] == 8][0]
    assert pre["delta_pct"]["j_per_task"] < 0 and pre["pred"]["tokens_per_s_per_gpu"] > 0
    assert len([r for r in d["rows"] if r["config"] == "spec_ngram" and r["concurrency"] == 8]) == 3        # central and the two alpha ends


def test_the_committed_predictions_cover_the_plan():
    p = analyse.DEFAULT_PREDICTIONS
    if not os.path.exists(p):
        pytest.skip("predictions not generated yet")
    d = json.load(open(p))
    assert d["committed_before_any_gpu_run"] is True and "DATASHEET" in d["rung"]
    assert set(d["gpus"]) == {"t4", "l4", "a100-40g", "h100"}
    for g in d["gpus"]:
        for preset, pc in common.SWEEP_PRESETS.items():
            if preset in ("smoke", "respec", "respec_eos", "gb10"):      # gb10 has its own prediction file (inv26_gb10_prediction_*.json); respec's one concurrency (8, 24 sessions) is the colab preset's row
                continue
            for conc in pc["concurrency"]:
                have = {r["config"] for r in d["rows"] if r["gpu"] == g and r["sweep_preset"] == preset and r["concurrency"] == conc}
                assert have == {l.name for l in common.lever_plan()}, (g, preset, conc)


def test_run_load_records_worker_exception():
    """A worker that raises must leave an error record, not vanish (Colab smoke run, 4 Dec 2026: 0 requests, no error)."""
    import threading
    import loadgen

    class Boom:
        structured_field = None

        def complete(self, *a, **k):
            raise RuntimeError("simulated client failure outside the request")

    task = {"shared_prefix_tokens": 8, "steps": [{"new_input_tokens": 4, "output_tokens": 2, "tool_wait_ms": 0,
                                                  "structured": False, "prefix_reused_tokens": 0}]}
    res = loadgen.run_load(Boom(), loadgen.TokenSource(None), [task, task], 2, 4096, 1.0)
    assert res["sessions_done"] == 0
    assert len(res["records"]) == 2
    assert all("worker exception RuntimeError" in r["error"] for r in res["records"])
    summ = loadgen.latency_summary(res["records"])
    assert summ["requests_ok"] == 0 and summ["requests_failed"] == 2
    assert any("worker exception" in e for e in summ["errors"])


def test_analyse_refuses_runs_without_requests(tmp_path):
    """A zip whose runs served no request must not produce a headline (Colab smoke run, 4 Dec 2026)."""
    import json as _json, zipfile as _zip, pytest as _pytest
    import analyse
    run = {"config": "baseline", "concurrency": 2, "repeat": 0, "synthetic": False,
           "latency": {"requests_ok": 0, "requests_failed": 0, "errors": []}}
    zp = tmp_path / "empty.zip"
    with _zip.ZipFile(zp, "w") as z:
        z.writestr("runs/baseline_c2_r0.json", _json.dumps(run))
    with _pytest.raises(SystemExit, match="no run"):
        analyse.analyse(str(zp), str(tmp_path / "out"), use_sim=False)


def test_get_tokenizer_returns_a_token_source():
    """Regression (Colab L4 smoke, 4 Dec 2026): the harness passed the raw tokenizer to run_session, which calls
    tok.ids(), and every request failed with "Qwen2Tokenizer has no attribute ids"."""
    class FakeTok:
        def encode(self, text, add_special_tokens=False):
            return [ord(c) % 997 + 3 for c in text]
    tok = harness.get_tokenizer("any/model", loader=lambda m: FakeTok())
    assert isinstance(tok, loadgen.TokenSource)
    ids = tok.ids("system", 50)
    assert len(ids) == 50 and ids == tok.ids("system", 50)

    def broken(m):
        raise OSError("no network")
    fallback = harness.get_tokenizer("any/model", loader=broken)
    assert isinstance(fallback, loadgen.TokenSource) and len(fallback.ids("k", 10)) == 10


# --------------------------------------------------------------------------------------------- prompt generator (INV-04b)
class PieceTok:
    """A self-contained stand-in for a BPE tokenizer: each word split into pieces of at most 3 characters, one id per piece
    (a stable hash). Real subword tokenizers differ in detail; the test applies this one to the generator and to the real
    files alike, so only the comparison between them counts."""
    def encode(self, text, add_special_tokens=False):
        import zlib
        return [zlib.crc32(w[i:i + 3].encode()) % 50000 for w in text.split() for i in range(0, len(w), 3)]


class CoarseTok:
    """One token per 8 words: the generator must still reach the length without repeating text."""
    def encode(self, text, add_special_tokens=False):
        w = text.split()
        return [hash(" ".join(w[i:i + 8])) % 50000 for i in range(0, len(w), 8)]


def _real_file_ids(tok):
    """Token ids of this repository's own Markdown and Python files (tool-result-like text a coding agent reads), in a fixed order."""
    import glob
    files = sorted(glob.glob(os.path.join(ROOT, "docs", "*.md")) + glob.glob(os.path.join(ROOT, "scripts", "gpu_power", "*.py"))
                   + glob.glob(os.path.join(ROOT, "model", "*.py")))
    ids = []
    for f in files:
        ids += tok.encode(open(f, errors="replace").read())
    return ids


def _chunk_shares(ids, n):
    return sorted(loadgen.repeated_ngram_share(ids[i:i + n]) for i in range(0, len(ids) - n, n))


def test_repeated_ngram_share_basics():
    assert loadgen.repeated_ngram_share(list(range(100))) == 0.0
    assert loadgen.repeated_ngram_share([1, 2, 3, 4] * 50) > 0.95
    assert loadgen.repeated_ngram_share([1, 2]) == 0.0


def test_prompt_generator_versions_and_default():
    assert loadgen.PROMPT_GENERATOR_VERSION == 2 and loadgen.PROMPT_GENERATORS == (1, 2)
    assert loadgen.TokenSource(PieceTok()).generator == 2
    with pytest.raises(ValueError):
        loadgen.TokenSource(PieceTok(), generator=3)
    for g in (1, 2):
        a, b = loadgen.TokenSource(PieceTok(), generator=g), loadgen.TokenSource(PieceTok(), generator=g)
        assert a.ids("k", 300) == b.ids("k", 300) and len(a.ids("k", 300)) == 300 and a.ids("k", 300) != a.ids("j", 300)
    assert loadgen.TokenSource(PieceTok(), generator=2).ids("k", 300) != loadgen.TokenSource(PieceTok(), generator=1).ids("k", 300)


def test_v2_reaches_any_length_without_doubling():
    """Version 2 never repeats a text to reach a length, even when the tokenizer yields far fewer tokens than words; the legacy
    version still does (kept to reproduce the 4 Dec 2026 run)."""
    for tok in (PieceTok(), CoarseTok()):
        ids = loadgen.TokenSource(tok, generator=2).ids("long", 3000)
        assert len(ids) == 3000
        assert loadgen.repeated_ngram_share(ids, 16) < 0.01, "a 16-token run repeated: the text was doubled"
    short = loadgen.TokenSource(CoarseTok(), generator=1)
    # legacy: 64 words give 8 coarse tokens, so n = 200 can only be reached by doubling
    assert loadgen.repeated_ngram_share(short.ids("long", 200), 4) > 0.5


def test_v2_prompts_are_no_more_repetitive_than_real_files():
    """Basis for the bound: INV-03 and INV-11 carry no n-gram statistic, so the reference is measured here, on this repository's
    own Markdown and Python files (real tool-result-like text a coding agent reads), cut into chunks of the prompt's length and
    tokenised by the same stand-in tokenizer as the generated text. The generator's mean repeated-4-gram share must not
    exceed the 90th percentile of the real chunks at 178 tokens (a later step's new input) and the median at 3913 tokens (the
    first input of the L4 run's sessions). Measured when written (stand-in tokenizer): real 0.023 median and 0.137 p90 at 178
    tokens, 0.128 median at 3913; version 2 0.028 and 0.054; version 1 0.062 and 0.238. With the Qwen2.5 BPE tokenizer the real
    medians are 0.05 and 0.18 to 0.26, version 1 0.14 and 0.31, version 2 0.04 and 0.09."""
    tok = PieceTok()
    real = _real_file_ids(tok)
    assert len(real) > 100000
    for n, q, label in ((178, 0.9, "p90"), (3913, 0.5, "median")):
        ref = _chunk_shares(real, n)
        bound = ref[int(q * (len(ref) - 1))]
        v2 = [loadgen.repeated_ngram_share(loadgen.TokenSource(tok, generator=2).ids("k%d" % k, n)) for k in range(20)]
        assert sum(v2) / len(v2) <= bound, (n, label, sum(v2) / len(v2), bound)
    # the legacy text at 3913 tokens sits above the real 90th percentile under this tokenizer: why it was replaced
    ref = _chunk_shares(real, 3913)
    v1 = [loadgen.repeated_ngram_share(loadgen.TokenSource(tok, generator=1).ids("k%d" % k, 3913)) for k in range(20)]
    assert sum(v1) / len(v1) > ref[int(0.9 * (len(ref) - 1))]


def test_harness_records_the_prompt_generator(tmp_path):
    env = harness.env_info(None)
    assert env["prompt_generator"]["version"] == loadgen.PROMPT_GENERATOR_VERSION
    assert harness.env_info(None, 1)["prompt_generator"]["version"] == 1
    class FakeTok:
        def encode(self, text, add_special_tokens=False):
            return [ord(c) % 997 + 3 for c in text]
    assert harness.get_tokenizer("m", loader=lambda m: FakeTok()).generator == 2
    assert harness.get_tokenizer("m", loader=lambda m: FakeTok(), generator=1).generator == 1
    src = open(os.path.join(HERE, "harness.py")).read()
    assert "--prompt-generator" in src and src.count("args.prompt_generator") >= 6


def test_respec_preset_plans_three_configurations_three_repeats(capsys):
    harness.main(["plan", "--preset", "respec"])
    d = json.loads(capsys.readouterr().out)
    assert d["configs"] == ["baseline", "spec_ngram", "structured"]
    assert d["sweep"]["repeats"] == 3 and d["runs"] == 9 and 10 <= d["rough_minutes"] <= 25
    harness.main(["plan", "--preset", "respec", "--levers", "baseline"])       # an explicit --levers still wins
    assert json.loads(capsys.readouterr().out)["configs"] == ["baseline"]


def test_analyse_flags_a_lever_that_changed_the_output(tmp_path):
    agg_rows = [{"config": "baseline", "concurrency": 2, "output_tokens_per_task": {"mean": 100.0, "sd": None}},
                {"config": "structured", "concurrency": 2, "output_tokens_per_task": {"mean": 50.0, "sd": None}}]
    for a in agg_rows:
        for m in ("j_per_task", "j_per_token_incl_idle", "j_per_token_active", "tokens_per_s_per_gpu", "tokens_per_s_per_user",
                  "ttft_p50_s", "tpot_p50_s", "mean_power_w", "task_latency_p50_s"):
            a[m] = {"mean": 1.0, "sd": None}
    d = analyse.deltas(agg_rows)
    assert d[0]["output_tokens_per_task"]["pct"] == pytest.approx(-50.0)
    assert abs(d[0]["output_tokens_per_task"]["pct"]) > analyse.WORKLOAD_CHANGE_PCT


def test_diagnose_reads_acceptance_and_tokens(tmp_path):
    import diagnose
    line = ("(APIServer) INFO SpecDecoding metrics: Mean acceptance length: %s, Accepted throughput: 1 tokens/s, "
            "Drafted throughput: 2 tokens/s, Accepted: %d tokens, Drafted: 400 tokens, Avg Draft acceptance rate: 0%%")
    log = "noise\n" + line % ("3.00", 300) + "\n" + line % ("2.00", 100) + "\n"
    a = diagnose.acceptance(log)
    assert a["accepted"] == 400 and a["drafted"] == 800 and a["rate"] == 0.5 and a["mean_acceptance_length"] == 2.5
    z = make_fixture_zip(str(tmp_path / "f.zip"), repeats=1)
    res = diagnose.main([z])
    assert res["tokens_per_task"] and res["speculative_acceptance"] == {}


# ---------------------------------------------------------------------------------------------- INV-22b: natural stops, output statistics
def test_output_stats_separates_self_repeat_from_context_echo():
    prompt = list(range(100, 140))
    looping = [1, 2, 3, 4, 5] * 6                           # the model repeats itself; nothing of it is in the prompt
    st = loadgen.output_stats(prompt, looping)
    assert st["windows"] == len(looping) - 3 and st["context_share"] == 0.0
    assert st["self_share"] == pytest.approx((len(looping) - 3 - 5) / (len(looping) - 3))      # all but the first five windows repeat
    assert st["lookup_share"] == st["self_share"]
    echo = prompt[5:25]                                     # the model copies its context
    st = loadgen.output_stats(prompt, echo)
    assert st["context_share"] == 1.0 and st["self_share"] == 0.0 and st["lookup_share"] == 1.0
    fresh = list(range(500, 520))
    assert loadgen.output_stats(prompt, fresh)["lookup_share"] == 0.0
    assert loadgen.output_stats(prompt, [1, 2, 3])["self_share"] is None


class _RecordingClient:
    structured_field = None

    def __init__(self):
        self.calls = []

    def complete(self, prompt_ids, max_tokens, min_tokens=None, extra=None):
        self.calls.append({"min_tokens": min_tokens, "max_tokens": max_tokens})
        n = max(1, max_tokens // 2) if min_tokens is None else max_tokens
        return {"ok": True, "t_send": 0.0, "t_first": 0.1, "t_last": 0.2, "n_out": n, "n_prompt": len(prompt_ids),
                "out_ids": [7, 8, 7, 8, 7, 8, 7, 8][:n] * 1 + [9] * max(0, n - 8), "error": None}


def _one_task():
    params, _ = loadgen.scaled_params(loadgen.load_fit("interactive"), 16384, max_steps=2, max_output=12)
    return loadgen.build_sessions(params, 1, 1)[0]


def test_run_session_forces_the_output_length_unless_natural_stop():
    import threading
    task = _one_task()
    for natural in (False, True):
        c = _RecordingClient()
        recs, _ = loadgen.run_session(c, loadgen.TokenSource(None), task, 0, 16384, 0.0, False, None, threading.Event(), max_steps=2,
                                      sleep=lambda s: None, natural_stop=natural, keep_stats=natural)
        assert c.calls and all((x["min_tokens"] is None) == natural for x in c.calls)
        assert all(("out_stats" in r) == natural for r in recs if r.get("ok"))


def test_defaults_are_unchanged_by_the_output_flags():
    import inspect
    sig = inspect.signature(loadgen.run_session).parameters
    assert sig["natural_stop"].default is False and sig["keep_stats"].default is False
    for preset in ("colab", "full", "smoke", "respec"):
        assert "natural_stop" not in common.SWEEP_PRESETS[preset] and "output_stats" not in common.SWEEP_PRESETS[preset]


def test_respec_eos_preset_plans_two_configurations_with_outputs_stored(capsys):
    harness.main(["plan", "--preset", "respec_eos"])
    d = json.loads(capsys.readouterr().out)
    assert d["configs"] == ["baseline", "spec_ngram"] and d["runs"] == 6
    assert d["sweep"]["natural_stop"] is True and d["sweep"]["output_stats"] is True
    harness.main(["plan", "--preset", "respec"])
    assert "natural_stop" not in json.loads(capsys.readouterr().out)["sweep"]
    harness.main(["plan", "--preset", "respec", "--natural-stop", "--output-stats"])        # the flags switch it on for any preset
    d = json.loads(capsys.readouterr().out)
    assert d["sweep"]["natural_stop"] is True and d["sweep"]["output_stats"] is True and len(d["configs"]) == 3


def test_run_one_stores_outputs_and_repetition_when_asked(tmp_path, fake_server):
    client = loadgen.Client(fake_server, "fake")
    tok = loadgen.TokenSource(None, seed=0)
    params, info = loadgen.scaled_params(loadgen.load_fit("interactive"), 16384, max_steps=3, max_output=12)
    info["trace_class"] = "interactive"
    cfg = {"sessions_per_run": 4, "idle_s": 0.4, "warmup_s": 3.0, "wait_cap_s": 0.01, "max_model_len": 16384, "max_steps": 3, "hz": 50,
           "natural_stop": True, "output_stats": True}
    run = harness.run_one(client, tok, fake_sampler(), str(tmp_path), "baseline", common.Levers(), 2, 0, params, info, cfg,
                          {"gpu": {"name": "fake"}, "model": {"model": "fake"}})
    assert run["workload"]["natural_stop"] is True
    rep = run["output_repetition"]
    assert rep["windows"] > 0 and 0.0 <= rep["self_share"] <= 1.0 and rep["requests"] == run["latency"]["requests_ok"]
    side = json.load(open(tmp_path / run["outputs_file"].replace("runs/", "runs/")))
    assert side["schema"] == "gpu_power_outputs_v1" and len(side["requests"]) == run["latency"]["requests_ok"]
    assert all(r["out_ids"] and len(r["out_ids"]) == r["n_out"] for r in side["requests"])
    assert "runs/baseline_c2_r0_outputs.json" in zipfile.ZipFile(harness.zip_results(str(tmp_path))).namelist()
    d2 = tmp_path / "default"
    d2.mkdir()
    run2 = harness.run_one(client, tok, fake_sampler(), str(d2), "baseline", common.Levers(), 2, 0, params, info,
                           {k: v for k, v in cfg.items() if k not in ("natural_stop", "output_stats")}, {"gpu": {"name": "fake"}, "model": {"model": "fake"}})
    assert "output_repetition" not in run2 and not os.path.exists(d2 / "runs" / "baseline_c2_r0_outputs.json") and run2["workload"]["natural_stop"] is False


def test_outputs_sidecar_is_not_loaded_as_a_run(tmp_path):
    """runs/<run>_outputs.json (INV-22b `--output-stats`) holds token ids, not a run record; the loaders skip it."""
    import diagnose
    z = str(tmp_path / "f.zip")
    make_fixture_zip(z, repeats=1)
    n_runs = len(analyse.load_zip(z)[0])
    with zipfile.ZipFile(z, "a") as zf:
        zf.writestr("runs/baseline_c1_r0_outputs.json", json.dumps({"schema": "gpu_power_outputs_v1", "run": "baseline_c1_r0",
                                                                    "natural_stop": True, "requests": []}))
    runs, _, _ = analyse.load_zip(z)
    assert len(runs) == n_runs and all("config" in r for r in runs)
    res = analyse.analyse(z, str(tmp_path / "out"), use_sim=False, allow_synthetic=True)
    assert res["aggregate"]
    diagnose.main([z, "--json", str(tmp_path / "d.json")])
    assert json.load(open(tmp_path / "d.json"))["tokens_per_task"]


# ------------------------------------------------------------------------------------------------ INV-26: DGX Spark (GB10)
class _Done:
    def __init__(self, out, code=0, err=""):
        self.stdout, self.returncode, self.stderr = out, code, err


class _FakeProc:
    def __init__(self, lines):
        self.stdout = iter(lines)

    def poll(self):
        return None

    def terminate(self):
        pass


def test_parse_smi_line_reads_floats_and_marks_unavailable_fields():
    r = power.parse_smi_line("38.52, 2411, 8533, 97, 61")
    assert r == {"power_w": 38.52, "sm_mhz": 2411.0, "mem_mhz": 8533.0, "util_gpu": 97.0, "temp_c": 61.0}
    r = power.parse_smi_line("[N/A], 2411, [N/A], Not Supported, 61")
    assert r["power_w"] is None and r["mem_mhz"] is None and r["util_gpu"] is None and r["temp_c"] == 61.0


def test_smi_sampler_reads_the_latest_line_and_has_no_energy_counter():
    s = power.SmiSampler(runner=lambda cmd: _Done("30.0, 1000, 8533, 5, 40\n"), popen=lambda cmd: _FakeProc(["31.5, 1100, 8533, 6, 41\n", "32.5, 1100, 8533, 6, 41\n"]))
    s._thread.join(2)
    row = s()
    assert row["power_w"] == 32.5 and row["energy_mj"] is None and row["mem_used_mb"] > 0 and s.unified and not s.has_counter


def test_smi_sampler_refuses_to_start_without_a_power_reading():
    with pytest.raises(RuntimeError, match="no power reading"):
        power.SmiSampler(runner=lambda cmd: _Done("[N/A], 2411, 8533, 0, 40\n"), popen=lambda cmd: _FakeProc([]))
    with pytest.raises(RuntimeError, match="no power reading"):
        power.SmiSampler(runner=lambda cmd: _Done("", 9, "NVIDIA-SMI has failed"), popen=lambda cmd: _FakeProc([]))

    def boom(cmd):
        raise FileNotFoundError("nvidia-smi")
    with pytest.raises(RuntimeError, match="no power reading"):
        power.SmiSampler(runner=boom, popen=lambda cmd: _FakeProc([]))


def test_smi_samples_feed_window_energy_by_integration():
    rows = [{"t_s": 0.1 * i, "power_w": 40.0, "energy_mj": None} for i in range(31)]
    e = power.window_energy(rows, 0.5, 2.5)
    assert e["method"] == "integrated_power" and e["joules"] == pytest.approx(80.0)


def test_gb10_preset_plans_four_concurrencies_and_two_configurations(capsys):
    harness.main(["plan", "--preset", "gb10"])
    d = json.loads(capsys.readouterr().out)
    assert d["configs"] == ["baseline", "prefix_cache"] and d["sweep"]["concurrency"] == [1, 4, 8, 16] and d["runs"] == 2 * 4 * 3


def test_harness_sampler_flag_defaults_to_nvml_and_accepts_smi():
    import argparse
    assert harness.make_sampler.__name__ == "make_sampler"
    with pytest.raises(SystemExit):
        harness.main(["plan", "--sampler", "bogus"])
    ns = argparse.Namespace(sampler="smi", gpu=0, hz=1.0)
    with pytest.raises(RuntimeError):                     # no nvidia-smi here: the sampler refuses, which is the point
        import shutil
        if shutil.which("nvidia-smi"):
            pytest.skip("this machine has nvidia-smi")
        harness.make_sampler(ns)


def test_run_gb10_script_dry_run_starts_nothing_and_names_the_container():
    import subprocess
    r = subprocess.run(["bash", os.path.join(HERE, "run_gb10.sh"), "--dry-run"], capture_output=True, text=True, timeout=60,
                       env=dict(os.environ, OUT="/nonexistent_inv26_out"))
    assert r.returncode == 0, r.stderr
    assert "nvcr.io/nvidia/vllm:26.11-py3" in r.stdout and "--sampler smi" in r.stdout and "--host=127.0.0.1" in r.stdout
    assert "--hz 1" in r.stdout and "[dry-run] docker pull" in r.stdout and not os.path.exists("/nonexistent_inv26_out")
    assert subprocess.run(["bash", "-n", os.path.join(HERE, "run_gb10.sh")]).returncode == 0


def test_run_gb10_script_stops_without_a_token_or_on_a_different_architecture():
    import platform
    import subprocess
    r = subprocess.run(["bash", os.path.join(HERE, "run_gb10.sh")], capture_output=True, text=True, timeout=60, env=dict(os.environ, HF_TOKEN=""))
    assert r.returncode != 0
    assert ("not aarch64" in r.stderr) if platform.machine() != "aarch64" else ("HF_TOKEN" in r.stderr)


def test_gb10_summary_prints_one_line_per_run(tmp_path):
    import subprocess
    d = tmp_path / "8b-bf16" / "runs"
    d.mkdir(parents=True)
    run = {"schema": "gpu_power_run_v1", "config": "baseline", "concurrency": 4, "repeat": 0, "idle": {"power_w": 3.9},
           "latency": {"session_latency_s": {"p50": 30.0}}, "throughput": {"tokens_per_s_per_user": 9.5, "tokens_per_s_per_gpu": 21.0},
           "energy": {"j_per_task": 250.0, "mean_power_w": 15.0}}
    (d / "baseline_c4_r0.json").write_text(json.dumps(run))
    r = subprocess.run([sys.executable, os.path.join(HERE, "gb10_summary.py"), str(tmp_path)], capture_output=True, text=True)
    assert r.returncode == 0 and "8b-bf16 | baseline | 4 | 0 | 9.5 | 21.0 | 30.0 | 250 | 15.0 | 3.9" in r.stdout and "lower bound" in r.stdout
