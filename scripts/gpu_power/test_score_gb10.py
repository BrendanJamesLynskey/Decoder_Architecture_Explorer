"""Tests of score_gb10.py (INV-26b) on a synthetic fixture zip that mirrors the layout run_gb10.sh writes:
<stage>/runs/<config>_c<conc>_r<rep>.json (+ .csv), <stage>/env.json, <stage>/logs/<config>.server.log, <stage>/sweep_status.json,
and run_manifest.json at the top. Every run carries "synthetic": true. Run: python3 -m pytest scripts/gpu_power/test_score_gb10.py -q"""
import json
import os
import subprocess
import sys
import zipfile

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import score_gb10 as sg  # noqa: E402

PRED = json.load(open(sg.PREDICTION))
CONCS = [1, 4, 8, 16]
CONFIGS = ["baseline", "prefix_cache"]


def pred_row(stage, cfg, conc):
    return next(r for r in PRED["rows"] if r["cell"] == stage and r["config"] == cfg and r["concurrency"] == conc)


def make_run(stage, cfg, conc, rep, factor=0.9, power="ok", failed=False, short=False):
    p = pred_row(stage, cfg, conc)["pred"]
    jit = 1.0 + 0.01 * rep
    n_ok = 0 if failed else 20
    return {
        "schema": "gpu_power_run_v1", "synthetic": True, "config": cfg, "concurrency": conc, "repeat": rep,
        "timing": {"sessions_planned": 12, "sessions_done": 5 if short else 12, "window_s": 200.0},
        "idle": {"power_w": 4.0},
        "energy": {"samples": 0 if power == "empty" else 200, "window_j": 0.0 if power == "empty" else 1500.0,
                   "j_per_task": 0.0 if power == "empty" else 0.5 * p["j_per_task"] * jit,
                   "active_j_per_task": 0.0 if power == "empty" else p["j_per_task"] * (1 - p["idle_power_share"]) * 0.8 * jit,
                   "mean_power_w": 7.0},
        "sample_rows": 0 if power == "empty" else 200, "power_csv": "runs/%s_c%d_r%d.csv" % (cfg, conc, rep),
        "latency": {"requests_ok": n_ok, "requests_failed": 20 if failed else 0, "prompt_tokens": n_ok * 14000,
                    "session_latency_s": {"p50": None if failed else p["task_latency_p50_s"] * 1.1 * jit}},
        "throughput": {"tokens_per_s_per_user": None if failed else p["tokens_per_s_per_user"] * factor * jit,
                       "tokens_per_s_per_gpu": None if failed else p["tokens_per_s_total"] * factor * jit},
    }


def make_zip(path, stages=("8b-bf16", "8b-fp8"), repeats=2, tweak=None, status_override=None, prefix=""):
    """tweak(stage, cfg, conc, rep) -> kwargs for make_run; status_override: {stage: [status dicts]}."""
    with zipfile.ZipFile(path, "w") as z:
        z.writestr(prefix + "run_manifest.json", json.dumps({"date": "2026-12-06", "stages": " ".join(stages), "repeats": repeats}))
        for s in stages:
            z.writestr("%s%s/env.json" % (prefix, s), json.dumps({"packages": {"vllm": "0.34.0"}, "platform": "Linux-aarch64"}))
            z.writestr("%s%s/sweep_status.json" % (prefix, s),
                       json.dumps((status_override or {}).get(s, [{"config": c, "status": "ok"} for c in CONFIGS])))
            for cfg in CONFIGS:
                kv = pred_row(s, cfg, 1)["kv"]["tokens"]
                z.writestr("%s%s/logs/%s.server.log" % (prefix, s, cfg),
                           "INFO starting\nINFO GPU KV cache size: %s tokens\nINFO Maximum concurrency 19.41x\n" % format(int(kv * 0.95), ","))
                for conc in CONCS:
                    for rep in range(repeats):
                        kw = tweak(s, cfg, conc, rep) if tweak else {}
                        if kw is None:
                            continue
                        r = make_run(s, cfg, conc, rep, **kw)
                        base = "%s%s/runs/%s_c%d_r%d" % (prefix, s, cfg, conc, rep)
                        z.writestr(base + ".json", json.dumps(r))
                        z.writestr(base + ".csv", "t_s,power_w\n" if kw.get("power") == "empty" else "t_s,power_w\n0,4\n1,9\n")
    return path


def run_score(zp, **kw):
    return sg.score(sg.Source(zp), PRED, **kw)


def cell(d, stage, cfg, conc):
    return next(c for c in d["cells"] if (c["stage"], c["config"], c["concurrency"]) == (stage, cfg, conc))


@pytest.fixture()
def full(tmp_path):
    return make_zip(str(tmp_path / "full.zip"))


def test_full_zip_scores_every_cell(full):
    d = run_score(full)
    assert len(d["cells"]) == 19 and d["synthetic"]
    scored = [c for c in d["cells"] if c["stage"] != "70b-fp8"]
    assert all(c["state"] == "scored" and c["repeats_used"] == 2 for c in scored)
    assert [c["state"] for c in d["cells"] if c["stage"] == "70b-fp8"] == ["missing"] * 3
    m = cell(d, "8b-bf16", "baseline", 4)["metrics"]["tokens_per_s_per_user"]
    p = pred_row("8b-bf16", "baseline", 4)["pred"]["tokens_per_s_per_user"]
    assert m["predicted"] == p
    assert m["error_pct"] == pytest.approx(-9.5, abs=0.2)           # 0.9 x (1 + 0.005 mean jitter) - 1
    assert m["position"] == "inside" and m["repeats_agree"] is True
    assert m["spread"]["n"] == 2 and len(m["per_repeat_error_pct"]) == 2


def test_positions_above_and_below(tmp_path):
    zp = make_zip(str(tmp_path / "z.zip"), tweak=lambda s, c, n, r: {"factor": 1.5 if c == "baseline" else 0.5})
    d = run_score(zp)
    assert cell(d, "8b-bf16", "baseline", 1)["metrics"]["tokens_per_s_per_user"]["position"] == "above"
    assert cell(d, "8b-bf16", "prefix_cache", 1)["metrics"]["tokens_per_s_per_user"]["position"] == "below"
    assert d["position_counts"]["tokens_per_s_per_user"]["above"] == 8


def test_kv_capacity_from_log_and_context(full):
    d = run_score(full)
    m = cell(d, "8b-bf16", "baseline", 1)["metrics"]["kv_capacity_sessions"]
    row = pred_row("8b-bf16", "baseline", 1)
    assert m["kv_tokens_logged"] == int(row["kv"]["tokens"] * 0.95)
    assert m["measured"] == pytest.approx(m["kv_tokens_logged"] / 14000, rel=1e-6)
    assert m["kv_tokens_error_pct"] == pytest.approx(-5.0, abs=0.01)


def test_energy_is_a_lower_bound_and_split(full):
    d = run_score(full)
    m = cell(d, "8b-bf16", "baseline", 1)["metrics"]["j_per_task_gpu_dynamic"]
    p = pred_row("8b-bf16", "baseline", 1)["pred"]
    assert m["label"] == "lower bound"
    assert m["predicted"] == pytest.approx(p["j_per_task"] * (1 - p["idle_power_share"]))
    assert m["whole_soc_predicted_j_per_task"] == p["j_per_task"]
    assert m["idle_inclusive_over_whole_soc_ratio"] == pytest.approx(0.5, abs=0.01)
    names = " ".join(n["quantity"] for n in d["not_scorable"])
    assert "box level" in names and "idle_power_share" in names


def test_roofline_reading(full):
    d = run_score(full)
    b = cell(d, "8b-bf16", "baseline", 1)["binding"]
    assert b["weights_gb"] == pytest.approx(16.06)
    assert b["weights_only_ceiling_tok_s_per_user"] == pytest.approx(273 / 16.06, rel=1e-6)
    assert b["fraction_of_weights_only_ceiling"] == pytest.approx(b["measured_tok_s_per_user"] / (273 / 16.06))
    assert b["predicted_binding_limit"] == "memory bandwidth" and b["reading"]
    fp8 = cell(d, "8b-fp8", "baseline", 1)["binding"]
    assert fp8["weights_gb"] == pytest.approx(8.03)


def test_missing_stage_is_reported_not_raised(tmp_path):
    d = run_score(make_zip(str(tmp_path / "p.zip"), stages=("8b-bf16",)))
    fp8 = [c for c in d["cells"] if c["stage"] == "8b-fp8"]
    assert len(fp8) == 8 and all(c["state"] == "missing" and "not in the zip" in c["issues"][0] for c in fp8)
    st = {s["stage"]: s for s in d["stages"]}
    assert st["8b-bf16"]["present"] and st["8b-bf16"]["cells_scored"] == 8
    assert not st["8b-fp8"]["present"] and st["8b-fp8"]["cells_scored"] == 0
    md = sg.render_md(d)
    assert "Not in the zip" in md and "Stage 8b-fp8" in md


def test_empty_zip_and_no_runs(tmp_path):
    zp = str(tmp_path / "e.zip")
    with zipfile.ZipFile(zp, "w") as z:
        z.writestr("run_manifest.json", "{}")
    d = run_score(zp)
    assert all(c["state"] == "missing" for c in d["cells"]) and any("nothing to score" in w for w in d["warnings"])
    assert "No cell was scored" in sg.render_md(d)


def test_failed_configuration_and_failed_run(tmp_path):
    status = {"8b-bf16": [{"config": "baseline", "status": "ok"}, {"config": "prefix_cache", "status": "run_failed", "error": "RuntimeError: no successful requests"}],
              "8b-fp8": [{"config": "baseline", "status": "server_failed", "log_tail": "boom"}, {"config": "prefix_cache", "status": "ok"}]}

    def tweak(s, c, n, r):
        if s == "8b-bf16" and c == "prefix_cache" and n == 8:
            return {"failed": True}
        if s == "8b-fp8" and c == "baseline":
            return None                                        # the server never started: no runs
        return {}
    d = run_score(make_zip(str(tmp_path / "f.zip"), tweak=tweak, status_override=status))
    c = cell(d, "8b-bf16", "prefix_cache", 8)
    assert c["state"] == "failed" and c["metrics"] == {} and any("no successful requests" in i for i in c["issues"])
    assert any("run_failed" in i for i in c["issues"])
    assert cell(d, "8b-bf16", "prefix_cache", 4)["state"] == "scored"
    assert any("run_failed" in i for i in cell(d, "8b-bf16", "prefix_cache", 4)["issues"])      # configuration status shown on its cells
    f8 = cell(d, "8b-fp8", "baseline", 1)
    assert f8["state"] == "failed" and any("server_failed" in i for i in f8["issues"])
    assert any("did not finish" in w for w in d["warnings"])
    sg.render_md(d)


def test_one_repeat_failed_gives_partial(tmp_path):
    d = run_score(make_zip(str(tmp_path / "r.zip"), tweak=lambda s, c, n, r: {"failed": True} if (s, c, n, r) == ("8b-bf16", "baseline", 4, 1) else {}))
    c = cell(d, "8b-bf16", "baseline", 4)
    assert c["state"] == "partial" and c["repeats_found"] == 2 and c["repeats_used"] == 1
    m = c["metrics"]["tokens_per_s_per_user"]
    assert m["spread"]["n"] == 1 and m["repeats_agree"] is None and m["spread"]["sd"] is None


def test_repeats_that_disagree(tmp_path):
    d = run_score(make_zip(str(tmp_path / "d.zip"), tweak=lambda s, c, n, r: {"factor": 0.9 if r == 0 else 1.6} if (s, c, n) == ("8b-bf16", "baseline", 8) else {}))
    m = cell(d, "8b-bf16", "baseline", 8)["metrics"]["tokens_per_s_per_user"]
    assert m["repeats_agree"] is False and m["spread"]["cv_pct"] > 10
    assert len({sg.position(e, 10.0) for e in m["per_repeat_error_pct"]}) == 2
    assert any(x["config"] == "baseline" and x["concurrency"] == 8 and x["metric"] == "tokens_per_s_per_user" for x in d["repeats_disagree"])
    assert "Repeats disagree" in sg.render_md(d) and "NO" in sg.render_md(d)


def test_empty_power_trace(tmp_path):
    d = run_score(make_zip(str(tmp_path / "pw.zip"), tweak=lambda s, c, n, r: {"power": "empty"} if (s, c, n) == ("8b-bf16", "baseline", 1) else {}))
    c = cell(d, "8b-bf16", "baseline", 1)
    j = c["metrics"]["j_per_task_gpu_dynamic"]
    assert j["status"] == "no data" and j["measured"] is None and j["position"] is None
    assert any("power trace is empty" in i for i in c["issues"])
    assert c["metrics"]["tokens_per_s_per_user"]["status"] == "scored"            # the rest still scores
    md = sg.render_md(d)
    assert "no data" in md
    # one repeat empty, one fine: the J figure comes from the good repeat only
    d2 = run_score(make_zip(str(tmp_path / "pw2.zip"), tweak=lambda s, c, n, r: {"power": "empty"} if (s, c, n, r) == ("8b-bf16", "baseline", 1, 0) else {}))
    j2 = cell(d2, "8b-bf16", "baseline", 1)["metrics"]["j_per_task_gpu_dynamic"]
    assert j2["status"] == "scored" and j2["spread"]["n"] == 1 and j2["per_repeat"][0] is None


def test_empty_csv_only(tmp_path):
    """The record claims samples but the CSV in the zip holds only a header."""
    zp = str(tmp_path / "csv.zip")
    make_zip(zp, stages=("8b-bf16",), repeats=1)
    out = str(tmp_path / "csv2.zip")
    with zipfile.ZipFile(zp) as zi, zipfile.ZipFile(out, "w") as zo:
        for n in zi.namelist():
            zo.writestr(n, "t_s,power_w\n" if n.endswith("baseline_c1_r0.csv") else zi.read(n))
    j = cell(run_score(out), "8b-bf16", "baseline", 1)["metrics"]["j_per_task_gpu_dynamic"]
    assert j["status"] == "no data"


def test_missing_kv_log_and_unreadable_members(tmp_path):
    zp = str(tmp_path / "k.zip")
    make_zip(zp, stages=("8b-bf16",), repeats=1)
    out = str(tmp_path / "k2.zip")
    with zipfile.ZipFile(zp) as zi, zipfile.ZipFile(out, "w") as zo:
        for n in zi.namelist():
            if n.endswith("logs/baseline.server.log"):
                zo.writestr(n, "no cache line here\n")
            elif n.endswith("prefix_cache_c4_r0.json") or n.endswith("sweep_status.json"):
                zo.writestr(n, "{not json")
            else:
                zo.writestr(n, zi.read(n))
    d = run_score(out)
    kv = cell(d, "8b-bf16", "baseline", 1)["metrics"]["kv_capacity_sessions"]
    assert kv["status"] == "no data" and "no 'GPU KV cache size'" in kv["note"]
    assert cell(d, "8b-bf16", "prefix_cache", 4)["state"] == "missing"
    assert any("unreadable" in w for w in d["warnings"])


def test_short_session_counts_flagged(tmp_path):
    d = run_score(make_zip(str(tmp_path / "s.zip"), stages=("8b-bf16",), tweak=lambda s, c, n, r: {"short": True}))
    assert any("5 of 12 sessions finished" in i for i in cell(d, "8b-bf16", "baseline", 1)["issues"])


def test_nested_prefix_and_directory_input(tmp_path):
    zp = make_zip(str(tmp_path / "n.zip"), stages=("8b-bf16",), prefix="gb10_out/")
    assert cell(run_score(zp), "8b-bf16", "baseline", 1)["state"] == "scored"
    root = tmp_path / "dir"
    with zipfile.ZipFile(zp) as z:
        z.extractall(root)
    assert cell(run_score(str(root)), "8b-bf16", "baseline", 16)["state"] == "scored"


def test_unknown_stage_is_warned(tmp_path):
    zp = str(tmp_path / "u.zip")
    with zipfile.ZipFile(zp, "w") as z:
        z.writestr("mystery/runs/x.json", json.dumps(make_run("8b-bf16", "baseline", 1, 0)))
    d = run_score(zp)
    assert any("mystery" in w and "not scored" in w for w in d["warnings"])


def test_prediction_file_is_not_modified(full, tmp_path):
    before = open(sg.PREDICTION, "rb").read()
    run_score(full)
    out = tmp_path / "o"
    sg.main([full, "--out-dir", str(out)])
    assert open(sg.PREDICTION, "rb").read() == before


def test_cli_writes_json_md_and_chart(full, tmp_path):
    out = tmp_path / "out"
    r = subprocess.run([sys.executable, os.path.join(HERE, "score_gb10.py"), full, "--out-dir", str(out)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    d = json.load(open(out / "inv26b_gb10_score.json"))
    assert d["schema"] == "inv26b_gb10_score_v1" and d["chart"] == "inv26b_gb10_tokens_per_user.png"
    assert (out / "inv26b_gb10_tokens_per_user.png").stat().st_size > 5000
    md = (out / "inv26b_gb10_score.md").read_text()
    assert md == sg.render_md(d)                                             # the md is generated from the json
    assert "Synthetic input" in md and "Not scorable here" in md and "lower bound" in md
    for banned in (" we ", " our ", " us ", "post hoc", "added later"):
        assert banned not in md.lower()


def test_cli_partial_zip_and_bad_inputs(tmp_path):
    zp = make_zip(str(tmp_path / "p.zip"), stages=("8b-bf16",))
    out = tmp_path / "o"
    r = subprocess.run([sys.executable, os.path.join(HERE, "score_gb10.py"), zp, "--out-dir", str(out)], capture_output=True, text=True)
    assert r.returncode == 0 and "scored 8 of 19" in r.stdout
    bad = tmp_path / "bad.zip"
    bad.write_text("not a zip")
    r = subprocess.run([sys.executable, os.path.join(HERE, "score_gb10.py"), str(bad), "--out-dir", str(out)], capture_output=True, text=True)
    assert r.returncode != 0 and "cannot read the results" in r.stderr and "Traceback" not in r.stderr
    r = subprocess.run([sys.executable, os.path.join(HERE, "score_gb10.py"), zp, "--prediction", str(tmp_path / "nope.json")], capture_output=True, text=True)
    assert r.returncode != 0 and "cannot read the prediction" in r.stderr
