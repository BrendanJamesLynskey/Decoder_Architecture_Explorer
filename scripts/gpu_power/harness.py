#!/usr/bin/env python3
"""GPU energy harness for agentic serving (INV-04): vLLM server, agent-session load, NVML power, per-run report.

    python3 harness.py plan  --preset colab                       # print the sweep, start nothing
    python3 harness.py sweep --preset colab --out OUT [--model M] # needs a GPU, vLLM and pynvml (owner-run)
    python3 harness.py run   --url http://127.0.0.1:8000 --model M --levers prefix_caching --out OUT

Each run (configuration x concurrency x repeat) is: idle power for idle_s with the server loaded and no requests;
warm-up (a few sessions, so the shared prefix is cached when the lever is on, the steady state of an agent fleet);
the measured window (a fixed number of sessions, so energy per task is defined); one JSON and one power CSV.
Run files are written under OUT/runs/. `zip` packs OUT as gpu_power_results.zip for analyse.py.
"""
import argparse
import json
import os
import platform
import re
import signal
import subprocess
import sys
import time
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common  # noqa: E402
import loadgen  # noqa: E402
import power  # noqa: E402

SCHEMA = "gpu_power_run_v1"


def prom(text, names):
    """Sum of the samples of the first metric name that exists in a Prometheus text page, else None."""
    for n in names:
        tot, seen = 0.0, False
        for line in text.splitlines():
            if line.startswith(n) and not line.startswith("#"):
                m = re.match(r"^%s(\{[^}]*\})?\s+([0-9.eE+-]+)$" % re.escape(n), line)
                if m:
                    tot += float(m.group(2))
                    seen = True
        if seen:
            return tot
    return None


def scrape(client):
    try:
        status, text = client.get("/metrics")
    except Exception:
        return None
    if status != 200:
        return None
    # The docs (usage/metrics) list vllm:prefix_cache_hits / vllm:prefix_cache_queries as counters; Prometheus exposes
    # counters with a _total suffix (the exposed form is unverified, so both are tried). The old hit-rate gauge was
    # replaced by these counters (docs); its name is kept only as a fallback for old servers.
    return {"hits": prom(text, ["vllm:prefix_cache_hits_total", "vllm:prefix_cache_hits"]),
            "queries": prom(text, ["vllm:prefix_cache_queries_total", "vllm:prefix_cache_queries"]),
            "old_rate": prom(text, ["vllm:gpu_prefix_cache_hit_rate"])}


def cache_hit(m0, m1):
    """Prefix-cache hit rate over the window from the counter deltas (tokens hit / tokens queried). None if the
    counters do not exist; a server with the lever off reports zero queries, which gives None, not 0."""
    if m0 and m1 and m0["hits"] is not None and m1["hits"] is not None and m1["queries"] is not None:
        dq = m1["queries"] - m0["queries"]
        if dq > 0:
            return {"rate": (m1["hits"] - m0["hits"]) / dq, "source": "vllm:prefix_cache_{hits,queries}_total delta",
                    "queried_tokens": dq}
    if m1 and m1.get("old_rate") is not None:
        return {"rate": m1["old_rate"], "source": "vllm:gpu_prefix_cache_hit_rate gauge (since server start)",
                "queried_tokens": None}
    return None


def run_one(client, tok, sampler, out_dir, cfg_name, lev, conc, rep, params, info, cfg, meta, sleep=time.sleep):
    """One run. cfg: sessions_per_run, idle_s, warmup_s, wait_cap_s, max_model_len, max_steps. Returns the run dict."""
    os.makedirs(os.path.join(out_dir, "runs"), exist_ok=True)
    base = "%s_c%d_r%d" % (cfg_name, conc, rep)
    csv_path = os.path.join(out_dir, "runs", base + ".csv")
    log = power.PowerLogger(csv_path, sampler, hz=cfg.get("hz", 20.0)).start()
    seed = 1000 * rep + conc
    try:
        # 1. idle, server loaded, no requests
        i0, i1 = power.measure_idle(log, cfg["idle_s"], sleep)
        # 2. warm-up with sessions of another seed
        w_n = max(conc, 2)
        warm = loadgen.build_sessions(params, w_n, seed + 777)
        deadline = cfg["warmup_s"]
        w = loadgen.run_load(client, tok, warm, conc, cfg["max_model_len"], cfg["wait_cap_s"], lev.structured,
                             common.TOOL_CALL_SCHEMA, sid0=10_000, max_steps=3, deadline_s=deadline,
                             natural_stop=bool(cfg.get("natural_stop")))
        # 3. measured window
        n_sessions = max(4, min(cfg["sessions_per_run"], 3 * conc))      # three rounds per thread, at least four
        sessions = loadgen.build_sessions(params, n_sessions, seed)
        m0 = scrape(client)
        a0 = log.now()
        t_mono0 = time.monotonic()
        res = loadgen.run_load(client, tok, sessions, conc, cfg["max_model_len"], cfg["wait_cap_s"], lev.structured,
                               common.TOOL_CALL_SCHEMA, sid0=0, max_steps=cfg.get("max_steps"),
                               natural_stop=bool(cfg.get("natural_stop")), keep_stats=bool(cfg.get("output_stats")))
        a1 = log.now()
        m1 = scrape(client)
        sleep(2.5 / cfg.get("hz", 20.0))        # one more sample after the window end, so the counter brackets it
    finally:
        log.stop()
    rows = power.read_csv(csv_path)
    idle = power.window_energy(rows, i0, i1)
    win = power.window_energy(rows, a0, a1)
    lat = loadgen.latency_summary(res["records"])
    T = a1 - a0
    tasks = max(res["sessions_done"], 1)
    toks = lat["output_tokens"]
    active_j = win["joules"] - idle["mean_w"] * T
    per_user = lat["tokens_per_s_per_user_mean"]
    run = {
        "schema": SCHEMA, "synthetic": False, "config": cfg_name, "levers": lev.to_dict(), "concurrency": conc,
        "repeat": rep, "seed": seed, "meta": meta,
        "workload": {"summary": loadgen.summarise_sessions(sessions, cfg["wait_cap_s"]), "scaling": info,
                     "tool_wait_cap_s": cfg["wait_cap_s"], "history_mode": res["history_mode"],
                     "natural_stop": bool(cfg.get("natural_stop")),
                     "structured_field": client.structured_field},
        "timing": {"idle_s": i1 - i0, "window_s": T, "warmup_sessions_done": w["sessions_done"],
                   "sessions_planned": len(sessions), "sessions_done": res["sessions_done"]},
        "idle": {"power_w": idle["mean_w"], "method": idle["method"]},
        "energy": {"window_j": win["joules"], "method": win["method"], "mean_power_w": win["mean_w"],
                   "counter_vs_integral": win["counter_vs_integral"], "samples": win["samples"],
                   "idle_inclusive_j_per_output_token": win["joules"] / toks if toks else None,
                   "active_j_per_output_token": active_j / toks if toks else None,
                   "j_per_task": win["joules"] / tasks, "active_j_per_task": active_j / tasks,
                   "note": "idle_inclusive = whole window including tool waits; active = window minus this run's idle "
                           "power x window length"},
        "latency": lat,
        "throughput": {"tokens_per_s_per_gpu": toks / T if T > 0 else None, "tokens_per_s_per_user": per_user,
                       "tasks_per_s": tasks / T if T > 0 else None},
        "prefix_cache": cache_hit(m0, m1),
        "power_csv": "runs/" + base + ".csv", "sampler_errors": log.errors, "sample_rows": log.rows,
    }
    if cfg.get("output_stats"):
        # INV-22b: the outputs themselves (token ids) and their repetition shares, so that the acceptance of an n-gram drafter can be
        # traced to the prompt or to the model repeating itself. Off by default (the respec run of 5 Dec 2026 stored neither).
        run["output_repetition"] = loadgen.output_repetition(res["records"])
        run["outputs_file"] = "runs/" + base + "_outputs.json"
        outs = [{"session": r["session"], "step": r["step"], "prompt_len": r["prompt_len"], "planned_out": r["planned_out"],
                 "n_out": r["n_out"], "stopped_early": r["n_out"] < r["planned_out"], "out_stats": r.get("out_stats"),
                 "out_ids": r["out_ids"]} for r in res["records"] if r.get("ok")]
        with open(os.path.join(out_dir, "runs", base + "_outputs.json"), "w") as f:
            json.dump({"schema": "gpu_power_outputs_v1", "run": base, "natural_stop": bool(cfg.get("natural_stop")), "requests": outs}, f)
    with open(os.path.join(out_dir, "runs", base + ".json"), "w") as f:
        json.dump(run, f, indent=1, sort_keys=True)
    return run


# --------------------------------------------------------------------------------------------- environment
def env_info(sampler, prompt_generator=None):
    d = {"prompt_generator": {"version": prompt_generator or loadgen.PROMPT_GENERATOR_VERSION,
                              "note": "loadgen.py: 1 = legacy (4 Dec 2026 Colab L4 run), 2 = seeded Zipf lexicon, no doubling"},
         "python": platform.python_version(), "platform": platform.platform(), "gpu": sampler.info() if sampler else None,
         "packages": {}}
    for pkg in ("vllm", "torch", "transformers", "nvidia-ml-py", "numpy"):
        try:
            from importlib.metadata import version
            d["packages"][pkg] = version(pkg)
        except Exception:
            d["packages"][pkg] = None
    try:
        import torch
        d["cuda_runtime"] = torch.version.cuda
    except Exception:
        d["cuda_runtime"] = None
    try:
        d["nvidia_smi_header"] = subprocess.run(["nvidia-smi"], capture_output=True, text=True, timeout=20).stdout[:600]
    except Exception:
        d["nvidia_smi_header"] = None
    d["vllm_pin"], d["nvml_pin"] = common.VLLM_PIN, common.NVML_PIN
    return d


def wait_healthy(client, proc, timeout):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            return False
        try:
            if client.get("/health", 3)[0] == 200:
                return True
        except Exception:
            pass
        time.sleep(3)
    return False


def make_sampler(args):
    """NVML through pynvml (default) or, with --sampler smi (INV-26: the DGX Spark's unified memory), nvidia-smi at 10 Hz."""
    if getattr(args, "sampler", "nvml") == "smi":
        return power.SmiSampler(args.gpu, period_ms=max(100, int(1000 / args.hz)))
    return power.NvmlSampler(args.gpu)


def stop_server(proc, sampler=None):
    if proc.poll() is None:
        proc.send_signal(signal.SIGINT)
        try:
            proc.wait(60)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
    if sampler and getattr(sampler, "unified", False):      # unified memory: no separate GPU memory to wait on
        time.sleep(10)
        return
    if sampler:                                 # wait for the GPU memory to be released before the next server
        for _ in range(30):
            if sampler()["mem_used_mb"] < 800:
                return
            time.sleep(2)


def tail(path, n=40):
    try:
        return "".join(open(path, errors="replace").readlines()[-n:])
    except OSError:
        return ""


def get_tokenizer(model, loader=None, generator=None):
    """The load generator's token source: the model's tokenizer wrapped in loadgen.TokenSource (which supplies .ids),
    or seeded random ids when the tokenizer cannot be loaded. Never the raw tokenizer: run_session calls tok.ids()."""
    try:
        if loader is None:
            from transformers import AutoTokenizer
            loader = AutoTokenizer.from_pretrained
        return loadgen.TokenSource(loader(model), generator=generator or loadgen.PROMPT_GENERATOR_VERSION)
    except Exception as e:
        print("tokenizer unavailable (%s): random token ids, n-gram speculation will see no repetition" % e)
        return loadgen.TokenSource(None, generator=generator or loadgen.PROMPT_GENERATOR_VERSION)


def build_plan(args, choice):
    p = dict(common.SWEEP_PRESETS[args.preset])
    for k in ("concurrency", "repeats", "sessions_per_run", "idle_s", "warmup_s"):
        v = getattr(args, k, None)
        if v is not None:
            p[k] = v
    plan = common.lever_plan("smoke" if args.preset == "smoke" else "levers")
    levers = args.levers or p.get("levers")          # a preset may name its configurations (respec)
    if levers:
        keep = set(levers.split(","))
        plan = [l for l in plan if l.name in keep]
    if args.skip_kv_fp8:
        plan = [l for l in plan if not l.kv_fp8]
    for k in ("natural_stop", "output_stats"):          # a preset may switch these on (respec_eos); a flag switches them on for any preset
        if getattr(args, k, False):
            p[k] = True
    return plan, p


def cmd_plan(args):
    choice = {"model": args.model or "(by GPU memory)", "max_model_len": args.max_model_len or "(by model)"}
    plan, p = build_plan(args, choice)
    runs = len(plan) * len(p["concurrency"]) * p["repeats"]
    per_run = p["idle_s"] + p["warmup_s"] + 60.0
    est_min = (runs * per_run + len(plan) * 100) / 60.0
    print(json.dumps({"preset": args.preset, "configs": [l.name for l in plan], "sweep": p, "runs": runs,
                      "rough_minutes": round(est_min), "model": choice,
                      "vllm_pin": common.VLLM_PIN}, indent=1))


def cmd_sweep(args):
    sampler = make_sampler(args)
    gpu = sampler.info()
    if gpu["mig_enabled"] and not args.allow_mig:
        sys.exit("MIG is enabled on this GPU: a MIG slice shares the board and its power reading. Use a whole GPU "
                 "(or --allow-mig, which marks every run as shared).")
    token = bool(os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN"))
    choice = common.pick_model(gpu["memory_gb"], gpu["compute_capability"], token)
    if args.model:
        choice["model"] = args.model
        choice["sim_model"] = args.sim_model
    if args.max_model_len:
        choice["max_model_len"] = args.max_model_len
    if args.dtype:
        choice["dtype"] = args.dtype
    if gpu["compute_capability"] < 8.0 and not args.keep_kv_fp8:
        args.skip_kv_fp8 = True                 # fp8 KV cache needs compute capability 8.0 or later (assumption)
    plan, p = build_plan(args, choice)
    os.makedirs(os.path.join(args.out, "logs"), exist_ok=True)
    env = env_info(sampler, args.prompt_generator)
    vllm_v = env["packages"].get("vllm") or "0.0.0"
    meta = {"gpu": gpu, "model": choice, "env_file": "env.json", "gpu_index": args.gpu, "allow_mig": args.allow_mig,
            "vllm_version": vllm_v, "prompt_generator": args.prompt_generator, "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    json.dump({**env, "choice": choice, "sweep": {**p, "hz": args.hz}, "plan": [l.to_dict() | {"name": l.name} for l in plan],
               "skipped_levers": ["kv_fp8 (compute capability < 8.0)"] if args.skip_kv_fp8 else []},
              open(os.path.join(args.out, "env.json"), "w"), indent=1)
    tok = get_tokenizer(choice["model"], generator=args.prompt_generator)
    max_conc = max(p["concurrency"])
    params, info = loadgen.scaled_params(loadgen.load_fit(args.trace_class), choice["max_model_len"],
                                         max_steps=args.max_steps, max_output=args.max_output)
    info["trace_class"] = args.trace_class
    info["prompt_generator"] = args.prompt_generator
    json.dump(info, open(os.path.join(args.out, "workload_scaling.json"), "w"), indent=1)
    status = []
    for lev in plan:
        name = lev.name
        cmd = common.server_cmd(choice["model"], args.port, lev, choice["dtype"], choice["max_model_len"], max_conc,
                                args.spec_draft, extra=args.vllm_arg or [])
        logp = os.path.join(args.out, "logs", name + ".server.log")
        print("== %s: %s" % (name, " ".join(cmd)), flush=True)
        proc = subprocess.Popen(cmd, stdout=open(logp, "w"), stderr=subprocess.STDOUT, env=os.environ.copy())
        client = loadgen.Client("http://127.0.0.1:%d" % args.port, choice["model"])
        ok = wait_healthy(client, proc, args.start_timeout)
        if not ok and "unrecognized arguments" in tail(logp, 80) and "--disable-" in " ".join(cmd):
            cmd = common.server_cmd(choice["model"], args.port, lev, choice["dtype"], choice["max_model_len"], max_conc,
                                    args.spec_draft, extra=args.vllm_arg or [], negate="no-enable")
            print("   retrying with --no-enable-... spelling", flush=True)
            proc = subprocess.Popen(cmd, stdout=open(logp, "w"), stderr=subprocess.STDOUT, env=os.environ.copy())
            ok = wait_healthy(client, proc, args.start_timeout)
        if not ok:
            status.append({"config": name, "status": "server_failed", "log_tail": tail(logp)})
            stop_server(proc, sampler)
            print("server failed for", name, flush=True)
            continue
        if lev.structured:
            f = client.probe_structured(common.TOOL_CALL_SCHEMA, [common.structured_field(vllm_v),
                                                                 "guided_json" if common.structured_field(vllm_v) ==
                                                                 "structured_outputs" else "structured_outputs"])
            if f is None:
                status.append({"config": name, "status": "structured_output_unsupported"})
                stop_server(proc, sampler)
                continue
        cfg = {"sessions_per_run": p["sessions_per_run"], "idle_s": p["idle_s"], "warmup_s": p["warmup_s"],
               "wait_cap_s": args.wait_cap_s, "max_model_len": choice["max_model_len"], "max_steps": args.max_steps,
               "hz": args.hz, "natural_stop": p.get("natural_stop", False), "output_stats": p.get("output_stats", False)}
        try:
            for conc in p["concurrency"]:
                for rep in range(p["repeats"]):
                    r = run_one(client, tok, sampler, args.out, name, lev, conc, rep, params, info, cfg,
                                {**meta, "server_cmd": cmd})
                    print("   c=%d r=%d: %.1f s, %.2f J/token (idle-inclusive), %s" % (
                        conc, rep, r["timing"]["window_s"], r["energy"]["idle_inclusive_j_per_output_token"] or -1,
                        r["energy"]["method"]), flush=True)
                    lat = r.get("latency", {})
                    if not lat.get("requests_ok"):
                        raise RuntimeError("no successful requests in the measured window (%d failed; errors: %s)"
                                           % (lat.get("requests_failed", 0), "; ".join(lat.get("errors", [])) or "none"))
            status.append({"config": name, "status": "ok"})
        except Exception as e:
            status.append({"config": name, "status": "run_failed", "error": "%s: %s" % (type(e).__name__, e)})
        stop_server(proc, sampler)
    json.dump(status, open(os.path.join(args.out, "sweep_status.json"), "w"), indent=1)
    zip_results(args.out)
    print("status:", json.dumps(status))
    bad = [x for x in status if x["status"] != "ok"]
    if bad:
        print("\n*** %d of %d configurations did not produce a valid run; see the errors above and sweep_status.json ***"
              % (len(bad), len(status)), flush=True)


def cmd_run(args):
    """One configuration against a server that is already running (started by the owner with the matching flags)."""
    sampler = make_sampler(args)
    lev = common.Levers.from_dict({k: True for k in (args.levers.split(",") if args.levers else [])})
    client = loadgen.Client(args.url, args.model)
    tok = get_tokenizer(args.model, generator=args.prompt_generator)
    ml = args.max_model_len or 16384
    params, info = loadgen.scaled_params(loadgen.load_fit(args.trace_class), ml, max_steps=args.max_steps,
                                         max_output=args.max_output)
    p = common.SWEEP_PRESETS[args.preset]
    env = env_info(sampler, args.prompt_generator)
    if lev.structured:
        client.probe_structured(common.TOOL_CALL_SCHEMA, ["structured_outputs", "guided_json"])
    cfg = {"sessions_per_run": args.sessions_per_run or p["sessions_per_run"], "idle_s": args.idle_s or p["idle_s"],
           "warmup_s": args.warmup_s or p["warmup_s"], "wait_cap_s": args.wait_cap_s, "max_model_len": ml,
           "max_steps": args.max_steps, "hz": args.hz,
           "natural_stop": bool(p.get("natural_stop") or args.natural_stop), "output_stats": bool(p.get("output_stats") or args.output_stats)}
    meta = {"gpu": sampler.info(), "model": {"model": args.model, "max_model_len": ml, "sim_model": args.sim_model},
            "vllm_version": env["packages"].get("vllm"), "server_cmd": "started by the owner",
            "prompt_generator": args.prompt_generator}
    os.makedirs(args.out, exist_ok=True)
    json.dump(env, open(os.path.join(args.out, "env.json"), "w"), indent=1)
    run_one(client, tok, sampler, args.out, lev.name, lev, args.concurrency, args.repeat, params, info, cfg, meta)


def zip_results(out, name="gpu_power_results.zip"):
    zp = os.path.join(out, name)
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
        for root, _, files in os.walk(out):
            for f in files:
                full = os.path.join(root, f)
                if full != zp:
                    z.write(full, os.path.relpath(full, out))
    return zp


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common_args(a):
        a.add_argument("--preset", choices=sorted(common.SWEEP_PRESETS), default="colab")
        a.add_argument("--model")
        a.add_argument("--sim-model", help="Disaggregated_Inference_Sim model name for the comparison, if --model is custom")
        a.add_argument("--max-model-len", type=int)
        a.add_argument("--trace-class", default=common.TRACE_CLASS, help="INV-03 class: interactive, unattended, subagent, ...")
        a.add_argument("--max-steps", type=int, default=common.MAX_STEPS, help="cap on steps per session (run time)")
        a.add_argument("--max-output", type=int, default=common.MAX_OUTPUT, help="cap on output tokens per step after scaling")
        a.add_argument("--wait-cap-s", type=float, default=common.WAIT_CAP_S, help="cap on one tool wait, seconds (heavy tail)")
        a.add_argument("--prompt-generator", type=int, choices=loadgen.PROMPT_GENERATORS, default=loadgen.PROMPT_GENERATOR_VERSION,
                       help="prompt text generator: 2 (default) seeded Zipf lexicon, no doubling; 1 reproduces the 4 Dec 2026 Colab L4 run")
        a.add_argument("--natural-stop", action="store_true", dest="natural_stop",
                       help="let the model stop before the planned output length (no min_tokens, no ignore_eos); preset respec_eos sets it")
        a.add_argument("--output-stats", action="store_true", dest="output_stats",
                       help="store each run's output token ids and their repetition shares (runs/<run>_outputs.json); preset respec_eos sets it")
        a.add_argument("--hz", type=float, default=20.0)
        a.add_argument("--gpu", type=int, default=0)
        a.add_argument("--sampler", choices=("nvml", "smi"), default="nvml",
                       help="power source: nvml (pynvml, the default) or smi (nvidia-smi at 10 Hz, for unified-memory machines such as the DGX Spark)")
        a.add_argument("--out", default="gpu_power_out")
    p = sub.add_parser("plan", help="print the sweep and start nothing")
    common_args(p)
    p.add_argument("--levers", help="comma list of configuration names to keep")
    p.add_argument("--skip-kv-fp8", action="store_true")
    p.add_argument("--concurrency", type=int, nargs="+")
    p.add_argument("--repeats", type=int)
    p.add_argument("--sessions-per-run", type=int, dest="sessions_per_run")
    p.add_argument("--idle-s", type=float, dest="idle_s")
    p.add_argument("--warmup-s", type=float, dest="warmup_s")
    p.set_defaults(fn=cmd_plan)
    s = sub.add_parser("sweep", help="start vLLM per configuration and run the sweep (GPU, owner-run)")
    common_args(s)
    s.add_argument("--levers", help="comma list of configuration names to keep, e.g. baseline,prefix_cache,all_on")
    s.add_argument("--skip-kv-fp8", action="store_true")
    s.add_argument("--keep-kv-fp8", action="store_true", help="try fp8 KV even below compute capability 8.0")
    s.add_argument("--concurrency", type=int, nargs="+")
    s.add_argument("--repeats", type=int)
    s.add_argument("--sessions-per-run", type=int, dest="sessions_per_run")
    s.add_argument("--idle-s", type=float, dest="idle_s")
    s.add_argument("--warmup-s", type=float, dest="warmup_s")
    s.add_argument("--dtype")
    s.add_argument("--port", type=int, default=8000)
    s.add_argument("--start-timeout", type=int, default=900)
    s.add_argument("--spec-draft", help="draft model for speculative decoding instead of n-gram")
    s.add_argument("--allow-mig", action="store_true")
    s.add_argument("--vllm-arg", action="append", help="extra argument for vllm serve, repeatable")
    s.set_defaults(fn=cmd_sweep)
    r = sub.add_parser("run", help="one run against a running server")
    common_args(r)
    r.add_argument("--url", required=True)
    r.add_argument("--levers", default="")
    r.add_argument("--concurrency", type=int, default=8)
    r.add_argument("--repeat", type=int, default=0)
    r.add_argument("--sessions-per-run", type=int, dest="sessions_per_run")
    r.add_argument("--idle-s", type=float, dest="idle_s")
    r.add_argument("--warmup-s", type=float, dest="warmup_s")
    r.set_defaults(fn=cmd_run)
    z = sub.add_parser("zip", help="pack a results directory as gpu_power_results.zip")
    z.add_argument("--out", default="gpu_power_out")
    z.set_defaults(fn=lambda a: print(zip_results(a.out)))
    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
