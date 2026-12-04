#!/usr/bin/env python3
"""Device-calibration microbenchmarks (INV-07): what a GPU actually achieves, by shape, with NVML power logged.

    python3 bench.py --plan --full                # the plan and its run-time estimate; starts nothing
    python3 bench.py --quick --out ~/bench_quick   # smoke test on a Colab T4 or L4 (minutes)
    python3 bench.py --full  --out ~/bench_full    # the rented-GPU session (about 60 to 75 minutes on an H100)

Benchmarks, each swept over shapes, each timed window at least ``min_time_s`` long with NVML power (INV-04 logger,
scripts/gpu_power/power.py) logged at 10 to 20 Hz:
  membw_stream   achieved memory bandwidth against transfer size (device-to-device copy)
  membw_gather   paged KV-block gathers at vLLM's block size (64 KiB per layer for Llama-3.1-8B), random and sequential
  matmul         bf16 and fp8 against M (1 to 8192), N, K: decode and prefill shapes
  attn_decode    one decode step of attention against context and batch (vLLM's FlashAttention if importable)
  attn_prefill   causal prefill attention against sequence length and batch
  host_copy      host-device bandwidth, pinned and pageable, both directions, KV-block to GiB sizes (the swap path)
  engine_step    time per decode step from the real vLLM engine, Llama-3.1-8B (or the model that fits), batch x context,
                 plus a near-empty step on a tiny model to separate the per-step overhead
  power_idle     idle with nothing loaded; idle with the weights allocated; idle with the engine loaded (60 s each in --full)
  power_util     power against utilisation: duty-cycled matmul, streaming and decode-attention loads

Output: one results zip, ``device_bench_results.zip``, with the environment recorded (device_common.py describes the format).
Every window records its energy: the NVML counter where the GPU has one, integrated power otherwise (power.window_energy).

Not run in the repository's tests: TorchBackend and the engine worker need a GPU, torch and vLLM, and were written without
access to one. The first real run is the Colab quick run; a benchmark that fails there (an API difference, an unsupported
dtype) is recorded in env.json under "skipped" with the reason, and the run continues, so nothing is dropped silently.
The generic runner (run_suite), the plan, the zip writer and the argument parsing are tested with a synthetic backend
(test_device_bench.py).
"""
import argparse
import json
import os
import subprocess
import sys
import time
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "gpu_power"))
import device_common as common  # noqa: E402


class Skip(Exception):
    """A benchmark point that cannot run here (unsupported dtype, out of memory, missing kernel). Recorded, not fatal."""


# ------------------------------------------------------------------------------------------------------ arguments
def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--quick", action="store_const", const="quick", dest="mode", help="smoke test: a few minutes, a small model")
    g.add_argument("--full", action="store_const", const="full", dest="mode", help="the full sweep for a rented GPU")
    ap.add_argument("--plan", action="store_true", help="print the plan and the run-time estimate, then stop (no GPU)")
    ap.add_argument("--out", default="device_bench_out", help="output directory (the zip goes inside it)")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--hz", type=float, default=20.0, help="NVML sampling rate, 10 to 20")
    ap.add_argument("--allow-mig", action="store_true", help="run on a MIG slice (not for a calibration: its power is shared)")
    ap.add_argument("--model", help="engine-step model (default: Llama-3.1-8B-Instruct if a Hugging Face token is set and the "
                                    "GPU has 30 GB or more, else the ungated model that fits; see gpu_power/common.pick_model)")
    ap.add_argument("--tiny-model", default="Qwen/Qwen2.5-0.5B-Instruct", help="model for the near-empty step (overhead)")
    ap.add_argument("--skip", action="append", default=[], choices=["engine", "power", "micro"],
                    help="leave a part out (repeatable); a skipped part is recorded in env.json")
    ap.add_argument("--engine-worker", action="store_true", help=argparse.SUPPRESS)       # internal: the vLLM subprocess
    ap.add_argument("--engine-model", help=argparse.SUPPRESS)
    ap.add_argument("--engine-dtype", default="bfloat16", help=argparse.SUPPRESS)
    ap.add_argument("--engine-role", choices=["sweep", "overhead"], default="sweep", help=argparse.SUPPRESS)
    return ap


def parse_args(argv=None):
    a = build_parser().parse_args(argv)
    if not 10.0 <= a.hz <= 20.0:
        build_parser().error("--hz must be between 10 and 20")
    return a


# ------------------------------------------------------------------------------------------------------ the runner
def run_suite(mode, backend, out_dir, log=print, skip=()):
    """Run every step against ``backend`` and write the results zip. Returns (zip path, records, env). Backend interface:
    env(), measure(bench, params, min_time_s) -> {"time_s","iters","bytes","flops","window"}, idle(state, seconds) and
    duty(kind, duty, seconds) -> {..., "window"}, engine(mode, model_hint) -> (records, skipped), window_power(window) ->
    {"power_w","energy_j","energy_method"}, raw_files() -> {name: path}, close()."""
    c = common.MODES[mode]
    os.makedirs(out_dir, exist_ok=True)
    records, skipped = [], [{"part": p, "reason": "left out with --skip"} for p in skip]
    t_start = time.time()
    if "micro" not in skip:
        pts = common.plan_points(mode)
        for i, p in enumerate(pts):
            for rep in range(c["repeats"]):
                try:
                    m = backend.measure(p["bench"], p["params"], c["min_time_s"])
                except Skip as e:
                    skipped.append({"bench": p["bench"], "params": p["params"], "reason": str(e)})
                    log("skip %s %s: %s" % (p["bench"], p["params"], e))
                    break
                except Exception as e:                      # an API difference must not end a paid session
                    skipped.append({"bench": p["bench"], "params": p["params"], "reason": "%s: %s" % (type(e).__name__, e)})
                    log("FAILED %s %s: %s: %s" % (p["bench"], p["params"], type(e).__name__, e))
                    break
                records.append(dict(bench=p["bench"], params=p["params"], rep=rep, **m))
            if i % 25 == 0:
                log("micro %d/%d" % (i + 1, len(pts)))
    if "power" not in skip:
        for state in ("unloaded", "allocated"):
            try:
                m = backend.idle(state, c["idle_s"])
                records.append(dict(bench="power_idle", params={"state": state}, rep=0, **m))
                log("idle %s done" % state)
            except Exception as e:
                skipped.append({"bench": "power_idle", "params": {"state": state}, "reason": "%s: %s" % (type(e).__name__, e)})
        for kind in common.POWER_KINDS:
            for duty in c["duties"]:
                try:
                    m = backend.duty(kind, duty, c["duty_s"])
                    records.append(dict(bench="power_util", params={"kind": kind, "duty": duty}, rep=0, **m))
                except Exception as e:
                    skipped.append({"bench": "power_util", "params": {"kind": kind, "duty": duty},
                                    "reason": "%s: %s" % (type(e).__name__, e)})
                    break
            log("power_util %s done" % kind)
    if "engine" not in skip:
        try:
            recs, sk = backend.engine(mode)
            records += recs
            skipped += sk
        except Exception as e:
            skipped.append({"part": "engine", "reason": "%s: %s" % (type(e).__name__, e)})
            log("engine part failed: %s: %s" % (type(e).__name__, e))
    # power of every window, from the logger (the counter where there is one)
    for r in records:
        w = r.pop("window", None)
        if w is not None and "power_w" not in r:
            r.update(backend.window_power(w))
            r["window_s"] = w[1] - w[0]
    env = backend.env()
    env.update({"schema": common.SCHEMA_BENCH, "mode": mode, "skipped": skipped, "wall_s": round(time.time() - t_start, 1),
                "plan": {"min_time_s": c["min_time_s"], "repeats": c["repeats"], "idle_s": c["idle_s"]}})
    zpath = write_zip(out_dir, env, records, backend.raw_files())
    backend.close()
    return zpath, records, env


def write_zip(out_dir, env, records, raw_files):
    zpath = os.path.join(out_dir, "device_bench_results.zip")
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("env.json", json.dumps(env, indent=1, sort_keys=True))
        z.writestr("points.jsonl", "".join(json.dumps(r, sort_keys=True) + "\n" for r in records))
        for name, path in sorted(raw_files.items()):
            if os.path.exists(path):
                z.write(path, "power/" + name)
    return zpath


# ------------------------------------------------------------------------------------------------------ real backend
class TorchBackend:
    """Measures on a CUDA GPU with PyTorch. Imports are lazy so the module loads anywhere."""

    def __init__(self, a):
        import torch
        import power
        self.torch, self.a, self.power = torch, a, power
        torch.cuda.set_device(a.gpu)
        self.dev = torch.device("cuda", a.gpu)
        self.sampler = power.NvmlSampler(a.gpu)
        self.info = self.sampler.info()
        if self.info.get("mig_enabled") and not a.allow_mig:
            raise SystemExit("MIG is enabled: a slice shares the board's power reading. Use a whole GPU (or --allow-mig).")
        os.makedirs(a.out, exist_ok=True)
        self.csv = os.path.join(a.out, "power_main.csv")
        self.logger = power.PowerLogger(self.csv, self.sampler, a.hz).start()
        self.rows = None
        self.cap = torch.cuda.get_device_capability(a.gpu)
        self.kernel = self._attention_kernel()
        self.free_bytes = torch.cuda.mem_get_info()[0]

    # -- environment
    def _attention_kernel(self):
        for mod, label in (("vllm.vllm_flash_attn", "vllm_flash_attn"), ("flash_attn", "flash_attn")):
            try:
                m = __import__(mod, fromlist=["x"])
                m.flash_attn_with_kvcache, m.flash_attn_func            # both must exist
                return {"name": label, "version": getattr(m, "__version__", None), "module": mod}
            except Exception:
                continue
        return {"name": "torch.nn.functional.scaled_dot_product_attention", "version": self.torch.__version__, "module": None}

    def env(self):
        t = self.torch
        e = dict(self.info)
        e.update({"torch": t.__version__, "cuda": t.version.cuda, "python": sys.version.split()[0],
                  "attention_kernel": self.kernel, "compute_capability_tuple": list(self.cap),
                  "whole_device": not self.info.get("mig_enabled"), "hz": self.a.hz})
        try:
            import vllm
            e["vllm"] = vllm.__version__
        except Exception:
            e["vllm"] = None
        try:
            e["nvidia_smi_clocks"] = subprocess.run(["nvidia-smi", "--query-gpu=clocks.max.sm,clocks.max.mem,clocks.sm,clocks.mem",
                                                     "--format=csv"], capture_output=True, text=True, timeout=20).stdout
        except Exception:
            e["nvidia_smi_clocks"] = None
        for k in ("engine_model", "engine_dtype", "engine_vllm_args", "engine_attention_backend"):
            if hasattr(self, k):
                e[k] = getattr(self, k)
        return e

    def raw_files(self):
        out = {"power_main.csv": self.csv}
        for n in ("power_engine.csv", "power_overhead.csv"):
            out[n] = os.path.join(self.a.out, n)
        return out

    def close(self):
        self.logger.stop()

    def window_power(self, w):
        if self.rows is None:
            self.logger.stop()
            self.rows = self.power.read_csv(self.csv)
        try:
            e = self.power.window_energy(self.rows, w[0], w[1])
            return {"power_w": e["mean_w"], "energy_j": e["joules"], "energy_method": e["method"]}
        except ValueError:
            return {"power_w": None, "energy_j": None, "energy_method": None}

    # -- timing
    def _time(self, fn, min_time_s):
        """Seconds per call of fn and the logger window of the final timed loop (cuda events around the loop)."""
        t = self.torch
        for _ in range(3):
            fn()
        t.cuda.synchronize()
        n = 1
        while True:
            s, e = t.cuda.Event(enable_timing=True), t.cuda.Event(enable_timing=True)
            s.record()
            for _ in range(n):
                fn()
            e.record()
            e.synchronize()
            ms = s.elapsed_time(e)
            if ms >= min_time_s * 1000.0 or n >= 1 << 22:
                break
            n = max(n * 2, int(n * min_time_s * 1000.0 / max(ms, 1e-3) * 1.2))
        s, e = t.cuda.Event(enable_timing=True), t.cuda.Event(enable_timing=True)
        t.cuda.synchronize()
        w0 = self.logger.now()
        s.record()
        for _ in range(n):
            fn()
        e.record()
        e.synchronize()
        w1 = self.logger.now()
        return s.elapsed_time(e) / 1000.0 / n, n, (w0, w1)

    def _fit_memory(self, nbytes, what):
        if nbytes > 0.8 * self.free_bytes:
            raise Skip("%s needs %.1f GiB, more than 80%% of the free memory" % (what, nbytes / 2 ** 30))

    def measure(self, bench, p, min_time_s):
        t = self.torch
        t.cuda.empty_cache()
        f = getattr(self, "_b_" + bench)
        fn, nbytes, flops = f(p)
        sec, n, window = self._time(fn, min_time_s)
        return {"time_s": sec, "iters": n, "bytes": nbytes, "flops": flops, "window": window}

    # -- benchmarks: each returns (callable, bytes moved per call, flops per call)
    def _b_membw_stream(self, p):
        n = p["buffer_bytes"]
        self._fit_memory(2 * n, "stream copy")
        src = self.torch.empty(n, dtype=self.torch.uint8, device=self.dev)
        dst = self.torch.empty_like(src)
        src.fill_(1)
        self._keep = (src, dst)
        return (lambda: dst.copy_(src)), 2.0 * n, 0.0

    def _b_membw_gather(self, p):
        t = self.torch
        nb, bb = p["blocks"], p["block_bytes"]
        pool_blocks = max(nb * 4, min(2 ** 17, int(0.25 * self.free_bytes // bb)))
        self._fit_memory(pool_blocks * bb + nb * bb, "gather pool")
        pool = t.empty(pool_blocks, bb // 2, dtype=t.bfloat16, device=self.dev)
        pool.normal_()
        idx = (t.randperm(pool_blocks, device=self.dev)[:nb] if p["pattern"] == "random"
               else t.arange(nb, device=self.dev))
        out = t.empty(nb, bb // 2, dtype=t.bfloat16, device=self.dev)
        self._keep = (pool, idx, out)
        return (lambda: t.index_select(pool, 0, idx, out=out)), 2.0 * nb * bb, 0.0

    def _b_matmul(self, p):
        t = self.torch
        m, n, k, dt = p["m"], p["n"], p["k"], p["dtype"]
        if dt == "bf16":
            a = t.randn(m, k, device=self.dev, dtype=t.bfloat16)
            w = t.randn(n, k, device=self.dev, dtype=t.bfloat16)
            self._keep = (a, w)
            return (lambda: t.nn.functional.linear(a, w)), 2.0 * (m * k + n * k + m * n), 2.0 * m * n * k
        if not hasattr(t, "_scaled_mm") or not hasattr(t, "float8_e4m3fn") or self.cap < (8, 9):
            raise Skip("no fp8 matmul on this GPU or torch (needs compute capability 8.9+ and torch._scaled_mm)")
        if m < 16 or m % 16 or n % 16 or k % 16:
            raise Skip("torch._scaled_mm needs M, N, K multiples of 16")
        a = t.randn(m, k, device=self.dev).to(t.float8_e4m3fn)
        w = t.randn(n, k, device=self.dev).to(t.float8_e4m3fn)
        one = t.ones((), device=self.dev, dtype=t.float32)
        self._keep = (a, w, one)
        return (lambda: t._scaled_mm(a, w.t(), scale_a=one, scale_b=one, out_dtype=t.bfloat16)), \
            1.0 * (m * k + n * k) + 2.0 * m * n, 2.0 * m * n * k

    def _b_attn_decode(self, p):
        t = self.torch
        b, ctx = p["batch"], p["ctx"]
        H, Hk, D = common.N_HEADS, common.N_KV_HEADS, common.HEAD_DIM
        kv_bytes = 2.0 * b * ctx * Hk * D * 2
        self._fit_memory(kv_bytes + 1e8, "decode KV")
        q = t.randn(b, 1, H, D, device=self.dev, dtype=t.bfloat16)
        kc = t.randn(b, ctx, Hk, D, device=self.dev, dtype=t.bfloat16)
        vc = t.randn(b, ctx, Hk, D, device=self.dev, dtype=t.bfloat16)
        flops = 4.0 * b * ctx * H * D
        self._keep = (q, kc, vc)
        if self.kernel["module"]:
            m = __import__(self.kernel["module"], fromlist=["x"])
            seq = t.full((b,), ctx, dtype=t.int32, device=self.dev)
            return (lambda: m.flash_attn_with_kvcache(q, kc, vc, cache_seqlens=seq, causal=True)), kv_bytes, flops
        qs, ks, vs = q.transpose(1, 2), kc.transpose(1, 2), vc.transpose(1, 2)
        F = t.nn.functional
        return (lambda: F.scaled_dot_product_attention(qs, ks, vs, enable_gqa=True)), kv_bytes, flops

    def _b_attn_prefill(self, p):
        t = self.torch
        b, s = p["batch"], p["seq"]
        H, Hk, D = common.N_HEADS, common.N_KV_HEADS, common.HEAD_DIM
        self._fit_memory(b * s * (H + 2 * Hk) * D * 2 * 3, "prefill q,k,v")
        q = t.randn(b, s, H, D, device=self.dev, dtype=t.bfloat16)
        k = t.randn(b, s, Hk, D, device=self.dev, dtype=t.bfloat16)
        v = t.randn(b, s, Hk, D, device=self.dev, dtype=t.bfloat16)
        flops = 2.0 * b * H * D * s * (s + 1)
        nbytes = 2.0 * b * s * (H + 2 * Hk) * D
        self._keep = (q, k, v)
        if self.kernel["module"]:
            m = __import__(self.kernel["module"], fromlist=["x"])
            return (lambda: m.flash_attn_func(q, k, v, causal=True)), nbytes, flops
        F = t.nn.functional
        qs, ks, vs = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        return (lambda: F.scaled_dot_product_attention(qs, ks, vs, is_causal=True, enable_gqa=True)), nbytes, flops

    def _b_host_copy(self, p):
        t = self.torch
        n, pinned = p["bytes"], p["pinned"]
        self._fit_memory(n, "host copy device buffer")
        dev = t.empty(n, dtype=t.uint8, device=self.dev)
        host = t.empty(n, dtype=t.uint8, pin_memory=pinned)
        host.fill_(1)
        self._keep = (dev, host)
        if p["direction"] == "h2d":
            return (lambda: dev.copy_(host, non_blocking=pinned)), float(n), 0.0
        return (lambda: host.copy_(dev, non_blocking=pinned)), float(n), 0.0

    # -- power states
    def idle(self, state, seconds):
        t = self.torch
        self._keep = None
        t.cuda.empty_cache()
        t.cuda.synchronize()
        hold = None
        if state == "allocated":                 # a weights-sized allocation, touched once, then nothing runs
            hold = t.empty(int(min(16.1e9, 0.8 * self.free_bytes)), dtype=t.uint8, device=self.dev)
            hold.fill_(1)
            t.cuda.synchronize()
        time.sleep(10.0)                         # let clocks and temperature settle
        w0 = self.logger.now()
        time.sleep(seconds)
        w1 = self.logger.now()
        del hold
        return {"time_s": w1 - w0, "iters": 1, "bytes": 0.0, "flops": 0.0, "window": (w0, w1)}

    def duty(self, kind, duty, seconds):
        """A load that is busy for ``duty`` of every 100 ms. Returns the achieved FLOP/s and byte/s over the window."""
        t = self.torch
        p = {"matmul": ("matmul", {"m": 8192, "n": 8192, "k": 8192, "dtype": "bf16"}),
             "stream": ("membw_stream", {"buffer_bytes": 2 ** 31}),
             "decode": ("attn_decode", {"batch": 64, "ctx": 4096})}[kind]
        fn, nbytes, flops = getattr(self, "_b_" + p[0])(p[1])
        for _ in range(3):
            fn()
        t.cuda.synchronize()
        calls, period = 0, 0.1
        w0 = self.logger.now()
        t_end = time.perf_counter() + seconds
        while time.perf_counter() < t_end:
            c0 = time.perf_counter()
            while time.perf_counter() - c0 < duty * period:
                fn()
                calls += 1
                if calls % 4 == 0:
                    t.cuda.synchronize()
            t.cuda.synchronize()
            rest = period - (time.perf_counter() - c0)
            if rest > 0 and duty < 1.0:
                time.sleep(rest)
        t.cuda.synchronize()
        w1 = self.logger.now()
        return {"time_s": w1 - w0, "iters": calls, "bytes": nbytes, "flops": flops, "window": (w0, w1),
                "flops_per_s": calls * flops / (w1 - w0), "bytes_per_s": calls * nbytes / (w1 - w0)}

    # -- the vLLM engine, in a subprocess so its memory and failures stay out of this process
    def engine(self, mode):
        import importlib.util
        spec = importlib.util.spec_from_file_location("gpu_power_common", os.path.join(HERE, "..", "gpu_power", "common.py"))
        gp = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(gp)
        pick_model = gp.pick_model
        self._keep = None
        self.torch.cuda.empty_cache()
        token = bool(os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN"))
        pick = pick_model(self.info["memory_gb"], self.info["compute_capability"], token)
        model = self.a.model or pick["model"]
        dtype = pick["dtype"]
        self.engine_model, self.engine_dtype = model, dtype
        recs, skipped = [], []
        for role, mdl in (("sweep", model), ("overhead", self.a.tiny_model)):
            out = os.path.join(self.a.out, "engine_%s.jsonl" % role)
            cmd = [sys.executable, os.path.abspath(__file__), "--%s" % mode, "--engine-worker", "--engine-role", role,
                   "--engine-model", mdl, "--engine-dtype", dtype, "--out", self.a.out, "--gpu", str(self.a.gpu),
                   "--hz", str(self.a.hz)]
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)
            open(os.path.join(self.a.out, "engine_%s.log" % role), "w").write(r.stdout[-20000:] + "\n--- stderr ---\n" + r.stderr[-20000:])
            if r.returncode != 0:
                skipped.append({"part": "engine_" + role, "reason": "worker exit %d: %s" % (r.returncode, r.stderr[-400:])})
            if os.path.exists(out):
                for line in open(out):
                    d = json.loads(line)
                    if d.get("skipped"):
                        skipped.append(d["skipped"])
                    else:
                        # the worker measured power itself with its own logger and wrote the window result
                        recs.append(d)
        return recs, skipped


# ------------------------------------------------------------------------------------------------------ engine worker
def engine_worker(a):
    """Runs in a subprocess: load the model in vLLM (offline API), time decode steps by difference, log power.
    step time = (T(1 + N tokens) - T(1 token)) / N for B prompts of ``ctx`` tokens, prefix caching off, greedy,
    ignore_eos, so every run does the same prefill and the difference is N decode steps. When B x ctx exceeds the
    batched-token budget the prefill is chunked and the first extra steps share a pass with prefill chunks: a small
    positive bias on the step time that grows with B x ctx / budget; the budget is recorded."""
    import power
    mode = a.mode
    c = common.MODES[mode]
    out = os.path.join(a.out, "engine_%s.jsonl" % a.engine_role)
    csv = os.path.join(a.out, "power_%s.csv" % ("engine" if a.engine_role == "sweep" else "overhead"))
    sampler = power.NvmlSampler(a.gpu)
    logger = power.PowerLogger(csv, sampler, a.hz).start()
    f = open(out, "w")
    wins = []

    def emit(rec, window):
        rec["_window"] = window
        wins.append(rec)

    try:
        from vllm import LLM, SamplingParams
        budget = 16384
        llm = LLM(model=a.engine_model, dtype=a.engine_dtype, max_model_len=min(common.MODES[mode]["engine_ctx"][-1] + 256, 32768),
                  gpu_memory_utilization=0.85, enable_prefix_caching=False, seed=0, max_num_seqs=256,
                  max_num_batched_tokens=budget)
        try:
            cc = llm.llm_engine.cache_config
            kv_tokens = cc.num_gpu_blocks * cc.block_size
        except Exception:
            kv_tokens = None

        def run(b, ctx, ntok):
            ids = [[(7 * i + 13 * j + 5) % 30000 + 1000 for j in range(ctx)] for i in range(b)]   # distinct prompts
            sp = SamplingParams(max_tokens=ntok, min_tokens=ntok, temperature=0.0, ignore_eos=True)
            t0 = time.perf_counter()
            llm.generate([{"prompt_token_ids": x} for x in ids], sp, use_tqdm=False)
            return time.perf_counter() - t0

        if a.engine_role == "overhead":
            pts = [(1, 16)] * 5
        else:
            pts = [(p["params"]["batch"], p["params"]["ctx"]) for p in common.engine_points(mode)]
            run(1, 128, 8)                      # warm-up (CUDA graphs, compilation)
            w0 = logger.now()
            time.sleep(c["idle_s"])
            wins.append({"bench": "power_idle", "params": {"state": "engine_loaded"}, "rep": 0, "time_s": c["idle_s"],
                         "iters": 1, "bytes": 0.0, "flops": 0.0, "_window": (w0, logger.now())})
        n = c["engine_steps"]
        for rep, (b, ctx) in enumerate(pts):
            if kv_tokens is not None and b * (ctx + n + 2) > kv_tokens:
                f.write(json.dumps({"skipped": {"bench": "engine_step", "params": {"batch": b, "ctx": ctx},
                                                "reason": "KV cache holds %d tokens" % kv_tokens}}) + "\n")
                continue
            try:
                w0 = logger.now()
                t1 = run(b, ctx, 1)
                t2 = run(b, ctx, 1 + n)
                w1 = logger.now()
            except Exception as e:
                f.write(json.dumps({"skipped": {"bench": "engine_step", "params": {"batch": b, "ctx": ctx},
                                                "reason": "%s: %s" % (type(e).__name__, e)}}) + "\n")
                continue
            emit({"bench": "engine_step", "params": {"batch": b, "ctx": ctx, "steps": n, "role": a.engine_role,
                                                      "model": a.engine_model, "max_num_batched_tokens": budget},
                  "rep": rep, "time_s": (t2 - t1) / n, "iters": n, "bytes": 0.0, "flops": 0.0, "t_one_token_s": t1,
                  "t_n_tokens_s": t2}, (w0, w1))
    finally:
        logger.stop()
        rows = power.read_csv(csv)
        for rec in wins:
            w = rec.pop("_window")
            try:
                e = power.window_energy(rows, w[0], w[1])
                rec.update({"power_w": e["mean_w"], "energy_j": e["joules"], "energy_method": e["method"]})
            except ValueError:
                rec.update({"power_w": None, "energy_j": None, "energy_method": None})
            rec["window_s"] = w[1] - w[0]
            f.write(json.dumps(rec, sort_keys=True) + "\n")
        f.close()


# ------------------------------------------------------------------------------------------------------ main
def main(argv=None):
    a = parse_args(argv)
    if a.plan:
        rows, total = common.plan_summary(a.mode)
        print("mode %s: planning estimate, minutes (not a measurement)" % a.mode)
        for name, n, mins in rows:
            print("  %-62s %4d points  %6.1f min" % (name, n, mins))
        print("  %-62s %11s  %6.1f min" % ("total", "", total))
        return 0
    if a.engine_worker:
        engine_worker(a)
        return 0
    backend = TorchBackend(a)
    zpath, records, env = run_suite(a.mode, backend, a.out, skip=a.skip)
    print("wrote %s: %d records, %d skipped, %.0f s" % (zpath, len(records), len(env["skipped"]), env["wall_s"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
