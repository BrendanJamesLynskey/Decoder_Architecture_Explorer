#!/usr/bin/env python3
"""Shared definitions of the GPU energy harness (INV-04): levers, sweep plans, model choice, vLLM command line.

Nothing here needs a GPU or vLLM. The server is started by harness.py; this module only builds its command line.
"""
import json
from dataclasses import dataclass, asdict, fields

# Pins from the planner's PyPI check of 3 Dec 2026 (latest releases that day). The run records the versions that were
# actually imported. Flags, request fields and metric names below were checked against the vLLM "latest" docs on
# 3 Dec 2026 (docs.vllm.ai: configuration/engine_args, features/structured_outputs, features/speculative_decoding,
# usage/metrics, serving/online_serving/openai_compatible_server); anything not confirmed there is marked "unverified".
VLLM_PIN = "vllm==0.34.0"
NVML_PIN = "nvidia-ml-py==13.615.71"

LEVER_FIELDS = ("prefix_caching", "kv_fp8", "chunked_prefill", "spec_ngram", "structured")
CONFIG_NAMES = {"prefix_caching": "prefix_cache", "kv_fp8": "kv_fp8", "chunked_prefill": "chunked_prefill",
                "spec_ngram": "spec_ngram", "structured": "structured"}


@dataclass(frozen=True)
class Levers:
    prefix_caching: bool = False     # --enable-prefix-caching
    kv_fp8: bool = False             # --kv-cache-dtype fp8
    chunked_prefill: bool = False    # --enable-chunked-prefill with a 2048-token budget
    spec_ngram: bool = False         # speculative decoding, n-gram (prompt lookup) or a draft model
    structured: bool = False         # guided JSON on structured (tool-call) steps

    def active(self):
        return [f for f in LEVER_FIELDS if getattr(self, f)]

    @property
    def name(self):
        a = self.active()
        if not a:
            return "baseline"
        if len(a) == len(LEVER_FIELDS):
            return "all_on"
        return "+".join(CONFIG_NAMES[f] for f in a)

    def to_dict(self):
        return asdict(self)

    @staticmethod
    def from_dict(d):
        return Levers(**{f.name: bool(d.get(f.name, False)) for f in fields(Levers)})


def lever_plan(kind="levers"):
    """Baseline (all off), each lever alone, then all on. kind 'levers' is the default sweep."""
    one = [Levers(**{f: True}) for f in LEVER_FIELDS]
    if kind == "levers":
        return [Levers()] + one + [Levers(**{f: True for f in LEVER_FIELDS})]
    if kind == "smoke":
        return [Levers(), Levers(prefix_caching=True)]
    raise ValueError("unknown plan " + kind)


# The workload defaults of harness.py (its argparse defaults read these; predict.py replays the same sessions).
TRACE_CLASS = "interactive"      # INV-03 class of the fit
MAX_STEPS = 8                    # cap on steps per session (run time)
MAX_OUTPUT = 160                 # cap on output tokens per step after scaling
WAIT_CAP_S = 5.0                 # cap on one tool wait, seconds (heavy tail)

# (minimum GPU memory in GB, gated model, ungated fallback, max_model_len, simulator model name)
MODEL_TABLE = [
    (30.0, ("meta-llama/Llama-3.1-8B-Instruct", "Qwen/Qwen2.5-7B-Instruct"), 32768, ("llama3-8b", None)),
    (0.0, ("meta-llama/Llama-3.2-1B-Instruct", "Qwen/Qwen2.5-1.5B-Instruct"), 16384, ("llama3.2-1b", None)),
]
# Sweep presets: concurrency levels and repeats. Colab's is sized for about 45 minutes on a T4 or L4
# (7 server starts of about 1.5 min, 14 runs of about 2.5 min each, one repeat); the full sweep is 3 repeats.
# sessions_per_run is a cap: a run replays min(cap, 3 x concurrency) sessions, at least 4.
SWEEP_PRESETS = {
    "colab": {"concurrency": [2, 8], "repeats": 1, "sessions_per_run": 24, "idle_s": 60.0, "warmup_s": 20.0},
    "full": {"concurrency": [1, 8, 32], "repeats": 3, "sessions_per_run": 96, "idle_s": 60.0, "warmup_s": 30.0},
    "smoke": {"concurrency": [2], "repeats": 1, "sessions_per_run": 4, "idle_s": 5.0, "warmup_s": 5.0},
    # INV-26: the rented DGX Spark (GB10). Concurrency 1, 4, 8, 16; the baseline and prefix_cache configurations; three repeats; 3 x concurrency
    # sessions per run capped at 48 (the 32k-token context makes a session long). 2 x 4 x 3 = 24 runs of about 4 to 8 minutes per model variant.
    "gb10": {"concurrency": [1, 4, 8, 16], "repeats": 3, "sessions_per_run": 48, "idle_s": 60.0, "warmup_s": 30.0,
             "levers": "baseline,prefix_cache"},
    # INV-04b re-run of the two rows the first L4 run left in doubt (spec_ngram, structured) against their baseline, with the
    # version 2 prompt generator: 3 configurations x 1 concurrency x 3 repeats = 9 runs, about 18 minutes on an L4.
    "respec": {"concurrency": [8], "repeats": 3, "sessions_per_run": 24, "idle_s": 20.0, "warmup_s": 10.0,
               "levers": "baseline,spec_ngram,structured"},
    # INV-22b: does the n-gram drafter's high acceptance in the respec run come from the model repeating itself under forced output
    # length? Natural stops (no min_tokens, no ignore_eos; max_tokens is still the planned length) and the outputs stored with their
    # repetition shares; baseline and spec_ngram, 2 configurations x 1 concurrency x 3 repeats = 6 runs, about 12 minutes on an L4.
    # Output lengths differ from the forced runs, so compare spec_ngram with baseline inside this preset only.
    "respec_eos": {"concurrency": [8], "repeats": 3, "sessions_per_run": 24, "idle_s": 20.0, "warmup_s": 10.0,
                   "levers": "baseline,spec_ngram", "natural_stop": True, "output_stats": True},
}


def pick_model(mem_gb, compute_capability, hf_token_present):
    """Model by GPU memory: gated Llama (comparable with the simulator's presets) when a Hugging Face token
    exists, the ungated Qwen of the same size otherwise. float16 below compute capability 8.0 (T4 has no bf16)."""
    for min_gb, ids, max_len, sim in MODEL_TABLE:
        if mem_gb >= min_gb:
            gated, open_ = ids
            model = gated if hf_token_present else open_
            return {"model": model, "dtype": "bfloat16" if compute_capability >= 8.0 else "float16",
                    "max_model_len": max_len, "sim_model": sim[0] if hf_token_present else None,
                    "gated": hf_token_present}
    raise ValueError("no model for %s GB" % mem_gb)


def version_tuple(v):
    out = []
    for p in str(v).split("+")[0].split(".")[:3]:
        d = ""
        for ch in p:
            if not ch.isdigit():
                break
            d += ch
        out.append(int(d) if d else 0)
    return tuple(out + [0] * (3 - len(out)))


def structured_field(vllm_version):
    """Request field for JSON-schema decoding: `structured_outputs: {"json": schema}` (verified in the 0.34 docs, which
    list guided_json as removed in v0.12.0). 'guided_json' is only for releases before 0.11 (unverified boundary: the
    harness probes the running server and falls back to the other form, and records which one worked)."""
    return "structured_outputs" if version_tuple(vllm_version) >= (0, 11, 0) else "guided_json"


def structured_body(field, schema):
    return {"structured_outputs": {"json": schema}} if field == "structured_outputs" else {"guided_json": schema}


TOOL_CALL_SCHEMA = {
    "type": "object",
    "properties": {"tool": {"type": "string", "enum": ["read_file", "search", "run", "write_file"]},
                   "arg": {"type": "string", "maxLength": 24}},
    "required": ["tool", "arg"], "additionalProperties": False}


def server_cmd(model, port, lev, dtype, max_model_len, max_num_seqs, spec_draft=None, mem_util=0.90, extra=(),
               negate="disable"):
    """The `vllm serve` command line for one configuration. Chunked prefill off means a token budget of at least the
    model length, so a whole prompt is one step; on means a budget of 2048 tokens.

    Off-switch spelling: the 0.34 engine-args page lists `--enable-prefix-caching, --disable-prefix-caching` and
    `--enable-chunked-prefill, --disable-chunked-prefill` (verified); older releases used `--no-enable-...`
    (negate="no-enable", tried by the harness if the server rejects the first form)."""
    off = (lambda f: "--disable-" + f) if negate == "disable" else (lambda f: "--no-enable-" + f)
    budget = 2048 if lev.chunked_prefill else max(8192, max_model_len)
    cmd = ["vllm", "serve", model, "--port", str(port), "--dtype", dtype, "--max-model-len", str(max_model_len),
           "--max-num-seqs", str(max_num_seqs), "--gpu-memory-utilization", str(mem_util), "--seed", "0",
           "--max-num-batched-tokens", str(budget),
           "--enable-prefix-caching" if lev.prefix_caching else off("prefix-caching"),
           "--enable-chunked-prefill" if lev.chunked_prefill else off("chunked-prefill")]
    if lev.kv_fp8:
        cmd += ["--kv-cache-dtype", "fp8"]       # verified: choices include fp8, fp8_e4m3, fp8_e5m2
    if lev.spec_ngram:
        # verified (features/speculative_decoding): draft model {"method": "draft_model", "model": M,
        # "num_speculative_tokens": N}; n-gram {"method": "ngram", "num_speculative_tokens", "prompt_lookup_min/max"}
        spec = ({"method": "draft_model", "model": spec_draft, "num_speculative_tokens": 4} if spec_draft else
                {"method": "ngram", "num_speculative_tokens": 4, "prompt_lookup_max": 4, "prompt_lookup_min": 2})
        cmd += ["--speculative-config", json.dumps(spec, separators=(",", ":"))]
    return cmd + list(extra)
