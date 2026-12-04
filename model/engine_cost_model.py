#!/usr/bin/env python3
"""R3 engine cost model: cycles, time and energy of the token engine (INV-01).

    python3 model/engine_cost_model.py --check          # reproduce the R2 formulae and print held-out error
    python3 model/engine_cost_model.py --fit results/investigation/inv01_probe_stages.json --write-cal

Structure. Every stage's cycle count is the loop structure read from the RTL (rtl/decoder/token_engine.sv,
transformer_decoder_stream.sv, multi_head_attention_stream.sv, feed_forward_stream.sv, layer_norm.sv,
softmax_unit.sv) as a function of the configuration, plus one fixed overhead per stage (hand-shake and pipeline
cycles). The overheads are the only fitted numbers: each is the mean residual over the "fit" tokens of the R2 probe
(scripts/inv01_probe.py, tb/decoder/tb_engine_stage_probe.sv, iverilog 12). Tokens not in the fit are held out and
compared (`check`).

Configuration scaling. The structural terms scale with d_model, heads, d_ff, layers, vocabulary, context and
`mac_lanes`. Only the built configuration (d_model 64, 4 heads, d_ff 256, 2 layers, vocabulary 512, context 128, one
multiply-accumulate lane) has been validated against the RTL; every other configuration is an unvalidated
extrapolation (see results/investigation/README.md, "Resizing"). The built engine does not instantiate the systolic
array (rtl/decoder/systolic_array.sv): it performs one multiply-accumulate per cycle in every projection, so the
array size of transformer_pkg.sv (PE_ROWS x PE_COLS) has no effect on cycles; `mac_lanes` is the modelled what-if
for parallel multiply-accumulate lanes (labelled "modelled").

Energy. Active energy = on-chip power x time at the clock. Power is the Vivado 2025.2 out-of-context, post-route,
vectorless estimate for the built engine (xc7a100tcsg324-1, 20 ns): 0.418 W total (0.329 W dynamic, 0.089 W device
static), from results/ooc_token_engine_20.0ns_power.rpt. A vectorless estimate has no switching activity, so it
cannot tell active from idle: the same figure is used for every cycle, and the idle power during tool waits is an
assumption (`idle_power_w`). `Power.source` is the hook for a SAIF-based figure to replace it.
"""
import argparse
import json
import math
import os
import sys
from dataclasses import dataclass, field, asdict

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
CAL_PATH = os.path.join(ROOT, "results", "investigation", "inv01_calibration.json")


@dataclass(frozen=True)
class EngineConfig:
    d_model: int = 64
    n_heads: int = 4
    d_ff: int = 256
    n_layers: int = 2
    vocab: int = 512
    context: int = 128
    mac_lanes: int = 1               # modelled: parallel multiply-accumulate lanes in the MAC loops (built: 1)
    clock_mhz: float = 50.0

    @property
    def d_head(self):
        return self.d_model // self.n_heads


BUILT = EngineConfig()


@dataclass(frozen=True)
class Power:
    active_w: float = 0.418          # Vivado 2025.2, OOC, post-route, vectorless, xc7a100tcsg324-1, 20 ns
    idle_w: float = 0.144            # ASSUMPTION: device static 0.089 W + clock tree 0.055 W (same report) while idle
    source: str = ("Vivado 2025.2 out of context, post-route, vectorless report_power, 0.418 W "
                   "(results/ooc_token_engine_20.0ns_power.rpt); idle power is an assumption")


def _mac(n, lanes):
    return math.ceil(n / lanes)


# Overhead constants (cycles) per stage, fitted at the built configuration. Defaults are filled by `--write-cal`;
# load_cal() overrides them from the calibration file.
STAGES = ["start_done", "embedding", "final_ln", "lmhead_row", "lmhead_masked", "topk_softmax", "sample_tail"]
LAYER_STAGES = ["handoff", "ln1", "qkv", "kv_write", "score", "softmax", "wsum", "oproj", "res1", "ln2", "ffn", "res2",
                "other"]


def structural(cfg, stage, pos=0, n_allowed=None, k_eff=1):
    """Loop-structure cycles of a stage without its fixed overhead. `stage` is a layer-less name for the per-layer
    ones (ln1, qkv, ...)."""
    D, F, H, DH, V, L = cfg.d_model, cfg.d_ff, cfg.n_heads, cfg.d_head, cfg.vocab, cfg.mac_lanes
    n = pos + 1
    n_allowed = V if n_allowed is None else n_allowed
    if stage == "embedding":
        return D                                    # one word of tok and pos per cycle (S_EMB, D+1 reads)
    if stage == "kv_write":
        return D                                    # the K and V vectors are written one word per cycle (found with
                                                    # the resized probe, d_model 32: the first form had a constant 68)
    if stage in ("ln1", "ln2", "final_ln"):
        return 3 * 64                               # the agent's LayerNorm (v2.3, INV-14) takes 247 clocks and is legal for
                                                    # 64 elements only (VEC_LEN), so it does not scale with d_model; the
                                                    # hand-written block it replaced took 3 * d_model + 73 (mean, variance,
                                                    # normalise each walk the vector once)
    if stage == "qkv":
        return D * (_mac(D, L) + 2)                 # per output dim: address, D MACs, store (Q, K, V in lockstep)
    if stage == "score":
        return H * n * (_mac(DH, L) + 2)            # per head and position: address, D_HEAD MACs, store
    if stage == "softmax":
        return H * (4 * n + 10)                     # per head: four passes (max, subtract-exp, sum, normalise) over n
                                                    # scores + 10 fixed (reciprocal 3, start, prep, store, done...)
    if stage == "wsum":
        return D * (_mac(n, L) + 2)                 # per (head, d): address, n MACs, store
    if stage == "oproj":
        return D * (_mac(D, L) + 2)
    if stage == "ffn":
        return F * (_mac(D, L) + 3) + D * (_mac(F, L) + 2)
    if stage == "lmhead_row":
        return n_allowed * (_mac(D, L) + 1)
    if stage == "lmhead_masked":
        return V - n_allowed
    if stage == "topk_softmax":
        return 4 * k_eff
    return 0                                        # constants only: handoff, res1, res2, other, sample_tail


@dataclass
class Calibration:
    overhead: dict = field(default_factory=dict)    # "stage" or "l0_stage" -> cycles
    fit_tokens: int = 0
    source: str = "uncalibrated"


def load_cal(path=CAL_PATH):
    if os.path.exists(path):
        d = json.load(open(path))
        return Calibration(d["overhead"], d.get("fit_tokens", 0), d.get("source", path))
    return Calibration()


class EngineModel:
    def __init__(self, cfg=BUILT, power=Power(), cal=None):
        self.cfg, self.power = cfg, power
        self.cal = cal if cal is not None else load_cal()

    def _oh(self, name):
        return self.cal.overhead.get(name, 0)

    def stage_cycles(self, pos, mode="full", n_allowed=None, k=1):
        """Cycles per stage for one token at position pos.
        mode: "full" (greedy or top-k with k >= 2, optional mask of n_allowed), "prefill" (no final LN, LM head or
        sampler). Returns {stage name: cycles}; layer stages are named l0_ln1, l0_qkv, ..."""
        c, V = self.cfg, self.cfg.vocab
        na = V if n_allowed is None else n_allowed
        k_eff = min(k, na) if k >= 2 else 1
        out = {}

        def put(name, struct_name):
            out[name] = structural(c, struct_name, pos, na, k_eff) + self._oh(name)
        for s in ("start_done", "embedding"):
            put(s, s)
        for l in range(c.n_layers):
            for s in LAYER_STAGES:
                put("l%d_%s" % (l, s), s)
        if mode != "prefill":
            put("final_ln", "final_ln")
            put("lmhead_row", "lmhead_row")
            put("lmhead_masked", "lmhead_masked")
            if k >= 2:
                put("topk_softmax", "topk_softmax")
                put("sample_tail", "sample_tail")
        return {s: int(v) for s, v in out.items()}

    def token_cycles(self, pos, mode="full", n_allowed=None, k=1):
        return sum(self.stage_cycles(pos, mode, n_allowed, k).values())

    # ---- grouping used by the task runner --------------------------------------------------------------------
    @staticmethod
    def group(stage):
        if stage == "embedding":
            return "embedding"
        if stage in ("final_ln",):
            return "final_ln"
        if stage.startswith("lmhead"):
            return "lm_head"
        if stage in ("topk_softmax", "sample_tail"):
            return "sampler"
        if stage == "start_done":
            return "overhead"
        s = stage.split("_", 1)[1]
        if s in ("ln1", "qkv", "kv_write", "score", "softmax", "wsum", "oproj", "res1"):
            return "attention"
        if s in ("ln2", "ffn", "res2"):
            return "ffn"
        return "overhead"

    def seconds(self, cycles):
        return cycles / (self.cfg.clock_mhz * 1e6)

    def energy_active_j(self, cycles):
        return self.power.active_w * self.seconds(cycles)

    def energy_idle_j(self, seconds):
        return self.power.idle_w * seconds

    # ---- KV movement (modelled levers) -------------------------------------------------------------------------
    def kv_bytes(self, positions):
        """Bytes of K and V for `positions` positions, all layers, 16-bit words."""
        return positions * self.cfg.n_layers * 2 * self.cfg.d_model * 2


# Assumed KV move bandwidths (bytes/s) for park/resume and snapshot restore. Labelled assumptions.
BANDWIDTH = {
    "uart": 921600 / 10.0,           # the board's 921,600-baud UART, 10 bits per byte (interface in the spec; measured
                                     # nowhere yet: rate from the baud setting)
    "ddr": 200e6,                    # ASSUMPTION: Nexys A7 DDR2 sustained, well below peak
    "bram": 100e6,                   # ASSUMPTION: on-fabric copy, 2 bytes per cycle at 50 MHz
}


# ---- fit and check ------------------------------------------------------------------------------------------------
def token_kwargs(t):
    return dict(pos=t["pos"], mode="prefill" if t["kind"] == "P" else "full",
                n_allowed=t["allowed"] if t["kind"] != "P" else None,
                k=int(t["kind"][1:]) if t["kind"].startswith("T") else 1)


def fit(tokens, cfg=BUILT):
    """Overheads = mean residual of the measured stage cycles over the fit tokens (all stage counts of a token are
    in t["stages"]). Returns Calibration."""
    m = EngineModel(cfg, cal=Calibration())
    sums, cnt = {}, {}
    for t in tokens:
        if t["split"] != "fit":
            continue
        kw = token_kwargs(t)
        pred = m.stage_cycles(**kw)
        for name, meas in t["stages"].items():
            if name not in pred:
                if meas:       # a stage the model leaves out but the RTL used
                    raise SystemExit("stage %s has %d cycles in a %s token" % (name, meas, t["kind"]))
                continue
            sums.setdefault(name, []).append(meas - pred[name])
    oh = {}
    for name, res in sums.items():
        # the residual must be one number across fit tokens or the structure is wrong
        if len(set(res)) != 1:
            raise SystemExit("stage %s: residual not constant over the fit tokens: %s" % (name, sorted(set(res))))
        oh[name] = res[0]
    return Calibration(oh, sum(1 for t in tokens if t["split"] == "fit"), "inv01_probe_stages.json (fit tokens)")


def check(tokens, model):
    """Per-token total and per-stage error of the model against R2. Returns summary dict."""
    rows = []
    for t in tokens:
        kw = token_kwargs(t)
        pred_stage = model.stage_cycles(**kw)
        pred = sum(pred_stage.values())
        stage_err = max(abs(pred_stage.get(s, 0) - v) for s, v in t["stages"].items())
        rows.append({"split": t["split"], "kind": t["kind"], "pos": t["pos"], "measured": t["cycles"], "model": pred,
                     "err": pred - t["cycles"], "max_stage_err": stage_err})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fit", default=None, help="probe JSON; fits the overheads")
    ap.add_argument("--write-cal", action="store_true")
    ap.add_argument("--check", action="store_true", help="reproduce the formulae of results/agent_features_2026-12-02.md")
    ap.add_argument("--probe", default=os.path.join(ROOT, "results", "investigation", "inv01_probe_stages.json"))
    a = ap.parse_args()
    if a.fit:
        data = json.load(open(a.fit))
        toks = data["runs"]["long_w1"]["tokens"]
        cal = fit(toks)
        print("fitted overheads (cycles):", json.dumps(cal.overhead, sort_keys=True))
        if a.write_cal:
            json.dump({"overhead": cal.overhead, "fit_tokens": cal.fit_tokens, "source": cal.source,
                       "config": asdict(BUILT)}, open(CAL_PATH, "w"), indent=1, sort_keys=True)
            print("wrote", CAL_PATH)
    if a.check:
        m = EngineModel()
        # LN-272 (4 Dec 2026): the agent's LayerNorm (247 clocks, was 262) saves 15 clocks in each of the 5 LayerNorms of a
        # full token (4 in a prefill token): 119,626 + 304 p, 86,096 + 304 p. The logged masked examples of
        # results/agent_features_2026-12-02.json was measured with the earlier block (the site is built from it and still
        # quotes it), so LN_SAVED is taken off its logged examples.
        FULL0, PRE0, LN_SAVED = 119626, 86096, 75
        print("full %d + 304p, prefill %d + 304p, masked %d + 304p - 64(512 - n):" % (FULL0, PRE0, FULL0))
        bad = 0
        for p in (0, 1, 63, 127):
            for mode, base in (("full", FULL0), ("prefill", PRE0)):
                got = m.token_cycles(p, mode)
                want = base + 304 * p
                bad += got != want
                print("  %-8s p=%3d model %6d formula %6d %s" % (mode, p, got, want, "OK" if got == want else "DIFF"))
        for n in (5, 9, 264, 266, 1, 511):
            got, want = m.token_cycles(0, "full", n), FULL0 - 64 * (512 - n)
            bad += got != want
            print("  masked   n=%3d model %6d formula %6d %s" % (n, got, want, "OK" if got == want else "DIFF"))
        af = json.load(open(os.path.join(ROOT, "results", "agent_features_2026-12-02.json")))
        for ex in af["cycles"]["masked_examples"]:
            got = m.token_cycles(ex["pos"], "full", ex["allowed"])
            want = ex["cycles"] - LN_SAVED
            bad += got != want
            print("  logged   n=%3d p=%3d model %6d logged %6d - %d %s" % (ex["allowed"], ex["pos"], got, ex["cycles"], LN_SAVED,
                                                                        "OK" if got == want else "DIFF"))
        data = json.load(open(a.probe))
        summary = {"max_heldout_total_err_cycles": 0, "max_heldout_stage_err_cycles": 0, "heldout_tokens": 0,
                   "fit_tokens": 0, "runs": {}}
        for run, d in data["runs"].items():
            rows = check(d["tokens"], m)
            for split in sorted({r["split"] for r in rows}):
                e = [abs(r["err"]) for r in rows if r["split"] == split]
                se = [r["max_stage_err"] for r in rows if r["split"] == split]
                print("  %-8s %-14s tokens %3d  max |total err| %d cycles  max |stage err| %d" % (
                    run, split, len(e), max(e), max(se)))
                summary["runs"].setdefault(run, {})[split] = {"tokens": len(e), "max_total_err": max(e),
                                                              "max_stage_err": max(se)}
                if split != "fit":
                    summary["max_heldout_total_err_cycles"] = max(summary["max_heldout_total_err_cycles"], max(e))
                    summary["max_heldout_stage_err_cycles"] = max(summary["max_heldout_stage_err_cycles"], max(se))
                    summary["heldout_tokens"] += len(e)
                else:
                    summary["fit_tokens"] += len(e)
        summary["formula_reproduction"] = "exact" if bad == 0 else "differs"
        json.dump(summary, open(os.path.join(ROOT, "results", "investigation", "inv01_model_check.json"), "w"),
                  indent=1, sort_keys=True)
        print("REPRODUCTION", "EXACT" if bad == 0 else "DIFFERS (%d)" % bad)
        return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main() or 0)
