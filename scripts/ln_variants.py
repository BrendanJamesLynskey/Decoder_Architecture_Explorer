#!/usr/bin/env python3
"""D11 diagnosis: LayerNorm precision variants inside the golden engine, REQ-ACC-3 measure on 2,048 positions.
ln_wide1 = full-precision c*c, Q8.8 variance, LUT rsqrt; ln_wide2 = full-precision variance, exact rsqrt in Q8.8;
ln_wide3 = as 2 with a 12-bit-fraction inv_std. Analysis only. Run: .venv/bin/python scripts/ln_variants.py"""
import sys, os, math, json, runpy
sys.path.insert(0, "model"); sys.path.insert(0, "spec/layer_norm/v1")
import golden, golden_engine
from ref_model import to16, to32, fp_mul, fp_sat_add, fp_inv_sqrt, LOG2N
def ln_wide1(x, g, b):          # full-precision c*c, variance still Q8.8, same LUT rsqrt
    s = sum(x); mean = to16(s >> LOG2N); cs = [to16(v - mean) for v in x]
    var = min(32767, sum(c * c for c in cs) >> (8 + LOG2N))
    inv = fp_inv_sqrt(to16(var + 1))
    return [fp_sat_add(fp_mul(gg, fp_mul(c, inv)), bb) for c, gg, bb in zip(cs, g, b)], None
def ln_wide2(x, g, b):          # full-precision variance (Q16.16), exact rsqrt rounded to Q8.8 (or Q4.12 below)
    s = sum(x); mean = to16(s >> LOG2N); cs = [to16(v - mean) for v in x]
    var = sum(c * c for c in cs) / 64 / 65536.0
    inv = min(32767, int(round(256 / math.sqrt(var + 1 / 256))))
    return [fp_sat_add(fp_mul(gg, fp_mul(c, inv)), bb) for c, gg, bb in zip(cs, g, b)], None
def ln_wide3(x, g, b):          # as wide2, but inv_std kept with 12 fractional bits and the product rounded
    s = sum(x); mean = to16(s >> LOG2N); cs = [to16(v - mean) for v in x]
    var = sum(c * c for c in cs) / 64 / 65536.0
    inv = int(round(4096 / math.sqrt(var + 1 / 256)))
    out = []
    for c, gg, bb in zip(cs, g, b):
        n = (c * inv + 2048) >> 12
        out.append(fp_sat_add((gg * n + 128) >> 8, bb))
    return out, None
evf = runpy.run_path("scripts/engine_vs_float.py", run_name="lib"); os.environ["EVF_OUT_DIR"] = "build"
for name, fn in (("ln_wide1", ln_wide1), ("ln_wide2", ln_wide2), ("ln_wide3", ln_wide3)):
    golden.layer_norm = fn; golden_engine.layer_norm = fn
    sys.argv = ["x", "--positions", "2000"]; evf["main"]()
    r = json.load(open("build/engine_vs_float_float_s1.json"))
    print("LNVAR", name, r["greedy_agreement"], r["ppl_rise"], flush=True)
