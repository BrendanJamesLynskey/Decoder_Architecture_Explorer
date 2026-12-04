#!/usr/bin/env python3
"""Unit test of the engine's LayerNorm block against model/golden.py layer_norm_v2 (D7/D11), in iverilog.

    python3 scripts/ln_unit.py [--n 10000] [--seed 1] [--eps-shift 26|30] [--fallback | --agent | --rtl DIR [--v21]]

Default: the engine's block, FPGA Force's v2.3 block (rtl/decoder/agent_ln_v23/, accepted in INV-14, no clock primitive).
--fallback tests the hand-written LayerNorm (rtl/decoder/fallback/layer_norm.sv). --agent tests the v2.1 block
(rtl/decoder/agent_ln/, with the spec's BUFGCE model); it is not in the engine (DEC-12).

--eps-shift 30 checks the INT8 engine's epsilon (DEC-10) against layer_norm_v2(eps_shift=30).

--rtl DIR tests a candidate block (REQ-AGT-1 acceptance) in place of the engine's block: every .sv in DIR except
simulation stubs, with the spec's BUFGCE model (spec/layer_norm/sim_models/BUFGCE.v); the candidate's own models are not used.
--v21 instantiates the candidate with the v2.1 parameters (VEC_LEN, EPS_SHIFT); without it, with none (v2).

Directed vectors (all equal, one outlier, full-range extremes, tiny spread like the trained embeddings, the D7
case |c| > 11.3, gamma/beta extremes) plus random ones in several profiles. Last line:
LN_UNIT vectors=<n> mismatches=<m>. Also reports the coverage of the edge cases in the golden model.
"""
import argparse
import os
import random
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(ROOT, "model"))
from golden import layer_norm_v2, to16  # noqa: E402

N = 64


def vectors(n, seed):
    r = random.Random(seed)
    q = lambda f: max(-32768, min(32767, int(round(f * 256))))
    one = [256] * N
    zero = [0] * N
    out = [([0] * N, one, zero), ([1234] * N, one, zero), ([-32768] * N, one, zero), ([32767] * N, one, zero),
           ([0] * 63 + [32767], one, zero), ([-32768] * 32 + [32767] * 32, one, zero),
           ([-32768] * 32 + [32767] * 32, [32767] * N, [32767] * N),
           ([-32768] * 32 + [32767] * 32, [-32768] * N, [-32768] * N),
           ([q(r.gauss(0, 0.02)) for _ in range(N)], one, zero),           # tiny spread (D11)
           ([q(r.gauss(0, 15)) for _ in range(N)], one, zero),             # D7: |c| > 11.3
           ([i % 2 for i in range(N)], one, zero)]                         # spread of 1 LSB
    profiles = ["tiny", "real", "wide", "full", "outlier"]
    while len(out) < n:
        p = profiles[len(out) % len(profiles)]
        if p == "tiny":
            x = [q(r.gauss(r.uniform(-1, 1), r.uniform(0.005, 0.1))) for _ in range(N)]
        elif p == "real":
            x = [q(r.gauss(0, r.uniform(0.1, 3))) for _ in range(N)]
        elif p == "wide":
            x = [q(r.gauss(0, r.uniform(5, 60))) for _ in range(N)]
        elif p == "full":
            x = [r.randint(-32768, 32767) for _ in range(N)]
        else:
            x = [q(r.gauss(0, 0.2)) for _ in range(N)]
            x[r.randrange(N)] = r.choice([-32768, 32767])
        if r.random() < 0.2:
            g = [r.randint(-32768, 32767) for _ in range(N)]
            b = [r.randint(-32768, 32767) for _ in range(N)]
        else:
            g = [q(r.gauss(1, 0.3)) for _ in range(N)]
            b = [q(r.gauss(0, 0.2)) for _ in range(N)]
        out.append((x, g, b))
    return out[:n]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=10000)   # the bench holds at most 10,000
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--no-scope", action="store_true")
    ap.add_argument("--rtl", default=None, help="directory of a candidate LayerNorm block (acceptance run)")
    ap.add_argument("--fallback", action="store_true", help="test the hand-written block in rtl/decoder/fallback/")
    ap.add_argument("--agent", action="store_true", help="test FPGA Force's block in rtl/decoder/agent_ln/ (sub-spec v2.1)")
    ap.add_argument("--v21", action="store_true", help="the candidate takes the v2.1 parameters VEC_LEN and EPS_SHIFT")
    ap.add_argument("--eps-shift", type=int, default=26, choices=(26, 30), help="LayerNorm epsilon 2^E (30: INT8 engine, DEC-10)")
    a = ap.parse_args()
    d = os.path.join(ROOT, "build", "ln_unit")
    os.makedirs(d, exist_ok=True)
    vf = os.path.join(d, "vectors.hex")
    sat = zero_var = 0
    with open(vf, "w") as f:
        for x, g, b in vectors(a.n, a.seed):
            y, I = layer_norm_v2(x, g, b, a.eps_shift)
            sat += sum(1 for v in I["z"] if v in (32767, -32768))
            zero_var += I["V"] == 0
            f.write(" ".join("%04x" % (v & 0xFFFF) for v in x + g + b + y) + "\n")
    print("coverage: %d saturated normalised values, %d zero-variance vectors" % (sat, zero_var))
    R = os.path.join(ROOT, "rtl", "decoder")
    exe = os.path.join(d, "tb_layer_norm")
    if a.agent:
        a.rtl, a.v21 = os.path.join(ROOT, "rtl", "decoder", "agent_ln"), True
    elif not a.fallback and not a.rtl:
        a.rtl, a.v21 = os.path.join(ROOT, "rtl", "decoder", "agent_ln_v23"), True
    if a.rtl:
        dut = [os.path.join(ROOT, "spec", "layer_norm", "sim_models", "BUFGCE.v")] + \
              sorted(os.path.join(a.rtl, f) for f in os.listdir(a.rtl) if f.endswith(".sv") and "stub" not in f)
        defs = ["-DCANDIDATE_V21" if a.v21 else "-DCANDIDATE"]
    else:
        dut, defs = [os.path.join(R, "fallback", "layer_norm.sv")], []
    defs.append("-DEPS_SHIFT=%d" % a.eps_shift)
    subprocess.run(["iverilog", "-g2012", *defs, "-o", exe, os.path.join(R, "transformer_pkg.sv"), *dut,
                    os.path.join(ROOT, "tb", "decoder", "tb_layer_norm.sv")], check=True)
    cmd = ([] if a.no_scope else ["systemd-run", "--user", "--scope", "-q", "-p", "MemoryMax=2G", "nice", "-n", "10"]) + \
          ["vvp", "-n", exe, "+VFILE=" + vf, "+NVEC=%d" % a.n]
    r = subprocess.run(cmd, capture_output=True, text=True)
    print(r.stdout.strip())
    ok = ("LN_UNIT vectors=%d mismatches=0" % a.n) in r.stdout
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
