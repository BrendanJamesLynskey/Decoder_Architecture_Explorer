#!/usr/bin/env python3
"""Unit tests of the W8A8 RTL units against model/golden_w8a8.py, in iverilog.

    python3 scripts/w8a8_units.py [--n 10000] [--seed 1] [--only qa16 qa64 rescale score pv]

Units: rtl/decoder/w8a8_qa.sv (N = 16 and 64), w8a8_rescale.sv, w8a8_wide_rescale.sv (scores, p.V). Python writes
decimal vector files (directed edge cases first, then random), iverilog runs the bench, the bench compares every output
with the golden value written by Python. Last line: W8A8_UNITS total_vectors=<n> mismatches=<m>.
Oracle: Qa, rnd, sat16, score_value, pv_value from model/golden_w8a8.py (S = 0 is not used by the golden model, the RTL
defines it as no shift; its expected value is computed here).
"""
import argparse
import os
import random
import re
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(ROOT, "model"))
from golden_w8a8 import Qa, rnd, sat16, score_value, pv_value, G_SCORE, H_PV  # noqa: E402

R = os.path.join(ROOT, "rtl", "decoder")
T = os.path.join(ROOT, "tb", "decoder")


# ----------------------------------------------------------------------------------------------------------------
# Qa
# ----------------------------------------------------------------------------------------------------------------
def qa_vectors(N, n, seed):
    r = random.Random(seed)
    out = []
    ties = [0]

    def clamp(v):
        return max(-32768, min(32767, v))

    z = [0] * N
    out.append(z)
    for v in (1, -1, 5, -5, 32767, -32768, 255, -256):
        for pos in (0, N - 1, N // 2):
            x = list(z)
            x[pos] = v
            out.append(x)
    for A in (1, 2, 3, 7, 127, 128, 129, 255, 256, 257, 1000, 32767, 32768):   # x = +-A at the max, mixed others
        for sgn in (1, -1):
            x = [r.randint(-min(A, 32767), min(A, 32767)) for _ in range(N)]
            x[r.randrange(N)] = clamp(sgn * A) if A < 32768 or sgn < 0 else 32767
            out.append(x)
    out.append([-32768] * N)
    out.append([32767] * N)
    out.append([-32768 if i % 2 else 32767 for i in range(N)])
    out.append([32767 if i % 2 else -32768 for i in range(N)])
    out.append([1 if i % 2 else -1 for i in range(N)])
    # negative rounding ties: x*R = 2^15 mod 2^16 with x < 0
    tries = 0
    while len(out) < 120 and tries < 200000:
        tries += 1
        A = r.choice([r.randint(1, 300), r.randint(1, 32768), 2 ** r.randint(0, 15)])
        Rr = (127 << 16) // A
        x = -r.randint(1, min(A, 32768))
        if (x * Rr) & 0xFFFF == 0x8000:
            v = [r.randint(-A, A) if A < 32768 else r.randint(-32768, 32767) for _ in range(N)]
            v = [max(-A, min(A, t)) for t in v]
            v[r.randrange(N)] = x
            v[r.randrange(N)] = A if A < 32768 else -32768
            out.append([clamp(t) for t in v])
    profiles = ["real", "small", "wide", "full", "pow2", "sparse"]
    while len(out) < n:
        p = profiles[len(out) % len(profiles)]
        if p == "real":
            s = r.uniform(0.01, 8)
            x = [clamp(int(round(r.gauss(0, s) * 256))) for _ in range(N)]
        elif p == "small":
            x = [r.randint(-3, 3) for _ in range(N)]
        elif p == "wide":
            x = [r.randint(-32768, 32767) // r.choice([1, 4, 64, 1024]) for _ in range(N)]
        elif p == "full":
            x = [r.randint(-32768, 32767) for _ in range(N)]
        elif p == "pow2":
            A = 2 ** r.randint(0, 14)
            x = [r.randint(-A, A) for _ in range(N)]
        else:
            x = [0] * N
            for _ in range(r.randint(1, 3)):
                x[r.randrange(N)] = r.randint(-32768, 32767)
        out.append(x)
    return out[:n]


def run_unit(name, exe_args, vfile, nvec, scope):
    d = os.path.dirname(vfile)
    exe = os.path.join(d, name)
    subprocess.run(["iverilog", "-g2012"] + exe_args["flags"] + ["-o", exe] + exe_args["files"], check=True)
    cmd = ([] if not scope else ["systemd-run", "--user", "--scope", "-q", "-p", "MemoryMax=4G", "nice", "-n", "10"]) + \
          ["vvp", "-n", exe, "+VFILE=" + vfile, "+NVEC=%d" % nvec]
    r = subprocess.run(cmd, capture_output=True, text=True)
    print(r.stdout.strip())
    if r.returncode:
        print(r.stderr.strip())
    m = re.search(r"vectors=(\d+) mismatches=(\d+)", r.stdout)
    return (int(m.group(1)), int(m.group(2))) if m else (0, 10 ** 9)


def do_qa(N, a, d):
    vs = qa_vectors(N, a.n, a.seed + N)
    vf = os.path.join(d, "qa%d.txt" % N)
    ties = zero = 0
    with open(vf, "w") as f:
        for x in vs:
            aa, A = Qa(x)
            zero += A == 0
            if A:
                Rr = (127 << 16) // A
                ties += any(t < 0 and (t * Rr) & 0xFFFF == 0x8000 for t in x)
            f.write(" ".join(str(t) for t in x + [int(t) for t in aa] + [A]) + "\n")
    print("coverage qa n=%d: %d zero-A vectors, %d vectors with a negative tie" % (N, zero, ties))
    return run_unit("tb_w8a8_qa%d" % N, {"flags": ["-Ptb_w8a8_qa.N=%d" % N],
                    "files": [os.path.join(R, "w8a8_qa.sv"), os.path.join(T, "tb_w8a8_qa.sv")]}, vf, len(vs), a.scope)


# ----------------------------------------------------------------------------------------------------------------
# rescale (linear)
# ----------------------------------------------------------------------------------------------------------------
def rescale_ref(acc, A, C, S):
    v = acc * A * C
    return sat16(rnd(v, S) if S else v)


def rescale_vectors(n, seed):
    r = random.Random(seed)
    out = []
    AM, CM = (1 << 22) - 1, (1 << 18) - 1
    for S in sorted(set(list(range(0, 41)) + [32, 33, 34])):
        for acc in (AM, -AM, 1, -1, 0):
            for A in (32768, 1, 0):
                for C in (CM, 1, 0):
                    out.append((acc, A, C, S))
    for S in range(1, 19):                         # exact ties (product = odd * 2^(S-1)), both signs
        for j in (0, 1, 2, 5, 100):
            for sg in (1, -1):
                out.append((sg * (2 * j + 1), 1, 1 << (S - 1), S))
    for S in (32, 33, 34):                         # golden range: ties near saturation edges
        for acc in (AM, -AM):
            out.append((acc, 32768, CM, S))
    while len(out) < n:
        k = len(out) % 5
        acc = r.choice([r.randint(-AM, AM), r.randint(-AM, AM) >> r.randint(0, 20), r.randint(-300, 300)])
        A = r.choice([r.randint(0, 32768), r.randint(0, 255), 32768, r.randint(0, 3)])
        C = r.choice([r.randint(0, CM), CM, r.randint(0, 255), r.randint(0, CM) >> r.randint(0, 17)])
        if k < 3:       # pick S so that the result lands near the 16-bit range
            p = abs(acc * A * C)
            S = max(0, min(40, p.bit_length() - 12 + r.randint(-2, 6)))
        elif k == 3:
            S = r.randint(32, 34)
        else:
            S = r.randint(0, 40)
        out.append((acc, A, C, S))
    return out[:n]


def do_rescale(a, d):
    vs = rescale_vectors(a.n, a.seed + 100)
    vf = os.path.join(d, "rescale.txt")
    sat = 0
    with open(vf, "w") as f:
        for acc, A, C, S in vs:
            y = rescale_ref(acc, A, C, S)
            sat += y in (32767, -32768)
            f.write("%d %d %d %d %d\n" % (acc, A, C, S, y))
    print("coverage rescale: %d saturated results" % sat)
    return run_unit("tb_w8a8_rescale", {"flags": ["-DUNIT_RESCALE"],
                    "files": [os.path.join(R, "w8a8_rescale.sv"), os.path.join(T, "tb_w8a8_rescale.sv")]},
                    vf, len(vs), a.scope)


# ----------------------------------------------------------------------------------------------------------------
# wide rescales
# ----------------------------------------------------------------------------------------------------------------
def logu(r, lo_bits, hi_bits):
    return r.getrandbits(r.randint(lo_bits, hi_bits)) if hi_bits else 0


def score_vectors(n, seed):
    r = random.Random(seed)
    AM = 16 * 127 * 127                            # 258064, the true bound of a score accumulator
    out = []
    for acc in (AM, -AM, 1, -1, 0, 128 * 5, -128 * 5):
        for a1 in (32768, 1, 0, 255):
            for a2 in (32768, 1, 0, 255):
                out.append((acc, a1, a2))
    for j in range(0, 16):                         # exact ties: acc * 2^30 = 2^37 * odd needs acc = 128 * odd
        for sg in (1, -1):
            out.append((sg * 128 * (2 * j + 1), 32768, 32768))
    for acc in (AM, -AM):                          # worst case for the width (about 2^64)
        out.append((acc, 32768, 32768))
    # beyond the true bound, up to the RTL's documented exactness limit |acc| < 2^24 (product < 2^71)
    out.append(((1 << 24) - 1, 32768, 32768)); out.append((-(1 << 24) + 1, 32768, 32768))
    while len(out) < n:
        acc = r.choice([-1, 1]) * min(AM, logu(r, 1, 18))
        a1, a2 = min(32768, logu(r, 0, 15)), min(32768, logu(r, 0, 15))
        if len(out) % 2:       # steer the product to 2^40 .. 2^56 so that most results are not saturated
            for _ in range(20):
                if 40 <= (abs(acc) * a1 * a2 * G_SCORE).bit_length() <= 56:
                    break
                acc = r.choice([-1, 1]) * min(AM, logu(r, 1, 18))
                a1, a2 = min(32768, logu(r, 0, 15)), min(32768, logu(r, 0, 15))
        out.append((acc, a1, a2))
    return out[:n]


def pv_vectors(n, seed):
    r = random.Random(seed)
    AM = (1 << 36) - 1
    out = []
    for acc in (AM, -AM, 1, -1, 0, (1 << 20), -(1 << 20)):
        for a1 in (32768, 1, 0, 255, 256):
            out.append((acc, a1, 0))
    for j in range(0, 16):                         # exact ties: acc * 2^15 = 2^35 * odd needs acc = 2^20 * odd
        for sg in (1, -1):
            out.append((sg * (1 << 20) * (2 * j + 1), 32768, 0))
    out.append(((1 << 37) - 1, 32768, 0)); out.append((-(1 << 37) + 1, 32768, 0))   # beyond the bound, still exact
    while len(out) < n:
        acc = r.choice([-1, 1]) * min(AM, logu(r, 1, 36))
        out.append((acc, min(32768, logu(r, 0, 15)), 0))
    return out[:n]


def do_wide(kind, a, d):
    if kind == "score":
        vs = score_vectors(a.n, a.seed + 200)
        ref = lambda acc, a1, a2: score_value(acc, a1, a2)
    else:
        vs = pv_vectors(a.n, a.seed + 300)
        ref = lambda acc, a1, a2: pv_value(acc, a1)
    vf = os.path.join(d, "%s.txt" % kind)
    sat = big = 0
    with open(vf, "w") as f:
        for acc, a1, a2 in vs:
            y = ref(acc, a1, a2)
            sat += y in (32767, -32768)
            prod = abs(acc * a1 * (a2 if kind == "score" else 1) * (G_SCORE if kind == "score" else H_PV))
            big = max(big, prod.bit_length())
            if kind == "score":
                f.write("%d %d %d %d\n" % (acc, a1, a2, y))
            else:
                f.write("%d %d %d\n" % (acc, a1, y))
    print("coverage %s: %d saturated results, largest product %d bits" % (kind, sat, big))
    return run_unit("tb_w8a8_" + kind, {"flags": ["-DUNIT_" + kind.upper()],
                    "files": [os.path.join(R, "w8a8_wide_rescale.sv"), os.path.join(T, "tb_w8a8_rescale.sv")]},
                    vf, len(vs), a.scope)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=10000)    # per unit; the benches hold at most 40,000
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--only", nargs="*", default=["qa16", "qa64", "rescale", "score", "pv"])
    ap.add_argument("--no-scope", dest="scope", action="store_false")
    a = ap.parse_args()
    d = os.path.join(ROOT, "build", "w8a8_units")
    os.makedirs(d, exist_ok=True)
    tot = bad = 0
    jobs = {"qa16": lambda: do_qa(16, a, d), "qa64": lambda: do_qa(64, a, d), "rescale": lambda: do_rescale(a, d),
            "score": lambda: do_wide("score", a, d), "pv": lambda: do_wide("pv", a, d)}
    for k in a.only:
        v, m = jobs[k]()
        tot += v
        bad += m
    print("W8A8_UNITS total_vectors=%d mismatches=%d" % (tot, bad))
    return 0 if bad == 0 and tot else 1


if __name__ == "__main__":
    sys.exit(main())
