#!/usr/bin/env python3
"""Bit-exact reference model of the LayerNorm block, v2.1 (exact variance; Q8.8 in and out, N = 64).

Self-contained (no imports from this repository). It equals model/golden.py layer_norm_v2, which is the
specification of rtl/decoder/layer_norm.sv after defects D7 and D11 (docs/defect_log.md). Every step is exact
integer arithmetic; Python's >> on a negative integer is a floor (the same as an arithmetic shift >>> in SystemVerilog).

    S      = sum of x[i]                                  exact (22 bits signed)
    c[i]   = 64 * x[i] - S                                exact centred value, 2^14 * (x[i] - mean) in Q8.8 units (24 bits)
    V      = sum of c[i]^2                                exact (53 bits unsigned) = 2^34 * variance (variance in real units)
    r      = floor( sqrt(V + 2^E) )                       E = EPS_SHIFT: 26 (epsilon 1/256, Q8.8 engine) or 30 (INT8
                                                          engine, DEC-10); r >= 2^13 (27 bits)
    inv    = floor( 2^33 / r )                            2^16 / std; inv <= 2^20 (21 bits)
    z[i]   = sat16( (c[i] * inv + 2^21) >> 22 )           normalised value, Q8.8, rounded half up
    y[i]   = sat_add16( sat16( (gamma[i] * z[i] + 128) >> 8 ), beta[i] )

Usage as a script:  python3 ref_model.py <vectors.hex> [eps_shift]   (checks a vector file; see gen_vectors.py;
                    vectors_eps30.hex is checked with eps_shift 30)
"""
import math
import sys

N = 64
EPS_V = 1 << 26        # epsilon (1/256) in V units: 2^34 * 2^-8 (EPS_SHIFT 26, the default)


def to16(v: int) -> int:
    """Interpret the low 16 bits as a signed value (used only to read vector files)."""
    v &= 0xFFFF
    return v - 0x10000 if v & 0x8000 else v


def sat16(v: int) -> int:
    return 32767 if v > 32767 else (-32768 if v < -32768 else v)


def sat_add16(a: int, b: int) -> int:
    return sat16(a + b)


def layer_norm(x, gamma, beta, eps_shift=26):
    """x, gamma, beta: lists of N signed 16-bit ints (Q8.8); eps_shift 26 or 30. Returns (y, intermediates)."""
    assert eps_shift in (26, 30)
    assert len(x) == len(gamma) == len(beta) == N
    S = sum(x)
    c = [64 * v - S for v in x]
    V = sum(t * t for t in c)
    r = math.isqrt(V + (1 << eps_shift))
    inv = (1 << 33) // r
    z = [sat16((t * inv + (1 << 21)) >> 22) for t in c]
    y = [sat_add16(sat16((g * zz + 128) >> 8), b) for zz, g, b in zip(z, gamma, beta)]
    return y, {"S": S, "V": V, "r": r, "inv": inv, "z": z}


def read_vectors(path):
    """Vector file: one vector per line, 4*N hex words: x[0..63] gamma[0..63] beta[0..63] y[0..63]."""
    out = []
    for line in open(path):
        w = [to16(int(t, 16)) for t in line.split()]
        if w:
            out.append((w[0:N], w[N:2 * N], w[2 * N:3 * N], w[3 * N:4 * N]))
    return out


def _self_check():
    """Width claims in the docstring, on the extremes."""
    lo, hi = [-32768] * 32 + [32767] * 32, [32767] * 32 + [-32768] * 32
    for x in (lo, hi, [0] * N, [32767] * N, [-32768] * N, [0] * 63 + [32767]):
        _, I = layer_norm(x, [256] * N, [0] * N)
        assert -(1 << 21) <= I["S"] < (1 << 21)
        assert I["V"] < (1 << 53) and I["r"] >= (1 << 13) and I["inv"] <= (1 << 20)
    y, _ = layer_norm([0] * N, [256] * N, [0] * N)
    assert y == [0] * N                              # all equal: c = 0, so z = 0


_self_check()

if __name__ == "__main__":
    bad = 0
    vecs = read_vectors(sys.argv[1])
    eps_shift = int(sys.argv[2]) if len(sys.argv) > 2 else 26
    for k, (x, g, b, y_exp) in enumerate(vecs):
        y, _ = layer_norm(x, g, b, eps_shift)
        if y != y_exp:
            bad += 1
            if bad <= 5:
                print(f"vector {k}: mismatch at", [i for i in range(N) if y[i] != y_exp[i]][:8])
    print(f"{len(vecs)} vectors, {bad} mismatches")
    sys.exit(1 if bad else 0)
