#!/usr/bin/env python3
"""Bit-exact reference model of the LayerNorm block (Q8.8), mirroring rtl/decoder/layer_norm.sv and the helper
functions in rtl/decoder/transformer_pkg.sv, including every truncation and wrap-around.

    y = sat_add( fp_mul(gamma, fp_mul(x - mean, inv_std)), beta )      element by element, N = 64
    mean    = to16( sum(x) >>> 6 )                  arithmetic shift, 32-bit sum
    var     = to16( sum( fp_mul(x - mean, x - mean) ) >>> 6 )   x - mean wraps to 16 bits
    inv_std = fp_inv_sqrt( to16(var + 1) )          CLZ + 32-entry LUT (Q2.14) + one Newton-Raphson step

Usage as a script:  python3 ref_model.py <vectors.hex>   (checks a vector file produced by gen_vectors.py)
"""
import sys

N = 64
LOG2N = 6
FRAC = 8
RSQRT_LUT = [  # Q2.14, 1/sqrt(0.5 + k/64 + 1/128)
    22992, 22646, 22315, 21999, 21695, 21404, 21124, 20855,
    20596, 20346, 20106, 19873, 19649, 19431, 19221, 19018,
    18821, 18630, 18444, 18264, 18090, 17920, 17755, 17594,
    17438, 17285, 17137, 16992, 16851, 16714, 16579, 16448,
]


def to16(v: int) -> int:
    """Truncate to 16 bits, signed (two's complement wrap)."""
    v &= 0xFFFF
    return v - 0x10000 if v & 0x8000 else v


def to32(v: int) -> int:
    v &= 0xFFFFFFFF
    return v - 0x100000000 if v & 0x80000000 else v


def fp_mul(a: int, b: int) -> int:
    return to16(to32(a * b) >> FRAC)          # Python >> on ints is arithmetic


def fp_sat_add(a: int, b: int) -> int:
    s = a + b
    return 32767 if s > 32767 else (-32768 if s < -32768 else s)


def clz16(u: int) -> int:
    for i in range(15, -1, -1):
        if u & (1 << i):
            return 15 - i
    return 16


def fp_inv_sqrt(x: int) -> int:
    if x <= 0:
        return 256                            # 1.0
    if x == 1:
        return 0x1000                         # 16.0
    xu = x & 0xFFFF
    lz = clz16(xu)
    x_norm = (xu << lz) & 0xFFFF
    r0 = RSQRT_LUT[(x_norm >> 10) & 0x1F]
    r0_sq_16 = ((r0 * r0) >> 14) & 0xFFFF     # r0_sq[29:14]
    xr2_16 = ((x_norm * r0_sq_16) >> 16) & 0xFFFF
    three_minus = (49152 - xr2_16) & 0xFFFF   # 16-bit unsigned wrap, as in the RTL
    r1 = ((r0 * three_minus) >> 15) & 0x7FFF  # r1_wide[29:15], 15 bits
    e = lz - 8
    if e & 1:
        r1_adj = ((r1 * 23170) & 0xFFFFFFFF) >> 14
        shift = 6 - int((e - 1) / 2)          # SystemVerilog signed division truncates toward zero
    else:
        r1_adj = r1
        shift = 6 - int(e / 2)
    r16 = r1_adj & 0xFFFF
    result = (r16 >> shift) if shift >= 0 else ((r16 << (-shift & 0xF)) & 0xFFFF)
    if result > 0x7FFF:
        return 0x7FFF
    if result == 0:
        return 1
    return to16(result)


def layer_norm(x, gamma, beta):
    """x, gamma, beta: lists of N signed 16-bit ints (Q8.8). Returns (y, intermediates)."""
    assert len(x) == len(gamma) == len(beta) == N
    s = 0
    for v in x:
        s = to32(s + v)
    mean = to16(s >> LOG2N)
    var_acc = 0
    centered = []
    for v in x:
        c = to16(v - mean)
        centered.append(c)
        var_acc = to32(var_acc + fp_mul(c, c))
    var = to16(var_acc >> LOG2N)
    inv_std = fp_inv_sqrt(to16(var + 1))
    y = [fp_sat_add(fp_mul(g, fp_mul(c, inv_std)), b) for c, g, b in zip(centered, gamma, beta)]
    return y, {"mean": mean, "var": var, "inv_std": inv_std}


def read_vectors(path):
    """Vector file: one vector per line, 4*N hex words: x[0..63] gamma[0..63] beta[0..63] y[0..63]."""
    out = []
    for line in open(path):
        w = [to16(int(t, 16)) for t in line.split()]
        if w:
            out.append((w[0:N], w[N:2 * N], w[2 * N:3 * N], w[3 * N:4 * N]))
    return out


if __name__ == "__main__":
    bad = 0
    vecs = read_vectors(sys.argv[1])
    for k, (x, g, b, y_exp) in enumerate(vecs):
        y, _ = layer_norm(x, g, b)
        if y != y_exp:
            bad += 1
            if bad <= 5:
                print(f"vector {k}: mismatch at", [i for i in range(N) if y[i] != y_exp[i]][:8])
    print(f"{len(vecs)} vectors, {bad} mismatches")
    sys.exit(1 if bad else 0)
