#!/usr/bin/env python3
"""Error of the (fixed) PWL exp of softmax_unit.sv against exp(x), x in [-8, 0] in Q8.8 steps (2049 points).

    python3 scripts/pwl_exp_error.py
"""
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "model"))
from golden import approx_exp  # noqa: E402

pts = [(x, approx_exp(x) / 256.0, math.exp(x / 256.0)) for x in range(-2048, 1)]
abs_err = max(pts, key=lambda t: abs(t[1] - t[2]))
rel_err = max(pts, key=lambda t: abs(t[1] - t[2]) / t[2])
print("PWL_EXP points=%d" % len(pts))
print("PWL_EXP max_abs_err=%.5f at x=%.4f (pwl %.5f, exp %.5f)" % (abs(abs_err[1] - abs_err[2]), abs_err[0] / 256, abs_err[1], abs_err[2]))
print("PWL_EXP max_rel_err=%.4f at x=%.4f (pwl %.5f, exp %.5f)" % (abs(rel_err[1] - rel_err[2]) / rel_err[2], rel_err[0] / 256, rel_err[1], rel_err[2]))
for lo, hi in ((-1, 0), (-2, -1), (-4, -2), (-8, -4)):
    seg = [t for t in pts if lo * 256 <= t[0] < hi * 256 or (hi == 0 and t[0] == 0)]
    print("PWL_EXP x in [%d,%d): max_abs=%.5f max_rel=%.4f" % (lo, hi, max(abs(a - b) for _, a, b in seg), max(abs(a - b) / b for _, a, b in seg)))
