#!/usr/bin/env python3
"""Vectors for EPS_SHIFT = 30 (v2.1; the INT8 engine, DEC-10): the same x, gamma and beta as vectors.hex, with y from
ref_model.layer_norm(eps_shift=30). Writes vectors_eps30.hex in the same format. Checked against the fallback RTL with
EPS_SHIFT = 30 by this repository (scripts/ln_unit.py bench, +VFILE)."""
import pathlib
import sys
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ref_model as rm

with open(HERE / "vectors_eps30.hex", "w") as f:
    for x, g, b, _ in rm.read_vectors(HERE / "vectors.hex"):
        y, _ = rm.layer_norm(x, g, b, 30)
        f.write(" ".join("%04x" % (v & 0xFFFF) for v in x + g + b + y) + "\n")
print("wrote", HERE / "vectors_eps30.hex")
