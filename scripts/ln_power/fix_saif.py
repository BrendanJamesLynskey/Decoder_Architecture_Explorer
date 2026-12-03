#!/usr/bin/env python3
"""Normalise net names in a SAIF file written by xsim from a routed (funcsim) netlist, so read_saif matches them.

xsim writes nets whose name holds a bracket before its end (a LUT output named after the register it feeds, such as
FSM_sequential_state[0]_i_1_n_0) as (\\\\FSM_sequential_state\\[0\\]_i_1_n_0\\  (T0 ...): a doubled leading backslash
and a trailing one. read_saif matches none of them, and Vivado gives those nets its default toggle rate. This rewrites
them to the form it matches on the other nets, (FSM_sequential_state\\[0\\]_i_1_n_0  (T0 ...). The finding came from
FPGA Force's LayerNorm evaluation (3 Dec 2026); the effect on the fallback is measured in results/ln_power/README.md.

    python3 fix_saif.py ln_active.saif [ln_idle.saif ...]     (rewrites in place, keeps <name>.orig.saif)
"""
import os
import re
import sys

DBL = re.compile(r"^(\s*)\(\\\\(\S+?)\\(\s)", re.M)

for p in sys.argv[1:]:
    t = open(p).read()
    orig = p[:-5] + ".orig.saif"
    if not os.path.exists(orig):
        open(orig, "w").write(t)
    else:
        t = open(orig).read()
    n = len(DBL.findall(t))
    open(p, "w").write(DBL.sub(lambda m: f"{m.group(1)}({m.group(2)}{m.group(3)}", t))
    print(f"{p}: {n} net names rewritten")
