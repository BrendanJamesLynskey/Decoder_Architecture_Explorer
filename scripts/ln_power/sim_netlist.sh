#!/bin/bash
# Simulate the routed LayerNorm netlist (ln_funcsim.v from impl_power.tcl) with tb_ln_power.sv in xsim and write
# ln_active.saif and ln_idle.saif. Run from build/ln_power with Vivado 2025.2 settings sourced.
set -e
xvlog ln_funcsim.v $XILINX_VIVADO/data/verilog/src/glbl.v > xvlog_net.log
python3 - <<'PY'
import re
net = open("ln_funcsim.v").read()
c = []
for port, sig in (("x_in", "x"), ("gamma", "g"), ("beta", "b"), ("y_out", "y")):
    if re.search(r"(input|output) \[1023:0\]%s;" % port, net):     # a block with flat 1,024-bit ports keeps them whole
        c.append("    .%s(%s)" % (port, sig))
    else:                                                          # one escaped scalar port per element
        c += ["    .\\%s[%d] (%s[%d])" % (port, i, sig, i) for i in range(64)]
open("ln_net_conn.svh", "w").write(",\n".join(c) + "\n")
PY
xvlog -sv -d NETLIST -i . ../../rtl/decoder/transformer_pkg.sv ../../scripts/ln_power/tb_ln_power.sv >> xvlog_net.log
xelab -debug typical -timescale 1ns/1ps -L unisims_ver tb_ln_power glbl -s lnnet > xelab_net.log
for m in active idle; do
  LN_MODE=$m xsim lnnet -testplusarg MODE=$m -tclbatch ../../scripts/ln_power/sim_saif.tcl > xsim_net_$m.log
done
python3 ../../scripts/ln_power/fix_saif.py ln_active.saif ln_idle.saif
