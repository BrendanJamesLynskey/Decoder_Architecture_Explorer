# Out-of-context build of layer_norm alone (xc7a100tcsg324-1, 20 ns) and its power: vectorless, and with the active
# and idle SAIF files. Run from build/ln_power:
#   vivado -mode batch -nojournal -source ../../scripts/ln_power/impl_power.tcl     (build, netlist, vectorless)
#   bash ../../scripts/ln_power/sim_netlist.sh                                        (SAIF from the routed netlist)
#   vivado -mode batch -nojournal -source ../../scripts/ln_power/power_saif.tcl      (power with that activity)
# A candidate block (REQ-AGT-1 acceptance): set LN_FILES to its .sv files (space separated, no simulation models; the
# BUFGCE is the UNISIM primitive) and LN_OUT to its results folder; the default is the engine's block (A3 at v2.1) into results/ln_power/engine_block. The fallback's figures in
# results/ln_power were made with LN_FILES=../../rtl/decoder/fallback/layer_norm.sv (then rtl/decoder/layer_norm.sv).
# LN_GENERICS (optional): space-separated NAME=VALUE parameter overrides, e.g. "EPS_SHIFT=30" (spec v2.1).
set part xc7a100tcsg324-1
set R ../../rtl/decoder
read_verilog -sv $R/transformer_pkg.sv
if {[info exists ::env(LN_FILES)]} { foreach f $::env(LN_FILES) { read_verilog -sv $f } } else { foreach f {rst_sync clk_gate ln_core layer_norm} { read_verilog -sv $R/$f.sv } }
set gargs {}
if {[info exists ::env(LN_GENERICS)]} { foreach kv $::env(LN_GENERICS) { lappend gargs -generic $kv } }
synth_design -top layer_norm -part $part -mode out_of_context {*}$gargs
create_clock -name clk -period 20.0 [get_ports clk]
opt_design
place_design
route_design
set out [expr {[info exists ::env(LN_OUT)] ? $::env(LN_OUT) : "../../results/ln_power/engine_block"}]
file mkdir $out
write_checkpoint -force ln_routed.dcp
write_verilog -force -mode funcsim ln_funcsim.v
report_utilization -file $out/ln_util.rpt
report_timing_summary -file $out/ln_timing.rpt
report_power -file $out/ln_power_vectorless.rpt
# SAIF from RTL simulation matches only part of the netlist; power_saif.tcl reads SAIF from the routed netlist
# simulation (sim_netlist.sh) instead, which matches every net.
