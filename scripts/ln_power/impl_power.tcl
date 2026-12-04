# Out-of-context build of layer_norm alone (xc7a100tcsg324-1, 20 ns) and its power: vectorless, and with the active
# and idle SAIF files. Run from build/ln_power:
#   vivado -mode batch -nojournal -source ../../scripts/ln_power/impl_power.tcl     (build, netlist, vectorless)
#   bash ../../scripts/ln_power/sim_netlist.sh                                        (SAIF from the routed netlist)
#   vivado -mode batch -nojournal -source ../../scripts/ln_power/power_saif.tcl      (power with that activity)
# A candidate block (REQ-AGT-1 acceptance): set LN_FILES to its .sv files (space separated, no simulation models; the
# BUFGCE is the UNISIM primitive) and LN_OUT to its results folder; the default is the engine's (hand-written) block into results/ln_power.
# FPGA Force's block: LN_FILES="$R/agent_ln/rst_sync.sv $R/agent_ln/clk_gate.sv $R/agent_ln/ln_core.sv $R/agent_ln/layer_norm.sv".
# LN_GENERICS (optional): space-separated NAME=VALUE parameter overrides, e.g. "EPS_SHIFT=30" (spec v2.1).
set part xc7a100tcsg324-1
set R ../../rtl/decoder
read_verilog -sv $R/transformer_pkg.sv
if {[info exists ::env(LN_FILES)]} { foreach f $::env(LN_FILES) { read_verilog -sv $f } } else { read_verilog -sv $R/fallback/layer_norm.sv }   ;# default: the hand-written fallback (the engine's block is rtl/decoder/agent_ln_v23)
set gargs {}
if {[info exists ::env(LN_GENERICS)]} { foreach kv $::env(LN_GENERICS) { lappend gargs -generic $kv } }
synth_design -top layer_norm -part $part -mode out_of_context {*}$gargs
create_clock -name clk -period 20.0 [get_ports clk]
opt_design
# LN_POWER_OPT=1: let Vivado add its own clock-enable gating (power_opt_design) before placement.
if {[info exists ::env(LN_POWER_OPT)] && $::env(LN_POWER_OPT)} { power_opt_design }
place_design
route_design
set out [expr {[info exists ::env(LN_OUT)] ? $::env(LN_OUT) : "../../results/ln_power"}]
file mkdir $out
write_checkpoint -force ln_routed.dcp
write_verilog -force -mode funcsim ln_funcsim.v
report_utilization -file $out/ln_util.rpt
report_timing_summary -file $out/ln_timing.rpt
report_power -file $out/ln_power_vectorless.rpt
# SAIF from RTL simulation matches only part of the netlist; power_saif.tcl reads SAIF from the routed netlist
# simulation (sim_netlist.sh) instead, which matches every net.
