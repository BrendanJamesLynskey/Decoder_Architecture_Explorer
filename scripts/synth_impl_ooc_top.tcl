# Out-of-context synthesis + place + route of a chosen top (default token_engine) on the Nexys A7-100T part.
# Usage: vivado -mode batch -nojournal -log build/ooc/vivado.log -source scripts/synth_impl_ooc_top.tcl -tclargs <period_ns> <threads> [top]
# Outputs: results/ooc_<top>_<period>ns_{util,timing,power}.rpt and results/ooc_<top>_<period>ns_summary.txt
set period  [expr {[llength $argv] > 0 ? [lindex $argv 0] : 20.0}]
set threads [expr {[llength $argv] > 1 ? [lindex $argv 1] : 2}]
set top     [expr {[llength $argv] > 2 ? [lindex $argv 2] : "token_engine"}]
set_param general.maxThreads $threads
set part xc7a100tcsg324-1
set root [file normalize [file dirname [info script]]/..]
set R $root/rtl/decoder
# Optional environment (LN-272): OOC_OUT = output folder (default results); OOC_LN_DIR = folder holding a LayerNorm
# block (layer_norm.sv and its helper files; default rtl/decoder/agent_ln_v23); OOC_LN_FALLBACK = the hand-written block;
# OOC_PLACE_DIRECTIVE / OOC_OPT_DIRECTIVE = place_design / opt_design -directive (default: the tool's default; a placer
# directive alone gave a bit-identical placement here, so the second placement of LN-272 also changes opt_design); OOC_THREADS is the tclargs thread count.
set out [expr {[info exists ::env(OOC_OUT)] ? [file normalize $::env(OOC_OUT)] : "$root/results"}]
file mkdir $out
# the engine's LayerNorm is the agent's v2.3 block (rtl/decoder/agent_ln_v23); OOC_LN_FALLBACK=1 builds the hand-written block instead
set ln_dir [expr {[info exists ::env(OOC_LN_DIR)] ? [file normalize $::env(OOC_LN_DIR)] : "$R/agent_ln_v23"}]
set ln_files [list]
foreach f {rst_sync clk_gate ln_core layer_norm} { lappend ln_files $ln_dir/$f.sv }
if {[info exists ::env(OOC_LN_FALLBACK)]} { set ln_files [list $R/fallback/layer_norm.sv] }
foreach f {transformer_pkg bram_sp bram_dp kv_cache_bram processing_element systolic_array exp_lut softmax_unit} {
  read_verilog -sv $R/$f.sv
}
foreach f $ln_files { read_verilog -sv $f }
foreach f {multi_head_attention_stream feed_forward_stream transformer_decoder_stream transformer_decoder_top_stream token_engine} {
  read_verilog -sv $R/$f.sv
}
set tag ooc_${top}_${period}ns
synth_design -top $top -part $part -mode out_of_context
create_clock -name clk -period $period [get_ports clk]
# OOC_CLK_SRC (optional, e.g. BUFGCTRL_X0Y16): the global buffer that drives clk in the full design (AMD UG905 HD.CLK_SRC).
# Without it clk is an unbuffered net in the OOC build, while each LayerNorm's gated clock goes through its BUFGCE, so
# paths from a LayerNorm into the engine carry clock skew a board build would not have.
if {[info exists ::env(OOC_CLK_SRC)]} { set_property HD.CLK_SRC $::env(OOC_CLK_SRC) [get_ports clk] }
if {[info exists ::env(OOC_OPT_DIRECTIVE)]} { opt_design -directive $::env(OOC_OPT_DIRECTIVE) } else { opt_design }
if {[info exists ::env(OOC_PLACE_DIRECTIVE)]} { place_design -directive $::env(OOC_PLACE_DIRECTIVE) } else { place_design }
route_design
report_utilization    -file $out/${tag}_util.rpt
report_utilization    -hierarchical -hierarchical_depth 3 -file $out/${tag}_util_hier.rpt
report_timing_summary -max_paths 10 -file $out/${tag}_timing.rpt
report_timing -max_paths 1 -nworst 1 -delay_type max -path_type full -file $out/${tag}_worst_path.rpt
report_power          -file $out/${tag}_power.rpt
report_clock_utilization -file $out/${tag}_clock_util.rpt
# Netlist inspection (v2.3 acceptance item 6): clock primitives anywhere in the design, and flip-flops whose clock pin is not on clk
set fh [open $out/${tag}_clock_inspect.txt w]
set prims [get_cells -hier -quiet -filter {REF_NAME =~ BUFG* || REF_NAME =~ BUFH* || REF_NAME =~ BUFR* || REF_NAME =~ BUFIO* || REF_NAME =~ MMCM* || REF_NAME =~ PLL* || REF_NAME =~ BUFMR*}]
puts $fh "clock primitives (BUFG*/BUFH*/BUFR*/BUFIO*/BUFMR*/MMCM*/PLL*): [llength $prims]"
foreach c $prims { puts $fh "  [get_property REF_NAME $c] [get_property NAME $c]" }
set ffs [get_cells -hier -quiet -filter {IS_SEQUENTIAL && PRIMITIVE_LEVEL != MACRO && REF_NAME =~ FD*}]
set off 0
foreach c $ffs {
  set n [get_nets -quiet -of_objects [get_pins -quiet [get_property NAME $c]/C]]
  if {$n eq "" || ![regexp {(^|/)clk$} [get_property NAME $n]]} { incr off; if {$off <= 20} { puts $fh "  off-clk FF: [get_property NAME $c] on [expr {$n eq {} ? {none} : [get_property NAME $n]}]" } }
}
puts $fh "flip-flops (FD*): [llength $ffs], clock pin not on net clk: $off"
close $fh
set wns [get_property SLACK [get_timing_paths -max_paths 1 -nworst 1 -setup]]
set fh [open $out/${tag}_summary.txt w]
puts $fh "part $part period_ns $period wns_ns $wns fmax_mhz_est [format %.1f [expr {1000.0/($period - $wns)}]]"
close $fh
