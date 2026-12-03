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
set out $root/results
file mkdir $out
foreach f {transformer_pkg bram_sp bram_dp kv_cache_bram processing_element systolic_array exp_lut softmax_unit rst_sync clk_gate ln_core layer_norm
           multi_head_attention_stream feed_forward_stream transformer_decoder_stream transformer_decoder_top_stream token_engine} {
  read_verilog -sv $R/$f.sv
}
set tag ooc_${top}_${period}ns
synth_design -top $top -part $part -mode out_of_context
create_clock -name clk -period $period [get_ports clk]
# OOC_CLK_SRC (optional, e.g. BUFGCTRL_X0Y16): the global buffer that drives clk in the full design (AMD UG905 HD.CLK_SRC).
# Without it clk is an unbuffered net in the OOC build, while each LayerNorm's gated clock goes through its BUFGCE, so
# paths from a LayerNorm into the engine carry clock skew a board build would not have.
if {[info exists ::env(OOC_CLK_SRC)]} { set_property HD.CLK_SRC $::env(OOC_CLK_SRC) [get_ports clk] }
opt_design
place_design
route_design
report_utilization    -file $out/${tag}_util.rpt
report_utilization    -hierarchical -hierarchical_depth 3 -file $out/${tag}_util_hier.rpt
report_timing_summary -max_paths 10 -file $out/${tag}_timing.rpt
report_power          -file $out/${tag}_power.rpt
set wns [get_property SLACK [get_timing_paths -max_paths 1 -nworst 1 -setup]]
set fh [open $out/${tag}_summary.txt w]
puts $fh "part $part period_ns $period wns_ns $wns fmax_mhz_est [format %.1f [expr {1000.0/($period - $wns)}]]"
close $fh
