# Out-of-context synthesis + place + route of the INT8 (W8A8) units, one at a time, on the Nexys A7-100T part.
# Units: w8a8_qa (N = 64), w8a8_rescale, w8a8_wide_rescale MODE 0 (scores) and MODE 1 (p.V).
# Usage: vivado -mode batch -nojournal -log build/ooc_w8a8/vivado.log -source scripts/synth_w8a8_units.tcl -tclargs <period_ns> <threads>
# Outputs: results/ooc_w8a8_<unit>_<period>ns_{util,timing}.rpt and results/ooc_w8a8_<period>ns_summary.txt
# Method: OOC implementation, no board I/O; the clock constraint is the only constraint. Numbers are post-route.
set period  [expr {[llength $argv] > 0 ? [lindex $argv 0] : 20.0}]
set threads [expr {[llength $argv] > 1 ? [lindex $argv 1] : 2}]
set_param general.maxThreads $threads
set part xc7a100tcsg324-1
set root [file normalize [file dirname [info script]]/..]
set R $root/rtl/decoder
set out $root/results
file mkdir $out
set units {
  {qa        w8a8_qa           w8a8_qa.sv           {N 64}}
  {rescale   w8a8_rescale      w8a8_rescale.sv      {}}
  {score     w8a8_wide_rescale w8a8_wide_rescale.sv {MODE 0}}
  {pv        w8a8_wide_rescale w8a8_wide_rescale.sv {MODE 1}}
}
set sfh [open $out/ooc_w8a8_${period}ns_summary.txt w]
puts $sfh "# part $part, OOC synth+place+route, clock period $period ns (scripts/synth_w8a8_units.tcl)"
puts $sfh "# unit slice_luts slice_registers dsps bram_tiles wns_ns fmax_mhz_est (counts from report_utilization)"
foreach u $units {
  lassign $u name top file generics
  close_project -quiet
  create_project -in_memory -part $part
  read_verilog -sv $R/$file
  set gargs {}
  foreach {k v} $generics { lappend gargs -generic $k=$v }
  synth_design -top $top -part $part -mode out_of_context {*}$gargs
  create_clock -name clk -period $period [get_ports clk]
  opt_design
  place_design
  route_design
  set tag ooc_w8a8_${name}_${period}ns
  report_utilization    -file $out/${tag}_util.rpt
  report_timing_summary -max_paths 5 -file $out/${tag}_timing.rpt
  set wns [get_property SLACK [get_timing_paths -max_paths 1 -nworst 1 -setup]]
  set ustr [report_utilization -return_string]
  proc ucount {u label} { if {[regexp "\\| $label +\\| +(\\d+)" $u -> n]} { return $n } ; return 0 }
  set lut [ucount $ustr {Slice LUTs}]
  set ff  [ucount $ustr {Slice Registers}]
  set dsp [ucount $ustr {DSPs}]
  set bram [ucount $ustr {Block RAM Tile}]
  puts $sfh "$name $lut $ff $dsp $bram $wns [format %.1f [expr {1000.0/($period - $wns)}]]"
  flush $sfh
}
close $sfh
