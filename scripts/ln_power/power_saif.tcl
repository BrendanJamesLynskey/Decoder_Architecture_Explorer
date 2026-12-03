# Power of the routed LayerNorm with switching activity from the routed-netlist simulation (sim_netlist.sh, names
# normalised by fix_saif.py). Unmatched nets are listed in ln_saif_<mode>_unmatched.txt.
open_checkpoint ln_routed.dcp
set_units -power uW
set out [expr {[info exists ::env(LN_OUT)] ? $::env(LN_OUT) : "../../results/ln_power/engine_block"}]
foreach m {active idle} {
  reset_switching_activity -all
  read_saif -strip_path tb_ln_power/dut -out_file $out/ln_saif_${m}_unmatched.txt ln_$m.saif
  report_power -file $out/ln_power_$m.rpt
  report_power -hier all -file $out/ln_power_${m}_hier.rpt
}
reset_switching_activity -all
report_power -file $out/ln_power_vectorless_uW.rpt
