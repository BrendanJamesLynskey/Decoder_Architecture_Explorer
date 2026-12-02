# Power of the routed LayerNorm with switching activity from the routed-netlist simulation (sim_netlist.sh).
open_checkpoint ln_routed.dcp
set_units -power uW
set out ../../results/ln_power
foreach m {active idle} {
  reset_switching_activity -all
  read_saif -strip_path tb_ln_power/dut ln_$m.saif
  report_power -file $out/ln_power_$m.rpt
  report_power -hier all -file $out/ln_power_${m}_hier.rpt
}
reset_switching_activity -all
report_power -file $out/ln_power_vectorless_uW.rpt
