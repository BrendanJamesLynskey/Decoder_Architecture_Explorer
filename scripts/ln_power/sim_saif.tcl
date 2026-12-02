# xsim: record switching activity of the LayerNorm between ACTIVITY_START and the end of the run
open_saif ln_$::env(LN_MODE).saif
log_saif [get_objects -r /tb_ln_power/dut/*]
run all
close_saif
quit
