# INV-05 task 2: Yosys synthesis of token_engine to ASAP7 7.5T RVT, typical corner (TT), pre-layout.
# bram_sp and bram_dp are black boxes (memories are modelled separately). Run by asap7_synth.sh.
plugin -i slang
read_slang --top token_engine --keep-hierarchy @FILES@ @STUBS@
hierarchy -top token_engine
synth -top token_engine -flatten -run :fine
synth -top token_engine -flatten -run fine:check
opt -purge
dfflibmap -liberty @SEQLIB@
opt
abc -liberty @L1@ -liberty @L2@ -liberty @L3@ -liberty @L4@ -liberty @L5@ -dont_use *x1p*_ASAP7* -dont_use *xp*_ASAP7* -dont_use SDF* -dont_use ICG* -D @PERIOD_PS@
opt_clean -purge
hilomap -singleton -hicell TIEHIx1_ASAP7_75t_R H -locell TIELOx1_ASAP7_75t_R L
tee -o @OUT@/synth_stat.txt stat -liberty @L1@ -liberty @L2@ -liberty @L3@ -liberty @L4@ -liberty @L5@ -liberty @SEQLIB@
write_verilog -noattr -noexpr -nohex -nodec @OUT@/token_engine_asap7.v
