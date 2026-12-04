#!/bin/bash
# Run the streaming decoder testbench (iverilog) and print cycles per token.
# Usage: scripts/run_stream_sim.sh   (writes results/stream_sim.log)
set -euo pipefail
cd "$(dirname "$0")/.."
R=rtl/decoder
mkdir -p build results
iverilog -g2012 -o build/stream_tb \
  $R/transformer_pkg.sv $R/bram_sp.sv $R/bram_dp.sv $R/kv_cache_bram.sv \
  $R/processing_element.sv $R/systolic_array.sv $R/exp_lut.sv $R/softmax_unit.sv $R/agent_ln_v23/rst_sync.sv $R/agent_ln_v23/clk_gate.sv $R/agent_ln_v23/ln_core.sv $R/agent_ln_v23/layer_norm.sv \
  $R/multi_head_attention_stream.sv $R/feed_forward_stream.sv \
  $R/transformer_decoder_stream.sv $R/transformer_decoder_top_stream.sv \
  tb/decoder/tb_transformer_decoder_stream.sv
vvp build/stream_tb | tee results/stream_sim.log
grep CYCLES results/stream_sim.log
