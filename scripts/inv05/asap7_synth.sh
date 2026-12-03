#!/usr/bin/env bash
# INV-05: Yosys to ASAP7 (RVT, TT). Run only while holding a heavy slot (CLAUDE.md), under systemd-run MemoryMax.
#   scripts/inv05/asap7_synth.sh <out_dir> [clock_period_ps]
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
OUT=${1:?out dir}; PERIOD=${2:-1000}
LIBD=$HOME/.local/opt/asap7/lib_rvt_tt
YOSYS=$HOME/.local/opt/oss-cad-suite/bin/yosys
mkdir -p "$OUT"
R=$ROOT/rtl/decoder
FILES=""
for f in transformer_pkg processing_element systolic_array exp_lut softmax_unit layer_norm multi_head_attention_stream \
         feed_forward_stream kv_cache_bram weight_bram transformer_decoder_stream transformer_decoder_top_stream token_engine; do
  [ -f "$R/$f.sv" ] && FILES="$FILES $R/$f.sv"
done
STUBS=$ROOT/scripts/inv05/bram_blackbox.sv
sed -e "s#@FILES@#$FILES#" -e "s#@STUBS@#$STUBS#" -e "s#@OUT@#$OUT#g" -e "s#@PERIOD_PS@#$PERIOD#" \
    -e "s#@SEQLIB@#$LIBD/asap7sc7p5t_SEQ_RVT_TT_nldm_220123.lib#" \
    -e "s#@L1@#$LIBD/asap7sc7p5t_SIMPLE_RVT_TT_nldm_211120.lib#" -e "s#@L2@#$LIBD/asap7sc7p5t_INVBUF_RVT_TT_nldm_220122.lib#" \
    -e "s#@L3@#$LIBD/asap7sc7p5t_AO_RVT_TT_nldm_211120.lib#" -e "s#@L4@#$LIBD/asap7sc7p5t_OA_RVT_TT_nldm_211120.lib#" \
    -e "s#@L5@#$LIBD/asap7sc7p5t_SEQ_RVT_TT_nldm_220123.lib#" \
    "$ROOT/scripts/inv05/asap7_synth.ys.tpl" > "$OUT/asap7_synth.ys"
"$YOSYS" -l "$OUT/yosys.log" "$OUT/asap7_synth.ys"
