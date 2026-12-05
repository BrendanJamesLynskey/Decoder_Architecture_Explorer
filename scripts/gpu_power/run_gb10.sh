#!/usr/bin/env bash
# INV-26: the GPU energy harness on a DGX Spark (GB10, aarch64, 128 GB unified LPDDR5x), in NVIDIA's public vLLM container.
#
#   git clone https://github.com/BrendanJamesLynskey/Inference_Architecture_Lab && cd Inference_Architecture_Lab
#   HF_TOKEN=hf_xxx bash scripts/gpu_power/run_gb10.sh              # the run: Llama-3.1-8B in BF16 and FP8, then (WITH_70B=1) the 70B FP8 cell
#   ./scripts/gpu_power/run_gb10.sh --dry-run                    # prints the plan and every command, starts nothing (no GPU, no Docker needed)
#
# What it does. Checks that this is an aarch64 machine with a power reading (it stops with a clear message if nvidia-smi gives none),
# pulls nvcr.io/nvidia/vllm:26.11-py3 (NVIDIA's NGC catalogue, tag read 5 Dec 2026), then runs harness.py sweep inside it, once per
# stage, with --sampler smi (nvidia-smi power.draw at 1 Hz: the GB10 reports GPU-domain power only, about 4 W idle, updated about once a second, and has no energy
# counter, so the harness integrates power and records the method; energy is a GPU-domain lower bound, never box energy). vLLM listens on 127.0.0.1 inside the container and no port is published: nothing is served to the outside.
# One results zip is written: $OUT/gb10_results_<date>.zip (every stage's runs/, env.json, logs/, sweep_status.json, run_manifest.json).
#
# Stages (the cells of results/investigation/inv26_gb10_prediction_2026-12-05.json):
#   8b-bf16   Llama-3.1-8B-Instruct, BF16,                 max_model_len 32768, concurrency 1 4 8 16, baseline and prefix_cache
#   8b-fp8    the same with --quantization fp8,            same plan
#   70b-fp8   Llama-3.1-70B-Instruct, FP8, max_model_len 16384, concurrency 1 4 8, kv_fp8   (only with WITH_70B=1; the weights are 70 GB to download)
# Time: about 1.5 to 2 hours per 8B stage at REPEATS=2 (default), plus model downloads and server starts. A prediction exists for one repeat.
#
# Environment: HF_TOKEN (required: the Llama models are gated), OUT (default ./gb10_out), REPEATS (default 2), WITH_70B (default 0),
# IMAGE (default the tag above), STAGES (default "8b-bf16 8b-fp8").
set -euo pipefail

IMAGE="${IMAGE:-nvcr.io/nvidia/vllm:26.11-py3}"
OUT="${OUT:-$PWD/gb10_out}"
REPEATS="${REPEATS:-2}"
WITH_70B="${WITH_70B:-0}"
STAGES="${STAGES:-8b-bf16 8b-fp8}"
[ "$WITH_70B" = "1" ] && STAGES="$STAGES 70b-fp8"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
DRY=0
[ "${1:-}" = "--dry-run" ] && DRY=1
DATE="$(date +%F)"

die() { echo "run_gb10.sh: $*" >&2; exit 1; }
say() { echo "== $*"; }
run() { if [ "$DRY" = 1 ]; then echo "[dry-run] $*"; else "$@"; fi; }

# Harness arguments for one stage (one line, no shell quoting needed: every value is a plain word).
stage_args() {
  case "$1" in
    8b-bf16) echo "--model meta-llama/Llama-3.1-8B-Instruct --sim-model llama3-8b --max-model-len 32768 --dtype bfloat16 --concurrency 1 4 8 16" ;;
    8b-fp8)  echo "--model meta-llama/Llama-3.1-8B-Instruct --sim-model llama3-8b --max-model-len 32768 --dtype bfloat16 --vllm-arg=--quantization=fp8 --concurrency 1 4 8 16" ;;
    70b-fp8) echo "--model meta-llama/Llama-3.1-70B-Instruct --sim-model llama3-70b --max-model-len 16384 --dtype bfloat16 --vllm-arg=--quantization=fp8 --levers kv_fp8 --concurrency 1 4 8" ;;
    *) die "unknown stage $1" ;;
  esac
}

if [ "$DRY" = 1 ]; then
  say "dry run: nothing is started; the checks below are what a real run does first"
else
  [ "$(uname -m)" = "aarch64" ] || die "this is $(uname -m), not aarch64: the script is for the DGX Spark (GB10)"
  [ -n "${HF_TOKEN:-}" ] || die "HF_TOKEN is not set: the Llama models are gated (accept the licence on Hugging Face, then export HF_TOKEN)"
  command -v docker >/dev/null || die "docker is not installed"
  command -v nvidia-smi >/dev/null || die "nvidia-smi is not on the PATH"
  P="$(nvidia-smi --query-gpu=power.draw --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' ' || true)"
  case "$P" in
    ''|*[!0-9.]*) die "no power reading: nvidia-smi gives power.draw='${P}' on this machine. The run measures energy and will not start without board power. Output of 'nvidia-smi -q -d POWER' is the thing to look at." ;;
  esac
  say "power reading present: ${P} W at idle"
fi

say "plan: image $IMAGE; stages: $STAGES; repeats $REPEATS; output $OUT"
for s in $STAGES; do
  echo "  stage $s: harness.py sweep --preset gb10 --sampler smi --hz 1 --repeats $REPEATS $(stage_args "$s")"
done

if [ "$DRY" = 1 ]; then
  python3 "$REPO/scripts/gpu_power/harness.py" plan --preset gb10 --repeats "$REPEATS" --concurrency 1 4 8 16 | head -30
fi

run mkdir -p "$OUT"
say "pull the container"
run docker pull "$IMAGE"

for s in $STAGES; do
  say "stage $s"
  # shellcheck disable=SC2046
  run docker run --rm --gpus all --ipc=host \
      -e HF_TOKEN="${HF_TOKEN:-unset}" -e HF_HOME=/hf \
      -v "$REPO":/work:ro -v "$OUT":/out -v "${HF_CACHE:-$HOME/.cache/huggingface}":/hf \
      "$IMAGE" bash -c "pip install --quiet nvidia-ml-py 2>/dev/null || true; cd /work && python3 scripts/gpu_power/harness.py sweep --preset gb10 --sampler smi --hz 1 --repeats $REPEATS --vllm-arg=--host=127.0.0.1 --vllm-arg=--gpu-memory-utilization=0.8 $(stage_args "$s") --out /out/$s"
done

say "pack one results zip"
if [ "$DRY" = 1 ]; then
  echo "[dry-run] print gb10_summary.txt, write $OUT/run_manifest.json (image digest, repo commit, date) and zip $OUT/*/ as gb10_results_$DATE.zip"
else
  COMMIT="$(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || echo unknown)"
  DIGEST="$(docker image inspect "$IMAGE" --format '{{index .RepoDigests 0}}' 2>/dev/null || echo unknown)"
  printf '{"date":"%s","image":"%s","image_digest":"%s","repo_commit":"%s","stages":"%s","repeats":%s}\n' "$DATE" "$IMAGE" "$DIGEST" "$COMMIT" "$STAGES" "$REPEATS" > "$OUT/run_manifest.json"
  python3 - "$OUT" "$DATE" <<'PY'
import os, sys, zipfile
out, date = sys.argv[1:3]
zp = os.path.join(out, "gb10_results_%s.zip" % date)
with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
    for root, _, files in os.walk(out):
        for f in files:
            full = os.path.join(root, f)
            if full != zp and not f.endswith("gpu_power_results.zip"):
                z.write(full, os.path.relpath(full, out))
print(zp)
PY
  python3 "$REPO/scripts/gpu_power/gb10_summary.py" "$OUT" | tee "$OUT/gb10_summary.txt" || true
  say "done: copy $OUT/gb10_results_$DATE.zip back with scp (or paste the table above, also in $OUT/gb10_summary.txt), then release the rental"
fi
