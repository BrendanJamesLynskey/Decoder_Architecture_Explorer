#!/bin/bash
# Reproduce the baseline float model: tokenizer (first 50 MB of the train split), token files, 15,000 training steps.
# Usage: scripts/train_baseline.sh [seed]    (data/ must hold the TinyStories V2 GPT-4 train and valid splits; see data/SHA256SUMS)
set -euo pipefail
cd "$(dirname "$0")/.."
SEED=${1:-1}
PY=.venv/bin/python
mkdir -p model/checkpoints data
[ -f model/tokenizer.json ] || $PY model/tokenizer_train.py data/TinyStoriesV2-GPT4-train.txt model/tokenizer.json 50000000
[ -f data/train.bin ] || $PY model/prepare_data.py model/tokenizer.json data/TinyStoriesV2-GPT4-train.txt data/train.bin 400000000
[ -f data/val.bin ] || $PY model/prepare_data.py model/tokenizer.json data/TinyStoriesV2-GPT4-valid.txt data/val.bin
$PY model/train.py --train data/train.bin --val data/val.bin --steps 15000 --seed "$SEED" --out model/checkpoints/float_s$SEED
