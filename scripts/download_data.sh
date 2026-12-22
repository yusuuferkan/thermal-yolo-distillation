#!/usr/bin/env bash
# Download the FLIR ADAS RGB/thermal video pairs from Hugging Face (Maxim37/flir_adas_video_pairs, ~1.6 GB)
# and build the YOLO dataset used in the README (2 classes, split by video).
# The frames come from the FLIR ADAS v2 dataset. Check FLIR's terms before redistributing them.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data/parquet
base=https://huggingface.co/datasets/Maxim37/flir_adas_video_pairs/resolve/main/data
for i in 0 1 2 3; do
  f="test-0000${i}-of-00004.parquet"
  curl -L --retry 5 -C - -o "data/parquet/$f" "$base/$f"
done
thermaldistill prepare data/parquet/*.parquet --out data/flir_thermal \
  --val-ids vbrSzr4vFTm5QwuGH --test-ids SCiKdG3MqZfiE292B --train-stride 3
