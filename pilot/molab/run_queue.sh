#!/usr/bin/env bash
set -euo pipefail
cd /home/marimo/tr/TimeLens
MODELS=(
  "TimeLens-8B TencentARC/TimeLens-8B 5557f14bfad6b17379d9cfd68b90aaabdbd7d1a9"
  "Qwen3-VL-8B-Instruct Qwen/Qwen3-VL-8B-Instruct 0c351dd01ed87e9c1b53cbc748cba10e6187ff3b"
  "Qwen2.5-VL-7B-Instruct Qwen/Qwen2.5-VL-7B-Instruct cc594898137f460bfe9f0759e9844b3ce807cfb5"
)
# fetch the later models while the first one runs
for m in "${MODELS[@]:1}"; do
  read -r tag repo rev <<< "$m"
  [ -d "/home/marimo/tr/models/$tag" ] || hf download "$repo" --revision "$rev" --local-dir "/home/marimo/tr/models/$tag" > "../logs/hf_model_$tag.log" 2>&1 &
done
for m in "${MODELS[@]}"; do
  read -r tag repo rev <<< "$m"
  while [ ! -f "/home/marimo/tr/models/$tag/config.json" ] || pgrep -f "local-dir /home/marimo/tr/models/$tag" > /dev/null; do sleep 20; done
  echo "[queue] $(date -u +%FT%TZ) start $tag"
  /home/marimo/tr/venv/bin/python run_grounding.py --model_path "/home/marimo/tr/models/$tag" \
    --model_tag "$tag" --model_revision "$rev" > "../logs/run_$tag.log" 2>&1
  hf upload xbastille/tr-runs "../logs/run_$tag.log" "runs/$tag/run.log" --repo-type dataset > /dev/null
  echo "[queue] $(date -u +%FT%TZ) done $tag"
done
echo "[queue] all done"
