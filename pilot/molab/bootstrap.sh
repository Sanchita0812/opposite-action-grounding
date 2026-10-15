#!/usr/bin/env bash
set -euo pipefail
R=/home/marimo/tr
mkdir -p "$R/logs" && cd "$R"
[ -d TimeLens ] || git clone -q https://github.com/TencentARC/TimeLens.git TimeLens
git -C TimeLens checkout -q 5d2110fb3faf74f4b0fc5957cd7ab73bea4763dc
git -C TimeLens rev-parse HEAD > logs/timelens_commit.txt
if [ ! -x venv/bin/python ]; then
  python -m venv --system-site-packages venv
  venv/bin/pip install -q --no-cache-dir transformers==4.57.1 accelerate==1.6.0 qwen-vl-utils==0.0.14 decord psutil==7.0.0
fi
B=TimeLens/data/TimeLens-Bench
if [ ! -d "$B/videos/charades" ]; then
  hf download TencentARC/TimeLens-Bench charades-timelens.json video_shards/charades/charades_shard_01.tar.gz \
    --repo-type dataset --local-dir "$B" > logs/hf_bench.log 2>&1
  mkdir -p "$B/videos/x"
  tar -xzf "$B/video_shards/charades/charades_shard_01.tar.gz" -C "$B/videos/x"
  mv "$B/videos/x/charades" "$B/videos/charades" && rmdir "$B/videos/x"
  rm -f "$B/video_shards/charades/charades_shard_01.tar.gz"
fi
echo "[bootstrap] $(date -u +%T) videos: $(ls "$B/videos/charades" | wc -l)"
hf download xbastille/tr-runs code/run_grounding.py --repo-type dataset --local-dir "$R/code_dl" > /dev/null
cp "$R/code_dl/code/run_grounding.py" TimeLens/run_grounding.py
# Finished on 2026-10-08 with 3,363 rows each; rerunning one would only overwrite its manifest:
#   "TimeLens-8B TencentARC/TimeLens-8B 5557f14bfad6b17379d9cfd68b90aaabdbd7d1a9"
#   "Qwen3-VL-8B-Instruct Qwen/Qwen3-VL-8B-Instruct 0c351dd01ed87e9c1b53cbc748cba10e6187ff3b"
MODELS=(
  "Qwen2.5-VL-7B-Instruct Qwen/Qwen2.5-VL-7B-Instruct cc594898137f460bfe9f0759e9844b3ce807cfb5"
)
cd TimeLens
for m in "${MODELS[@]}"; do
  read -r tag repo rev <<< "$m"
  hf download "$repo" --revision "$rev" --local-dir "$R/models/$tag" > "$R/logs/hf_model_$tag.log" 2>&1
  echo "[bootstrap] $(date -u +%T) start $tag"
  "$R/venv/bin/python" run_grounding.py --model_path "$R/models/$tag" --model_tag "$tag" \
    --model_revision "$rev" --num_workers 6 >> "$R/logs/run_$tag.log" 2>&1
  echo "[bootstrap] $(date -u +%T) done $tag"
done
echo "[bootstrap] all done"
