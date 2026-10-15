#!/usr/bin/env bash
set -euo pipefail
R=/home/marimo/tr
RARFT=d789eaaab80f0de954bc3be080916f7b27e031cf
mkdir -p "$R/logs" "$R/rarft" && cd "$R"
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
for f in src/utils/vision_process.py dataset/anno/hi_vtg_charades.json; do
  curl -sfL "https://raw.githubusercontent.com/JINSUBY/RA-RFT/$RARFT/$f" -o "rarft/$(basename "$f")"
done
echo "$RARFT" > logs/rarft_commit.txt
hf download xbastille/tr-runs code/run_rarft.py data/swap_map.json data/vneg_anno.json data/vneg_map.json \
  --repo-type dataset --local-dir "$R/code_dl" > /dev/null
cp "$R/code_dl/code/run_rarft.py" rarft/run_rarft.py
# tag, repo, revision, then any extra runner arguments. A finished run exits at once.
MODELS=(
  "RA-RFT-Qwen2.5-VL-7B nuetee/RA-RFT-Qwen2.5-VL-7B f2fe32d61812a33cae40ae7f0b9985e6a78431c1"
  "Time-R1-7B Boshenxx/Time-R1-7B 9cdff40f6253b306e7dc59af12ba1701ebce479a"
  "RA-RFT-Qwen2.5-VL-7B nuetee/RA-RFT-Qwen2.5-VL-7B f2fe32d61812a33cae40ae7f0b9985e6a78431c1 --dataset hi-charades-swapped --video_map $R/code_dl/data/swap_map.json"
  # Round 2: Charades-TimeLens queries on their own video and on near-miss videos that lack the event.
  "RA-RFT-Qwen2.5-VL-7B nuetee/RA-RFT-Qwen2.5-VL-7B f2fe32d61812a33cae40ae7f0b9985e6a78431c1 --dataset charades-vneg --anno $R/code_dl/data/vneg_anno.json --video_map $R/code_dl/data/vneg_map.json"
  "Time-R1-7B Boshenxx/Time-R1-7B 9cdff40f6253b306e7dc59af12ba1701ebce479a --dataset charades-vneg --anno $R/code_dl/data/vneg_anno.json --video_map $R/code_dl/data/vneg_map.json"
  "Qwen3-VL-8B-Instruct Qwen/Qwen3-VL-8B-Instruct 0c351dd01ed87e9c1b53cbc748cba10e6187ff3b --dataset charades-vneg --anno $R/code_dl/data/vneg_anno.json --video_map $R/code_dl/data/vneg_map.json"
  # ArrowGEV (trained with time-reversed copies, linked from its GitHub README) on the same items.
  "ArrowGEV-7B ParadiseYu/ArrowGEV-7B 286dbead2b1290c41b82444cde95284b25848666 --dataset charades-vneg --anno $R/code_dl/data/vneg_anno.json --video_map $R/code_dl/data/vneg_map.json"
)
cd rarft
for m in "${MODELS[@]}"; do
  read -r tag repo rev extra <<< "$m"
  hf download "$repo" --revision "$rev" --local-dir "$R/models/$tag" > "$R/logs/hf_model_$tag.log" 2>&1
  echo "[bootstrap] $(date -u +%T) start $tag $extra"
  # shellcheck disable=SC2086  # $extra is meant to split into arguments
  "$R/venv/bin/python" run_rarft.py --model_path "$R/models/$tag" --model_tag "$tag" \
    --model_revision "$rev" $extra >> "$R/logs/run_$tag.log" 2>&1
  echo "[bootstrap] $(date -u +%T) done $tag $extra"
done
echo "[bootstrap] all done"
