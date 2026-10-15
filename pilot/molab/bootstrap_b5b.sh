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
curl -sfL "https://raw.githubusercontent.com/JINSUBY/RA-RFT/$RARFT/src/utils/vision_process.py" -o rarft/vision_process.py
MODELS=(
  "ArrowGEV-7B ParadiseYu/ArrowGEV-7B 286dbead2b1290c41b82444cde95284b25848666"
  "Time-R1-7B Boshenxx/Time-R1-7B 9cdff40f6253b306e7dc59af12ba1701ebce479a"
  "RA-RFT-Qwen2.5-VL-7B nuetee/RA-RFT-Qwen2.5-VL-7B f2fe32d61812a33cae40ae7f0b9985e6a78431c1"
  "Qwen3-VL-8B-Instruct Qwen/Qwen3-VL-8B-Instruct 0c351dd01ed87e9c1b53cbc748cba10e6187ff3b"
)
lists=()
for m in "${MODELS[@]}"; do lists+=("data/revcopy_dircheck_items_lowres_${m%% *}.json"); done
hf download xbastille/tr-runs code/run_dircheck.py "${lists[@]}" --repo-type dataset --local-dir "$R/code_dl" > /dev/null
cp "$R/code_dl/code/run_dircheck.py" rarft/run_dircheck.py
cd rarft
for m in "${MODELS[@]}"; do
  read -r tag repo rev <<< "$m"
  hf download "$repo" --revision "$rev" --local-dir "$R/models/$tag" > "$R/logs/hf_model_$tag.log" 2>&1
  items="$R/code_dl/data/revcopy_dircheck_items_lowres_$tag.json"
  echo "[bootstrap] $(date -u +%T) start $tag direction check at round-4 detail, clips forward"
  "$R/venv/bin/python" run_dircheck.py --model_path "$R/models/$tag" --model_tag "$tag" --model_revision "$rev" \
    --items "$items" --dataset charades-vneg-revcopy-dircheck-lowres-fwd >> "$R/logs/run_$tag.log" 2>&1
  echo "[bootstrap] $(date -u +%T) start $tag direction check at round-4 detail, clips played backwards"
  "$R/venv/bin/python" run_dircheck.py --model_path "$R/models/$tag" --model_tag "$tag" --model_revision "$rev" \
    --items "$items" --dataset charades-vneg-revcopy-dircheck-lowres-bwd --reverse_frames >> "$R/logs/run_$tag.log" 2>&1
  echo "[bootstrap] $(date -u +%T) done $tag round 5b"
done
echo "[bootstrap] all done"
