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
hf download xbastille/tr-runs code/run_dircheck.py data/r8_twoway_own_both.json data/r8_twoway_reverse_both.json \
  data/r8_yesno_own.json data/r8_yesno_reverse.json data/r8_yesno_own_clean.json --repo-type dataset \
  --local-dir "$R/code_dl" > /dev/null
cp "$R/code_dl/code/run_dircheck.py" rarft/run_dircheck.py
MODELS=(
  "ArrowGEV-7B ParadiseYu/ArrowGEV-7B 286dbead2b1290c41b82444cde95284b25848666"
  "Time-R1-7B Boshenxx/Time-R1-7B 9cdff40f6253b306e7dc59af12ba1701ebce479a"
  "RA-RFT-Qwen2.5-VL-7B nuetee/RA-RFT-Qwen2.5-VL-7B f2fe32d61812a33cae40ae7f0b9985e6a78431c1"
  "Qwen3-VL-8B-Instruct Qwen/Qwen3-VL-8B-Instruct 0c351dd01ed87e9c1b53cbc748cba10e6187ff3b"
)
# item list, run name, extra arguments, what the live log says
RUNS=(
  "r8_twoway_own_both charades-vneg-own-both-twoway two_way - two-way, own videos that also show the opposite"
  "r8_twoway_reverse_both charades-vneg-reverse-both-twoway two_way - two-way, their real reverse videos"
  "r8_yesno_own charades-vneg-own-yesno yes_no - yes/no, all own videos"
  "r8_yesno_reverse charades-vneg-reverse-yesno yes_no - yes/no, all real reverse videos"
  "r8_yesno_own_clean charades-vneg-revcopy-yesno yes_no --reverse_frames yes/no, own videos played backwards"
)
cd rarft
for m in "${MODELS[@]}"; do
  read -r tag repo rev <<< "$m"
  hf download "$repo" --revision "$rev" --local-dir "$R/models/$tag" > "$R/logs/hf_model_$tag.log" 2>&1
  for r in "${RUNS[@]}"; do
    read -r list dataset question flag what <<< "$r"
    echo "[bootstrap] $(date -u +%T) start $tag direction check, $what"
    # shellcheck disable=SC2046  # the flag is either "-" (none) or one argument
    "$R/venv/bin/python" run_dircheck.py --model_path "$R/models/$tag" --model_tag "$tag" --model_revision "$rev" \
      --items "$R/code_dl/data/$list.json" --dataset "$dataset" --question "$question" \
      $( [ "$flag" = "-" ] || echo "$flag" ) >> "$R/logs/run_$tag.log" 2>&1
  done
  echo "[bootstrap] $(date -u +%T) done $tag round 8"
done
echo "[bootstrap] all done"
