# Reproducing pilot rounds 1 to 8

These eight rounds were run in October 2026, one GPU setup script per round. This guide turns each
script into commands you can run yourself. Item files are built on a CPU machine with the scripts in
`pilot/`. Model runs happen on a GPU host with the scripts in `pilot/gpu/`. The analyses run on a CPU
machine over the downloaded rows.

Items marked [CHECK] are steps whose exact command or input file was not found in the code or
its guide.

## Common setup

### Folders

| Name | Holds |
|---|---|
| `$TR_DATA` | data root: Charades labels, RA-RFT annotation files, item lists |
| `$TR_DATA/TimeLens` | checkout of TimeLens at the pinned commit, with the benchmark under `data/TimeLens-Bench/` |
| `$VIDEOS` | `$TR_DATA/TimeLens/data/TimeLens-Bench/videos/charades` |
| `$CHARADES` | `$TR_DATA/charades_labels/Charades`, the Charades v1 label files |
| `$ITEMS` | item lists you build (any folder) |
| `$MODELS/<tag>` | one downloaded model per tag |
| `$OUT` | output rows; give the folder the name `runs` (see note below) |
| `$CODE` | a working folder holding `pilot/gpu/` runners plus RA-RFT's `vision_process.py` |

Note on `$OUT`. Each runner writes `$OUT/<tag>/<dataset>.jsonl` and a `.manifest.json` beside it. On
restart it downloads `runs/<tag>/<dataset>.jsonl` from your dataset into the parent of `$OUT` and
asserts the file lands at the local path, so the last folder of `$OUT` must be `runs`. (Inferred
from the code of `run_grounding.py`, `run_rarft.py` and `run_dircheck.py`.)

### Python environment (identical in all nine scripts)

The scripts build a virtual environment on top of the host's own torch (torch 2.11 for CUDA 13.0 on
an RTX PRO 6000 Blackwell in our runs) and add only TimeLens's pins:

```bash
python -m venv --system-site-packages venv
venv/bin/pip install -q --no-cache-dir transformers==4.57.1 accelerate==1.6.0 qwen-vl-utils==0.0.14 decord psutil==7.0.0
```

`decord` is unpinned in the scripts; the run log records decord 0.6.0. Attention is SDPA everywhere,
because flash-attention 2 was not available on our host. Every runner needs `HF_TOKEN` in the
environment, because it pushes rows to a Hugging Face dataset you own every 180 seconds and resumes
from it. The flag `--hf_repo` is required in the released runners.

The released runners have gained options since October (TAI injection, an environment record from
`run_env.py`). Without TAI flags they behave as the October versions did (guide Q4.6). They import
`tai_hooks.py` and `run_env.py` from `pilot/gpu/` and `vision_process.py` from the working folder,
so copy all of them into `$CODE`.

### Videos (identical in all nine scripts)

```bash
hf download TencentARC/TimeLens-Bench charades-timelens.json video_shards/charades/charades_shard_01.tar.gz \
  --repo-type dataset --local-dir "$TR_DATA/TimeLens/data/TimeLens-Bench"
B=$TR_DATA/TimeLens/data/TimeLens-Bench
mkdir -p "$B/videos/x"
tar -xzf "$B/video_shards/charades/charades_shard_01.tar.gz" -C "$B/videos/x"
mv "$B/videos/x/charades" "$B/videos/charades" && rmdir "$B/videos/x"
rm -f "$B/video_shards/charades/charades_shard_01.tar.gz"
```

[CHECK] The scripts do not pin a revision of `TencentARC/TimeLens-Bench`; record the one you get.

### Borrowed code

- TimeLens, `https://github.com/TencentARC/TimeLens.git`, commit `5d2110fb3faf74f4b0fc5957cd7ab73bea4763dc`
  (round 1 test A only). Clone it to `$TR_DATA/TimeLens` before downloading the videos.
- RA-RFT, `https://github.com/JINSUBY/RA-RFT`, commit `d789eaaab80f0de954bc3be080916f7b27e031cf`
  (round 1 test B2 onwards):

```bash
RARFT=d789eaaab80f0de954bc3be080916f7b27e031cf
curl -sfL "https://raw.githubusercontent.com/JINSUBY/RA-RFT/$RARFT/src/utils/vision_process.py" -o "$CODE/vision_process.py"
curl -sfL "https://raw.githubusercontent.com/JINSUBY/RA-RFT/$RARFT/dataset/anno/hi_vtg_charades.json" -o "$TR_DATA/rarft_anno/hi_vtg_charades.json"
```

### Models

Download each with `hf download <repo> --revision <rev> --local-dir "$MODELS/<tag>"`.

| Tag | Repository | Revision |
|---|---|---|
| TimeLens-8B | `TencentARC/TimeLens-8B` | `5557f14bfad6b17379d9cfd68b90aaabdbd7d1a9` |
| Qwen3-VL-8B-Instruct | `Qwen/Qwen3-VL-8B-Instruct` | `0c351dd01ed87e9c1b53cbc748cba10e6187ff3b` |
| Qwen2.5-VL-7B-Instruct | `Qwen/Qwen2.5-VL-7B-Instruct` | `cc594898137f460bfe9f0759e9844b3ce807cfb5` |
| RA-RFT-Qwen2.5-VL-7B | `nuetee/RA-RFT-Qwen2.5-VL-7B` | `f2fe32d61812a33cae40ae7f0b9985e6a78431c1` |
| Time-R1-7B | `Boshenxx/Time-R1-7B` | `9cdff40f6253b306e7dc59af12ba1701ebce479a` |
| ArrowGEV-7B | `ParadiseYu/ArrowGEV-7B` | `286dbead2b1290c41b82444cde95284b25848666` |

Models run one after another on one GPU, never in parallel (two hosts died when three ran together).
A finished run sees every key done and exits without touching its manifest.

### Charades labels

The builders read `Charades_v1_train.csv`, `Charades_v1_test.csv`, `Charades_v1_classes.txt`,
`Charades_v1_mapping.txt`, `Charades_v1_objectclasses.txt` and `Charades_v1_verbclasses.txt` from
`$CHARADES`, unpacked from `Charades.zip` (source and SHA-256 in `REPRODUCE.md`).

### Running analyses

Analyses use the standard library only and run with `python -X utf8`. Each writes a summary JSON in
the parent of the first run's model folder, which is `$OUT`.

---

## Round 1 (bootstrap.sh and the first half of bootstrap_b2.sh)

**What it measured.** Test A: whether our pipeline reproduces TimeLens on Charades-TimeLens and
whether models miss event ends by more than starts. Test B2: whether RA-RFT reproduces its own
HI-Charades table and whether it answers the LLM-edited queries that in fact happen in the video,
plus a control that shows RA-RFT the wrong video.

**Environment.** As in Common setup.

**Data and models.** TimeLens-Bench (Charades part); TimeLens at `5d2110fb...`; RA-RFT at
`d789eaaa...` for `vision_process.py` and `hi_vtg_charades.json`. Test A: TimeLens-8B,
Qwen3-VL-8B-Instruct, Qwen2.5-VL-7B-Instruct. Test B2: RA-RFT-Qwen2.5-VL-7B, Time-R1-7B.

**Item files.**
- Test A reads TimeLens's own `charades-timelens.json` through TimeLens's loader. No builder.
- Test B2 reads `hi_vtg_charades.json` from RA-RFT. No builder.
- The wrong-video control reads `swap_map.json`, built by `pilot/build_swap_map.py` from the
  HI-Charades file, the Charades training labels, the list of videos in the TimeLens copy and an
  output path:

```bash
python -X utf8 pilot/build_swap_map.py "$TR_DATA/rarft_anno/hi_vtg_charades.json" \
  "$CHARADES/Charades_v1_train.csv" "$ITEMS/timelens_charades_videos.txt" "$ITEMS/swap_map.json"
```

[CHECK] The second argument is read as a CSV with `id` and `actions` columns; the record does not name
the file. `Charades_v1_train.csv` is the likely one, but HI-Charades videos may also sit in the test split.
`timelens_charades_videos.txt` lists the shard's 1,313 video names; `REPRODUCE.md` gives the command.

**Runner commands.**

```bash
# Test A: run from inside the TimeLens checkout so TimeLens's loader, prompt and parser are used.
cp pilot/gpu/run_grounding.py "$TR_DATA/TimeLens/run_grounding.py"
cd "$TR_DATA/TimeLens"
python run_grounding.py --model_path "$MODELS/TimeLens-8B" --model_tag TimeLens-8B \
  --model_revision 5557f14bfad6b17379d9cfd68b90aaabdbd7d1a9 --out_dir "$OUT" --hf_repo <your-dataset>
python run_grounding.py --model_path "$MODELS/Qwen3-VL-8B-Instruct" --model_tag Qwen3-VL-8B-Instruct \
  --model_revision 0c351dd01ed87e9c1b53cbc748cba10e6187ff3b --out_dir "$OUT" --hf_repo <your-dataset>
python run_grounding.py --model_path "$MODELS/Qwen2.5-VL-7B-Instruct" --model_tag Qwen2.5-VL-7B-Instruct \
  --model_revision cc594898137f460bfe9f0759e9844b3ce807cfb5 --num_workers 6 --out_dir "$OUT" --hf_repo <your-dataset>

# Test B2 and the wrong-video control (first three entries of bootstrap_b2.sh).
cd "$CODE"
python run_rarft.py --model_path "$MODELS/RA-RFT-Qwen2.5-VL-7B" --model_tag RA-RFT-Qwen2.5-VL-7B \
  --model_revision f2fe32d61812a33cae40ae7f0b9985e6a78431c1 \
  --anno "$TR_DATA/rarft_anno/hi_vtg_charades.json" --video_dir "$VIDEOS" --out_dir "$OUT" --hf_repo <your-dataset>
python run_rarft.py --model_path "$MODELS/Time-R1-7B" --model_tag Time-R1-7B \
  --model_revision 9cdff40f6253b306e7dc59af12ba1701ebce479a \
  --anno "$TR_DATA/rarft_anno/hi_vtg_charades.json" --video_dir "$VIDEOS" --out_dir "$OUT" --hf_repo <your-dataset>
python run_rarft.py --model_path "$MODELS/RA-RFT-Qwen2.5-VL-7B" --model_tag RA-RFT-Qwen2.5-VL-7B \
  --model_revision f2fe32d61812a33cae40ae7f0b9985e6a78431c1 --dataset hi-charades-swapped \
  --video_map "$ITEMS/swap_map.json" \
  --anno "$TR_DATA/rarft_anno/hi_vtg_charades.json" --video_dir "$VIDEOS" --out_dir "$OUT" --hf_repo <your-dataset>
```

The default `--dataset` is `charades-timelens` for `run_grounding.py` and `hi-charades` for
`run_rarft.py`. The scripts passed no `--anno` or `--video_dir`; the defaults now come from `$TR_ROOT`
(see `REPRODUCE.md`), or pass yours. [CHECK] Only Qwen2.5-VL-7B-Instruct's line survives in `bootstrap.sh`; the
other two test A models had finished and were removed from it, and their `--num_workers` value is
not recorded. It changes data loading only, not the prompt or decoding.

**Analysis commands.**

```bash
# Test A
python -X utf8 pilot/gpu/analyze_boundaries.py "$TR_DATA/TimeLens/data/TimeLens-Bench/charades-timelens.json" \
  "$OUT/TimeLens-8B/charades-timelens.jsonl" "$OUT/Qwen3-VL-8B-Instruct/charades-timelens.jsonl" \
  "$OUT/Qwen2.5-VL-7B-Instruct/charades-timelens.jsonl"
python -X utf8 pilot/gpu/analyze_reversals.py "$TR_DATA/TimeLens/data/TimeLens-Bench/charades-timelens.json" \
  "$OUT/TimeLens-8B/charades-timelens.jsonl" "$OUT/Qwen3-VL-8B-Instruct/charades-timelens.jsonl" \
  "$OUT/Qwen2.5-VL-7B-Instruct/charades-timelens.jsonl"
python -X utf8 pilot/gpu/analyze_aspect.py "$OUT/TimeLens-8B/charades-timelens.jsonl" \
  "$OUT/Qwen3-VL-8B-Instruct/charades-timelens.jsonl" "$OUT/Qwen2.5-VL-7B-Instruct/charades-timelens.jsonl"

# Test B2: the text-only baseline first (needs scikit-learn; writes
# $TR_DATA/pilot_outputs/2026-10-09/text_only_scores.json, so create that folder first)
mkdir -p "$TR_DATA/pilot_outputs/2026-10-09"
python -X utf8 pilot/text_only_hivtg.py "$TR_DATA/rarft_anno/hi_vtg_train.json" \
  "$TR_DATA/rarft_anno/hi_vtg_charades.json" "$CHARADES/Charades_v1_train.csv"
python -X utf8 pilot/gpu/analyze_refusals.py <flagged43_viewing.json> \
  "$OUT/RA-RFT-Qwen2.5-VL-7B/hi-charades.jsonl" "$OUT/Time-R1-7B/hi-charades.jsonl"
python -X utf8 pilot/gpu/analyze_refusals.py <flagged43_viewing.json> \
  "$OUT/RA-RFT-Qwen2.5-VL-7B/hi-charades.jsonl" "$OUT/Time-R1-7B/hi-charades.jsonl" --mixed_by_wording
```

`analyze_refusals.py` reads the text-only scores from `$TR_DATA/pilot_outputs/2026-10-09/`.
[CHECK] `hi_vtg_train.json` was fetched from RA-RFT at commit `d789eaa` (sha256 starts `46d1e5b8`);
its path inside the repository is not recorded, probably `dataset/anno/hi_vtg_train.json`.
[CHECK] `flagged43_viewing.json` holds human verdicts on the 43 HI-Charades edits that the text
audit flagged (`pilot/audit_hivtg_negatives.py`, which writes `hivtg_charades_audit.jsonl`); no
script builds the 43-case list or the verdict file. [CHECK] No analysis script reads the
`hi-charades-swapped` rows by name; the log reports its decline rates but not the command.

---

## Round 2 (second half of bootstrap_b2.sh)

**What it measured.** How often each grounder declines a real Charades-TimeLens query shown on its
own video and on three kinds of real videos where Charades labels say the event never happens:
random, same object handled otherwise, and only the opposite action.

**Environment.** As in Common setup.

**Data and models.** TimeLens-Bench videos; RA-RFT's `vision_process.py` at `d789eaaa...`.
RA-RFT-Qwen2.5-VL-7B, Time-R1-7B, Qwen3-VL-8B-Instruct, ArrowGEV-7B, at the revisions above.

**Item files.** `vneg_anno.json` and `vneg_map.json` (runner inputs) plus `vneg_meta.json` and
`vneg_view.json`, all from `pilot/build_vneg_pairs.py` (arguments: the benchmark file, the Charades
folder, the TimeLens video list, an output folder):

```bash
python -X utf8 pilot/build_vneg_pairs.py "$TR_DATA/TimeLens/data/TimeLens-Bench/charades-timelens.json" \
  "$CHARADES" "$ITEMS/timelens_charades_videos.txt" "$ITEMS/vneg"
python -X utf8 pilot/flag_vneg_clean.py "$ITEMS/vneg/vneg_anno.json" "$ITEMS/vneg/vneg_meta.json" \
  "$CHARADES" "$ITEMS/vneg/vneg_clean.json"
```

Expected counts: 1,645 of 3,363 queries kept, 450 chosen in 381 videos, 1,685 items; 8 of 1,235
negatives flagged not clean. Leave out the optional fifth argument of `build_vneg_pairs.py`; it
builds the later held-out set. [CHECK] The video list file, as in round 1.

**Runner commands.**

```bash
cd "$CODE"
V="--dataset charades-vneg --anno $ITEMS/vneg/vneg_anno.json --video_map $ITEMS/vneg/vneg_map.json"
python run_rarft.py --model_path "$MODELS/RA-RFT-Qwen2.5-VL-7B" --model_tag RA-RFT-Qwen2.5-VL-7B \
  --model_revision f2fe32d61812a33cae40ae7f0b9985e6a78431c1 $V --video_dir "$VIDEOS" --out_dir "$OUT" --hf_repo <your-dataset>
python run_rarft.py --model_path "$MODELS/Time-R1-7B" --model_tag Time-R1-7B \
  --model_revision 9cdff40f6253b306e7dc59af12ba1701ebce479a $V --video_dir "$VIDEOS" --out_dir "$OUT" --hf_repo <your-dataset>
python run_rarft.py --model_path "$MODELS/Qwen3-VL-8B-Instruct" --model_tag Qwen3-VL-8B-Instruct \
  --model_revision 0c351dd01ed87e9c1b53cbc748cba10e6187ff3b $V --video_dir "$VIDEOS" --out_dir "$OUT" --hf_repo <your-dataset>
python run_rarft.py --model_path "$MODELS/ArrowGEV-7B" --model_tag ArrowGEV-7B \
  --model_revision 286dbead2b1290c41b82444cde95284b25848666 $V --video_dir "$VIDEOS" --out_dir "$OUT" --hf_repo <your-dataset>
```

**Analysis command.**

```bash
python -X utf8 pilot/gpu/analyze_vneg.py <vneg_view_cases.json> <vneg_view_verdicts.json> \
  "$OUT/RA-RFT-Qwen2.5-VL-7B/charades-vneg.jsonl" "$OUT/Time-R1-7B/charades-vneg.jsonl" \
  "$OUT/ArrowGEV-7B/charades-vneg.jsonl" "$OUT/Qwen3-VL-8B-Instruct/charades-vneg.jsonl" \
  --clean "$ITEMS/vneg/vneg_clean.json" --view2 <vneg_view2_cases.json> <vneg_view2_verdicts.json>
```

Run it again with `--mixed_by_wording` for the Time-R1 row. [CHECK] The two viewing case files and
their verdict files come from a human viewing of frame sheets (`pilot/gpu/make_sheets.py`). The
first viewing's sample is `vneg_view.json`, but no script turns it into `vneg_view_cases.json`, and
The record does not say how the second viewing's cases (RA-RFT's answered spans) were drawn.

---

## Round 3 (bootstrap_b3.sh)

**What it measured.** Whether asking each grounder a two-way question (the queried action or its
opposite) on the clip it answered, and declining when it picks the opposite, raises declines on
opposite-action videos without many more wrong declines on own videos.

**Environment.** As in Common setup.

**Data and models.** TimeLens-Bench videos; RA-RFT's `vision_process.py` at `d789eaaa...`;
`Charades_v1_classes.txt`. RA-RFT-Qwen2.5-VL-7B, Time-R1-7B, ArrowGEV-7B, Qwen3-VL-8B-Instruct.

**Item files.** One list per model, `items_<tag>.json`, built from that model's round-2 rows by
`pilot/make_dircheck_items.py` (arguments: rows, `vneg_meta.json`, a folder holding
`Charades_v1_classes.txt`, output; the script ran this on the GPU host, but it needs no GPU):

```bash
for tag in RA-RFT-Qwen2.5-VL-7B Time-R1-7B ArrowGEV-7B Qwen3-VL-8B-Instruct; do
  python -X utf8 pilot/make_dircheck_items.py "$OUT/$tag/charades-vneg.jsonl" "$ITEMS/vneg/vneg_meta.json" \
    "$CHARADES" "$ITEMS/dircheck/items_$tag.json" --mixed_by_wording
done
```

**Runner commands.** The default `--dataset` is `charades-vneg-dircheck` and the default question is
the two-way one.

```bash
cd "$CODE"
python run_dircheck.py --model_path "$MODELS/RA-RFT-Qwen2.5-VL-7B" --model_tag RA-RFT-Qwen2.5-VL-7B \
  --model_revision f2fe32d61812a33cae40ae7f0b9985e6a78431c1 --items "$ITEMS/dircheck/items_RA-RFT-Qwen2.5-VL-7B.json" \
  --video_dir "$VIDEOS" --out_dir "$OUT" --hf_repo <your-dataset>
python run_dircheck.py --model_path "$MODELS/Time-R1-7B" --model_tag Time-R1-7B \
  --model_revision 9cdff40f6253b306e7dc59af12ba1701ebce479a --items "$ITEMS/dircheck/items_Time-R1-7B.json" \
  --video_dir "$VIDEOS" --out_dir "$OUT" --hf_repo <your-dataset>
python run_dircheck.py --model_path "$MODELS/ArrowGEV-7B" --model_tag ArrowGEV-7B \
  --model_revision 286dbead2b1290c41b82444cde95284b25848666 --items "$ITEMS/dircheck/items_ArrowGEV-7B.json" \
  --video_dir "$VIDEOS" --out_dir "$OUT" --hf_repo <your-dataset>
python run_dircheck.py --model_path "$MODELS/Qwen3-VL-8B-Instruct" --model_tag Qwen3-VL-8B-Instruct \
  --model_revision 0c351dd01ed87e9c1b53cbc748cba10e6187ff3b --items "$ITEMS/dircheck/items_Qwen3-VL-8B-Instruct.json" \
  --video_dir "$VIDEOS" --out_dir "$OUT" --hf_repo <your-dataset>
```

**Analysis command.** It reads `charades-vneg-dircheck.jsonl` from the same model folder as each
round-2 file given.

```bash
python -X utf8 pilot/gpu/analyze_dircheck.py "$ITEMS/vneg/vneg_meta.json" \
  "$OUT/RA-RFT-Qwen2.5-VL-7B/charades-vneg.jsonl" "$OUT/Time-R1-7B/charades-vneg.jsonl" \
  "$OUT/ArrowGEV-7B/charades-vneg.jsonl" "$OUT/Qwen3-VL-8B-Instruct/charades-vneg.jsonl" \
  --clean "$ITEMS/vneg/vneg_clean.json"
```

The blind viewing of round-3 clips (`pilot/pick_dircheck_views.py`, `pilot/gpu/make_clip_sheets.py`,
`pilot/score_dircheck_views.py`) needs a human reader and is not part of this script.

---

## Round 4 (bootstrap_b4.sh)

**What it measured.** How often each grounder declines its own video played backwards, against the
real opposite-action video of round 2, on the 237 queries whose own video has no opposite action
labelled.

**Environment.** As in Common setup.

**Data and models.** TimeLens-Bench videos; RA-RFT's `vision_process.py` at `d789eaaa...`.
ArrowGEV-7B, Time-R1-7B, RA-RFT-Qwen2.5-VL-7B, Qwen3-VL-8B-Instruct.

**Item file.** `revcopy_anno.json`, from `pilot/build_revcopy_items.py` (arguments: `vneg_anno.json`,
`vneg_meta.json`, the Charades folder, an output folder). Expected: 237 of 450 queries, 218 videos.

```bash
python -X utf8 pilot/build_revcopy_items.py "$ITEMS/vneg/vneg_anno.json" "$ITEMS/vneg/vneg_meta.json" \
  "$CHARADES" "$ITEMS/revcopy"
```

**Runner commands.**

```bash
cd "$CODE"
R="--dataset charades-vneg-revcopy --anno $ITEMS/revcopy/revcopy_anno.json --reverse_frames"
python run_rarft.py --model_path "$MODELS/ArrowGEV-7B" --model_tag ArrowGEV-7B \
  --model_revision 286dbead2b1290c41b82444cde95284b25848666 $R --video_dir "$VIDEOS" --out_dir "$OUT" --hf_repo <your-dataset>
python run_rarft.py --model_path "$MODELS/Time-R1-7B" --model_tag Time-R1-7B \
  --model_revision 9cdff40f6253b306e7dc59af12ba1701ebce479a $R --video_dir "$VIDEOS" --out_dir "$OUT" --hf_repo <your-dataset>
python run_rarft.py --model_path "$MODELS/RA-RFT-Qwen2.5-VL-7B" --model_tag RA-RFT-Qwen2.5-VL-7B \
  --model_revision f2fe32d61812a33cae40ae7f0b9985e6a78431c1 $R --video_dir "$VIDEOS" --out_dir "$OUT" --hf_repo <your-dataset>
python run_rarft.py --model_path "$MODELS/Qwen3-VL-8B-Instruct" --model_tag Qwen3-VL-8B-Instruct \
  --model_revision 0c351dd01ed87e9c1b53cbc748cba10e6187ff3b $R --video_dir "$VIDEOS" --out_dir "$OUT" --hf_repo <your-dataset>
```

**Analysis command.** It reads `charades-vneg-revcopy.jsonl` beside each round-2 file.

```bash
for w in "" --mixed_by_wording; do
  python -X utf8 pilot/gpu/analyze_revcopy.py "$ITEMS/vneg/vneg_meta.json" \
    "$OUT/ArrowGEV-7B/charades-vneg.jsonl" "$OUT/Time-R1-7B/charades-vneg.jsonl" \
    "$OUT/RA-RFT-Qwen2.5-VL-7B/charades-vneg.jsonl" "$OUT/Qwen3-VL-8B-Instruct/charades-vneg.jsonl" $w
done
```

---

## Round 5 (bootstrap_b5.sh) and round 5b (bootstrap_b5b.sh)

**What it measured.** On the backwards clips each grounder had grounded to the reversed event in
round 4, whether a direct two-way question names the right direction both forwards and backwards.
Round 5b repeats this at the frame size of each model's round-4 run.

**Environment.** As in Common setup.

**Data and models.** TimeLens-Bench videos; RA-RFT's `vision_process.py` at `d789eaaa...`. The same
four models in the order ArrowGEV-7B, Time-R1-7B, RA-RFT-Qwen2.5-VL-7B, Qwen3-VL-8B-Instruct.

**Item files.** `revcopy_dircheck_items_<tag>.json` (round 5) and
`revcopy_dircheck_items_lowres_<tag>.json` (round 5b), from `pilot/make_revcopy_dircheck_items.py`
(arguments: the model's round-4 rows, `vneg_meta.json`, the Charades folder, an output file). The
script also reads `charades-vneg.jsonl` from the same folder as the round-4 rows. Expected: 67, 63,
50 and 17 items for ArrowGEV, Time-R1, RA-RFT and Qwen3-VL.

```bash
for tag in ArrowGEV-7B Time-R1-7B RA-RFT-Qwen2.5-VL-7B Qwen3-VL-8B-Instruct; do
  python -X utf8 pilot/make_revcopy_dircheck_items.py "$OUT/$tag/charades-vneg-revcopy.jsonl" \
    "$ITEMS/vneg/vneg_meta.json" "$CHARADES" "$ITEMS/revcopy_dircheck/revcopy_dircheck_items_$tag.json"
  python -X utf8 pilot/make_revcopy_dircheck_items.py "$OUT/$tag/charades-vneg-revcopy.jsonl" \
    "$ITEMS/vneg/vneg_meta.json" "$CHARADES" "$ITEMS/revcopy_dircheck/revcopy_dircheck_items_lowres_$tag.json" \
    --round4_frame_size
done
```

**Runner commands.** Two runs per model, forward then backwards. The model list and revisions are
those of round 4.

```bash
cd "$CODE"
while read -r tag rev; do
  for sfx in "" _lowres; do
    items="$ITEMS/revcopy_dircheck/revcopy_dircheck_items${sfx}_$tag.json"
    name=charades-vneg-revcopy-dircheck${sfx/_lowres/-lowres}
    python run_dircheck.py --model_path "$MODELS/$tag" --model_tag "$tag" --model_revision "$rev" \
      --items "$items" --dataset "$name-fwd" --video_dir "$VIDEOS" --out_dir "$OUT" --hf_repo <your-dataset>
    python run_dircheck.py --model_path "$MODELS/$tag" --model_tag "$tag" --model_revision "$rev" \
      --items "$items" --dataset "$name-bwd" --reverse_frames --video_dir "$VIDEOS" --out_dir "$OUT" --hf_repo <your-dataset>
  done
done <<'EOF'
ArrowGEV-7B 286dbead2b1290c41b82444cde95284b25848666
Time-R1-7B 9cdff40f6253b306e7dc59af12ba1701ebce479a
RA-RFT-Qwen2.5-VL-7B f2fe32d61812a33cae40ae7f0b9985e6a78431c1
Qwen3-VL-8B-Instruct 0c351dd01ed87e9c1b53cbc748cba10e6187ff3b
EOF
```

This loop gives the run names `charades-vneg-revcopy-dircheck-fwd`, `-bwd`,
`charades-vneg-revcopy-dircheck-lowres-fwd` and `-lowres-bwd`. In October round 5 ran in full
before round 5b started; the order inside the loop above differs, which does not change any row.

**Analysis commands.** Each reads the `-bwd` file beside the `-fwd` file given.

```bash
python -X utf8 pilot/gpu/analyze_revcopy_dircheck.py \
  "$OUT/ArrowGEV-7B/charades-vneg-revcopy-dircheck-fwd.jsonl" "$OUT/Time-R1-7B/charades-vneg-revcopy-dircheck-fwd.jsonl" \
  "$OUT/RA-RFT-Qwen2.5-VL-7B/charades-vneg-revcopy-dircheck-fwd.jsonl" "$OUT/Qwen3-VL-8B-Instruct/charades-vneg-revcopy-dircheck-fwd.jsonl"
python -X utf8 pilot/gpu/analyze_revcopy_dircheck.py \
  "$OUT/ArrowGEV-7B/charades-vneg-revcopy-dircheck-lowres-fwd.jsonl" "$OUT/Time-R1-7B/charades-vneg-revcopy-dircheck-lowres-fwd.jsonl" \
  "$OUT/RA-RFT-Qwen2.5-VL-7B/charades-vneg-revcopy-dircheck-lowres-fwd.jsonl" "$OUT/Qwen3-VL-8B-Instruct/charades-vneg-revcopy-dircheck-lowres-fwd.jsonl"
```

---

## Round 6 (bootstrap_b6.sh)

**What it measured.** The same two-way direction question on the whole own video of each of the
237 round-4 queries, forwards and backwards, with frames identical to round 4, so that the only
difference from round 4 is the question.

**Environment.** As in Common setup.

**Data and models.** As in round 5.

**Item file.** `wholevideo_dircheck_items.json` (one list for all models), from
`pilot/build_wholevideo_dircheck_items.py` (arguments: the annotation file, `vneg_meta.json`, the
Charades folder, an output file). It skips samples with no items, so it takes round 4's
`revcopy_anno.json`. Expected: 237 items.

```bash
python -X utf8 pilot/build_wholevideo_dircheck_items.py "$ITEMS/revcopy/revcopy_anno.json" \
  "$ITEMS/vneg/vneg_meta.json" "$CHARADES" "$ITEMS/revcopy_dircheck/wholevideo_dircheck_items.json"
```

**Runner commands.**

```bash
cd "$CODE"
while read -r tag rev; do
  python run_dircheck.py --model_path "$MODELS/$tag" --model_tag "$tag" --model_revision "$rev" \
    --items "$ITEMS/revcopy_dircheck/wholevideo_dircheck_items.json" --dataset charades-vneg-revcopy-wholevideo-fwd \
    --video_dir "$VIDEOS" --out_dir "$OUT" --hf_repo <your-dataset>
  python run_dircheck.py --model_path "$MODELS/$tag" --model_tag "$tag" --model_revision "$rev" \
    --items "$ITEMS/revcopy_dircheck/wholevideo_dircheck_items.json" --dataset charades-vneg-revcopy-wholevideo-bwd \
    --reverse_frames --video_dir "$VIDEOS" --out_dir "$OUT" --hf_repo <your-dataset>
done <<'EOF'
ArrowGEV-7B 286dbead2b1290c41b82444cde95284b25848666
Time-R1-7B 9cdff40f6253b306e7dc59af12ba1701ebce479a
RA-RFT-Qwen2.5-VL-7B f2fe32d61812a33cae40ae7f0b9985e6a78431c1
Qwen3-VL-8B-Instruct 0c351dd01ed87e9c1b53cbc748cba10e6187ff3b
EOF
```

**Analysis command.** It reads the `-bwd` file, round 4's `charades-vneg-revcopy.jsonl` and round 5's
`charades-vneg-revcopy-dircheck-fwd.jsonl` from the same folder, and stops if any frame shape
differs from round 4.

```bash
python -X utf8 pilot/gpu/analyze_wholevideo_dircheck.py \
  "$OUT/ArrowGEV-7B/charades-vneg-revcopy-wholevideo-fwd.jsonl" "$OUT/Time-R1-7B/charades-vneg-revcopy-wholevideo-fwd.jsonl" \
  "$OUT/RA-RFT-Qwen2.5-VL-7B/charades-vneg-revcopy-wholevideo-fwd.jsonl" "$OUT/Qwen3-VL-8B-Instruct/charades-vneg-revcopy-wholevideo-fwd.jsonl"
```

---

## Round 7 (bootstrap_b7.sh)

**What it measured.** The same two-way question on the whole real opposite-action video of each of
the 237 queries, with round 2's frames, and whether declining when the model's own answer names the
opposite raises declines on those videos at a small cost on own videos.

**Environment.** As in Common setup.

**Data and models.** As in round 5.

**Item file.** `realreverse_dircheck_items.json`, from the round-6 builder with `--real_reverse`.
Expected: 237 items, 190 videos.

```bash
python -X utf8 pilot/build_wholevideo_dircheck_items.py "$ITEMS/revcopy/revcopy_anno.json" \
  "$ITEMS/vneg/vneg_meta.json" "$CHARADES" "$ITEMS/revcopy_dircheck/realreverse_dircheck_items.json" --real_reverse
```

**Runner commands.**

```bash
cd "$CODE"
while read -r tag rev; do
  python run_dircheck.py --model_path "$MODELS/$tag" --model_tag "$tag" --model_revision "$rev" \
    --items "$ITEMS/revcopy_dircheck/realreverse_dircheck_items.json" --dataset charades-vneg-reverse-wholevideo \
    --video_dir "$VIDEOS" --out_dir "$OUT" --hf_repo <your-dataset>
done <<'EOF'
ArrowGEV-7B 286dbead2b1290c41b82444cde95284b25848666
Time-R1-7B 9cdff40f6253b306e7dc59af12ba1701ebce479a
RA-RFT-Qwen2.5-VL-7B f2fe32d61812a33cae40ae7f0b9985e6a78431c1
Qwen3-VL-8B-Instruct 0c351dd01ed87e9c1b53cbc748cba10e6187ff3b
EOF
```

**Analysis command.** It reads round 2's `charades-vneg.jsonl` and round 6's
`charades-vneg-revcopy-wholevideo-fwd.jsonl` from the same folder, and stops if any frame shape
differs from round 2.

```bash
python -X utf8 pilot/gpu/analyze_realreverse_dircheck.py \
  "$OUT/ArrowGEV-7B/charades-vneg-reverse-wholevideo.jsonl" "$OUT/Time-R1-7B/charades-vneg-reverse-wholevideo.jsonl" \
  "$OUT/RA-RFT-Qwen2.5-VL-7B/charades-vneg-reverse-wholevideo.jsonl" "$OUT/Qwen3-VL-8B-Instruct/charades-vneg-reverse-wholevideo.jsonl"
```

---

## Round 8 (bootstrap_b8.sh)

**What it measured.** The self-check of round 7 on all 450 queries, in two forms (the two-way
question and a yes/no question about the queried action), to decide which form, if any, works for
at least 3 of the 4 grounders.

**Environment.** As in Common setup.

**Data and models.** As in round 5.

**Item files.** Five lists from `pilot/build_round8_items.py` (arguments: `vneg_anno.json`,
`vneg_meta.json`, `revcopy_anno.json`, the Charades folder, an output folder): `r8_twoway_own_both.json`,
`r8_twoway_reverse_both.json` (213 queries each), `r8_yesno_own.json`, `r8_yesno_reverse.json` (450
each) and `r8_yesno_own_clean.json` (237).

```bash
python -X utf8 pilot/build_round8_items.py "$ITEMS/vneg/vneg_anno.json" "$ITEMS/vneg/vneg_meta.json" \
  "$ITEMS/revcopy/revcopy_anno.json" "$CHARADES" "$ITEMS/round8"
```

**Runner commands.** Five runs per model, in this order.

```bash
cd "$CODE"
while read -r tag rev; do
  run() { python run_dircheck.py --model_path "$MODELS/$tag" --model_tag "$tag" --model_revision "$rev" \
            --video_dir "$VIDEOS" --out_dir "$OUT" --hf_repo <your-dataset> "$@"; }
  run --items "$ITEMS/round8/r8_twoway_own_both.json"     --dataset charades-vneg-own-both-twoway     --question two_way
  run --items "$ITEMS/round8/r8_twoway_reverse_both.json" --dataset charades-vneg-reverse-both-twoway --question two_way
  run --items "$ITEMS/round8/r8_yesno_own.json"           --dataset charades-vneg-own-yesno           --question yes_no
  run --items "$ITEMS/round8/r8_yesno_reverse.json"       --dataset charades-vneg-reverse-yesno       --question yes_no
  run --items "$ITEMS/round8/r8_yesno_own_clean.json"     --dataset charades-vneg-revcopy-yesno       --question yes_no --reverse_frames
done <<'EOF'
ArrowGEV-7B 286dbead2b1290c41b82444cde95284b25848666
Time-R1-7B 9cdff40f6253b306e7dc59af12ba1701ebce479a
RA-RFT-Qwen2.5-VL-7B f2fe32d61812a33cae40ae7f0b9985e6a78431c1
Qwen3-VL-8B-Instruct 0c351dd01ed87e9c1b53cbc748cba10e6187ff3b
EOF
```

**Analysis command.** It joins rounds 2, 4, 6, 7 and 8 from each model folder, asserts the counts
(450, 450, 237, 213) and stops if any round-8 frame shape differs from round 2.

```bash
python -X utf8 pilot/gpu/analyze_round8.py \
  "$OUT/ArrowGEV-7B/charades-vneg.jsonl" "$OUT/Time-R1-7B/charades-vneg.jsonl" \
  "$OUT/RA-RFT-Qwen2.5-VL-7B/charades-vneg.jsonl" "$OUT/Qwen3-VL-8B-Instruct/charades-vneg.jsonl"
```

---

## Open items ([CHECK])

1. The October scripts did not pin a `TencentARC/TimeLens-Bench` revision. Its last change (19 Dec 2025)
   predates every run, so `5fc78c4b401b2dadf7a3a4355d51d566ff28e0c9` is the one they read.
2. The label file passed as the second argument of `build_swap_map.py` is not named in the record.
3. The path of `hi_vtg_train.json` inside the RA-RFT repository is not recorded.
4. `--num_workers` for TimeLens-8B and Qwen3-VL-8B-Instruct in round 1 test A is not recorded.
5. `flagged43_viewing.json`, `vneg_view_cases.json`, `vneg_view2_cases.json` and their verdict files
   come from human viewings with no script that builds the case lists.
6. No analysis script reads the `hi-charades-swapped` control rows by name.
