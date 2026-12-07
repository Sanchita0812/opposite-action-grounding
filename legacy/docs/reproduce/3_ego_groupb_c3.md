# Reproduction: Charades-Ego, Group B, Molmo2 pilot, timing, Group C3

The five run sets below share one environment, one data layout and one way of calling the runners. That shared part
comes first; each section after it lists only what differs.

## Shared set-up

### Environment

Every run so far used one kind of host: Python 3.13.11 on Linux, one NVIDIA RTX PRO 6000 Blackwell (96 GB), driver
595.71.05 (some C3 rows were written on 580.178.04), torch 2.11.0+cu130, torchvision 0.26.0, huggingface_hub 0.36.2.
The host image supplied those packages; the notebooks did not install them. The versions come from the `pip freeze`
each runner uploads next to its manifest (SHA-256 `fbed497f...` for the Ego and C3 rows).

Each notebook creates a virtual environment that can see the host's packages, then installs what is missing:

```bash
python -m venv --system-site-packages venv
venv/bin/python -m pip install -q --no-cache-dir transformers==4.57.1 accelerate==1.6.0 \
    qwen-vl-utils==0.0.14 decord einops psutil==7.0.0
```

The Charades-Ego notebook leaves out `einops`. The Molmo2 pilot leaves out `qwen-vl-utils`. `decord` and `einops` are
not pinned; the recorded freeze shows decord 0.6.0 and einops 0.8.2.

### Data downloads

TimeLens-Bench, with the Charades videos (6.5 GB) and the cleaned annotation file:

```bash
hf download TencentARC/TimeLens-Bench charades-timelens.json video_shards/charades/charades_shard_01.tar.gz \
    --repo-type dataset --revision 5fc78c4b401b2dadf7a3a4355d51d566ff28e0c9 --local-dir $TR_DATA/TimeLens-Bench
mkdir -p $TR_DATA/TimeLens-Bench/videos/x
tar -xzf $TR_DATA/TimeLens-Bench/video_shards/charades/charades_shard_01.tar.gz -C $TR_DATA/TimeLens-Bench/videos/x
mv $TR_DATA/TimeLens-Bench/videos/x/charades $TR_DATA/TimeLens-Bench/videos/charades
```

Charades-Ego videos (Ego, Group B and C3 only). The archive is 11,375,974,400 bytes, SHA-256
`3df448ab1a004bb48fe8f188e0738f5cbb73f04e24217a655b6b0390784b1110`. Only the videos in `ego/videos.txt` are extracted:

```bash
curl -fL --retry 3 -o $TR_DATA/charades_ego/CharadesEgo_v1_480.tar \
    https://ai2-public-datasets.s3-us-west-2.amazonaws.com/charades/CharadesEgo_v1_480.tar
sed 's|^|CharadesEgo_v1_480/|' $TR_DATA/data/ego/videos.txt > $TR_DATA/charades_ego/members.txt
tar -xf $TR_DATA/charades_ego/CharadesEgo_v1_480.tar -C $TR_DATA/charades_ego -T $TR_DATA/charades_ego/members.txt
mv $TR_DATA/charades_ego/CharadesEgo_v1_480 $TR_DATA/charades_ego/videos
```

The notebook writes `members.txt` from Python; the `sed` line does the same job. The Ego notebook also decodes every
listed video with decord and stops if an own-video span ends more than 0.5 s after the end of the file.

Third-party code: RA-RFT's frame sampler, at commit `d789eaaab80f0de954bc3be080916f7b27e031cf`. The runners import it,
so it has to sit next to them in `pilot/gpu/`:

```bash
curl -sfL https://raw.githubusercontent.com/JINSUBY/RA-RFT/d789eaaab80f0de954bc3be080916f7b27e031cf/src/utils/vision_process.py \
    -o pilot/gpu/vision_process.py
```

Models. Each is downloaded with `hf download <repo> --revision <revision> --local-dir $MODELS/<tag>`:

| Tag | Repository | Revision |
|---|---|---|
| ArrowGEV-7B | ParadiseYu/ArrowGEV-7B | 286dbead2b1290c41b82444cde95284b25848666 |
| Time-R1-7B | Boshenxx/Time-R1-7B | 9cdff40f6253b306e7dc59af12ba1701ebce479a |
| RA-RFT-Qwen2.5-VL-7B | nuetee/RA-RFT-Qwen2.5-VL-7B | f2fe32d61812a33cae40ae7f0b9985e6a78431c1 |
| Qwen3-VL-8B-Instruct | Qwen/Qwen3-VL-8B-Instruct | 0c351dd01ed87e9c1b53cbc748cba10e6187ff3b |
| Qwen2.5-VL-7B-Instruct | Qwen/Qwen2.5-VL-7B-Instruct | cc594898137f460bfe9f0759e9844b3ce807cfb5 |
| Molmo2-O-7B | allenai/Molmo2-O-7B | 784410650d12be9bc086118fdefa32d2c3bced86 |

### Item files and their builders

Put the files under `$TR_DATA/data/` with the names below; the notebooks check each one by SHA-256 before any run.
Our copies match every hash listed.

| File under `$TR_DATA/data/` | SHA-256 | Built by |
|---|---|---|
| `vneg_anno.json`, `vneg_map.json` (development) | `4f28c0d8...`, `670e62ce...` | `build_vneg_pairs.py`, run 1 |
| `heldout_vneg_anno.json`, `heldout_vneg_map.json` | `09724ffe...`, `8c1be2c5...` | `build_vneg_pairs.py`, run 2 |
| `cx_dev_flip.json` | `32cad5b6...` | `build_contrast_items.py` on the development folder (its `cx_flip.json`) |
| `cx_heldout_flip.json` | `f0eff913...` | `build_contrast_items.py` on the held-out folder (its `cx_flip.json`) |
| `cx_heldout_flip_other.json` | `bb0eb4e8...` | `build_flip_other_items.py` |
| `ego/vneg_anno.json`, `ego/vneg_map.json` | `95a20a53...`, `2d597445...` | `build_ego_items.py` |
| `ego/cx_flip.json`, `ego/cx_flip_other.json`, `ego/videos.txt` | `90785f88...`, `6cc734cb...`, `29f323e0...` | `build_ego_items.py` |
| `tai_profile_items.json` | `75db94de...` | [CHECK] no builder found |

The full hashes are in the notebooks' `EXPECTED` tables. All builders run on a CPU with the standard library:

```bash
# Charades labels folder: Charades_v1_train.csv, Charades_v1_test.csv, Charades_v1_classes.txt, Charades_v1_mapping.txt,
# Charades_v1_objectclasses.txt, Charades_v1_verbclasses.txt
CH=$TR_DATA/Charades
python -X utf8 pilot/build_vneg_pairs.py $TR_DATA/TimeLens-Bench/charades-timelens.json $CH $TR_DATA/timelens_charades_videos.txt $TR_DATA/build/vneg
python -X utf8 pilot/build_vneg_pairs.py $TR_DATA/TimeLens-Bench/charades-timelens.json $CH $TR_DATA/timelens_charades_videos.txt $TR_DATA/build/heldout $TR_DATA/build/vneg
python -X utf8 pilot/build_contrast_items.py $TR_DATA/build/vneg $CH $TR_DATA/build/contrast_dev
python -X utf8 pilot/build_contrast_items.py $TR_DATA/build/heldout $CH $TR_DATA/build/contrast_heldout
python -X utf8 pilot/build_flip_other_items.py $TR_DATA/build/heldout $CH $TR_DATA/build/contrast_heldout/cx_flip_other.json
python -X utf8 pilot/build_ego_items.py $TR_DATA/CharadesEgo.zip $TR_DATA/charades_sta_train.txt $CH $TR_DATA/build/ego 1109
```

Run 2 takes run 1's folder as its fifth argument, so the held-out set leaves out every development query. Then copy
the outputs to the published names in the table above (for example `build/contrast_dev/cx_flip.json` becomes
`data/cx_dev_flip.json` and `build/heldout/vneg_anno.json` becomes `data/heldout_vneg_anno.json`).

Inputs of the Ego builder, from its `sources.json`: `CharadesEgo.zip` from
`https://ai2-public-datasets.s3-us-west-2.amazonaws.com/charades/CharadesEgo.zip` (SHA-256 `ee54787f...`) and
`charades_sta_train.txt` from
`https://raw.githubusercontent.com/microsoft/VideoX/1744b2159c3d11694f94dab4fcde8660c685e79a/2D-TAN/data/Charades-STA/charades_sta_train.txt`
(SHA-256 `47ec9b6b...`).

The Charades labels come from `Charades.zip` and `timelens_charades_videos.txt` lists the shard's 1,313 video names
(both in `REPRODUCE.md`). `tai_profile_items.json` is rebuilt by `pilot/build_tai_profile_items.py` from the
development `cx_flip.json`.

### How the runners are called

Run every runner from `pilot/gpu/`, so it finds `vision_process.py`, `tai_hooks.py`, `run_env.py` and `decline_rule.py`.
The commands below use these variables:

```bash
D=$TR_DATA/data
CV=$TR_DATA/TimeLens-Bench/videos/charades
EGO=$TR_DATA/charades_ego/videos
SINK="--out_dir $OUT/runs --hf_repo <your-dataset>"
A="--model_path $MODELS/ArrowGEV-7B --model_tag ArrowGEV-7B --model_revision 286dbead2b1290c41b82444cde95284b25848666"
T="--model_path $MODELS/Time-R1-7B --model_tag Time-R1-7B --model_revision 9cdff40f6253b306e7dc59af12ba1701ebce479a"
R="--model_path $MODELS/RA-RFT-Qwen2.5-VL-7B --model_tag RA-RFT-Qwen2.5-VL-7B --model_revision f2fe32d61812a33cae40ae7f0b9985e6a78431c1"
Q3="--model_path $MODELS/Qwen3-VL-8B-Instruct --model_tag Qwen3-VL-8B-Instruct --model_revision 0c351dd01ed87e9c1b53cbc748cba10e6187ff3b"
QB="--model_path $MODELS/Qwen2.5-VL-7B-Instruct --model_tag Qwen2.5-VL-7B-Instruct --model_revision cc594898137f460bfe9f0759e9844b3ce807cfb5"
MO="--model_path $MODELS/Molmo2-O-7B --model_tag Molmo2-O-7B --model_revision 784410650d12be9bc086118fdefa32d2c3bced86"
export PYTHONUNBUFFERED=1 HF_HUB_DISABLE_PROGRESS_BARS=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
```

The Ego and Molmo2 pilot notebooks did not set `PYTORCH_CUDA_ALLOC_CONF`. The other three did.

The commands differ from the notebooks in three places, all on flags the runners already have:
- **Output.** `--out_dir` and `--hf_repo` are added: `--hf_repo` is required and `--out_dir` otherwise defaults to `$TR_ROOT/runs`.
  `--out_dir` must end in `runs`: a runner resumes by downloading `runs/<tag>/<run>.jsonl` into the folder above it
  and asserts that the file lands at `<out_dir>/<tag>/<run>.jsonl`.
- **Video folder.** `--video_dir $CV` is added to every Charades run, which relied on the default.
- **Uploads.** `run_rarft.py` and `run_dircheck.py` always upload to `--hf_repo`. Only `run_molmo2.py` has `--no_push`.

`run_rarft.py` reads RA-RFT's commit from `$TR_ROOT/logs/rarft_commit.txt`, written once before any run
(`REPRODUCE.md`).

**Code versions.** The runs used older copies of two runners:
- Ego: `run_dircheck.py` `cce5c728...` and `run_rarft.py` `1f4b8482...`.
- Group B and C3: `run_dircheck.py` `cce5c728...` and `run_rarft.py` `bca28b13...`.
- Timing: the current files, `run_rarft.py` `9ff8b496...` and `run_dircheck.py` `e3237c53...`.

The release ships the current files. According to the log's diffs, three things changed between the versions:
- `bca28b13` added `--prompt`. Its default prompt is byte-identical to the old fixed prompt.
- `9ff8b496` added `--keys` and a `batch` field on each row.
- `e3237c53` added `--shuffle_frames`.

The files were not diffed for this guide; the log says so.

**TAI profiles.** Group B and C3 do not measure TAI profiles. They download them from earlier runs of another notebook,
expected hashes ArrowGEV `e7197a75...`, Time-R1 `c27dd6d1...`, RA-RFT `3179274d...` and Qwen3-VL `acabf4b1...`.
That notebook measured each one with:

```bash
python -u run_dircheck.py $A --dataset charades-vneg-tai-profile --items $D/tai_profile_items.json --question yes_no \
    --tai_measure_to $OUT/runs/ArrowGEV-7B/charades-vneg-tai-profile.json --video_dir $CV $SINK
# the same with $T, $R and $Q3, writing to $OUT/runs/<tag>/charades-vneg-tai-profile.json
```

A new measurement gives a file with a different hash. Every TAI row records its profile's hash, so rows made with a new
profile will not match the published ones.

## 1. Charades-Ego (`ego_notebook.py`)

**What it measured.** How often four grounders decline Charades-Ego queries on the query's own video and on random,
same-object and opposite-action videos, plus their yes/no answer with the frames forwards and backwards.

**Environment and downloads.** As in the shared set-up, without `einops`. Charades-Ego videos, the RA-RFT sampler and
four models: ArrowGEV-7B, Time-R1-7B, RA-RFT-Qwen2.5-VL-7B and Qwen3-VL-8B-Instruct.

**Items.** `ego/vneg_anno.json`, `ego/vneg_map.json`, `ego/cx_flip.json`, `ego/cx_flip_other.json` and `ego/videos.txt`,
all from `build_ego_items.py` with seed 1109.

**Runs**, one model after another, five runs each. A smoke cell first runs ArrowGEV on 8 items of each run, under
names ending `-smoke-<code hash>`.

```bash
for M in "$A" "$T" "$R" "$Q3"; do
python -u run_rarft.py $M --dataset ego-charades --anno $D/ego/vneg_anno.json --video_map $D/ego/vneg_map.json --video_dir $EGO $SINK
python -u run_dircheck.py $M --dataset ego-yesno --items $D/ego/cx_flip.json --question yes_no --video_dir $EGO $SINK
python -u run_dircheck.py $M --dataset ego-yesno-bwd --items $D/ego/cx_flip.json --question yes_no --video_dir $EGO --reverse_frames $SINK
python -u run_dircheck.py $M --dataset ego-other-yesno --items $D/ego/cx_flip_other.json --question yes_no --video_dir $EGO $SINK
python -u run_dircheck.py $M --dataset ego-other-yesno-bwd --items $D/ego/cx_flip_other.json --question yes_no --video_dir $EGO --reverse_frames $SINK
done
```

Expected rows per model: 1,169, 600, 600, 569 and 569.

**Analysis.** Run on a CPU over the downloaded rows:

```bash
python -X utf8 pilot/gpu/analyze_ego.py $TR_DATA/build/ego $OUT/runs <development contrast_summary.json> \
    ArrowGEV-7B Time-R1-7B RA-RFT-Qwen2.5-VL-7B Qwen3-VL-8B-Instruct
```

`contrast_summary.json` holds the thresholds frozen on the development set. An earlier development analysis
(`analyze_contrast.py`) writes it. The tag order above follows the script's arguments: the log does not
record the exact command.

## 2. Group B (`groupb_notebook.py`)

**What it measured.** Four things:
- TAI on the Charades-Ego yes/no items, at three strengths per model.
- TAI on the development yes/no items, at a quarter of and four times the paper's strength.
- Qwen3-VL-8B grounding the development set with the short "not present" prompt.
- Molmo2-O-7B's yes/no on the development set: forward, frames reversed, and only the position numbers reversed.

**Environment and downloads.** As in the shared set-up. Charades videos, Charades-Ego videos, the RA-RFT sampler, the
four TAI profiles and five models: the four above plus Molmo2-O-7B. Code checked by hash: `run_molmo2.py`
`ff4b98b2...`, `tai_hooks.py` `3c613839...`, `run_env.py` `44a2432e...`, `decline_rule.py` `35189723...`.

**Items.** `cx_dev_flip.json`, `vneg_anno.json`, `vneg_map.json`, `ego/cx_flip.json`, `ego/cx_flip_other.json` and
`ego/videos.txt`.

**Runs.** The notebook runs three chains side by side on one GPU. A smoke cell first runs 8 rows on each new path.

```bash
P=$OUT/runs
# chain 1: ArrowGEV, then Time-R1
python -u run_dircheck.py $A --dataset ego-tai-yesno-b0.35 --items $D/ego/cx_flip.json --question yes_no --video_dir $EGO --tai_profile $P/ArrowGEV-7B/charades-vneg-tai-profile.json --tai_beta 0.35 $SINK
python -u run_dircheck.py $A --dataset ego-other-tai-yesno-b0.35 --items $D/ego/cx_flip_other.json --question yes_no --video_dir $EGO --tai_profile $P/ArrowGEV-7B/charades-vneg-tai-profile.json --tai_beta 0.35 $SINK
python -u run_dircheck.py $A --dataset ego-tai-yesno-b2.8 --items $D/ego/cx_flip.json --question yes_no --video_dir $EGO --tai_profile $P/ArrowGEV-7B/charades-vneg-tai-profile.json --tai_beta 2.8 $SINK
python -u run_dircheck.py $A --dataset ego-other-tai-yesno-b2.8 --items $D/ego/cx_flip_other.json --question yes_no --video_dir $EGO --tai_profile $P/ArrowGEV-7B/charades-vneg-tai-profile.json --tai_beta 2.8 $SINK
python -u run_dircheck.py $A --dataset charades-vneg-tai-yesno-b0.175 --items $D/cx_dev_flip.json --question yes_no --tai_profile $P/ArrowGEV-7B/charades-vneg-tai-profile.json --tai_beta 0.175 --video_dir $CV $SINK
python -u run_dircheck.py $A --dataset charades-vneg-tai-yesno-b2.8 --items $D/cx_dev_flip.json --question yes_no --tai_profile $P/ArrowGEV-7B/charades-vneg-tai-profile.json --tai_beta 2.8 --video_dir $CV $SINK
for b in 0.35 1.4 2.8; do
python -u run_dircheck.py $T --dataset ego-tai-yesno-b$b --items $D/ego/cx_flip.json --question yes_no --video_dir $EGO --tai_profile $P/Time-R1-7B/charades-vneg-tai-profile.json --tai_beta $b $SINK
python -u run_dircheck.py $T --dataset ego-other-tai-yesno-b$b --items $D/ego/cx_flip_other.json --question yes_no --video_dir $EGO --tai_profile $P/Time-R1-7B/charades-vneg-tai-profile.json --tai_beta $b $SINK
done
for b in 0.175 2.8; do
python -u run_dircheck.py $T --dataset charades-vneg-tai-yesno-b$b --items $D/cx_dev_flip.json --question yes_no --tai_profile $P/Time-R1-7B/charades-vneg-tai-profile.json --tai_beta $b --video_dir $CV $SINK
done

# chain 2: RA-RFT, then Qwen3-VL
for b in 0.35 1.4 2.8; do
python -u run_dircheck.py $R --dataset ego-tai-yesno-b$b --items $D/ego/cx_flip.json --question yes_no --video_dir $EGO --tai_profile $P/RA-RFT-Qwen2.5-VL-7B/charades-vneg-tai-profile.json --tai_beta $b $SINK
python -u run_dircheck.py $R --dataset ego-other-tai-yesno-b$b --items $D/ego/cx_flip_other.json --question yes_no --video_dir $EGO --tai_profile $P/RA-RFT-Qwen2.5-VL-7B/charades-vneg-tai-profile.json --tai_beta $b $SINK
done
for b in 0.175 2.8; do
python -u run_dircheck.py $R --dataset charades-vneg-tai-yesno-b$b --items $D/cx_dev_flip.json --question yes_no --tai_profile $P/RA-RFT-Qwen2.5-VL-7B/charades-vneg-tai-profile.json --tai_beta $b --video_dir $CV $SINK
done
for b in 0.2 0.8 1.6; do
python -u run_dircheck.py $Q3 --dataset ego-tai-yesno-b$b --items $D/ego/cx_flip.json --question yes_no --video_dir $EGO --tai_profile $P/Qwen3-VL-8B-Instruct/charades-vneg-tai-profile.json --tai_beta $b $SINK
python -u run_dircheck.py $Q3 --dataset ego-other-tai-yesno-b$b --items $D/ego/cx_flip_other.json --question yes_no --video_dir $EGO --tai_profile $P/Qwen3-VL-8B-Instruct/charades-vneg-tai-profile.json --tai_beta $b $SINK
done
for b in 0.1 1.6; do
python -u run_dircheck.py $Q3 --dataset charades-vneg-tai-yesno-b$b --items $D/cx_dev_flip.json --question yes_no --tai_profile $P/Qwen3-VL-8B-Instruct/charades-vneg-tai-profile.json --tai_beta $b --video_dir $CV $SINK
done

# chain 3: Molmo2, then Qwen3-VL's short prompt
python -u run_molmo2.py $MO --dataset charades-vneg-molmo2-yesno-forward --task yes_no --items $D/cx_dev_flip.json --video_dir $CV $SINK
python -u run_molmo2.py $MO --dataset charades-vneg-molmo2-yesno-reverse_frames --task yes_no --items $D/cx_dev_flip.json --reverse_frames --video_dir $CV $SINK
python -u run_molmo2.py $MO --dataset charades-vneg-molmo2-yesno-reverse_positions --task yes_no --items $D/cx_dev_flip.json --reverse_positions --video_dir $CV $SINK
python -u run_rarft.py $Q3 --dataset charades-vneg-shortprompt --anno $D/vneg_anno.json --video_map $D/vneg_map.json --prompt plain --video_dir $CV $SINK
```

The notebook writes each `--tai_beta` with Python's `:g` format, so the strengths in the names and flags are exactly
the ones above. Expected rows: 600 or 569 per Charades-Ego TAI run, 900 per development TAI or Molmo2 run, and 1,685
for the short prompt.

**Analysis.** First choose one strength per model from five development strengths: the three of the earlier TAI run
(0.5, 1 and 2 times the paper's 0.7 or 0.4) plus this run's 0.25 and 4 times. Then run the pre-registered readout:

```bash
python -X utf8 pilot/gpu/select_tai_beta.py <ArrowGEV-7B/charades-vneg.jsonl> $OUT/groupb/ArrowGEV-7B-beta5.json 0.7 \
    0.175=$P/ArrowGEV-7B/charades-vneg-tai-yesno-b0.175.jsonl 0.35=$P/ArrowGEV-7B/charades-vneg-tai-yesno-b0.35.jsonl \
    0.7=$P/ArrowGEV-7B/charades-vneg-tai-yesno-b0.7.jsonl 1.4=$P/ArrowGEV-7B/charades-vneg-tai-yesno-b1.4.jsonl \
    2.8=$P/ArrowGEV-7B/charades-vneg-tai-yesno-b2.8.jsonl
python -X utf8 pilot/gpu/analyze_groupb.py $OUT/runs $D/ego/vneg_anno.json $OUT/groupb/groupb_summary.json
```

The `select_tai_beta.py` line is assembled from its argument order (development grounding rows, output, the paper's
strength, then `strength=rows`). The exact call that wrote the `-beta5.json` files is not logged [CHECK]. For Qwen3-VL
the strengths are 0.1, 0.2, 0.4, 0.8 and 1.6 with paper value 0.4. `analyze_groupb.py` also needs the earlier plain
yes/no and TAI rows in the same `runs` folder; the full list was not traced [CHECK].

## 3. Molmo2-O-7B pilot (`molmo2_pilot_notebook.py`)

**What it measured.** Whether a model outside the Qwen family can take the grounding test. Molmo2-O-7B ran on 10
development queries, each on its own video and its opposite-action video: three grounding prompts and the yes/no
question in three frame orders.

**Environment and downloads.** As in the shared set-up, without `qwen-vl-utils`. Charades videos, the RA-RFT sampler
and Molmo2-O-7B only. Code checked by hash: `run_molmo2.py` `ff4b98b2...`, `analyze_molmo2_pilot.py` `62652c7a...`,
`run_env.py`, `decline_rule.py`.

**Items.** `vneg_anno.json`, `vneg_map.json` and `cx_dev_flip.json`. The runner draws the 10 queries with
`--sample 10 --seed 0`.

**Runs.** There is no smoke cell.

```bash
python -u run_molmo2.py $MO --dataset charades-vneg-molmo2pilot-ground-rarft --task ground --prompt rarft --anno $D/vneg_anno.json --video_map $D/vneg_map.json --sample 10 --seed 0 --video_dir $CV $SINK
python -u run_molmo2.py $MO --dataset charades-vneg-molmo2pilot-ground-native --task ground --prompt native --anno $D/vneg_anno.json --video_map $D/vneg_map.json --sample 10 --seed 0 --video_dir $CV $SINK
python -u run_molmo2.py $MO --dataset charades-vneg-molmo2pilot-ground-plain --task ground --prompt plain --anno $D/vneg_anno.json --video_map $D/vneg_map.json --sample 10 --seed 0 --video_dir $CV $SINK
python -u run_molmo2.py $MO --dataset charades-vneg-molmo2pilot-yesno-forward --task yes_no --items $D/cx_dev_flip.json --sample 10 --seed 0 --video_dir $CV $SINK
python -u run_molmo2.py $MO --dataset charades-vneg-molmo2pilot-yesno-reverse_frames --task yes_no --items $D/cx_dev_flip.json --sample 10 --seed 0 --reverse_frames --video_dir $CV $SINK
python -u run_molmo2.py $MO --dataset charades-vneg-molmo2pilot-yesno-reverse_positions --task yes_no --items $D/cx_dev_flip.json --sample 10 --seed 0 --reverse_positions --video_dir $CV $SINK
```

Each run writes 20 rows.

**Analysis.** The notebook runs it in its last cell, from `pilot/gpu/`:

```bash
python analyze_molmo2_pilot.py --runs $OUT/runs/Molmo2-O-7B --tag charades-vneg-molmo2pilot \
    --ref_rows <ArrowGEV-7B/charades-vneg.jsonl> <ArrowGEV-7B/charades-vneg-cx-flip.jsonl> \
    --out $OUT/runs/Molmo2-O-7B/charades-vneg-molmo2pilot-summary.json
```

The two reference files are ArrowGEV's earlier development rows, one grounding and one yes/no; the script uses them to
compare frame counts. Earlier notebooks wrote them, not this one.

## 4. Timing (`timing_notebook.py`)

**What it measured.** Seconds per item for each check, on the first 128 test-set items. ArrowGEV-7B and Qwen3-VL-8B
were each timed on grounding and on the yes/no question with frames forwards, backwards and shuffled.

**Environment and downloads.** As in the shared set-up; this notebook runs the `pip install` every time. Charades
videos, the RA-RFT sampler, ArrowGEV-7B and Qwen3-VL-8B-Instruct. Code checked by hash: `run_rarft.py` `9ff8b496...`
and `run_dircheck.py` `e3237c53...`, the versions the release ships.

**Items.** `heldout_vneg_anno.json`, `heldout_vneg_map.json` and `cx_heldout_flip.json`.

**Runs**, one at a time, each with its output saved to its own log. The original run had stamp `20261116T0801`. There
is no smoke cell.

```bash
STAMP=$(date -u +%Y%m%dT%H%M); L=$OUT/timing; mkdir -p $L
python -u run_rarft.py $A --dataset timing-$STAMP-ground --limit 128 --anno $D/heldout_vneg_anno.json --video_map $D/heldout_vneg_map.json --video_dir $CV $SINK > $L/ArrowGEV-7B_grounding.log 2>&1
python -u run_dircheck.py $A --dataset timing-$STAMP-yesno-forward --limit 128 --items $D/cx_heldout_flip.json --question yes_no --video_dir $CV $SINK > $L/ArrowGEV-7B_yesno_forward.log 2>&1
python -u run_dircheck.py $A --dataset timing-$STAMP-yesno-backward --limit 128 --items $D/cx_heldout_flip.json --question yes_no --reverse_frames --video_dir $CV $SINK > $L/ArrowGEV-7B_yesno_backward.log 2>&1
python -u run_dircheck.py $A --dataset timing-$STAMP-yesno-shuffled --limit 128 --items $D/cx_heldout_flip.json --question yes_no --shuffle_frames --video_dir $CV $SINK > $L/ArrowGEV-7B_yesno_shuffled.log 2>&1
python -u run_rarft.py $Q3 --dataset timing-$STAMP-ground --limit 128 --anno $D/heldout_vneg_anno.json --video_map $D/heldout_vneg_map.json --prompt plain --video_dir $CV $SINK > $L/Qwen3-VL-8B-Instruct_grounding.log 2>&1
python -u run_dircheck.py $Q3 --dataset timing-$STAMP-yesno-forward --limit 128 --items $D/cx_heldout_flip.json --question yes_no --video_dir $CV $SINK > $L/Qwen3-VL-8B-Instruct_yesno_forward.log 2>&1
python -u run_dircheck.py $Q3 --dataset timing-$STAMP-yesno-backward --limit 128 --items $D/cx_heldout_flip.json --question yes_no --reverse_frames --video_dir $CV $SINK > $L/Qwen3-VL-8B-Instruct_yesno_backward.log 2>&1
python -u run_dircheck.py $Q3 --dataset timing-$STAMP-yesno-shuffled --limit 128 --items $D/cx_heldout_flip.json --question yes_no --shuffle_frames --video_dir $CV $SINK > $L/Qwen3-VL-8B-Instruct_yesno_shuffled.log 2>&1
```

**Analysis.** There is no separate script; the notebook computes the rate itself [CHECK: the computation ships nowhere
unless it is moved into a script]. The runners print one line per answer, `[HH:MM:SS] i/n | ...`. For each log the
notebook asserts 128 such lines, takes the 8th and the last, and divides the seconds between them by the items between
them. That leaves out model loading and the first batch, and adds a day when a run passes midnight UTC. It writes
`timing_<stamp>.json` with the GPU name.

## 5. Group C3 (`c3_notebook.py`)

**What it measured.** Five things:
- Qwen3-VL-8B grounding with the short prompt on the held-out set and on Charades-Ego.
- Qwen3-VL's TAI at strength 1.6 on the held-out yes/no items.
- The base Qwen2.5-VL-7B-Instruct's yes/no on all three sets.
- The base model's grounding of the development set.
- ArrowGEV and Qwen3-VL rerun twice on the first 104 Charades-Ego items, to measure how much a rerun moves the rows.

**Environment and downloads.** As in the shared set-up. Charades videos, Charades-Ego videos, the RA-RFT sampler,
Qwen3-VL's TAI profile (`acabf4b1...`) and three models: ArrowGEV-7B, Qwen3-VL-8B-Instruct and Qwen2.5-VL-7B-Instruct.

**Items.** `cx_dev_flip.json`, `vneg_anno.json`, `vneg_map.json`, `cx_heldout_flip.json`, `cx_heldout_flip_other.json`,
`heldout_vneg_anno.json`, `heldout_vneg_map.json` and every `ego/` file.

**Runs.** The three chains run one after another; run all three at once and the session was lost five times. A smoke
cell first runs 8 rows per new path, three chains together.

```bash
# chain 1: Qwen3-VL short prompt
python -u run_rarft.py $Q3 --dataset charades-heldout-shortprompt --anno $D/heldout_vneg_anno.json --video_map $D/heldout_vneg_map.json --prompt plain --video_dir $CV $SINK
python -u run_rarft.py $Q3 --dataset ego-shortprompt --anno $D/ego/vneg_anno.json --video_map $D/ego/vneg_map.json --video_dir $EGO --prompt plain $SINK

# chain 2: base model yes/no
python -u run_dircheck.py $QB --dataset charades-vneg-yesno-fwd --items $D/cx_dev_flip.json --question yes_no --video_dir $CV $SINK
python -u run_dircheck.py $QB --dataset charades-heldout-yesno --items $D/cx_heldout_flip.json --question yes_no --video_dir $CV $SINK
python -u run_dircheck.py $QB --dataset charades-heldout-other-yesno --items $D/cx_heldout_flip_other.json --question yes_no --video_dir $CV $SINK
python -u run_dircheck.py $QB --dataset ego-yesno --items $D/ego/cx_flip.json --video_dir $EGO --question yes_no $SINK
python -u run_dircheck.py $QB --dataset ego-other-yesno --items $D/ego/cx_flip_other.json --video_dir $EGO --question yes_no $SINK

# chain 3: TAI at 1.6, reruns, base grounding
python -u run_dircheck.py $Q3 --dataset charades-heldout-tai-yesno-b1.6 --items $D/cx_heldout_flip.json --question yes_no --tai_profile $OUT/runs/Qwen3-VL-8B-Instruct/charades-vneg-tai-profile.json --tai_beta 1.6 --video_dir $CV $SINK
python -u run_dircheck.py $Q3 --dataset charades-heldout-other-tai-yesno-b1.6 --items $D/cx_heldout_flip_other.json --question yes_no --tai_profile $OUT/runs/Qwen3-VL-8B-Instruct/charades-vneg-tai-profile.json --tai_beta 1.6 --video_dir $CV $SINK
for n in 1 2; do
for M in "$A" "$Q3"; do
python -u run_dircheck.py $M --dataset ego-yesno-rerun$n --items $D/ego/cx_flip.json --question yes_no --video_dir $EGO --limit 104 $SINK
python -u run_rarft.py $M --dataset ego-charades-rerun$n --anno $D/ego/vneg_anno.json --video_map $D/ego/vneg_map.json --video_dir $EGO --limit 104 $SINK
done
done
python -u run_rarft.py $QB --dataset charades-vneg --anno $D/vneg_anno.json --video_map $D/vneg_map.json --video_dir $CV $SINK
```

Expected rows:
- Short prompt: 1,551 (held-out) and 1,169 (Charades-Ego).
- TAI: 590 and 792.
- Base yes/no: 900, 590, 792, 600 and 569.
- Base grounding: 1,685.
- Each rerun: 104.

The notebook also uploads a memory and disk trace every minute to `runs/c3_health/` on `--hf_repo`. That trace is a
diagnostic, not a result.

**Analysis.**

```bash
python -X utf8 pilot/gpu/analyze_c3.py $OUT/runs $TR_DATA/build/heldout $TR_DATA/build/ego \
    <spot-check key.json> <spot-check answers.csv> $OUT/c3/c3_summary.json
python -X utf8 pilot/analyze_viewing_models.py <study key.json> <viewing_summary.json> $TR_DATA/build/heldout $OUT/runs \
    [label=rows.jsonl ...]
```

The first command prints the four pre-registered readouts. The second uses the viewing-study verdicts to print the
clean gap per grounder.

The first command also needs the earlier rows in the same `runs` folder: the four-model held-out and Charades-Ego
runs, Group B's TAI rows, and the original Ego rows the reruns are compared with. The full list was not traced
[CHECK]. The two spot-check files come from the 50-item Charades-Ego viewing check [CHECK: whether the key and the
answers ship with the release].
