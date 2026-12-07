# Reproduction: frame-flip score and TAI runs

This part covers five run notebooks: contrastive existence on the development set, the frame-flip score on the
held-out set, the frame-flip score on the other held-out negative kinds, the TAI baseline on Charades, and the TAI
replication on TempCompass. Commands below are the notebooks' argument lists written out as shell lines. Runners
and analyses live in `pilot/gpu/`, item builders in `pilot/`.

## Shared set-up (sections 1 to 4)

**Host.** One RTX PRO 6000 Blackwell GPU. The host image provided torch 2.11 for CUDA 13.0 (as recorded in the code
guide; each run's manifest records the exact torch, CUDA, cuDNN, driver and the SHA-256 of `pip freeze`).

**Environment.** A venv that sees the system torch, plus TimeLens's pins:

```bash
python -m venv --system-site-packages venv
venv/bin/python -m pip install -q --no-cache-dir transformers==4.57.1 accelerate==1.6.0 \
    qwen-vl-utils==0.0.14 decord psutil==7.0.0
```

`decord` is not pinned in the notebooks; the recorded `pip freeze` shows 0.6.0.

**Videos.** TimeLens-Bench, Charades shard. Only the TAI notebook pins the revision; the code log says the dataset's
last change was 19 Dec 2025, so the earlier notebooks saw the same files.

```bash
hf download TencentARC/TimeLens-Bench charades-timelens.json \
    video_shards/charades/charades_shard_01.tar.gz --repo-type dataset \
    --revision 5fc78c4b401b2dadf7a3a4355d51d566ff28e0c9 --local-dir $TR_DATA/TimeLens-Bench
mkdir -p $TR_DATA/TimeLens-Bench/videos
tar -xzf $TR_DATA/TimeLens-Bench/video_shards/charades/charades_shard_01.tar.gz \
    -C $TR_DATA/TimeLens-Bench/videos      # gives videos/charades/*.mp4
```

**Third-party code.** RA-RFT's frame loader, placed next to the runners (both runners import it):

```bash
curl -sfL https://raw.githubusercontent.com/JINSUBY/RA-RFT/d789eaaab80f0de954bc3be080916f7b27e031cf/src/utils/vision_process.py \
    -o pilot/gpu/vision_process.py
```

The held-out and TAI runs also wrote that commit (`d789eaaab80f0de954bc3be080916f7b27e031cf`) to
`$TR_ROOT/logs/rarft_commit.txt`, which `run_rarft.py` copies into each manifest (`REPRODUCE.md`). The commands below
pass `--video_dir` and `--out_dir` explicitly.

**Models** (tag, public repository, revision):

```bash
hf download ParadiseYu/ArrowGEV-7B --revision 286dbead2b1290c41b82444cde95284b25848666 --local-dir $MODELS/ArrowGEV-7B
hf download Boshenxx/Time-R1-7B --revision 9cdff40f6253b306e7dc59af12ba1701ebce479a --local-dir $MODELS/Time-R1-7B
hf download nuetee/RA-RFT-Qwen2.5-VL-7B --revision f2fe32d61812a33cae40ae7f0b9985e6a78431c1 --local-dir $MODELS/RA-RFT-Qwen2.5-VL-7B
hf download Qwen/Qwen3-VL-8B-Instruct --revision 0c351dd01ed87e9c1b53cbc748cba10e6187ff3b --local-dir $MODELS/Qwen3-VL-8B-Instruct
```

Keep "qwen3" in the Qwen3-VL folder name: `run_dircheck.py` chooses the Qwen3 frame loader by checking the model
path for that string.

**Uploads.** Both runners push rows to a Hugging Face dataset every 180 s and resume from it, so they need
`HF_TOKEN` with write access and `--hf_repo <your-dataset>`. Rows land in `$OUT/runs/<tag>/<run name>.jsonl`.
The notebooks also set `PYTHONUNBUFFERED=1` and `HF_HUB_DISABLE_PROGRESS_BARS=1` (no effect on results). Every
runner command below is run from `pilot/gpu/`.

**Charades labels.** The builders read the Charades v1 annotation folder (`Charades_v1_train.csv`,
`Charades_v1_test.csv`, `Charades_v1_classes.txt`, `Charades_v1_mapping.txt`, the object and verb class lists),
written here as `$TR_DATA/charades_labels/Charades` and unpacked from `Charades.zip` (source and SHA-256 in
`REPRODUCE.md`).

**Benchmark item files** (`pilot/build_vneg_pairs.py`, CPU). The development set (450 queries, 1,685 items) and
the held-out set (450 queries, 1,551 items, built with the development folder passed as a fifth argument so that no
query or (query, video) item repeats):

```bash
python -X utf8 pilot/build_vneg_pairs.py $TR_DATA/TimeLens-Bench/charades-timelens.json \
    $TR_DATA/charades_labels/Charades $TR_DATA/timelens_charades_videos.txt $TR_DATA/vneg
python -X utf8 pilot/build_vneg_pairs.py $TR_DATA/TimeLens-Bench/charades-timelens.json \
    $TR_DATA/charades_labels/Charades $TR_DATA/timelens_charades_videos.txt $TR_DATA/heldout $TR_DATA/vneg
```

The third argument lists the shard's 1,313 video names (command in `REPRODUCE.md`). Held-out SHA-256:
`vneg_anno.json` 09724ffea237bf90d2f28bd90aa18df00847d35ec7033a7ea8069f3d8c8d2224, `vneg_map.json`
8c1be2c5f57ba3cc299545bba8b2a0b9e46b18e5f8ae011698f98d1dc6488765.

---

## 1. `contrast_notebook.py`: contrastive existence, development set

**What it measured.** On the 450 development queries' own and real opposite-action videos, the four grounders
answered yes/no about the opposite action, about an unrelated control action, and about the queried action with the
frames played backwards, all on round 2's frames.

**Environment, data, models, third-party code.** As in the shared set-up. No grounding run, so `rarft_commit.txt` is
not needed.

**Item files.** `cx_dev_yesno.json` (1,800 items, SHA-256 b7ef18b46fb2dcaa0cb1d4d57e44b44bde4aed780121132e1dae1d8c63993ce7)
and `cx_dev_flip.json` (900 items, SHA-256 32cad5b6ab6a68c2693e425e7ac9199de108a736137d271f1d8285d3d6121121). These
are `cx_yesno.json` and `cx_flip.json` from `pilot/build_contrast_items.py` on the development set, renamed when they
were uploaded:

```bash
python -X utf8 pilot/build_contrast_items.py $TR_DATA/vneg $TR_DATA/charades_labels/Charades $TR_DATA/contrast_dev
# writes $TR_DATA/contrast_dev/cx_yesno.json (= cx_dev_yesno.json) and cx_flip.json (= cx_dev_flip.json)
```

**Runner commands.** A smoke cell runs ArrowGEV on the first 16 items of each list (`--limit 16`, run names ending
`-smoke`). It checks frame shapes against round 2 and the backwards scores against round 8 before the full run.

```bash
cd pilot/gpu
for M in "ArrowGEV-7B 286dbead2b1290c41b82444cde95284b25848666" \
         "Time-R1-7B 9cdff40f6253b306e7dc59af12ba1701ebce479a" \
         "RA-RFT-Qwen2.5-VL-7B f2fe32d61812a33cae40ae7f0b9985e6a78431c1" \
         "Qwen3-VL-8B-Instruct 0c351dd01ed87e9c1b53cbc748cba10e6187ff3b"; do
  set -- $M; TAG=$1; REV=$2
  python -u run_dircheck.py --model_path $MODELS/$TAG --model_tag $TAG --model_revision $REV \
      --items $TR_DATA/contrast_dev/cx_yesno.json --dataset charades-vneg-cx-yesno --question yes_no \
      --video_dir $TR_DATA/TimeLens-Bench/videos/charades --out_dir $OUT/runs --hf_repo <your-dataset>
  python -u run_dircheck.py --model_path $MODELS/$TAG --model_tag $TAG --model_revision $REV \
      --items $TR_DATA/contrast_dev/cx_flip.json --dataset charades-vneg-cx-flip --question yes_no --reverse_frames \
      --video_dir $TR_DATA/TimeLens-Bench/videos/charades --out_dir $OUT/runs --hf_repo <your-dataset>
done
```

**Analysis.** The first argument is the development `vneg_anno.json`; after it comes each model's round-2 grounding
file. Each model folder must also contain the earlier runs `charades-vneg-own-yesno`, `charades-vneg-reverse-yesno`,
`charades-vneg-revcopy-wholevideo-fwd`, `charades-vneg-own-both-twoway`, `charades-vneg-reverse-wholevideo` and
`charades-vneg-reverse-both-twoway` (rounds 2, 6, 7 and 8, covered elsewhere). It writes
`$OUT/runs/contrast_summary.json`, which sections 2 to 4 read for their frozen thresholds.

```bash
python -X utf8 pilot/gpu/analyze_contrast.py $TR_DATA/vneg/vneg_anno.json \
    $OUT/runs/ArrowGEV-7B/charades-vneg.jsonl $OUT/runs/Time-R1-7B/charades-vneg.jsonl \
    $OUT/runs/RA-RFT-Qwen2.5-VL-7B/charades-vneg.jsonl $OUT/runs/Qwen3-VL-8B-Instruct/charades-vneg.jsonl
```

---

## 2. `heldout_flip_notebook.py`: frame-flip score, held-out confirmation

**What it measured.** On the held-out set, each grounder grounded all 1,551 items. It also answered yes/no about the
queried action on the own and opposite-action videos of 295 queries, once with the frames in order and once played
backwards, so the decline thresholds frozen on the development set could be tested on new queries.

**Environment, data, models, third-party code.** As in the shared set-up, including `logs/rarft_commit.txt`.

**Item files.** The held-out `vneg_anno.json` and `vneg_map.json` (from `build_vneg_pairs.py`, shared set-up), and
`cx_heldout_flip.json` (590 items, SHA-256 f0eff91324c62d703c9c436e3e42d24380ca94ac99d7d7e9750f57e65a5b1e2d), which
is `cx_flip.json` from the held-out build of `build_contrast_items.py`. That build also writes `cx_yesno.json`
(SHA-256 e279de69..., not used here).

```bash
python -X utf8 pilot/build_contrast_items.py $TR_DATA/heldout $TR_DATA/charades_labels/Charades $TR_DATA/contrast_heldout
# $TR_DATA/contrast_heldout/cx_flip.json = cx_heldout_flip.json
```

**Runner commands.** A smoke cell grounds the first 24 items with ArrowGEV (`--limit 24`), asks yes/no in both
directions on the 13 frame-flip items among them, and checks that the frames match.

```bash
cd pilot/gpu
for M in "ArrowGEV-7B 286dbead2b1290c41b82444cde95284b25848666" \
         "Time-R1-7B 9cdff40f6253b306e7dc59af12ba1701ebce479a" \
         "RA-RFT-Qwen2.5-VL-7B f2fe32d61812a33cae40ae7f0b9985e6a78431c1" \
         "Qwen3-VL-8B-Instruct 0c351dd01ed87e9c1b53cbc748cba10e6187ff3b"; do
  set -- $M; TAG=$1; REV=$2
  python -u run_rarft.py --model_path $MODELS/$TAG --model_tag $TAG --model_revision $REV \
      --dataset charades-heldout --anno $TR_DATA/heldout/vneg_anno.json --video_map $TR_DATA/heldout/vneg_map.json \
      --video_dir $TR_DATA/TimeLens-Bench/videos/charades --out_dir $OUT/runs --hf_repo <your-dataset>
  python -u run_dircheck.py --model_path $MODELS/$TAG --model_tag $TAG --model_revision $REV \
      --dataset charades-heldout-yesno --items $TR_DATA/contrast_heldout/cx_flip.json --question yes_no \
      --video_dir $TR_DATA/TimeLens-Bench/videos/charades --out_dir $OUT/runs --hf_repo <your-dataset>
  python -u run_dircheck.py --model_path $MODELS/$TAG --model_tag $TAG --model_revision $REV \
      --dataset charades-heldout-yesno-bwd --items $TR_DATA/contrast_heldout/cx_flip.json --question yes_no --reverse_frames \
      --video_dir $TR_DATA/TimeLens-Bench/videos/charades --out_dir $OUT/runs --hf_repo <your-dataset>
done
```

`run_rarft.py` ran with its defaults otherwise: RA-RFT's prompt (`--prompt rarft`), batch size 8, seed 42, up to 512
new tokens.

**Analysis.** Arguments: held-out folder, development `contrast_summary.json`, the development `vneg_map.json`, the
Charades labels folder, then one run folder per model. Writes `$OUT/runs/heldout_flip_summary.json`.

```bash
python -X utf8 pilot/gpu/analyze_heldout_flip.py $TR_DATA/heldout $OUT/runs/contrast_summary.json \
    $TR_DATA/vneg/vneg_map.json $TR_DATA/charades_labels/Charades \
    $OUT/runs/ArrowGEV-7B $OUT/runs/Time-R1-7B $OUT/runs/RA-RFT-Qwen2.5-VL-7B $OUT/runs/Qwen3-VL-8B-Instruct
```

---

## 3. `flip_other_notebook.py`: frame-flip score on held-out random and same-object videos

**What it measured.** The same yes/no question, frames in order and backwards, on the 792 held-out random and
same-object videos. This lets the frame-flip score be compared across all four video kinds, using the grounding rows
from section 2.

**Environment, data, models, third-party code.** As in the shared set-up. No grounding run.

**Item file.** `cx_heldout_flip_other.json` (792 items: 450 random, 342 same_object, on 564 videos; SHA-256
bb0eb4e8631b8e3e65fc010ac27d0cd142f93d8c1a041af940ead8d6c679e718). It asserts that 14 "holding" items are left out:

```bash
python -X utf8 pilot/build_flip_other_items.py $TR_DATA/heldout $TR_DATA/charades_labels/Charades \
    $TR_DATA/contrast_heldout/cx_flip_other.json
```

**Runner commands.** A smoke cell runs ArrowGEV on the first 16 items both ways (`--limit 16`) and compares frames
with the section 2 grounding rows.

```bash
cd pilot/gpu
for M in "ArrowGEV-7B 286dbead2b1290c41b82444cde95284b25848666" \
         "Time-R1-7B 9cdff40f6253b306e7dc59af12ba1701ebce479a" \
         "RA-RFT-Qwen2.5-VL-7B f2fe32d61812a33cae40ae7f0b9985e6a78431c1" \
         "Qwen3-VL-8B-Instruct 0c351dd01ed87e9c1b53cbc748cba10e6187ff3b"; do
  set -- $M; TAG=$1; REV=$2
  python -u run_dircheck.py --model_path $MODELS/$TAG --model_tag $TAG --model_revision $REV \
      --dataset charades-heldout-other-yesno --items $TR_DATA/contrast_heldout/cx_flip_other.json --question yes_no \
      --video_dir $TR_DATA/TimeLens-Bench/videos/charades --out_dir $OUT/runs --hf_repo <your-dataset>
  python -u run_dircheck.py --model_path $MODELS/$TAG --model_tag $TAG --model_revision $REV \
      --dataset charades-heldout-other-yesno-bwd --items $TR_DATA/contrast_heldout/cx_flip_other.json --question yes_no --reverse_frames \
      --video_dir $TR_DATA/TimeLens-Bench/videos/charades --out_dir $OUT/runs --hf_repo <your-dataset>
done
```

**Analysis.** Arguments: held-out folder, development `contrast_summary.json`, the item file, one run folder per model
(each must also hold section 2's rows). Writes `$OUT/runs/flip_other_summary.json`.

```bash
python -X utf8 pilot/gpu/analyze_flip_other.py $TR_DATA/heldout $OUT/runs/contrast_summary.json \
    $TR_DATA/contrast_heldout/cx_flip_other.json \
    $OUT/runs/ArrowGEV-7B $OUT/runs/Time-R1-7B $OUT/runs/RA-RFT-Qwen2.5-VL-7B $OUT/runs/Qwen3-VL-8B-Instruct
```

---

## 4. `tai_notebook.py`: TAI baseline on Charades

**What it measured.** Temporal Activation Injection (from Before It Fades) on the four grounders. For each model:
a direction profile; the yes/no question with TAI on the 900 development items at three strengths; the strength
with the largest development gain, frozen; then TAI on the held-out yes/no lists (590 and 792) and inside the
grounder on all 1,551 held-out items.

**Environment, data, models, third-party code.** As in the shared set-up, with the TimeLens-Bench revision pinned
as shown there (the notebook also records the shard's SHA-256 in `logs/charades_shard_sha256.txt`). TAI itself is our
port in `pilot/gpu/tai_hooks.py`, following Before It Fades at commit `9baf6a0f173fcc60ef5222a926e001b79ccf7284`. No
code from that repository is fetched in this notebook. The notebook ran the runner versions stored under `code/tai/`
(SHA-256 `run_dircheck.py` cce5c728..., `run_rarft.py` 1f4b8482..., `tai_hooks.py` 3c613839..., `run_env.py`
44a2432e..., `decline_rule.py` 35189723..., `select_tai_beta.py` 8abea322...). The released files lost their header
comments, so their hashes differ.

**Item files.** `cx_dev_flip.json` (section 1), `cx_heldout_flip.json` (section 2), `cx_heldout_flip_other.json`
(section 3), the held-out `vneg_anno.json` and `vneg_map.json`, and `tai_profile_items.json` (SHA-256
75db94de8f5467ba581786316f5d2dd8370ad59592aa1a8ae9c31c6cf4a39b97): the first 50 own-video items of
`cx_dev_flip.json` in key order. `pilot/build_tai_profile_items.py` rebuilds it byte for byte:

```bash
python -X utf8 pilot/build_tai_profile_items.py $TR_DATA/contrast_dev/cx_flip.json $TR_DATA/tai_profile_items.json
```

**Runner commands.** The smoke cell tests ArrowGEV fully: a profile on 8 videos; plain, strength 0, the paper's
strength and its negative on 16 items; one batch-size-1 run; and grounding plain, at strength 0 and at the paper's
strength on 8 items. It also runs Qwen3-VL on 8 items, under run names that carry the code hashes.
Strengths are the paper's value times 0.5, 1 and 2: 0.35, 0.7 and 1.4 for the three Qwen2.5-VL-7B fine-tunes, and
0.2, 0.4 and 0.8 for Qwen3-VL-8B.

```bash
cd pilot/gpu
for M in "ArrowGEV-7B 286dbead2b1290c41b82444cde95284b25848666 0.7 0.35 0.7 1.4" \
         "Time-R1-7B 9cdff40f6253b306e7dc59af12ba1701ebce479a 0.7 0.35 0.7 1.4" \
         "RA-RFT-Qwen2.5-VL-7B f2fe32d61812a33cae40ae7f0b9985e6a78431c1 0.7 0.35 0.7 1.4" \
         "Qwen3-VL-8B-Instruct 0c351dd01ed87e9c1b53cbc748cba10e6187ff3b 0.4 0.2 0.4 0.8"; do
  set -- $M; TAG=$1; REV=$2; PAPER=$3; B1=$4; B2=$5; B3=$6
  PROFILE=$OUT/runs/$TAG/charades-vneg-tai-profile.json
  # 1. direction profile (measures instead of scoring)
  python -u run_dircheck.py --model_path $MODELS/$TAG --model_tag $TAG --model_revision $REV \
      --dataset charades-vneg-tai-profile --items $TR_DATA/tai_profile_items.json --question yes_no \
      --tai_measure_to $PROFILE \
      --video_dir $TR_DATA/TimeLens-Bench/videos/charades --out_dir $OUT/runs --hf_repo <your-dataset>
  # 2. development sweep, one run per strength
  for BETA in $B1 $B2 $B3; do
    python -u run_dircheck.py --model_path $MODELS/$TAG --model_tag $TAG --model_revision $REV \
        --dataset charades-vneg-tai-yesno-b$BETA --items $TR_DATA/contrast_dev/cx_flip.json --question yes_no \
        --tai_profile $PROFILE --tai_beta $BETA \
        --video_dir $TR_DATA/TimeLens-Bench/videos/charades --out_dir $OUT/runs --hf_repo <your-dataset>
  done
  # 3. choose the strength (reads the round-2 development grounding rows)
  python -u select_tai_beta.py $OUT/runs/$TAG/charades-vneg.jsonl $OUT/runs/$TAG/tai-beta-choice.json $PAPER \
      $B1=$OUT/runs/$TAG/charades-vneg-tai-yesno-b$B1.jsonl \
      $B2=$OUT/runs/$TAG/charades-vneg-tai-yesno-b$B2.jsonl \
      $B3=$OUT/runs/$TAG/charades-vneg-tai-yesno-b$B3.jsonl
  BETA=$(python -c "import json; print(json.load(open('$OUT/runs/$TAG/tai-beta-choice.json'))['chosen_beta'])")
  # 4. held-out runs with the chosen strength
  python -u run_dircheck.py --model_path $MODELS/$TAG --model_tag $TAG --model_revision $REV \
      --dataset charades-heldout-tai-yesno --items $TR_DATA/contrast_heldout/cx_flip.json --question yes_no \
      --tai_profile $PROFILE --tai_beta $BETA \
      --video_dir $TR_DATA/TimeLens-Bench/videos/charades --out_dir $OUT/runs --hf_repo <your-dataset>
  python -u run_dircheck.py --model_path $MODELS/$TAG --model_tag $TAG --model_revision $REV \
      --dataset charades-heldout-other-tai-yesno --items $TR_DATA/contrast_heldout/cx_flip_other.json --question yes_no \
      --tai_profile $PROFILE --tai_beta $BETA \
      --video_dir $TR_DATA/TimeLens-Bench/videos/charades --out_dir $OUT/runs --hf_repo <your-dataset>
  python -u run_rarft.py --model_path $MODELS/$TAG --model_tag $TAG --model_revision $REV \
      --dataset charades-heldout-tai --anno $TR_DATA/heldout/vneg_anno.json --video_map $TR_DATA/heldout/vneg_map.json \
      --tai_profile $PROFILE --tai_beta $BETA \
      --video_dir $TR_DATA/TimeLens-Bench/videos/charades --out_dir $OUT/runs --hf_repo <your-dataset>
done
```

The notebook uploads `tai-beta-choice.json` to the dataset by hand after step 3. Re-running it never re-measures a
profile that already exists on the dataset, because the profile's hash gates resumed rows. The strengths it chose
were 0.35 (ArrowGEV), 1.4 (Time-R1), 1.4 (RA-RFT) and 0.8 (Qwen3-VL). Qwen3-VL's later five-strength sweep (chosen
strength 1.6) was run by a different notebook and is not covered here.

**Analysis.** Arguments: held-out folder, development run folder, held-out run folder, development
`contrast_summary.json`, model tags. The development folder must hold each model's `charades-vneg.jsonl` and
`charades-vneg-tai-yesno-b<beta>.jsonl`. The held-out folder must hold `tai-beta-choice.json`, sections 2 and 3's
rows and the three TAI runs. With everything under `$OUT/runs`, both folders are the same path (INFERRED from the
paths the script reads). Writes `$OUT/runs/tai_summary.json`.

```bash
python -X utf8 pilot/gpu/analyze_tai.py $TR_DATA/heldout $OUT/runs $OUT/runs $OUT/runs/contrast_summary.json \
    ArrowGEV-7B Time-R1-7B RA-RFT-Qwen2.5-VL-7B Qwen3-VL-8B-Instruct
```

---

## 5. `tai_replication_notebook.py`: TAI replication on TempCompass

**What it measured.** Whether the authors' released TAI code reproduces their published TempCompass accuracy at 16
frames (Qwen2.5-VL-7B 73.39 to 75.58, Qwen3-VL-8B 77.1 to 78.0). It also checked whether our batched port
(`tai_hooks.py`, used in section 4) gives the same answers and the same profile as their code on the same inputs.

**Environment.** The shared venv, plus `matplotlib` and `tqdm` (unpinned, needed by their profile script; their versions are in the
recorded pip freeze). Runs use these environment variables: `HF_HUB_OFFLINE=1`, `TQDM_MININTERVAL=30`,
`OMP_NUM_THREADS=6`, `USE_TF=0`, and `PYTHONPATH` set to the absolute path of `pilot/gpu` (so `tai_hooks.py` and
`run_env.py` import).

**Third-party code.** Before It Fades at commit `9baf6a0f173fcc60ef5222a926e001b79ccf7284`, extracted fresh each run.
Its SHA-256 as released: `tai/tai_core.py` b7f29122d734a8029b59730260744c40b9e9ae0c869ee3a9431b442eef53c953,
`evaluations/eval_tempcompass.py` 5b51dbbd0d8877ba3a3a19d90bbdde0980b56c18d12d18b2cab4e0f00bc177da,
`tau_profile/tau_norm_multi_model.py` cb69fae4ab25c99f45513908cbb55d37835caa3f3ea95e1454fc539de0545e51. The one edit,
made only when flash-attention 2 is not usable (checked with `transformers.utils.is_flash_attn_2_available()`), swaps
its two `flash_attention_2` lines for `sdpa`. The reported runs used sdpa.

```bash
TAI_REPO=$OUT/tai_repo; mkdir -p $TAI_REPO
curl -fL --retry 3 -o $OUT/before-it-fades-9baf6a0f.tar.gz \
    https://codeload.github.com/Youngwoo-git/Before-It-Fades/tar.gz/9baf6a0f173fcc60ef5222a926e001b79ccf7284
tar -xzf $OUT/before-it-fades-9baf6a0f.tar.gz -C $TAI_REPO --strip-components=1
sed -i 's/attn_implementation="flash_attention_2"/attn_implementation="sdpa"/' $TAI_REPO/tai/tai_core.py  # exactly 2 lines
```

**Data and models.** TempCompass questions from github.com/llyx97/TempCompass at commit
`e1b463166400633e6061962d890a9ae85db29f70`, folder `questions/`: `yes_no.json` (SHA-256 f10910c5...),
`caption_matching.json` (ef8038ed...), `multi-choice.json` (c5bbdd24...). Videos come from `tempcompass_videos.zip`
in the dataset `lmms-lab/TempCompass` at revision `c8a67d88a3bc6fd4b2f9ae2f9e112668fbe05722` (418,421,516 bytes,
SHA-256 fb7c8a2b742a3d10ae1bd1a6183fb602edb346a4c7fd91c631dba46b753e0f0b9b). After unzipping, all 410 videos the
questions name must be present.

```bash
TC=$TR_DATA/tempcompass/TempCompass; mkdir -p $TC
for F in yes_no.json caption_matching.json multi-choice.json; do
  curl -fL --retry 3 -o $TC/$F https://raw.githubusercontent.com/llyx97/TempCompass/e1b463166400633e6061962d890a9ae85db29f70/questions/$F
done
hf download lmms-lab/TempCompass tempcompass_videos.zip --repo-type dataset \
    --revision c8a67d88a3bc6fd4b2f9ae2f9e112668fbe05722 --local-dir $TR_DATA/tempcompass
unzip $TR_DATA/tempcompass/tempcompass_videos.zip -d $TC      # gives $TC/videos/*.mp4
hf download Qwen/Qwen2.5-VL-7B-Instruct --revision cc594898137f460bfe9f0759e9844b3ce807cfb5 --local-dir $MODELS/Qwen2.5-VL-7B-Instruct
hf download Qwen/Qwen3-VL-8B-Instruct --revision 0c351dd01ed87e9c1b53cbc748cba10e6187ff3b --local-dir $MODELS/Qwen3-VL-8B-Instruct
# their scripts load models by hub name; run them from a folder where Qwen/<model> points at the pinned copy
HUB=$OUT/hub_names; mkdir -p $HUB/Qwen
ln -s $MODELS/Qwen2.5-VL-7B-Instruct $HUB/Qwen/Qwen2.5-VL-7B-Instruct
ln -s $MODELS/Qwen3-VL-8B-Instruct $HUB/Qwen/Qwen3-VL-8B-Instruct
```

**Item files.** None from `pilot/`. The smoke set is a subset of TempCompass: clips 1034419625, 1094590221 and
1111657885 plus their `_reverse` copies (122 questions). It keeps those keys in each of the three question files and
links the six videos into `$OUT/tc_smoke/TempCompass/videos/`. The smoke cannot be skipped here: the final check reads
its batch-size-1 comparison rows (`--smoke_rows`). The notebook named its smoke folder `smoke-c83f93ef` after the
port's hash; any folder name works if `--smoke_rows` points at it.

**Runner commands**, per model, for Qwen2.5-VL-7B-Instruct (strength 0.7) and then Qwen3-VL-8B-Instruct (strength
0.4; replace the name, revision and strength). Every command runs with the environment above and from `$HUB`, except
the final analysis, which ran from the working root. The three lines marked "side by side" ran at the same time on
one GPU. Each of their eval lines is one command per question format: `yes_no`, then `caption_matching`, then
`multi-choice`.

```bash
cd $HUB
M=Qwen2.5-VL-7B-Instruct; REV=cc594898137f460bfe9f0759e9844b3ce807cfb5; BETA=0.7
R=$OUT/repl/$M; S=$R/smoke-c83f93ef; SD=$OUT/tc_smoke/TempCompass; G=<abs path to pilot/gpu>

# smoke pieces the final check needs: their profile on 3 pairs, our port one question at a time against theirs
python -u $TAI_REPO/tau_profile/tau_norm_multi_model.py --video_dir $SD/videos --qa_json $SD/yes_no.json \
    --model_name Qwen/$M --max_pairs 3 --n_frames 16 --output_dir $S/profile
python -u $G/tai_tempcompass_port.py --tai_repo $TAI_REPO --model_name Qwen/$M --model_tag $M --model_revision $REV \
    --data_dir $SD --profile $S/profile/tau_norm_$M.json --beta $BETA --out_dir $S/ours_single --batch_size 1 --compare_theirs

# their profile on 50 pairs
python -u $TAI_REPO/tau_profile/tau_norm_multi_model.py --video_dir $TC/videos --qa_json $TC/yes_no.json \
    --model_name Qwen/$M --max_pairs 50 --n_frames 16 --output_dir $R/profile
P=$R/profile/tau_norm_$M.json

# side by side: their code without TAI, their code with TAI, our port
( for F in yes_no caption_matching multi-choice; do
    python -u $TAI_REPO/evaluations/eval_tempcompass.py --video_dir $TC/videos --data_dir $TC --model_name Qwen/$M \
        --n_frames 16 --output_dir $R/theirs --skip_existing --formats $F --method baseline; done ) &
( for F in yes_no caption_matching multi-choice; do
    python -u $TAI_REPO/evaluations/eval_tempcompass.py --video_dir $TC/videos --data_dir $TC --model_name Qwen/$M \
        --n_frames 16 --output_dir $R/theirs --skip_existing --formats $F --method tai --tau_profile $P --beta $BETA; done ) &
python -u $G/tai_tempcompass_port.py --tai_repo $TAI_REPO --model_name Qwen/$M --model_tag $M --model_revision $REV \
    --data_dir $TC --profile $P --beta $BETA --out_dir $R/ours --batch_size 8 &
wait

# our profile code on their 50 pairs
python -u $G/tai_tempcompass_port.py --tai_repo $TAI_REPO --model_name Qwen/$M --model_tag $M --model_revision $REV \
    --data_dir $TC --profile $P --beta $BETA --out_dir $R/ours_profile --profile_pairs 50
```

The smoke cell also runs the plain and TAI evaluations and the batched port on the 122 smoke questions, gated on
Rule 2 parts a and c. Only the two smoke commands above feed the final check.

**Analysis** (per model; writes `$R/summary.json` with Rule 1, their code against the paper, and Rule 2, our port
against their code):

```bash
python $G/analyze_tai_replication.py --tai_repo $TAI_REPO --model $M --theirs $R/theirs \
    --their_profile $R/profile/tau_norm_$M.json --ours $R/ours --our_profile $R/ours_profile/profile_ours.json \
    --expect 5536 --out $R/summary.json --smoke_rows $S/ours_single/rows.jsonl
```

---

## Open items

- Unpinned packages: `decord` (all notebooks), `matplotlib` and `tqdm` (replication). The versions used can be
  recovered only from the uploaded pip freeze files beside each run's manifest.
