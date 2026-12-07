# Reproduction guide, part D: groups C3b and C3c, PerceptionLM-8B, RaTSG

This part covers six run groups. Each was run as one notebook on a rented Linux GPU host, except RaTSG, which needs only a CPU. The release ships no notebooks, so every step below is written out as a plain command.

## Conventions used in every section

- `$TR_DATA` is the data root, `$MODELS/<tag>` holds one model folder and `$OUT` is the output folder.
- Item files are read from one flat folder, `$TR_DATA/items/`, with the names the runs used (for example `$TR_DATA/items/heldout_vneg_anno.json`). The table under each section says which builder output to copy to which name.
- The GPU runners are `pilot/gpu/run_rarft.py`, `pilot/gpu/run_dircheck.py` and `pilot/gpu/run_plm.py`. They are run from inside `pilot/gpu/`, because they import `tai_hooks.py`, `run_env.py`, `decline_rule.py` and RA-RFT's `vision_process.py` from the folder they sit in.
- **Three flags the notebooks left at their defaults.** `--video_dir` and `--out_dir` default to folders under `$TR_ROOT` and `--hf_repo` is required. The commands pass all three. The commands below carry them in two shell variables:

```bash
CHV="--video_dir $TR_DATA/TimeLens-Bench/videos/charades"
HUB="--out_dir $OUT/runs --hf_repo <your-dataset>"
```

  `--out_dir` must end in a folder named `runs`. On resume the runner downloads `runs/<model tag>/<run>.jsonl` into the parent of `--out_dir` and asserts that the file landed where it expected. Every 180 s the runner also pushes its rows to the Hugging Face dataset given by `--hf_repo`, and on a fresh host it resumes from that copy. `push` is called unconditionally, so a writable dataset is needed.
- Every GPU notebook ran a smoke test before the full runs: 1 to 8 items per run, under run names ending in `-smoke-<code hash>`, compared against earlier rows of the same videos. Those cells are skipped below.
- Every GPU notebook also ran these variables in the environment: `PYTHONUNBUFFERED=1`, `HF_HUB_DISABLE_PROGRESS_BARS=1` and `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.

## Shared set-up for the five GPU sections

**Python environment.** Make a venv with `--system-site-packages` on top of the host's own torch and CUDA, then install only what is missing:

```bash
python -m venv --system-site-packages venv
venv/bin/python -m pip install -q --no-cache-dir transformers==4.57.1 accelerate==1.6.0 \
    qwen-vl-utils==0.0.14 decord einops psutil==7.0.0          # C3b
# C3c and all three PerceptionLM sections add: timm==1.0.20 (PerceptionLM's vision tower)
```

`decord` and `einops` were not pinned. The torch, CUDA and Python versions came from the host and the notebooks do not state them. Each run's manifest records them, along with the GPU, the driver and the SHA-256 of `pip freeze`.

**Charades videos (TimeLens-Bench).**

```bash
hf download TencentARC/TimeLens-Bench charades-timelens.json video_shards/charades/charades_shard_01.tar.gz \
    --repo-type dataset --revision 5fc78c4b401b2dadf7a3a4355d51d566ff28e0c9 --local-dir $TR_DATA/TimeLens-Bench
mkdir -p $TR_DATA/TimeLens-Bench/videos/x
tar -xzf $TR_DATA/TimeLens-Bench/video_shards/charades/charades_shard_01.tar.gz -C $TR_DATA/TimeLens-Bench/videos/x
mv $TR_DATA/TimeLens-Bench/videos/x/charades $TR_DATA/TimeLens-Bench/videos/charades
```

**Third-party code: RA-RFT's frame loader** (needed by `run_rarft.py` and `run_dircheck.py`), from github.com/JINSUBY/RA-RFT at commit `d789eaaab80f0de954bc3be080916f7b27e031cf`:

```bash
curl -sfL https://raw.githubusercontent.com/JINSUBY/RA-RFT/d789eaaab80f0de954bc3be080916f7b27e031cf/src/utils/vision_process.py \
    -o pilot/gpu/vision_process.py
```

The notebooks do not pin this file's hash. Each manifest records it as `vision_process_sha256`. The RA-RFT commit for the manifest is read from `$TR_ROOT/logs/rarft_commit.txt` (`REPRODUCE.md`).

**Models** (public repositories, exact revisions):

```bash
hf download Qwen/Qwen2.5-VL-7B-Instruct --revision cc594898137f460bfe9f0759e9844b3ce807cfb5 --local-dir $MODELS/Qwen2.5-VL-7B-Instruct
hf download Boshenxx/Time-R1-7B         --revision 9cdff40f6253b306e7dc59af12ba1701ebce479a --local-dir $MODELS/Time-R1-7B
hf download nuetee/RA-RFT-Qwen2.5-VL-7B --revision f2fe32d61812a33cae40ae7f0b9985e6a78431c1 --local-dir $MODELS/RA-RFT-Qwen2.5-VL-7B
hf download ParadiseYu/ArrowGEV-7B      --revision 286dbead2b1290c41b82444cde95284b25848666 --local-dir $MODELS/ArrowGEV-7B
hf download Qwen/Qwen3-VL-8B-Instruct   --revision 0c351dd01ed87e9c1b53cbc748cba10e6187ff3b --local-dir $MODELS/Qwen3-VL-8B-Instruct
hf download facebook/Perception-LM-8B   --revision 969497c228e880aacb82693813f3169330bec9c8 --local-dir $MODELS/Perception-LM-8B
```

`facebook/Perception-LM-8B` is gated, so the token you use needs access to it.

**The shared item builders (CPU).** Several sections read the same development and held-out sets. With `CHARADES=$TR_DATA/charades_labels/Charades` (the Charades v1 label files: `Charades_v1_train.csv`, `Charades_v1_test.csv`, `Charades_v1_classes.txt`, `Charades_v1_mapping.txt`, `Charades_v1_objectclasses.txt`, `Charades_v1_verbclasses.txt`):

```bash
# development set (byte-identical to the 9 Oct build without a fifth argument)
python -X utf8 pilot/build_vneg_pairs.py $TR_DATA/TimeLens-Bench/charades-timelens.json $CHARADES <video list> $TR_DATA/build/dev
# held-out (test) set: same rules and seed, leaving out every query of the development build
python -X utf8 pilot/build_vneg_pairs.py $TR_DATA/TimeLens-Bench/charades-timelens.json $CHARADES <video list> $TR_DATA/build/heldout $TR_DATA/build/dev
# yes/no lists on own and opposite-action videos (writes cx_yesno.json and cx_flip.json)
python -X utf8 pilot/build_contrast_items.py $TR_DATA/build/dev $CHARADES $TR_DATA/build/contrast_dev
python -X utf8 pilot/build_contrast_items.py $TR_DATA/build/heldout $CHARADES $TR_DATA/build/contrast_heldout
# yes/no list on the held-out random and same_object videos
python -X utf8 pilot/build_flip_other_items.py $TR_DATA/build/heldout $CHARADES $TR_DATA/build/contrast_heldout/cx_flip_other.json
```

`<video list>` holds the shard's 1,313 video names, one per line (command in `REPRODUCE.md`).

| Name in `$TR_DATA/items/` | Builder output | SHA-256 the runs checked |
|---|---|---|
| `vneg_anno.json`, `vneg_map.json`, `vneg_meta.json` | `build/dev/` | `4f28c0d8...`, `670e62ce...`, `b10ec80f...` |
| `heldout_vneg_anno.json`, `heldout_vneg_map.json` | `build/heldout/vneg_anno.json`, `vneg_map.json` | `09724ffe...`, `8c1be2c5...` |
| `cx_dev_flip.json` | `build/contrast_dev/cx_flip.json` | `32cad5b6...` |
| `cx_heldout_flip.json` | `build/contrast_heldout/cx_flip.json` | `f0eff913...` |
| `cx_heldout_flip_other.json` | `build/contrast_heldout/cx_flip_other.json` | `bb0eb4e8...` |

The full 64-character hashes are in the notebooks' `EXPECTED` tables. Copy them into the release's manifest.

---

## 1. Group C3b (`c3b_notebook.py`)

**What it measured.** How often the untrained base Qwen2.5-VL-7B declines on the held-out set, on Charades-Ego and on HI-Charades, given RA-RFT's prompt. It also reran 13 whole batches of three earlier runs, to check that the same batches give the same answers in a new session.

**Environment.** The shared venv with `transformers==4.57.1 accelerate==1.6.0 qwen-vl-utils==0.0.14 decord einops psutil==7.0.0` (no timm).

**Data and models downloaded.**
- TimeLens-Bench at `5fc78c4b401b2dadf7a3a4355d51d566ff28e0c9` (shared set-up).
- The Charades-Ego videos: `https://ai2-public-datasets.s3-us-west-2.amazonaws.com/charades/CharadesEgo_v1_480.tar`, 11,375,974,400 bytes, SHA-256 `3df448ab1a004bb48fe8f188e0738f5cbb73f04e24217a655b6b0390784b1110`. Only the videos listed in `ego/videos.txt` are extracted:

```bash
sed 's#^#CharadesEgo_v1_480/#' $TR_DATA/items/ego/videos.txt > $TR_DATA/charades_ego/members.txt
tar -xf CharadesEgo_v1_480.tar -C $TR_DATA/charades_ego -T $TR_DATA/charades_ego/members.txt
mv $TR_DATA/charades_ego/CharadesEgo_v1_480 $TR_DATA/charades_ego/videos
```

- From RA-RFT at `d789eaaab80f0de954bc3be080916f7b27e031cf`: `src/utils/vision_process.py` and `dataset/anno/hi_vtg_charades.json`. The second must have SHA-256 `1569a4dd771ade97a0441a9b7fa967728325229480fc4f7b8d34de7b85c7069d`, the file the October runs read. Save it as `$TR_DATA/rarft/hi_vtg_charades.json`.
- Models: Qwen2.5-VL-7B-Instruct, ArrowGEV-7B, Qwen3-VL-8B-Instruct and RA-RFT-Qwen2.5-VL-7B, at the revisions above.
- Code hashes the notebook checked: `run_rarft.py` `9ff8b4963676...` (this is also the copy in the release tree), `tai_hooks.py` `3c613839...`, `run_env.py` `44a2432e...`, `decline_rule.py` `35189723...`.

**Item files and their builders.**
- `heldout_vneg_anno.json`, `heldout_vneg_map.json`: shared builders.
- `ego/vneg_anno.json` (`95a20a53...`), `ego/vneg_map.json` (`2d597445...`), `ego/videos.txt` (`29f323e0...`), from `pilot/build_ego_items.py` with seed 1109 (log: rerunning it with seed 1109 reproduces the files byte for byte):

```bash
python -X utf8 pilot/build_ego_items.py $TR_DATA/CharadesEgo.zip <Charades-STA train sentences> $CHARADES $TR_DATA/items/ego 1109
```

  Inputs, from the log: `CharadesEgo.zip` (labels) from AI2's public bucket, SHA-256 `ee54787f...`, 2,436,008 bytes; the Charades-STA train sentences from github.com/microsoft/VideoX at `1744b2159c3d11694f94dab4fcde8660c685e79a`, SHA-256 `47ec9b6b...`, 12,408 lines. [CHECK] Neither the file path inside VideoX nor the exact download URL of `CharadesEgo.zip` appears in what I read. The builder writes both into `sources.json`, so read them from there.
- `c3b/rerun_ego.json` (`b442c22b...`) and `c3b/rerun_hi.json` (`4962c26b...`), plus the `_smoke` files the builder writes beside each, from `pilot/build_rerun_keys.py`. It needs the original run's rows and manifest:

```bash
python -X utf8 pilot/build_rerun_keys.py $TR_DATA/items/ego/vneg_anno.json $TR_DATA/items/ego/vneg_map.json \
    $OUT/runs/ArrowGEV-7B/ego-charades.jsonl $OUT/runs/ArrowGEV-7B/ego-charades.manifest.json $TR_DATA/items/c3b/rerun_ego.json
python -X utf8 pilot/build_rerun_keys.py $TR_DATA/rarft/hi_vtg_charades.json - \
    $OUT/runs/RA-RFT-Qwen2.5-VL-7B/hi-charades.jsonl $OUT/runs/RA-RFT-Qwen2.5-VL-7B/hi-charades.manifest.json $TR_DATA/items/c3b/rerun_hi.json
```

  The log says `rerun_ego.json` is "the same for ArrowGEV and Qwen3-VL", so either model's original Charades-Ego rows should give it. [CHECK] Not confirmed which of the two files was passed. The original HI-Charades rows of RA-RFT come from the 9 October run, made by an older runner version.

**Runner commands, in the notebook's order.** Each stream ran on its own, one command after another, from `pilot/gpu/`:

```bash
cd pilot/gpu
EGO="--anno $TR_DATA/items/ego/vneg_anno.json --video_map $TR_DATA/items/ego/vneg_map.json --video_dir $TR_DATA/charades_ego/videos"
HELD="--anno $TR_DATA/items/heldout_vneg_anno.json --video_map $TR_DATA/items/heldout_vneg_map.json"
HI="--anno $TR_DATA/rarft/hi_vtg_charades.json"

# stream "reruns"
python -u run_rarft.py --model_path $MODELS/ArrowGEV-7B --model_tag ArrowGEV-7B --model_revision 286dbead2b1290c41b82444cde95284b25848666 \
    --dataset ego-charades-batchrerun $EGO --keys $TR_DATA/items/c3b/rerun_ego.json $HUB
python -u run_rarft.py --model_path $MODELS/Qwen3-VL-8B-Instruct --model_tag Qwen3-VL-8B-Instruct --model_revision 0c351dd01ed87e9c1b53cbc748cba10e6187ff3b \
    --dataset ego-charades-batchrerun $EGO --keys $TR_DATA/items/c3b/rerun_ego.json $HUB
python -u run_rarft.py --model_path $MODELS/RA-RFT-Qwen2.5-VL-7B --model_tag RA-RFT-Qwen2.5-VL-7B --model_revision f2fe32d61812a33cae40ae7f0b9985e6a78431c1 \
    --dataset hi-charades-batchrerun $HI --keys $TR_DATA/items/c3b/rerun_hi.json $CHV $HUB
# stream "base_heldout"
python -u run_rarft.py --model_path $MODELS/Qwen2.5-VL-7B-Instruct --model_tag Qwen2.5-VL-7B-Instruct --model_revision cc594898137f460bfe9f0759e9844b3ce807cfb5 \
    --dataset charades-heldout $HELD $CHV $HUB
# stream "base_ego"
python -u run_rarft.py --model_path $MODELS/Qwen2.5-VL-7B-Instruct --model_tag Qwen2.5-VL-7B-Instruct --model_revision cc594898137f460bfe9f0759e9844b3ce807cfb5 \
    --dataset ego-charades $EGO $HUB
# stream "base_hi"
python -u run_rarft.py --model_path $MODELS/Qwen2.5-VL-7B-Instruct --model_tag Qwen2.5-VL-7B-Instruct --model_revision cc594898137f460bfe9f0759e9844b3ce807cfb5 \
    --dataset hi-charades $HI $CHV $HUB
```

Expected rows: 104, 104, 104, 1,551, 1,169 and 2,176. Everything else (prompt `rarft`, batch size 8, seed 42, `--total_pixels 3584*28*28`, 512 new tokens, `sdpa` attention) is the runner's default. The smoke cell ran each of the base's three sets with `--limit 8` and one rerun batch (`rerun_ego_smoke.json`), then compared frames, shown video and query against earlier rows.

**Analysis (CPU).** `$OUT/runs` must also hold the other grounders' rows from earlier sections: their held-out, Charades-Ego and HI-Charades runs, and the original runs the reruns repeat.

```bash
python -X utf8 pilot/gpu/analyze_c3b.py $OUT/runs $TR_DATA/build/heldout $TR_DATA/items/ego \
    <flagged43_viewing.json> <spot key.json> <spot answers.csv> $OUT/c3b_summary.json
```

[CHECK] `flagged43_viewing.json` holds the October viewing verdicts on 43 HI-Charades edits. `<spot key.json>` and `<spot answers.csv>` are the Charades-Ego spot check: the key from `pilot/build_ego_spotcheck.py` with seed 20261111, and one viewer's answers file. All three are results of viewing studies, not builder outputs, and I could not confirm whether the release ships them.

---

## 2. Group C3c (`c3c_notebook.py`)

**What it measured.** Three things. First, a 20-item gate for PerceptionLM-8B. Second, how five grounders decline 627 human sentences edited by rule (opposite action, another verb on the same object, another object), each shown on its own video. Third, the yes/no question on held-out videos whose frames are shuffled, as a control for the reversed-frames contrast.

**Environment.** The shared venv plus `timm==1.0.20`.

**Data and models downloaded.** TimeLens-Bench at `5fc78c4b401b2dadf7a3a4355d51d566ff28e0c9`; RA-RFT's `src/utils/vision_process.py` at `d789eaaab80f0de954bc3be080916f7b27e031cf`; all six models at the revisions above. Code hashes checked: `run_rarft.py` `9ff8b496...`, `run_dircheck.py` `e3237c53...` (both equal to the release tree), and `run_plm.py` `b2407fbb...`. [CHECK] That `run_plm.py` is an older version than the release tree's (`71e96300...`). By the log, later versions only added prompts and flags, but I have not compared the files.

**Item files and their builders.**
- `vneg_anno.json`, `vneg_map.json`, `cx_dev_flip.json`, `cx_heldout_flip.json`, `cx_heldout_flip_other.json`: shared builders. The notebook also checked `heldout_vneg_*` but did not use them in this group.
- `c3c/tflip_anno.json` (`a01de14f...`) and `c3c/tflip_run_keys.json` (`31bca5c4...`), from `pilot/build_text_flip_items.py` (`e6c20545...`):

```bash
python -X utf8 pilot/build_text_flip_items.py $CHARADES $TR_DATA/items/c3c held-out $TR_DATA/build/heldout development $TR_DATA/build/dev
```

  The set names `held-out` and `development` are literal; the script branches on them. It also writes `tflip_keys.json` and `tflip_items.csv`, which the analysis reads.

**Runner commands, in the notebook's order** (from `pilot/gpu/`, one stream at a time):

```bash
cd pilot/gpu
PLMR="--model_path $MODELS/Perception-LM-8B --model_tag Perception-LM-8B --model_revision 969497c228e880aacb82693813f3169330bec9c8"
TFLIP="--anno $TR_DATA/items/c3c/tflip_anno.json --keys $TR_DATA/items/c3c/tflip_run_keys.json"

# stream "plm_gate": the 10 development queries of an earlier pilot (--sample 10 --seed 0)
python -u run_plm.py $PLMR --dataset charades-vneg-plmpilot-ground-rarft --task ground --prompt rarft \
    --anno $TR_DATA/items/vneg_anno.json --video_map $TR_DATA/items/vneg_map.json --sample 10 --seed 0 $CHV $HUB
python -u run_plm.py $PLMR --dataset charades-vneg-plmpilot-ground-plain --task ground --prompt plain \
    --anno $TR_DATA/items/vneg_anno.json --video_map $TR_DATA/items/vneg_map.json --sample 10 --seed 0 $CHV $HUB
python -u run_plm.py $PLMR --dataset charades-vneg-plmpilot-yesno --task yes_no \
    --items $TR_DATA/items/cx_dev_flip.json --sample 10 --seed 0 $CHV $HUB

# stream "tflip": four Qwen2.5-VL models with RA-RFT's prompt, then Qwen3-VL with the short prompt
python -u run_rarft.py --model_path $MODELS/Qwen2.5-VL-7B-Instruct --model_tag Qwen2.5-VL-7B-Instruct --model_revision cc594898137f460bfe9f0759e9844b3ce807cfb5 --dataset tflip $TFLIP $CHV $HUB
python -u run_rarft.py --model_path $MODELS/Time-R1-7B --model_tag Time-R1-7B --model_revision 9cdff40f6253b306e7dc59af12ba1701ebce479a --dataset tflip $TFLIP $CHV $HUB
python -u run_rarft.py --model_path $MODELS/RA-RFT-Qwen2.5-VL-7B --model_tag RA-RFT-Qwen2.5-VL-7B --model_revision f2fe32d61812a33cae40ae7f0b9985e6a78431c1 --dataset tflip $TFLIP $CHV $HUB
python -u run_rarft.py --model_path $MODELS/ArrowGEV-7B --model_tag ArrowGEV-7B --model_revision 286dbead2b1290c41b82444cde95284b25848666 --dataset tflip $TFLIP $CHV $HUB
python -u run_rarft.py --model_path $MODELS/Qwen3-VL-8B-Instruct --model_tag Qwen3-VL-8B-Instruct --model_revision 0c351dd01ed87e9c1b53cbc748cba10e6187ff3b --dataset tflip-shortprompt $TFLIP --prompt plain $CHV $HUB

# stream "shuffle": for each model, own and opposite-action videos, then random and same_object videos
for M in "ArrowGEV-7B 286dbead2b1290c41b82444cde95284b25848666" "Time-R1-7B 9cdff40f6253b306e7dc59af12ba1701ebce479a" \
         "RA-RFT-Qwen2.5-VL-7B f2fe32d61812a33cae40ae7f0b9985e6a78431c1" "Qwen3-VL-8B-Instruct 0c351dd01ed87e9c1b53cbc748cba10e6187ff3b"; do
  set -- $M
  python -u run_dircheck.py --model_path $MODELS/$1 --model_tag $1 --model_revision $2 --dataset charades-heldout-yesno-shuf \
      --items $TR_DATA/items/cx_heldout_flip.json --question yes_no --shuffle_frames $CHV $HUB
  python -u run_dircheck.py --model_path $MODELS/$1 --model_tag $1 --model_revision $2 --dataset charades-heldout-other-yesno-shuf \
      --items $TR_DATA/items/cx_heldout_flip_other.json --question yes_no --shuffle_frames $CHV $HUB
done
```

Expected rows: 20, 20, 20; 627 per grounder; then 590 and 792 per model. The PerceptionLM grounding runs leave `--difficulties` at its default (`pos reverse`). The smoke cell ran the base and Qwen3-VL on 8 edited sentences, ArrowGEV's shuffled yes/no on 8 items, and PerceptionLM's `plain` and yes/no runs on 1 query (`--sample 1 --seed 0`).

**Analysis (CPU).** It needs scikit-learn and numpy; the notebook does not pin their versions. `$OUT/runs` must also hold earlier rows: the grounders' held-out and development grounding runs, and their forward and reversed held-out yes/no runs.

```bash
python -X utf8 pilot/gpu/analyze_c3c.py $OUT/runs $TR_DATA/build/heldout $TR_DATA/build/dev $TR_DATA/items/c3c \
    <hi_vtg_train.json> $OUT/c3c_summary.json
```

`hi_vtg_train.json` holds RA-RFT's training queries, fetched at commit `d789eaaab80f0de954bc3be080916f7b27e031cf` (log, SHA-256 `46d1e5b8...`). [CHECK] Its path in the repository is not in what I read. `dataset/anno/hi_vtg_train.json`, beside `hi_vtg_charades.json`, is my guess.

---

## 3. PerceptionLM-8B in its own answer format (`plm_notebook.py`)

**What it measured.** Whether PerceptionLM-8B declines when it is asked in its own frame-number format (prompt `plm`). Then, on the held-out set, its grounding declines per kind of video and its yes/no forwards and with the frames reversed.

**Environment.** The shared venv plus `timm==1.0.20`.

**Data and models downloaded.** TimeLens-Bench at `5fc78c4b401b2dadf7a3a4355d51d566ff28e0c9`; `facebook/Perception-LM-8B` at `969497c228e880aacb82693813f3169330bec9c8`. No third-party code. Code hashes checked: `run_plm.py` `85283318...` (older than the release tree; [CHECK] as in section 2), `analyze_plm.py` `fafb312a...` (equal to the release tree), `run_env.py` and `decline_rule.py` as above.

**Item files and their builders.**
- `vneg_anno.json`, `vneg_map.json`, `cx_dev_flip.json`, `heldout_vneg_anno.json`, `heldout_vneg_map.json`, `cx_heldout_flip.json`, `cx_heldout_flip_other.json`: shared builders.
- `plm2/plm_gate_queries.json` (`e9c45dd1...`): development queries 13, 90, 176, 203, 274, 341, 374, 396, 406 and 435, drawn from 406 eligible queries with seed 20261115 (log). [CHECK] No builder script was kept for this file in `pilot/`. The release should ship the file itself or the code that drew it.

**Runner commands, in the notebook's order** (from `pilot/gpu/`):

```bash
cd pilot/gpu
PLMR="--model_path $MODELS/Perception-LM-8B --model_tag Perception-LM-8B --model_revision 969497c228e880aacb82693813f3169330bec9c8"
Q=$TR_DATA/items/plm2/plm_gate_queries.json

# the gate (20 grounding items, 20 yes/no items)
python -u run_plm.py $PLMR --dataset charades-vneg-plmgate2-ground-plm --task ground --prompt plm --max_new_tokens 32 \
    --anno $TR_DATA/items/vneg_anno.json --video_map $TR_DATA/items/vneg_map.json --difficulties pos reverse --queries $Q $CHV $HUB
python -u run_plm.py $PLMR --dataset charades-vneg-plmgate2-yesno --task yes_no --items $TR_DATA/items/cx_dev_flip.json --queries $Q $CHV $HUB

# the notebook decides the gate here, without printing any held-out number
python pilot/gpu/analyze_plm.py $OUT/runs $TR_DATA/items/heldout $Q $OUT/plm2_gate_summary.json gate-only

# only if "gate" -> "passed" is true in that file: held-out runs
python -u run_plm.py $PLMR --dataset charades-heldout-plm --task ground --prompt plm --max_new_tokens 32 \
    --anno $TR_DATA/items/heldout_vneg_anno.json --video_map $TR_DATA/items/heldout_vneg_map.json \
    --difficulties pos random same_object reverse $CHV $HUB
python -u run_plm.py $PLMR --dataset charades-heldout-yesno           --task yes_no --items $TR_DATA/items/cx_heldout_flip.json $CHV $HUB
python -u run_plm.py $PLMR --dataset charades-heldout-yesno-bwd       --task yes_no --items $TR_DATA/items/cx_heldout_flip.json --reverse_frames $CHV $HUB
python -u run_plm.py $PLMR --dataset charades-heldout-other-yesno     --task yes_no --items $TR_DATA/items/cx_heldout_flip_other.json $CHV $HUB
python -u run_plm.py $PLMR --dataset charades-heldout-other-yesno-bwd --task yes_no --items $TR_DATA/items/cx_heldout_flip_other.json --reverse_frames $CHV $HUB
```

Expected rows: 20, 20, then 1,551, 590, 590, 792 and 792. The notebook passed `$TR_DATA/items/heldout` (a folder that did not exist) as the held-out folder in gate-only mode. I take that to mean the gate-only branch never reads it (INFERRED). The smoke cell ran one query (`--sample 1 --seed 0`) for the grounding and for both yes/no directions.

**Analysis (CPU).** It needs the standard library only.

```bash
python -X utf8 pilot/gpu/analyze_plm.py $OUT/runs $TR_DATA/build/heldout $TR_DATA/items/plm2/plm_gate_queries.json $OUT/plm2_summary.json
```

---

## 4. PerceptionLM-8B: prompt chosen on development, then the test set (`plm3_notebook.py`)

**What it measured.** Three prompts were compared on 60 development queries, and the logged rule picked one. That prompt then ran on all 1,551 test-set items. Development grounding and the yes/no forwards and reversed ran on 900 development items, to freeze the reversal contrast's threshold.

**Environment.** The shared venv plus `timm==1.0.20`.

**Data and models downloaded.** TimeLens-Bench at `5fc78c4b401b2dadf7a3a4355d51d566ff28e0c9`; `facebook/Perception-LM-8B` at `969497c228e880aacb82693813f3169330bec9c8`. Code hashes checked: `run_plm.py` `b4c063fa...` ([CHECK] older than the release tree), `analyze_plm2.py` `c48fc053...` (equal to the release tree), `run_env.py` and `decline_rule.py` as above.

**Item files and their builders.**
- `vneg_anno.json`, `vneg_map.json`, `vneg_meta.json`, `cx_dev_flip.json`, `heldout_vneg_anno.json`, `heldout_vneg_map.json`: shared builders. `vneg_meta.json` sits beside the other two so that `$TR_DATA/items/` can serve as the "development folder" for `analyze_plm2.py select`.
- `plm2/plm_select_queries.json` (`83df6497...`): 60 of the 430 development queries outside both gates, seed 20261116 (log). [CHECK] No builder script was kept for this file either.

**Runner commands, in the notebook's order** (from `pilot/gpu/`):

```bash
cd pilot/gpu
PLMR="--model_path $MODELS/Perception-LM-8B --model_tag Perception-LM-8B --model_revision 969497c228e880aacb82693813f3169330bec9c8"
DEV="--anno $TR_DATA/items/vneg_anno.json --video_map $TR_DATA/items/vneg_map.json"

# stage 1: three prompts on 60 development queries (own and random videos, 120 items each)
for P in plm plm_when plm_does; do
  python -u run_plm.py $PLMR --dataset charades-vneg-plmsel-$P --task ground --prompt $P --max_new_tokens 32 $DEV \
      --difficulties pos random --queries $TR_DATA/items/plm2/plm_select_queries.json $CHV $HUB
done
python pilot/gpu/analyze_plm2.py select $OUT/runs $TR_DATA/items $TR_DATA/items/plm2/plm_select_queries.json $OUT/plm3_choice.json

# stage 2, only if plm3_choice.json has "new_run": true; the run chose plm_does
python -u run_plm.py $PLMR --dataset charades-heldout-plm_does --task ground --prompt plm_does --max_new_tokens 32 \
    --anno $TR_DATA/items/heldout_vneg_anno.json --video_map $TR_DATA/items/heldout_vneg_map.json \
    --difficulties pos random same_object reverse $CHV $HUB
# stage 3, always, with "stage3_prompt" from plm3_choice.json (plm_does in the run)
python -u run_plm.py $PLMR --dataset charades-vneg-plmdev-plm_does --task ground --prompt plm_does --max_new_tokens 32 $DEV \
    --difficulties pos reverse $CHV $HUB
python -u run_plm.py $PLMR --dataset charades-vneg-yesno     --task yes_no --items $TR_DATA/items/cx_dev_flip.json $CHV $HUB
python -u run_plm.py $PLMR --dataset charades-vneg-yesno-bwd --task yes_no --items $TR_DATA/items/cx_dev_flip.json --reverse_frames $CHV $HUB
```

Expected rows: 120 per stage-1 prompt, then 1,551, 900, 900 and 900. The smoke cell ran `plm_when` and `plm_does` on one query (`--sample 1 --seed 0`, own and random videos).

**Analysis (CPU).** Standard library only.

```bash
python -X utf8 pilot/gpu/analyze_plm2.py readout $OUT/runs $TR_DATA/build/heldout $TR_DATA/build/dev $OUT/plm3_choice.json $OUT/plm3_summary.json
```

---

## 5. PerceptionLM-8B: runner-up prompt and shuffled frames (`plm4_notebook.py`)

**What it measured.** Two things on the test set. First, PerceptionLM's grounding declines under the runner-up prompt `plm_when`, as a robustness check. Second, its yes/no on shuffled frames, as the control for the reversed-frames contrast.

**Environment.** The shared venv plus `timm==1.0.20`.

**Data and models downloaded.** TimeLens-Bench at `5fc78c4b401b2dadf7a3a4355d51d566ff28e0c9`; `facebook/Perception-LM-8B` at `969497c228e880aacb82693813f3169330bec9c8`. The notebook used two versions of `run_plm.py` side by side: `b4c063fa...` for the grounding run, and `71e963000ed3...` for the shuffled run. The second adds `--shuffle_frames` and is the copy in the release tree. [CHECK] Whether the release copy gives the same grounding output as `b4c063fa...` is something I have not confirmed by a diff. The log says only that the flag was added.

**Item files and their builders.** `heldout_vneg_anno.json`, `heldout_vneg_map.json`, `cx_heldout_flip.json`, `cx_heldout_flip_other.json`: shared builders.

**Runner commands.** The notebook ran the two streams at the same time on one GPU. The shuffled stream ran its two commands one after the other.

```bash
cd pilot/gpu
PLMR="--model_path $MODELS/Perception-LM-8B --model_tag Perception-LM-8B --model_revision 969497c228e880aacb82693813f3169330bec9c8"

# stream "heldout"
python -u run_plm.py $PLMR --dataset charades-heldout-plm_when --task ground --prompt plm_when --max_new_tokens 32 \
    --anno $TR_DATA/items/heldout_vneg_anno.json --video_map $TR_DATA/items/heldout_vneg_map.json \
    --difficulties pos random same_object reverse $CHV $HUB &
# stream "shuffled"
( python -u run_plm.py $PLMR --dataset charades-heldout-yesno-shuf --task yes_no --items $TR_DATA/items/cx_heldout_flip.json --shuffle_frames $CHV $HUB && \
  python -u run_plm.py $PLMR --dataset charades-heldout-other-yesno-shuf --task yes_no --items $TR_DATA/items/cx_heldout_flip_other.json --shuffle_frames $CHV $HUB ) &
wait
```

Expected rows: 1,551, 590 and 792. The smoke cell ran each stream on one query (`--sample 1 --seed 0`) and checked that the shuffled order is a true permutation of the 32 frames.

**Analysis (CPU).** `analyze_plm_shuf.py` needs numpy. Both scripts also need section 3's forward and reversed yes/no rows and section 4's `plm_does` rows in `$OUT/runs`.

```bash
python -X utf8 pilot/gpu/analyze_plm_when.py $OUT/runs $TR_DATA/build/heldout $OUT/plm_when_summary.json
python -X utf8 pilot/gpu/analyze_plm_shuf.py $OUT/runs $TR_DATA/build/heldout
```

---

## 6. RaTSG, a second refusal-trained grounder (`ratsg_notebook.py`)

**What it measured.** First, whether RaTSG's released checkpoint reproduces its own published Charades-RF table. Then how often it flags our development and test items as "event not in this video", per kind of video.

**Environment.** CPU only (`CUDA_VISIBLE_DEVICES=""`). A venv with `--system-site-packages`, plus `nltk==3.10.4`. torch and numpy came from the host, and the notebook does not state their versions. The runner records in its manifest any stand-ins it installs for the authors' training-only imports (transformers' AdamW and scheduler, timm's `trunc_normal_`).

**Data, code and checkpoint downloaded.**
- RaTSG's code: github.com/HuiGuanLab/RaTSG at commit `ab7360ee01c7c279a32d57c6726cafa19ee84585`, fetched as `https://codeload.github.com/HuiGuanLab/RaTSG/zip/ab7360ee01c7c279a32d57c6726cafa19ee84585` and unpacked to `RaTSG-<commit>/`. Seven files are checked by SHA-256: `main.py` `843c0b4f4c4cfea1482c9f6517dc979bb938689d254759aaa6a2b255717ebd7e`, `model/model.py` `35198e1c3ed29b012ff14128cbce43019a72201eb23c9fb20806e830df8f5dcb`, `model/model_components.py` `7ea65bbadea9722758dc236b1ffbb2042f67871731be26d000a122bfeb889c82`, `util/data_gen_light.py` `fe9765d7515128c12c189c5a9f9d1c7719ee5c075aca3588b01ea72080f67f94`, `util/data_loader_light_t7.py` `ca2a979f08f086cb1ace5e9f33e77043dce50328ac67566613b4ca944fe74b4b`, `util/data_util.py` `a841d977d78b2993a77d0a8814d7d761378474a650a8344032c32f6d9168ee45` and `util/runner_utils_light_t7.py` `45c0b6c72cce103c09e44ed6d4554b1c4dd2818a928966f6aa0069c4a97491fd`.
- The authors' files, pinned by SHA-256: `RaTSG_35696.t7` `6fd21450602a1837f1d1e2c5b42889677ed54f1d308898016769cdc5d06645f4`, `configs.json` `5f03bb90e0af40e0e145babfc5910bf6d45f36fdd3ce23eb5dd9a5482374b3e4` and `charades_RF_i3d_128.pkl` `800db1b09446ff80967e1311b6e9284cc08cc0a084c66d9c99db61bd2582fc37` (all three from the authors' Drive folder), plus their `charades.json` `42de4feae0ae2705d847776393637edafce6d8d47cfbf9ed19b8cd182d370155`. [CHECK] The Drive folder's link is not in what I read. Nor could I confirm whether `charades.json` comes from the GitHub tree (`data/dataset/charades_RF/charades.json`, per the runner's help text) or from the Drive folder.
- I3D features: the authors' Mega folder file `charades.rar`, 1,482,288,398 bytes, 6,672 feature files, SHA-256 starting `078710fb`. The run read a subset: `i3d_needed.tar` (`e647e8c3990bd27b77e9f007042f5c2f9fa0a177de883a7b823df15a50c0cb2e`), which holds the 1,283 `.npy` files our sets and their test set need under `i3d/`. It came with `i3d_needed_files.json` (`d4134d1b65c159d5b9858d58ea1cdeaf23097b83bb57a075ea21b1e1361bab6d`), which lists each file's SHA-256 under the key `files`. The notebook checks every extracted file against that list. [CHECK] I found no script that cuts the subset from the rar. With the full rar unpacked into `i3d/`, the runner should need only the listed files (INFERRED).
- nltk's tokenizer data: `punkt_tab.zip` (`a9c328c925fbacd8abccb99d360967a175b81583edee67a06e2c1f7639e76230`), unzipped into `nltk_data/`. [CHECK] Its download source is not stated in what I read.
- Code hashes checked: `run_ratsg.py` `0fc90fa0...` and `analyze_ratsg.py` `67d4fc57...`, both equal to the release tree.

**Item files and their builders.** `vneg_anno.json`, `vneg_map.json`, `heldout_vneg_anno.json` and `heldout_vneg_map.json`, from the shared builders.

**Runner commands, in the notebook's order.** This group has no smoke cell.

```bash
R=$TR_DATA/ratsg
COMMON="--code_dir $R/RaTSG-ab7360ee01c7c279a32d57c6726cafa19ee84585 --ckpt $R/RaTSG_35696.t7 --configs $R/configs.json \
  --data_pkl $R/charades_RF_i3d_128.pkl --features $R/i3d --charades_json $R/charades.json --nltk_data $R/nltk_data"
mkdir -p $OUT/ratsg
CUDA_VISIBLE_DEVICES="" python pilot/gpu/run_ratsg.py $COMMON --mode replicate --out $OUT/ratsg/ratsg-replicate.json
CUDA_VISIBLE_DEVICES="" python pilot/gpu/run_ratsg.py $COMMON --mode ours --anno $TR_DATA/items/vneg_anno.json \
    --video_map $TR_DATA/items/vneg_map.json --out $OUT/ratsg/charades-vneg.jsonl
CUDA_VISIBLE_DEVICES="" python pilot/gpu/run_ratsg.py $COMMON --mode ours --anno $TR_DATA/items/heldout_vneg_anno.json \
    --video_map $TR_DATA/items/heldout_vneg_map.json --out $OUT/ratsg/charades-heldout.jsonl
```

`run_ratsg.py` has no `--hf_repo`. The notebook uploaded the four output files to its dataset afterwards; a reproduction can skip that step.

**Analysis.** The notebook ran it right after the three commands. Standard library only.

```bash
python pilot/gpu/analyze_ratsg.py $OUT/ratsg/charades-vneg.jsonl $OUT/ratsg/charades-heldout.jsonl \
    $OUT/ratsg/ratsg-replicate.json $OUT/ratsg/ratsg_summary.json
```

---

## Open [CHECK] items in this part

1. Which original Charades-Ego rows (ArrowGEV's or Qwen3-VL's) went into `build_rerun_keys.py`.
2. The C3b viewing inputs (`flagged43_viewing.json`, the spot-check key and the answers file) and whether the release ships them.
3. RA-RFT's `hi_vtg_train.json` path at `d789eaa`.
4. No builder found for `plm_gate_queries.json` (seed 20261115) or `plm_select_queries.json` (seed 20261116).
5. `run_plm.py`: the runs used four versions (`b2407fbb`, `85283318`, `b4c063fa`, `71e96300`), and the release ships the last. Not diffed.
6. RaTSG: the Drive link, the source of `charades.json` and `punkt_tab.zip`, and the script that cut `i3d_needed.tar` from `charades.rar`.

