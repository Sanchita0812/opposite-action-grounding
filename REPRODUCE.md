# Reproducing the experiments

This file covers what every experiment shares: hardware, packages, data, models and the order of the steps. The exact
commands for each experiment are in `docs/reproduce/`:

| Part | Experiments |
|---|---|
| `docs/reproduce/1_pilot_rounds.md` | pilot rounds 1 to 8 on the development set (October) |
| `docs/reproduce/2_flip_and_tai.md` | the reversal (frame-flip) score on development and held-out data, the TAI baseline, the TAI replication on TempCompass |
| `docs/reproduce/3_ego_groupb_c3.md` | Charades-Ego, TAI and the decline family on Charades-Ego (Group B), the Molmo2 pilot, timing, Group C3 (Qwen3-VL short prompt, the untrained base model) |
| `docs/reproduce/4_c3b_c3c_plm_ratsg.md` | Group C3b (base model on held-out and HI-Charades, same-batch reruns), Group C3c (edited sentences, shuffled frames), PerceptionLM-8B, RaTSG |

The runs were driven by notebooks, which are not part of this repository; the parts write out every command those
notebooks ran, with each flag, and "the notebook" in them means that driver. The parts were written from the run records. Where a step's input was not recorded, they say so in a line marked
`[CHECK]`; the last section of this file collects what is still open.

## Code layout

| Folder | What is in it | Where it ran |
|---|---|---|
| `pilot/` | item builders (`build_*.py`, `make_*.py`), label audits, viewing-study sampling and scoring | CPU |
| `pilot/gpu/` | the runners (`run_*.py`), TAI hooks (`tai_hooks.py`), the decline rule (`decline_rule.py`), the environment record (`run_env.py`) and one `analyze_*.py` per experiment | runners on one GPU, analyses on CPU |
| `pilot/posthoc/<date>/` | exploratory analyses run after a readout; see `pilot/posthoc/README.md` | CPU |
| `pilot/figures/` | the data behind the paper's figures (`make_fig_data.py`) and the example strips | CPU |
| `pilot/paper/paper_numbers.py` | the numbers quoted in the paper text | CPU |
| `pilot/viewing_kit/` | the page people used to view videos and answer, and its instructions | browser |

Every analysis was fixed in a log entry before the rows it reads existed, then run once. Post hoc scripts are labelled
as such and live apart.

## Hardware and packages

All GPU rows come from one kind of host: Linux, Python 3.13.11, one NVIDIA RTX PRO 6000 Blackwell (96 GB), torch
2.11.0+cu130 and torchvision 0.26.0 supplied by the host image. Each run builds a virtual environment that sees those
packages and adds only what is missing:

```bash
python -m venv --system-site-packages venv
venv/bin/python -m pip install -q --no-cache-dir transformers==4.57.1 accelerate==1.6.0 \
    qwen-vl-utils==0.0.14 decord einops psutil==7.0.0
# PerceptionLM-8B also needs timm==1.0.20
```

`decord` and `einops` were not pinned; the recorded `pip freeze` shows decord 0.6.0 and einops 0.8.2. Attention is SDPA
throughout. Every runner writes a manifest beside its rows with the model revision, the SHA-256 of the code and the
item list, Python, torch, CUDA, cuDNN, the GPU, its driver and the SHA-256 of `pip freeze` (the freeze itself is saved
beside it).

The CPU side needs Python 3.13 or later with numpy and scikit-learn (round 1's text-only baseline and C3c's text
classifier); everything else uses the standard library.

## Environment variables and folders

| Name | Meaning |
|---|---|
| `TR_DATA` | data root: label files, built item lists, downloaded rows. Read by several CPU scripts. |
| `TR_ROOT` | the GPU run folder. The runners take their default paths from it: `$TR_ROOT/TimeLens/data/TimeLens-Bench/videos/charades`, `$TR_ROOT/rarft/hi_vtg_charades.json`, `$TR_ROOT/runs` and `$TR_ROOT/logs/rarft_commit.txt`. Every flag can still be passed explicitly. |
| `HF_TOKEN` | a Hugging Face token with write access. The runners push their rows to the dataset named by `--hf_repo` every 180 s and resume from it after an interruption, so `--hf_repo` is required. |
| `MODELS`, `OUT` | used in the commands of `docs/reproduce/`: model folders and the output folder |

`run_rarft.py` and `run_grounding.py` copy a third-party commit into each manifest from a small file you write once:

```bash
mkdir -p $TR_ROOT/logs
echo d789eaaab80f0de954bc3be080916f7b27e031cf > $TR_ROOT/logs/rarft_commit.txt     # RA-RFT
echo 5d2110fb3faf74f4b0fc5957cd7ab73bea4763dc > $TR_ROOT/logs/timelens_commit.txt  # TimeLens (round 1 only)
```

The output folder must end in a folder named `runs`: on resume a runner downloads `runs/<model>/<run>.jsonl` into the
folder above it and checks that the file landed where it expects.

## Data

| Data | Source and version | Check |
|---|---|---|
| Charades videos and the cleaned Charades-STA annotation | `TencentARC/TimeLens-Bench` (Hugging Face dataset), revision `5fc78c4b401b2dadf7a3a4355d51d566ff28e0c9`, files `charades-timelens.json` and `video_shards/charades/charades_shard_01.tar.gz` | shard 6,539,500,646 bytes; its SHA-256 equals the Hub's own LFS fingerprint (`0e23434f...`) |
| Charades labels (`Charades_v1_train.csv`, `Charades_v1_test.csv`, class, mapping, object and verb lists) | `Charades.zip` from the Charades project (Allen Institute for AI) | SHA-256 `c616913ef79c2ddde06d9c562eae57bb8901d459d7568a0d27bf09cbf33ae866` |
| Charades-Ego labels | `https://ai2-public-datasets.s3-us-west-2.amazonaws.com/charades/CharadesEgo.zip` | SHA-256 `ee54787f666a0b2dddee4863b53388385544e2095653760ee82e7ae5b3e7e66e`, 2,436,008 bytes |
| Charades-Ego videos | `https://ai2-public-datasets.s3-us-west-2.amazonaws.com/charades/CharadesEgo_v1_480.tar` | SHA-256 `3df448ab1a004bb48fe8f188e0738f5cbb73f04e24217a655b6b0390784b1110` |
| Charades-STA train sentences | `microsoft/VideoX` at `1744b2159c3d11694f94dab4fcde8660c685e79a`, `2D-TAN/data/Charades-STA/charades_sta_train.txt` | 12,408 lines |
| HI-Charades and RA-RFT's frame sampler | `JINSUBY/RA-RFT` at `d789eaaab80f0de954bc3be080916f7b27e031cf`: `dataset/anno/hi_vtg_charades.json`, `src/utils/vision_process.py` (placed in `pilot/gpu/`) | |
| TempCompass (TAI replication only) | see `docs/reproduce/2_flip_and_tai.md` section 5 | hashes given there |
| RaTSG checkpoint and features | the authors' release, code at `HuiGuanLab/RaTSG` commit `ab7360ee`; see `docs/reproduce/4_c3b_c3c_plm_ratsg.md` section 6 | hashes given there |

The TimeLens-Bench revision last changed on 19 Dec 2025, before any run, so the October rounds that did not pin it
read the same files.

Several builders take a list of the videos in the TimeLens shard (one `.mp4` name per line; the builders keep only the
lines ending in `.mp4`). Our list holds the 1,313 names of the shard, sorted:

```bash
tar -tzf charades_shard_01.tar.gz | grep '\.mp4$' | xargs -n1 basename | sort > $TR_DATA/timelens_charades_videos.txt
```

## Models

`hf download <repository> --revision <revision> --local-dir $MODELS/<tag>`. Keep "qwen3" in the Qwen3-VL folder name:
`run_dircheck.py` picks the Qwen3 frame loader from the model path.

| Tag | Repository | Revision |
|---|---|---|
| Qwen2.5-VL-7B-Instruct | `Qwen/Qwen2.5-VL-7B-Instruct` | `cc594898137f460bfe9f0759e9844b3ce807cfb5` |
| Time-R1-7B | `Boshenxx/Time-R1-7B` | `9cdff40f6253b306e7dc59af12ba1701ebce479a` |
| RA-RFT-Qwen2.5-VL-7B | `nuetee/RA-RFT-Qwen2.5-VL-7B` | `f2fe32d61812a33cae40ae7f0b9985e6a78431c1` |
| ArrowGEV-7B | `ParadiseYu/ArrowGEV-7B` | `286dbead2b1290c41b82444cde95284b25848666` |
| Qwen3-VL-8B-Instruct | `Qwen/Qwen3-VL-8B-Instruct` | `0c351dd01ed87e9c1b53cbc748cba10e6187ff3b` |
| Perception-LM-8B | `facebook/Perception-LM-8B` | `969497c228e880aacb82693813f3169330bec9c8` |
| Molmo2-O-7B (pilot only) | `allenai/Molmo2-O-7B` | `784410650d12be9bc086118fdefa32d2c3bced86` |
| TimeLens-8B (round 1 only) | `TencentARC/TimeLens-8B` | `5557f14bfad6b17379d9cfd68b90aaabdbd7d1a9` |

Models ran one after another on the GPU, or at most three small streams side by side as each part states.

## Order of the steps

1. **Build the item lists on a CPU.** The development set (450 queries, 1,685 items) and the held-out test set (450
   queries, 1,551 items, no query shared with development) come from `pilot/build_vneg_pairs.py` with seed and rules
   fixed in the code. The yes/no lists come from `build_contrast_items.py`, `build_flip_other_items.py` and
   `build_tai_profile_items.py`; Charades-Ego from `build_ego_items.py`; the edited sentences from
   `build_text_flip_items.py`. Each part gives the command and the SHA-256 the runs checked; rebuilding should give the
   same bytes.
2. **Run the models on the GPU** with the commands of each part. Every run first does a short smoke test on a few
   items (described in each part, not needed for the numbers).
3. **Analyse on a CPU** with the part's `analyze_*.py`. Thresholds are fixed on the development rows and read from the
   development summary when the held-out rows are scored.
4. **Paper numbers and figures.** `pilot/paper/paper_numbers.py <pilot/gpu> <runs> <development folder> <held-out
   folder>` prints the numbers the text quotes. `pilot/figures/make_fig_data.py <pilot/gpu> <runs> <held-out folder>
   <RaTSG runs> <out folder> <c3b_summary.json> <c3c_summary.json> [<PerceptionLM runs>]` writes the flag rates,
   intervals and curves the figures draw. `make_example.py` cuts the example frames from a spec file
   (`pilot/figures/spec_*.json`); `pick_examples.py` lists candidate queries and `stream_videos.py` pulls their videos
   out of the shard.

The 14 same-object items whose target is "holding" an object the shown video handles are dropped from every held-out
readout (listed in the analyses as `HOLDING`).

## The viewing study

People watched a sample of the benchmark's videos to check the labels. `pilot/build_viewing_sample.py` draws the
items (seed 41103) and gives each to two of three viewers; `build_viewing_kit.py` packs one folder per viewer with
`pilot/viewing_kit/viewer.html` and `instructions.md`; `analyze_viewing.py` and `analyze_viewing_models.py` score the
answers. Passing the names `viewer1,viewer2,viewer3` reproduces our assignment, which depends only on their sorted
order. The viewers' answer files are not part of this repository.

## Still open

- Round 1 test A: `--num_workers` for TimeLens-8B and Qwen3-VL-8B was not recorded (it affects loading only).
- The human viewing files of the October rounds (`flagged43_viewing.json`, `vneg_view_cases.json`,
  `vneg_view2_cases.json` and their verdicts) have no builder; they record what people saw.
- `run_plm.py` ran in four versions (SHA-256 starting `b2407fbb`, `85283318`, `b4c063fa`, `71e96300`); this repository
  ships the last. Each run's manifest holds the hash of the version that wrote it.
- The PerceptionLM gate and prompt-selection query lists (`plm_gate_queries.json`, `plm_select_queries.json`) were
  were drawn with seeds 20261115 and 20261116 by code that was not kept; their hashes are in part 4.
- RaTSG: the subset of the authors' I3D feature archive the run read (`i3d_needed.tar`) was cut by hand from
  `charades.rar`; its file list and hash are in part 4.
- Released code differs from the hashed run copies only in removed host paths and account names (checked by comparing
  syntax trees before release); the run manifests carry the hashes of the copies that ran.
