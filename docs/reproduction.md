# Reproducing the Charades experiments

## Build the benchmark on CPU

From the repository root, run this command with Python 3.12 or later. The first run downloads about 4.1 MB of annotations. It uses the standard library and requires no video files, model weights, or credentials.

```bash
python scripts/build_splits.py --output build
```

The script checks the SHA-256 of the Charades label archive and the pinned Charades-TimeLens annotation. The latter lists all 1,313 video IDs needed by the original builder. It uses those IDs as the video manifest, runs the builder first for development and then for held-out with the development exclusions, and verifies the output files. A second run reuses the downloads in `build/inputs/`. [Original builder](../legacy/pilot/build_vneg_pairs.py) · [TimeLens-Bench revision](https://huggingface.co/datasets/TencentARC/TimeLens-Bench/tree/5fc78c4b401b2dadf7a3a4355d51d566ff28e0c9) · [Charades annotation archive](https://ai2-public-datasets.s3-us-west-2.amazonaws.com/charades/Charades.zip)

| Split | Query instances | Original | Unrelated | Same object | Opposite action | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Development | 450 | 450 | 450 | 335 | 450 | 1,685 |
| Held-out, constructed | 450 | 450 | 450 | 356 | 295 | 1,551 |
| Held-out, scored | 450 | 450 | 450 | 342 | 295 | 1,537 |

The scored split omits 14 cases in which handling an object implies holding it. The files in `build/heldout/` retain those items under their original keys. The scorer applies the exclusion. The 295 held-out queries with an opposite-action example also have an unrelated example, allowing a paired comparison. [Evaluation instructions](../evaluation/)

A query instance is identified by its original video, sentence and time span. Development and held-out share zero such instances and zero sentence–shown-video pairs. They share 34 exact sentence strings used on different videos. Of the 890 distinct videos in the scored held-out set, 604 also appear in development.

### Read the files

These four files appear in both `build/dev/` and `build/heldout/`.

| File | Contents |
| --- | --- |
| `vneg_anno.json` | An ordered list of queries with original video, sentence, ground-truth span, duration and available conditions in `GRPO` |
| `vneg_map.json` | Item key to filename of the video shown to the model |
| `vneg_meta.json` | Item key to condition (`pos`, `random`, `same_object`, `reverse`), target action and scene metadata |
| `vneg_view.json` | A sample of candidates for manual inspection |

For item `i:j`, the query is `vneg_anno[i]["query_text"]`, the condition is entry `j` in that record's `GRPO` list, and `vneg_map["i:j"]` names the video to show. Using the original video from the annotation for every item would invalidate the three negative conditions.

The two complete SHA-256 values in the archived held-out run record match the rebuilt files byte for byte. The development annotations, map and metadata match the eight-character prefixes in the development records. The build script records the full hashes of all eight rebuilt JSON files and writes them with the original CRLF line endings on every platform. [Held-out checksums](../legacy/docs/reproduce/2_flip_and_tai.md) · [Development checksum prefixes](../legacy/docs/reproduce/4_c3b_c3c_plm_ratsg.md)

## Run a grounder on the videos

The original Qwen-family experiments used Linux, Python 3.13.11, PyTorch 2.11.0 with CUDA 13.0, Transformers 4.57.1 and one 96 GB NVIDIA RTX PRO 6000 Blackwell. The setup guide records exact model revisions, the pinned frame sampler and the video shard. The archived GPU runners use a writable Hugging Face dataset to save and resume runs. Set `TR_ROOT` to the run directory, set `HF_TOKEN` for that dataset, and use an output directory ending in `runs`. Run commands that start with `pilot/` from inside `legacy/`. [Environment, models and data](../legacy/REPRODUCE.md)

| Paper result | How to rerun it |
| --- | --- |
| Table 1, grounding flags | Run the held-out grounding commands with `vneg_anno.json` and `vneg_map.json`. Qwen3-VL has separate two-sentence and RA-RFT prompt rows. PerceptionLM uses its selected development prompt. RaTSG runs on released I3D features. [Grounding commands](../legacy/docs/reproduce/2_flip_and_tai.md) · [Qwen3 short prompt](../legacy/docs/reproduce/3_ego_groupb_c3.md) · [Base, PerceptionLM and RaTSG](../legacy/docs/reproduce/4_c3b_c3c_plm_ratsg.md) |
| Refusal-training comparison | Evaluate the base and RA-RFT with the same inputs, then compare their flag rates for HI-Charades, rule-made edits and the real-video conditions. [Groups C3b and C3c](../legacy/docs/reproduce/4_c3b_c3c_plm_ratsg.md) |
| Table 2, reversed frames | Build the paired yes/no items, run the reader forwards and backwards, fit the threshold on development, then apply it to held-out rows. [Reversal experiments](../legacy/docs/reproduce/2_flip_and_tai.md) · [PerceptionLM experiments](../legacy/docs/reproduce/4_c3b_c3c_plm_ratsg.md) |

The released score data support a smaller offline check of four Table 2 AUROCs. Regenerating model predictions requires the external datasets and checkpoints. The archive records some unavailable inputs, including individual human verdicts and two PerceptionLM prompt-selection lists. [Offline results](../results/) · [Availability by experiment](../legacy/REPRODUCE.md#still-open)
