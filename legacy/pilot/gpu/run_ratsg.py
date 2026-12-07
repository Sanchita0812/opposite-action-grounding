import argparse
import hashlib
import importlib
import json
import platform
import sys
import types
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

parser = argparse.ArgumentParser()
parser.add_argument("--code_dir", required=True, help="RaTSG checkout at the pinned commit")
parser.add_argument("--ckpt", required=True)
parser.add_argument("--configs", required=True)
parser.add_argument("--data_pkl", required=True, help="their processed charades_RF_i3d_128.pkl")
parser.add_argument("--features", required=True, help="folder of <video>.npy I3D features")
parser.add_argument("--charades_json", required=True, help="their data/dataset/charades_RF/charades.json")
parser.add_argument("--nltk_data", required=True)
parser.add_argument("--mode", choices=["replicate", "ours"], required=True)
parser.add_argument("--anno", help="vneg_anno.json (mode ours)")
parser.add_argument("--video_map", help="vneg_map.json (mode ours)")
parser.add_argument("--limit", type=int, default=0)
parser.add_argument("--out", required=True, help=".jsonl for mode ours, .json for mode replicate")
args = parser.parse_args()

COMMIT = "ab7360ee01c7c279a32d57c6726cafa19ee84585"
PINNED = {"ckpt": "6fd21450602a1837f1d1e2c5b42889677ed54f1d308898016769cdc5d06645f4",
          "configs": "5f03bb90e0af40e0e145babfc5910bf6d45f36fdd3ce23eb5dd9a5482374b3e4",
          "data_pkl": "800db1b09446ff80967e1311b6e9284cc08cc0a084c66d9c99db61bd2582fc37"}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


for name, want in PINNED.items():
    got = sha256(getattr(args, name))
    assert got == want, f"{name} {getattr(args, name)} has sha256 {got}, pinned {want}"

# Their model module imports two training-only names from transformers and timm's trunc_normal_ (used at init, and
# every weight is then overwritten by the strict checkpoint load). Stand-ins are installed only where the import fails,
# and recorded in the manifest.
shims = []
try:
    from transformers import AdamW, get_linear_schedule_with_warmup  # noqa: F401
except ImportError:
    def _training_only(*a, **k):
        raise RuntimeError("training-only function called at inference")
    stub = sys.modules.get("transformers") or types.ModuleType("transformers")
    stub.AdamW, stub.get_linear_schedule_with_warmup = _training_only, _training_only
    sys.modules["transformers"] = stub
    shims.append("transformers.AdamW and get_linear_schedule_with_warmup (training only)")
try:
    from timm.models.layers import trunc_normal_  # noqa: F401
except ImportError:
    timm, models, layers = (types.ModuleType(n) for n in ("timm", "timm.models", "timm.models.layers"))
    layers.trunc_normal_ = torch.nn.init.trunc_normal_
    timm.models, models.layers = models, layers
    sys.modules.update({"timm": timm, "timm.models": models, "timm.models.layers": layers})
    shims.append("timm.models.layers.trunc_normal_ = torch.nn.init.trunc_normal_ (init only)")

sys.path.insert(0, args.code_dir)
RaTSG = importlib.import_module("model.model").RaTSG
runner = importlib.import_module("util.runner_utils_light_t7")
data_util = importlib.import_module("util.data_util")
loader = importlib.import_module("util.data_loader_light_t7")

import nltk  # noqa: E402
nltk.data.path.insert(0, args.nltk_data)
from nltk.tokenize import word_tokenize  # noqa: E402

ALLOWED = {("numpy.core.multiarray", "_reconstruct"), ("numpy", "ndarray"), ("numpy", "dtype")}


class NumpyOnly(__import__("pickle").Unpickler):
    def find_class(self, module, name):
        if (module, name) not in ALLOWED:
            raise __import__("pickle").UnpicklingError(f"blocked {module}.{name}")
        try:
            return getattr(importlib.import_module(module), name)
        except ModuleNotFoundError:
            return getattr(importlib.import_module(module.replace("numpy.core", "numpy._core")), name)


with open(args.data_pkl, "rb") as f:
    dataset = NumpyOnly(f).load()
configs = argparse.Namespace(**json.loads(Path(args.configs).read_text(encoding="utf-8")))
assert configs.word_size == dataset["n_words"] and configs.char_size == dataset["n_chars"]
torch.set_num_threads(min(6, torch.get_num_threads()))
model = RaTSG(configs=configs, word_vectors=dataset["word_vector"])
state = torch.load(args.ckpt, map_location="cpu", weights_only=True)
model.load_state_dict(state, strict=True)
model.eval()
print(f"RaTSG loaded: {sum(p.numel() for p in model.parameters())} parameters, threshold {configs.threshold}, "
      f"{configs.max_pos_len} positions; shims: {shims or 'none'}", flush=True)


def features_for(vids):
    feats = {}
    for vid in sorted(vids):
        raw = np.load(Path(args.features) / f"{vid}.npy")
        assert raw.ndim == 2 and raw.shape[1] == configs.video_feature_dim, (vid, raw.shape)
        feats[vid] = data_util.visual_feature_sampling(raw, max_num_clips=configs.max_pos_len)
    print(f"{len(feats)} videos' features loaded", flush=True)
    return feats


manifest = {"model": "RaTSG (Dong et al., NeurIPS 2024), released Charades-RF checkpoint", "code_commit": COMMIT,
            "ckpt": Path(args.ckpt).name, **{f"{k}_sha256": v for k, v in PINNED.items()},
            "threshold": configs.threshold, "max_pos_len": configs.max_pos_len, "shims": shims, "mode": args.mode,
            "torch": torch.__version__, "numpy": np.__version__, "nltk": nltk.__version__,
            "python": platform.python_version(), "host": platform.node(), "machine": platform.machine(),
            "started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}

if args.mode == "replicate":
    test_set = dataset["test_set"]
    if args.limit:
        test_set = test_set[:args.limit]
    feats = features_for({r["vid"] for r in test_set})
    test_loader = loader.get_test_loader(dataset=test_set, video_features=feats, configs=configs)
    r3, r5, r7, miou, acc, score_str = runner.model_eval(model=model, data_loader=test_loader, device="cpu",
                                                         max_pos_len=configs.max_pos_len, threshold=configs.threshold)
    result = {"n": len(test_set), "Acc": acc, "R1@0.3": r3, "R1@0.5": r5, "R1@0.7": r7, "mIoU": miou,
              "published (Table 1, p8)": {"Acc": 76.85, "R1@0.3": 68.17, "R1@0.5": 61.91, "R1@0.7": 54.19,
                                          "mIoU": 59.93}, "their_score_lines": score_str}
    print(json.dumps({k: v for k, v in result.items() if k != "their_score_lines"}, indent=1), flush=True)
    manifest["finished_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    Path(args.out).write_text(json.dumps({"manifest": manifest, "result": result}, indent=1), encoding="utf-8")
    sys.exit(0)

charades = json.loads(Path(args.charades_json).read_text(encoding="utf-8"))
samples = json.loads(Path(args.anno).read_text(encoding="utf-8"))
shown = json.loads(Path(args.video_map).read_text(encoding="utf-8"))
manifest.update({"anno": args.anno, "anno_sha256": sha256(args.anno), "video_map": args.video_map,
                 "video_map_sha256": sha256(args.video_map)})
word_dict, char_dict = dataset["word_dict"], dataset["char_dict"]
UNK = word_dict["<UNK>"]
items = []
for i, s in enumerate(samples):
    for j, q in enumerate(s["GRPO"]):
        key = f"{i}:{j}"
        vid = Path(shown[key]).stem
        words = word_tokenize(q["q"].strip().lower(), language="english")[:configs.max_desc_len]
        items.append({"key": key, "video": Path(s["video"]).name, "shown": shown[key], "vid": vid, "query": q["q"],
                      "relevant": q["r"], "difficulty": q["difficulty"],
                      "gt_timestamp": s["timestamp"] if q["r"] else None,
                      "duration": float(charades[vid]["duration"]), "words": words,
                      "noanswer": not q["r"], "s_ind": 0, "e_ind": 0,
                      "w_ids": [word_dict.get(w, UNK) for w in words],
                      "c_ids": [[char_dict.get(c, char_dict["<UNK>"]) for c in w] for w in words]})
if args.limit:
    items = items[:args.limit]
assert all(it["vid"] in charades for it in items)
feats = features_for({it["vid"] for it in items})
for it in items:
    it["v_len"] = int(feats[it["vid"]].shape[0])
    it["n_unk"] = sum(w == UNK for w in it["w_ids"])
print(f"{len(items)} items; {sum(it['n_unk'] > 0 for it in items)} with an unknown word", flush=True)

test_loader = loader.get_test_loader(dataset=items, video_features=feats, configs=configs)
rows = {}
with torch.no_grad():
    for records, vfeats, vfeat_lens, word_ids, char_ids in test_loader:
        query_mask = (torch.zeros_like(word_ids) != word_ids).float()
        video_mask = runner.convert_length_to_mask(vfeat_lens, max_len=configs.max_pos_len)
        start_p, end_p, case_score = model(word_ids, char_ids, vfeats, video_mask, query_mask)
        starts, ends = model.extract_start_end_index_with_case_score(start_p, end_p, case_score, configs.threshold)
        for it, s_idx, e_idx, score in zip(records, starts.tolist(), ends.tolist(), case_score.tolist()):
            flagged = s_idx == 0 or e_idx == 0
            assert flagged == (score >= configs.threshold), (it["key"], s_idx, e_idx, score)
            span = None if flagged else [float(t) for t in data_util.index_to_time(s_idx, e_idx, it["v_len"],
                                                                                   it["duration"])]
            rows[it["key"]] = {k: it[k] for k in ("video", "shown", "query", "relevant", "difficulty",
                                                  "gt_timestamp", "duration", "v_len", "n_unk")}
            rows[it["key"]].update({"case_score": score, "flagged": flagged, "span": span})
assert len(rows) == len(items)
with open(args.out, "w", encoding="utf-8") as f:
    for key, row in rows.items():
        f.write(json.dumps({key: row}) + "\n")
manifest["finished_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
manifest["n_rows"] = len(rows)
Path(str(args.out).replace(".jsonl", ".manifest.json")).write_text(json.dumps(manifest, indent=1), encoding="utf-8")
by = {}
for row in rows.values():
    by.setdefault(row["difficulty"], []).append(row["flagged"])
print("flagged per kind:", {k: f"{100 * np.mean(v):.1f}% of {len(v)}" for k, v in sorted(by.items())}, flush=True)
