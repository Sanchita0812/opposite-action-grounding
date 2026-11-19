import argparse
import importlib
import json
import os
import pickle
import sys
import types
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
R = Path(os.environ["TR_DATA"], "ratsg")
HERE = Path(__file__).parent / "runs" / "RaTSG"
P = Path(os.environ["TR_DATA"], "pilot_outputs")


def read(path):
    with open(path, encoding="utf-8") as f:
        return {k: v for l in f if l.strip() for k, v in json.loads(l).items()}


def iou(a, b):
    inter = max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
    union = max(a[1], b[1]) - min(a[0], b[0])
    return inter / union if union > 0 else 0.0


class NumpyOnly(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) not in {("numpy.core.multiarray", "_reconstruct"), ("numpy", "ndarray"), ("numpy", "dtype")}:
            raise pickle.UnpicklingError(f"blocked {module}.{name}")
        try:
            return getattr(importlib.import_module(module), name)
        except ModuleNotFoundError:
            return getattr(importlib.import_module(module.replace("numpy.core", "numpy._core")), name)


print("=== 1. Audit of the GPU host's rows")
for name, n in (("charades-vneg", 1685), ("charades-heldout", 1551)):
    rows, man = read(HERE / f"{name}.jsonl"), json.loads((HERE / f"{name}.manifest.json").read_text(encoding="utf-8"))
    assert len(rows) == n == man["n_rows"], (name, len(rows))
    assert all(r["flagged"] == (r["case_score"] >= 0.5) == (r["span"] is None) for r in rows.values())
    print(f"  {name}: {len(rows)} rows; host {man['host']}; torch {man['torch']}; code {man['code_commit'][:8]}; ckpt "
          f"{man['ckpt_sha256'][:8]}; anno {man['anno_sha256'][:8]}; started {man['started_utc']}; shims {len(man['shims'])}")
lap, mol = read(R / "test_out" / "heldout64.jsonl"), read(HERE / "charades-heldout.jsonl")
diff = max(abs(lap[k]["case_score"] - mol[k]["case_score"]) for k in lap)
print(f"  laptop against the GPU host on the 64 code-check items: same flag on {sum(lap[k]['flagged'] == mol[k]['flagged'] for k in lap)}"
      f" of {len(lap)}, same span on {sum(lap[k]['span'] == mol[k]['span'] for k in lap)}, largest score difference {diff:.2e}")

print("\n=== 2. RaTSG on its own test set, split by whether the event is there (laptop, diagnostic)")
with open(R / "drive/datasets/charades_RF_i3d_128.pkl", "rb") as f:
    dataset = NumpyOnly(f).load()
stub = types.ModuleType("transformers")
stub.AdamW = stub.get_linear_schedule_with_warmup = None
sys.modules.setdefault("transformers", stub)
timm, models, layers = (types.ModuleType(n) for n in ("timm", "timm.models", "timm.models.layers"))
layers.trunc_normal_ = torch.nn.init.trunc_normal_
sys.modules.update({"timm": timm, "timm.models": models, "timm.models.layers": layers})
sys.path.insert(0, str(R / "code"))
RaTSG = importlib.import_module("model.model").RaTSG
runner = importlib.import_module("util.runner_utils_light_t7")
data_util = importlib.import_module("util.data_util")
loader = importlib.import_module("util.data_loader_light_t7")
configs = argparse.Namespace(**json.loads((R / "drive/model/configs.json").read_text(encoding="utf-8")))
torch.set_num_threads(6)
model = RaTSG(configs=configs, word_vectors=dataset["word_vector"])
model.load_state_dict(torch.load(R / "drive/model/RaTSG_35696.t7", map_location="cpu", weights_only=True), strict=True)
model.eval()
test_set = dataset["test_set"]
feats = {v: data_util.visual_feature_sampling(np.load(R / "features/charades/i3d" / f"{v}.npy"), 128)
         for v in {r["vid"] for r in test_set}}
theirs = []
with torch.no_grad():
    for records, vf, vl, w, c in loader.get_test_loader(dataset=test_set, video_features=feats, configs=configs):
        qm = (torch.zeros_like(w) != w).float()
        vm = runner.convert_length_to_mask(vl, max_len=128)
        sp, ep, score = model(w, c, vf, vm, qm)
        s, e = model.extract_start_end_index_with_case_score(sp, ep, score, configs.threshold)
        for r, si, ei, sc in zip(records, s.tolist(), e.tolist(), score.tolist()):
            span = None if si == 0 or ei == 0 else [float(t) for t in data_util.index_to_time(si, ei, r["v_len"], r["duration"])]
            theirs.append((r, span, sc))
has = [(r, s, sc) for r, s, sc in theirs if not r["noanswer"]]
no = [(r, s, sc) for r, s, sc in theirs if r["noanswer"]]
print(f"  event present: {len(has)} items, flagged {100 * np.mean([s is None for _, s, _ in has]):.1f}%, IoU >= 0.3 on "
      f"{100 * np.mean([s is not None and iou(s, [r['s_time'], r['e_time']]) >= 0.3 for r, s, _ in has]):.1f}%, IoU >= 0.5 on "
      f"{100 * np.mean([s is not None and iou(s, [r['s_time'], r['e_time']]) >= 0.5 for r, s, _ in has]):.1f}%")
print(f"  event absent (their unrelated-video negatives): {len(no)} items, flagged {100 * np.mean([s is None for _, s, _ in no]):.1f}%")
print(f"  median length of their true spans {np.median([r['e_time'] - r['s_time'] for r, _, _ in has]):.1f} s; of its "
      f"answered spans {np.median([s[1] - s[0] for _, s, _ in has if s]):.1f} s")

print("\n=== 3. Our own-video items against RaTSG's own (legacy Charades-STA) version of the same query")
legacy = defaultdict(list)
for r, s, sc in has:
    legacy[(r["vid"], " ".join(r["words"]).rstrip(" ."))].append((r, s, sc))
nltk = importlib.import_module("nltk")
nltk.data.path.insert(0, str(R / "nltk_data"))
tok = importlib.import_module("nltk.tokenize").word_tokenize
charades = json.loads((R / "code/data/dataset/charades_RF/charades.json").read_text(encoding="utf-8"))
for name, folder in (("development", P / "2026-10-09/vneg"), ("test", P / "2026-11-02/heldout")):
    rows = read(HERE / ("charades-vneg.jsonl" if name == "development" else "charades-heldout.jsonl"))
    anno = json.loads((folder / "vneg_anno.json").read_text(encoding="utf-8"))
    own = {k: r for k, r in rows.items() if r["difficulty"] == "pos"}
    dur = [abs(r["duration"] - anno[int(k.split(":")[0])]["duration"]) for k, r in own.items()]
    matched, shift, both, gaps, same_flag = [], [], [], [], []
    for k, r in own.items():
        key = (Path(r["shown"]).stem, " ".join(tok(r["query"].strip().lower())).rstrip(" ."))
        if key in legacy:
            lr, ls, lsc = legacy[key][0]
            matched.append(k)
            shift.append(iou(r["gt_timestamp"], [lr["s_time"], lr["e_time"]]))
            if r["span"]:
                both.append((iou(r["span"], r["gt_timestamp"]), iou(r["span"], [lr["s_time"], lr["e_time"]])))
            gaps.append(abs(lsc - r["case_score"]))
            same_flag.append((ls is None) == r["flagged"])
    un = [k for k in own if k not in matched]
    rate = lambda ks: 100 * np.mean([own[k]["flagged"] for k in ks]) if ks else float("nan")
    hit = lambda ks: 100 * np.mean([bool(own[k]["span"]) and iou(own[k]["span"], own[k]["gt_timestamp"]) >= 0.3 for k in ks])
    print(f"  {name}: {len(own)} own items; largest duration difference to our item list {max(dur):.2f} s; "
          f"{len(matched)} have the same video and sentence in RaTSG's test set, {len(un)} do not")
    print(f"     same sentence: flagged {rate(matched):.1f}%, IoU >= 0.3 against our (TimeLens) span {hit(matched):.1f}%; "
          f"new or reworded: flagged {rate(un):.1f}%, IoU >= 0.3 {hit(un):.1f}%")
    print(f"     for the same sentences, TimeLens span against legacy span: IoU >= 0.3 on {100 * np.mean([x >= 0.3 for x in shift]):.1f}%, "
          f"median IoU {np.median(shift):.2f}; RaTSG's answered spans reach IoU >= 0.3 on "
          f"{100 * np.mean([a >= 0.3 for a, _ in both]):.1f}% against TimeLens and {100 * np.mean([b >= 0.3 for _, b in both]):.1f}% "
          f"against legacy (n {len(both)})")
    print(f"     same sentence, their record against ours (theirs ends with a full stop): median score difference "
          f"{np.median(gaps):.3f}, same flag on {100 * np.mean(same_flag):.1f}%")
    span_len = [r["gt_timestamp"][1] - r["gt_timestamp"][0] for r in own.values()]
    print(f"     median length of our true spans {np.median(span_len):.1f} s; of RaTSG's answered spans "
          f"{np.median([r['span'][1] - r['span'][0] for r in own.values() if r['span']]):.1f} s")
    q = [r["span"] is not None and iou(r["span"], r["gt_timestamp"]) >= 0.3 for r in own.values() if not r["flagged"]]
    print(f"     among answered own videos, IoU >= 0.3 on {100 * np.mean(q):.1f}%")
