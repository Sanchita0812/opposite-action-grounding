import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

anno_path, meta_path, charades, out = (Path(a) for a in sys.argv[1:5])
anno = json.loads(anno_path.read_text(encoding="utf-8"))
meta = json.loads(meta_path.read_text(encoding="utf-8"))
labelled = defaultdict(set)
for split in ("train", "test"):
    with open(charades / f"Charades_v1_{split}.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            labelled[r["id"]] |= {a.split()[0] for a in r["actions"].split(";") if a.strip()}

samples, kept = [], 0
for i, s in enumerate(anno):
    m = meta[f"{i}:0"]
    assert m["tier"] == "pos" and f"{m['shown']}.mp4" == s["video"], f"sample {i}: item 0 is not its own video"
    assert m["shown"] in labelled, f"{m['shown']} has no Charades labels"
    keep = m["reverse_class"] not in labelled[m["shown"]]
    kept += keep
    samples.append({**{k: s[k] for k in ("video", "query_text", "timestamp", "duration")},
                    "GRPO": [{"q": s["GRPO"][0]["q"], "r": False, "difficulty": "reversed_copy"}] if keep else []})
out.mkdir(parents=True, exist_ok=True)
(out / "revcopy_anno.json").write_text(json.dumps(samples, indent=1), encoding="utf-8")
print(f"{kept} of {len(anno)} queries kept (no opposite action labelled in the own video), "
      f"{len({s['video'] for s in samples if s['GRPO']})} videos -> {out / 'revcopy_anno.json'}")
