import json
import random
import sys
from pathlib import Path

REAL_REVERSE = "--real_reverse" in sys.argv
if REAL_REVERSE:
    sys.argv.remove("--real_reverse")
anno_path, meta_path, charades, out = (Path(a) for a in sys.argv[1:5])
SEED = 0

names = dict(l.strip().split(" ", 1) for l in (charades / "Charades_v1_classes.txt").read_text(encoding="utf-8").splitlines())
anno = json.loads(anno_path.read_text(encoding="utf-8"))
meta = json.loads(meta_path.read_text(encoding="utf-8"))
reverse_key = {k.split(":")[0]: k for k, m in meta.items() if m["tier"] == "reverse"}
items = {}
for i, s in enumerate(anno):
    if not s["GRPO"]:
        continue
    assert f"{meta[f'{i}:0']['shown']}.mp4" == s["video"], f"{i}:0: meta and anno disagree on the video"
    key = reverse_key[str(i)] if REAL_REVERSE else f"{i}:0"
    m = meta[key]
    assert m["target"] == meta[f"{i}:0"]["target"], f"{key}: not the same query as {i}:0"
    own, rev = names[m["target"]].lower(), names[m["reverse_class"]].lower()
    target_first = random.Random(f"{SEED}:{key}").random() < 0.5
    items[key] = {"shown": f"{m['shown']}.mp4", "tier": "real_reverse" if REAL_REVERSE else "whole_video", "clip": None,
                  "A": own if target_first else rev, "B": rev if target_first else own,
                  "target_letter": "A" if target_first else "B"}
out.write_text(json.dumps(items, indent=0), encoding="utf-8")
print(f"{len(items)} whole-video items, {len({it['shown'] for it in items.values()})} videos, "
      f"target listed first in {sum(it['target_letter'] == 'A' for it in items.values())} -> {out}")
