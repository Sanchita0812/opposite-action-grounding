import json
import os
import random
import sys
from pathlib import Path

anno_path, map_path, rows_path, manifest_path, out_path = sys.argv[1:6]
N_BATCHES, SEED, SIZE = 13, 14, 8

anno = json.loads(Path(anno_path).read_text(encoding="utf-8"))
shown = json.loads(Path(map_path).read_text(encoding="utf-8")) if map_path != "-" else None
missing = set(json.loads(Path(manifest_path).read_text(encoding="utf-8"))["missing_videos"])

# the runner's order: items with video, sorted by (shown video, key), cut into batches of 8
items = sorted((shown[f"{i}:{j}"] if shown else os.path.basename(s["video"]), f"{i}:{j}")
               for i, s in enumerate(anno) for j, _ in enumerate(s["GRPO"]) if os.path.basename(s["video"]) not in missing)
keys = [k for _, k in items]
batches = [keys[b:b + SIZE] for b in range(0, len(keys), SIZE)]

# rows are written batch by batch, so the original file's order shows the batches it really ran
with open(rows_path, encoding="utf-8") as f:
    order = [next(iter(json.loads(l))) for l in f if l.strip()]
assert order == keys, "the original rows were not written in one pass over the sorted items"
full = [b for b, ks in enumerate(batches) if len(ks) == SIZE]
chosen = sorted(random.Random(SEED).sample(full, N_BATCHES))
picked = [k for b in chosen for k in batches[b]]
Path(out_path).write_text(json.dumps(picked), encoding="utf-8")
smoke = Path(out_path).with_name(Path(out_path).stem + "_smoke.json")
smoke.write_text(json.dumps(batches[chosen[0]]), encoding="utf-8")
print(f"{len(keys)} items, {len(batches)} batches ({len(full)} full); chosen {chosen}; wrote {len(picked)} keys to "
      f"{out_path} and batch {chosen[0]} to {smoke.name}")
