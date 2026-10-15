import csv
import json
import random
import sys
from pathlib import Path

SEED = 0
samples = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
with open(sys.argv[2], encoding="utf-8") as f:
    classes = {r["id"]: {a.split()[0] for a in r["actions"].split(";") if a} for r in csv.DictReader(f)}
have = {l.strip() for l in Path(sys.argv[3]).read_text(encoding="utf-8").splitlines() if l.strip()}
vids = sorted({Path(s["video"]).stem for s in samples if f"{Path(s['video']).stem}.mp4" in have})
missing_labels = [v for v in vids if v not in classes]
assert not missing_labels, f"{len(missing_labels)} videos without Charades labels: {missing_labels[:5]}"
order = vids[:]
random.Random(SEED).shuffle(order)
donor = {}
for v in vids:
    start = order.index(v) + 1
    for d in order[start:] + order[:start]:
        if d != v and not classes[v] & classes[d]:
            donor[v] = d
            break
assert len(donor) == len(vids), f"no donor for {len(vids) - len(donor)} videos"
out = {}
for i, s in enumerate(samples):
    v = Path(s["video"]).stem
    if v in donor:
        for j in range(len(s["GRPO"])):
            out[f"{i}:{j}"] = f"{donor[v]}.mp4"
Path(sys.argv[4]).write_text(json.dumps(out, indent=0), encoding="utf-8")
print(f"{len(vids)} videos with labels and files; {len(set(donor.values()))} distinct donors; "
      f"{len(out)} items mapped -> {sys.argv[4]}")
