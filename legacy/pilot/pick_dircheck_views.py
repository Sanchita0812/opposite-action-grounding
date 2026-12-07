import csv
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

run, meta_path, charades, out = (Path(a) for a in sys.argv[1:5])
SEED = 3
meta = json.loads(meta_path.read_text(encoding="utf-8"))
names = dict(l.strip().split(" ", 1) for l in (charades / "Charades_v1_classes.txt").read_text(encoding="utf-8").splitlines())
labels = defaultdict(list)
for split in ("train", "test"):
    with open(charades / f"Charades_v1_{split}.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            for a in r["actions"].split(";"):
                if a.strip():
                    c, s, e = a.split()
                    labels[r["id"]].append((c, float(s), float(e)))


def seconds_inside(clip, vid, cls):
    return round(sum(max(0.0, min(clip[1], e) - max(clip[0], s)) for c, s, e in labels[vid] if c == cls), 2)


pools = defaultdict(list)
for line in run.read_text(encoding="utf-8").splitlines():
    (key, c), = json.loads(line).items()
    m = meta[key]
    vid = c["shown"][:-4]
    q, o = seconds_inside(c["clip"], vid, m["target"]), seconds_inside(c["clip"], vid, m["reverse_class"])
    row = {"key": key, "tier": c["tier"], "vid": vid, "clip": c["clip"], "target": names[m["target"]],
           "opposite": names[m["reverse_class"]], "queried_inside_s": q, "opposite_inside_s": o,
           "model_chose": names[m["target"]] if c["says_target"] else names[m["reverse_class"]]}
    if c["tier"] == "reverse" and o > 0 and q == 0:
        pools["A" if c["says_target"] else "C_reverse"].append(row)
    elif c["tier"] == "pos" and q > 0 and o == 0:
        pools["C_pos" if c["says_target"] else "B"].append(row)
print({k: len(v) for k, v in sorted(pools.items())})

rng = random.Random(SEED)
picked = [{**r, "sample": s[0]} for s, n in (("A", 20), ("B", 20), ("C_reverse", 5), ("C_pos", 5))
          for r in rng.sample(sorted(pools[s], key=lambda r: r["key"]), n)]
rng.shuffle(picked)
cases, key = [], []
for i, r in enumerate(picked, start=1):
    cases.append({"case": i, "vid": r["vid"], "clip": r["clip"], "actions": sorted([r["target"], r["opposite"]])})
    key.append({"case": i, **r})
out.mkdir(parents=True, exist_ok=True)
(out / "dircheck_view_cases.json").write_text(json.dumps(cases, indent=1), encoding="utf-8")
(out / "dircheck_view_key.json").write_text(json.dumps(key, indent=1), encoding="utf-8")
print(f"{len(cases)} cases -> {out / 'dircheck_view_cases.json'}; key kept apart in dircheck_view_key.json")
