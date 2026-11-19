import csv
import json
import random
import sys
from pathlib import Path

vneg, charades, out = (Path(a) for a in sys.argv[1:4])
SEED = 0

names = dict(l.strip().split(" ", 1) for l in (charades / "Charades_v1_classes.txt").read_text(encoding="utf-8").splitlines())
obj_of, verb_of = {}, {}
for line in (charades / "Charades_v1_mapping.txt").read_text(encoding="utf-8").splitlines():
    code, obj, verb = line.split()
    obj_of[code], verb_of[code] = obj, verb
labelled = {}
with open(charades / "Charades_v1_test.csv", encoding="utf-8") as f:
    for row in csv.DictReader(f):
        labelled[row["id"]] = {a.split()[0] for a in row["actions"].split(";") if a}

anno = json.loads((vneg / "vneg_anno.json").read_text(encoding="utf-8"))
meta = json.loads((vneg / "vneg_meta.json").read_text(encoding="utf-8"))
reverse_key = {k.split(":")[0]: k for k, m in meta.items() if m["tier"] == "reverse"}


def item(key, tier, code):
    return {"shown": f"{meta[key]['shown']}.mp4", "tier": tier, "clip": None, "action": names[code].lower(),
            "asks": code}


yesno, flip, n_pairs = {}, {}, 0
for i, s in enumerate(anno):
    if str(i) not in reverse_key:  # held-out queries filled with same_object only have no reverse video
        continue
    own_key, rev_key = f"{i}:0", reverse_key[str(i)]
    own, rev = meta[own_key], meta[rev_key]
    assert own["tier"] == "pos" and f"{own['shown']}.mp4" == s["video"], f"{own_key}: not the own video"
    assert rev["target"] == own["target"] and rev["reverse_class"] in labelled[rev["shown"]], f"{rev_key}: not a reverse video"
    target, opposite = own["target"], own["reverse_class"]
    # The control: a class sharing neither verb nor object with the target or its opposite, labelled in neither video.
    pool = sorted(c for c in names if c not in (target, opposite)
                  and obj_of[c] not in (obj_of[target], obj_of[opposite])
                  and verb_of[c] not in (verb_of[target], verb_of[opposite])
                  and c not in labelled[own["shown"]] | labelled[rev["shown"]])
    control = random.Random(f"{SEED}:{i}").choice(pool)
    for key, tier in ((own_key, "own_video"), (rev_key, "real_reverse")):
        yesno[f"{key}|opposite"] = item(key, tier, opposite)
        yesno[f"{key}|control"] = item(key, tier, control)
        flip[key] = item(key, tier, target)
    n_pairs += 1

assert len(yesno) == 4 * n_pairs and len(flip) == 2 * n_pairs, "unexpected item counts"
out.mkdir(parents=True, exist_ok=True)
for name, items in (("cx_yesno", yesno), ("cx_flip", flip)):
    (out / f"{name}.json").write_text(json.dumps(items, indent=0), encoding="utf-8")
    print(f"{name}: {len(items)} items, {len({it['shown'] for it in items.values()})} videos")
print(f"{n_pairs} queries with an own and a real reverse video")
for k in sorted(yesno)[:4]:
    print(f"  {k}: {yesno[k]}")
