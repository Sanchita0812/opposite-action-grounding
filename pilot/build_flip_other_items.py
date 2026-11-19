import csv
import json
import sys
from collections import Counter
from pathlib import Path

vneg, charades, out = (Path(a) for a in sys.argv[1:4])


def table(name):
    return dict(l.strip().split(" ", 1) for l in (charades / name).read_text(encoding="utf-8").splitlines())


names, verb_name = table("Charades_v1_classes.txt"), table("Charades_v1_verbclasses.txt")
obj_of, verb_of = {}, {}
for line in (charades / "Charades_v1_mapping.txt").read_text(encoding="utf-8").splitlines():
    code, obj, verb = line.split()
    obj_of[code], verb_of[code] = obj, verb
labelled = {}
with open(charades / "Charades_v1_test.csv", encoding="utf-8") as f:
    for row in csv.DictReader(f):
        labelled[row["id"]] = {a.split()[0] for a in row["actions"].split(";") if a}

meta = json.loads((vneg / "vneg_meta.json").read_text(encoding="utf-8"))
# D-030, as in build_viewing_sample.py: "holding X" is no negative when the shown video takes, puts or throws X.
HANDLING = {"take", "put", "throw", "tidy", "grasp", "dress", "undress", "wash", "fix"}
items, dropped = {}, []
for key, m in sorted(meta.items()):
    if m["tier"] not in ("random", "same_object"):
        continue
    t = m["target"]
    assert t not in labelled[m["shown"]], f"{key}: the queried class is labelled in the shown video"
    if m["tier"] == "same_object" and verb_name[verb_of[t]] == "hold" and any(
            obj_of[c] == obj_of[t] and verb_name[verb_of[c]] in HANDLING for c in labelled[m["shown"]]):
        dropped.append(key)
        continue
    items[key] = {"shown": f"{m['shown']}.mp4", "tier": m["tier"], "clip": None, "action": names[t].lower(), "asks": t}

assert len(dropped) == 14, dropped
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(items, indent=0), encoding="utf-8")
print(f"{len(items)} items {dict(Counter(it['tier'] for it in items.values()))}, "
      f"{len({it['shown'] for it in items.values()})} videos; {len(dropped)} holding items left out (D-030)")
