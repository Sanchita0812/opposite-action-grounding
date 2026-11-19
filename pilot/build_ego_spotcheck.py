import csv
import hashlib
import json
import random
import sys
from collections import Counter
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ego, out = Path(sys.argv[1]), Path(sys.argv[2])
seed, viewer = int(sys.argv[3]), sys.argv[4]
SIZES = {"reverse": 40, "pos": 5, "random": 5}  # log 2026-11-11, pre-registration

anno = json.loads((ego / "vneg_anno.json").read_text(encoding="utf-8"))
meta = json.loads((ego / "vneg_meta.json").read_text(encoding="utf-8"))
shown = json.loads((ego / "vneg_map.json").read_text(encoding="utf-8"))
assert len(anno) == 300 and len(meta) == 1169, (len(anno), len(meta))
assert all(shown[k] == f"{m['shown']}.mp4" for k, m in meta.items()), "map and meta disagree on the shown video"


def shown_sentence(s):  # as in build_viewing_sample.py
    s = s.strip().rstrip(".").strip()
    return s[0].upper() + s[1:]


# Reverse items first, so the 40 reverse items are drawn from the whole pool; controls then avoid their queries and videos.
rng = random.Random(seed)
used_q, used_v, picked = set(), set(), []
for group in ("reverse", "pos", "random"):
    pool = sorted(k for k, m in meta.items() if m["tier"] == group)
    rng.shuffle(pool)
    n = 0
    for k in pool:
        q, v = k.split(":")[0], meta[k]["shown"]
        if n == SIZES[group] or q in used_q or v in used_v:
            continue
        picked.append(k)
        used_q.add(q)
        used_v.add(v)
        n += 1
    assert n == SIZES[group], f"only {n} {group} items free"
assert len({meta[k]["shown"] for k in picked}) == len({k.split(':')[0] for k in picked}) == len(picked) == 50

order = sorted(picked, key=lambda k: hashlib.sha256(f"{seed}:{k}".encode()).hexdigest())  # display order hides the groups
out.mkdir(parents=True, exist_ok=False)
key = []
for n, k in enumerate(order, 1):
    m, q = meta[k], anno[int(k.split(":")[0])]
    key.append({"item": f"E{n}", "key": k, "group": m["tier"], "video": m["shown"], "sentence": shown_sentence(q["query_text"]),
                "target_name": m["target_name"], "reverse_class": m.get("reverse_class"),
                "labels_say": "happens" if m["tier"] == "pos" else "absent",
                "own_span": q["timestamp"] if m["tier"] == "pos" else None, "shown_length": m["shown_length"]})
(out / "key.json").write_text(json.dumps(key, indent=1), encoding="utf-8", newline="\n")
with open(out / f"items_{viewer}.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(["item", "video", "sentence"])
    for x in key:
        w.writerow([x["item"], f"{x['video']}.mp4", x["sentence"]])
(out / f"videos_{viewer}.txt").write_text("".join(f"CharadesEgo_v1_480/{x['video']}.mp4\n" for x in key),
                                           encoding="utf-8", newline="\n")
print(f"{len(key)} items: {dict(Counter(x['group'] for x in key))}; {len({x['video'] for x in key})} videos")
for name in ("key.json", f"items_{viewer}.csv", f"videos_{viewer}.txt"):
    print(f"  {name}: sha256 {hashlib.sha256((out / name).read_bytes()).hexdigest()[:12]}")
