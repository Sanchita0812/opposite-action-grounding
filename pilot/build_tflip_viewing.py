import csv
import hashlib
import json
import random
import sys
from collections import Counter
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
tflip, heldout, dev, study, out = (Path(a) for a in sys.argv[1:6])
seed = int(sys.argv[6])
SIZES = {"t_reverse": 40, "pos": 5, "t_object": 5}  # log 2026-11-15, pre-registration of the viewing check

keyed = json.loads((tflip / "tflip_keys.json").read_text(encoding="utf-8"))
run_keys = json.loads((tflip / "tflip_run_keys.json").read_text(encoding="utf-8"))
anno = json.loads((tflip / "tflip_anno.json").read_text(encoding="utf-8"))
meta = {s: json.loads((f / "vneg_meta.json").read_text(encoding="utf-8")) for s, f in (("held-out", heldout), ("development", dev))}
assert len(run_keys) == 627 and set(run_keys) <= set(keyed), "not the C3c item list"

# Every video any main-study viewer has or will have (their lists include the practice videos).
lists = sorted(study.glob("sample/videos_*.txt")) + sorted(study.glob("kit/*/videos_*.txt"))
assert len(lists) == 6, [p.name for p in lists]
in_study = {Path(l.strip()).stem for p in lists for l in p.read_text(encoding="utf-8").split()}

span = {(a["set"], a["set_query"]): a["timestamp"] for a in anno}
original = {(v["set"], v["set_query"]): v["query"] for v in keyed.values() if v["kind"] == "pos"}


def own(k):
    v = keyed[k]
    return meta[v["set"]][f"{v['set_query']}:0"]


pos_keys = [k for k, v in keyed.items() if v["kind"] == "pos" and (v["set"], v["set_query"]) in {(keyed[r]["set"], keyed[r]["set_query"]) for r in run_keys}]
pools = {"t_reverse": [k for k in run_keys if keyed[k]["kind"] == "t_reverse"],
         "pos": pos_keys,
         "t_object": [k for k in run_keys if keyed[k]["kind"] == "t_object"]}
for g, pool in pools.items():
    assert all(own(k)["tier"] == "pos" for k in pool), f"{g}: an own-video key is not the own video"
eligible = {g: sorted(k for k in pool if own(k)["shown"] not in in_study) for g, pool in pools.items()}
print("eligible (own video in no main-study list):", {g: len(v) for g, v in eligible.items()})
assert len(eligible["t_reverse"]) == 157, "the count logged on 2026-11-15 has changed"

rng = random.Random(seed)
used_q, used_v, picked = set(), set(), []
for group in ("t_reverse", "pos", "t_object"):
    pool = list(eligible[group])
    rng.shuffle(pool)
    n = 0
    for k in pool:
        q, v = (keyed[k]["set"], keyed[k]["set_query"]), own(k)["shown"]
        if n == SIZES[group] or q in used_q or v in used_v:
            continue
        picked.append(k)
        used_q.add(q)
        used_v.add(v)
        n += 1
    assert n == SIZES[group], f"only {n} {group} items free"
assert len(picked) == len(used_q) == len(used_v) == 50


def shown_sentence(s):  # as in build_viewing_sample.py
    s = s.strip().rstrip(".").strip()
    return s[0].upper() + s[1:]


order = sorted(picked, key=lambda k: hashlib.sha256(f"{seed}:{k}".encode()).hexdigest())  # display order hides the groups
out.mkdir(parents=True, exist_ok=False)
key = []
for n, k in enumerate(order, 1):
    v, m = keyed[k], own(k)
    q = (v["set"], v["set_query"])
    key.append({"item": f"T{n}", "key": k, "group": v["kind"], "set": v["set"], "set_query": v["set_query"],
                "video": m["shown"], "sentence": shown_sentence(v["query"]), "original_sentence": original[q],
                "target_name": m["target_name"], "reverse_class": m["reverse_class"],
                "labels_say": "happens" if v["kind"] == "pos" else "absent", "labelled_span": span[q],
                "shown_length": m["shown_length"], "original_words": len(original[q].split())})
(out / "key.json").write_text(json.dumps(key, indent=1), encoding="utf-8", newline="\n")
with open(out / "check_items.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(["item", "video", "sentence"])
    for x in key:
        w.writerow([x["item"], f"{x['video']}.mp4", x["sentence"]])
(out / "videos.txt").write_text("".join(f"charades/{x['video']}.mp4\n" for x in key), encoding="utf-8", newline="\n")
print(f"{len(key)} items: {dict(Counter(x['group'] for x in key))}; {len({x['video'] for x in key})} videos; "
      f"sets {dict(Counter(x['set'] for x in key))}")
for name in ("key.json", "check_items.csv", "videos.txt"):
    print(f"  {name}: sha256 {hashlib.sha256((out / name).read_bytes()).hexdigest()[:12]}")
