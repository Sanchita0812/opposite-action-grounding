import csv
import json
import math
import os
from collections import Counter
from pathlib import Path

DATA = Path(os.environ["TR_DATA"])
OUT = Path(__file__).parent / "out"
OUT.mkdir(exist_ok=True)
MATCH_IOU = 0.5


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def tiou(a, b):
    inter = max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
    union = (a[1] - a[0]) + (b[1] - b[0]) - inter
    return inter / union if union > 0 else 0.0


def wilson(k, n, z=1.96):
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


pos = {r["qid"]: r for r in read_jsonl(DATA / "navmr/charades_pos_test.jsonl")}
neg = {r["qid"]: r for r in read_jsonl(DATA / "navmr/charades_id_neg_test.jsonl")}
print(f"loaded {len(pos)} positives, {len(neg)} in-domain negatives")
assert pos.keys() == neg.keys(), "positive and negative qids differ"
text_mismatch = sum(pos[q]["query"] != neg[q]["query"] for q in pos)
print(f"qids whose negative text differs from the positive text: {text_mismatch}")

classes = {}
with open(DATA / "charades_labels/Charades/Charades_v1_classes.txt", encoding="utf-8") as f:
    for line in f:
        code, name = line.strip().split(" ", 1)
        classes[code] = name

actions, lengths = {}, {}
with open(DATA / "charades_labels/Charades/Charades_v1_test.csv", encoding="utf-8") as f:
    for row in csv.DictReader(f):
        spans = []
        for item in filter(None, row["actions"].split(";")):
            code, s, e = item.split()
            spans.append((code, float(s), float(e)))
        actions[row["id"]] = spans
        lengths[row["id"]] = float(row["length"])
print(f"Charades test videos with labels: {len(actions)}")

missing = {r["vid"] for r in list(pos.values()) + list(neg.values())} - actions.keys()
assert not missing, f"videos without Charades labels: {sorted(missing)[:5]}"

# Time units: STA windows and Charades action intervals are both seconds.
# Check durations agree before comparing intervals.
dur_gap = [abs(r["duration"] - lengths[r["vid"]]) for r in neg.values()]
print(f"|NA-VMR duration - Charades length| for negatives: max {max(dur_gap):.2f} s, "
      f"share > 1 s: {sum(g > 1 for g in dur_gap) / len(dur_gap):.3f}")

source_class, best_ious = {}, []
for qid, r in pos.items():
    (s, e), = r["relevant_windows"]
    assert 0 <= s < e <= r["duration"] + 1e-6, f"bad window {qid}: {(s, e)} in {r['duration']}"
    scored = [(tiou((s, e), (a, b)), code) for code, a, b in actions[r["vid"]]]
    iou, code = max(scored) if scored else (0.0, None)
    best_ious.append(iou)
    if iou >= MATCH_IOU:
        source_class[qid] = code
n = len(best_ious)
print(f"positives whose window matches a Charades action interval: "
      f"IoU>=0.99 {sum(i >= 0.99 for i in best_ious) / n:.3f}, "
      f"IoU>={MATCH_IOU} {sum(i >= MATCH_IOU for i in best_ious) / n:.3f}, "
      f"no match {sum(i < MATCH_IOU for i in best_ious)}")

flagged, per_class = [], Counter()
for qid, code in source_class.items():
    r = neg[qid]
    hits = [(a, b) for c, a, b in actions[r["vid"]] if c == code]
    if hits:
        flagged.append({"qid": qid, "query": r["query"], "target_vid": r["vid"],
                        "class": code, "class_name": classes[code],
                        "target_intervals": hits, "source_vid": pos[qid]["vid"]})
        per_class[classes[code]] += 1

k, m = len(flagged), len(source_class)
lo, hi = wilson(k, m)
print(f"\nnegatives checked (source class identified): {m} of {len(neg)}")
print(f"negatives whose source action class is labelled in the target video: "
      f"{k} = {k / m:.3f} (95% Wilson {lo:.3f} to {hi:.3f})")
print("most frequent flagged classes:")
for name, c in per_class.most_common(10):
    print(f"  {c:4d}  {name}")

with open(OUT / "navmr_flagged_negatives.jsonl", "w", encoding="utf-8") as f:
    for row in flagged:
        f.write(json.dumps(row) + "\n")
print(f"\nwrote {k} flagged rows to {OUT / 'navmr_flagged_negatives.jsonl'}")

# Difficulty of the remaining negatives: does the target video contain an action
# on the same object, or with the same verb, as the query's source action?
# "None" objects (o000) carry no information, so they never count as shared.
obj_of, verb_of = {}, {}
with open(DATA / "charades_labels/Charades/Charades_v1_mapping.txt", encoding="utf-8") as f:
    for line in f:
        code, obj, verb = line.split()
        obj_of[code], verb_of[code] = obj, verb

flagged_qids = {row["qid"] for row in flagged}
tiers = {}
for qid, code in source_class.items():
    if qid in flagged_qids:
        tiers[qid] = "same action"
        continue
    target = actions[neg[qid]["vid"]]
    same_obj = obj_of[code] != "o000" and any(obj_of[c] == obj_of[code] for c, _, _ in target)
    same_verb = any(verb_of[c] == verb_of[code] for c, _, _ in target)
    tiers[qid] = ("same object and verb, different action" if same_obj and same_verb
                  else "same object" if same_obj
                  else "same verb" if same_verb
                  else "nothing shared" if target
                  else "target has no labelled actions")
print("\nnegatives by how close the target video comes to the query's action:")
for tier, c in Counter(tiers.values()).most_common():
    print(f"  {c:5d}  {c / len(tiers):.3f}  {tier}")
with open(OUT / "navmr_negative_tiers.json", "w", encoding="utf-8") as f:
    json.dump(tiers, f)
