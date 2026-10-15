import csv
import json
import os
import math
import random
import re
import sys
from collections import Counter
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

DATA = Path(os.environ["TR_DATA"])
CHARADES = DATA / "charades_labels/Charades"
OUT = DATA / "pilot_outputs/2026-10-07"
OUT.mkdir(parents=True, exist_ok=True)
SEED = 0
N_SHOW = 30

# Surface forms of the 33 Charades verbs. Hand-written, kept narrow: a form is
# listed only when Charades' own class names use the verb that way.
VERB_FORMS = {
    "awaken": "awaken awakens awakened awakening wake wakes woke waking",
    "close": "close closes closed closing shut shuts shutting",
    "cook": "cook cooks cooked cooking",
    "dress": "dress dresses dressed dressing",
    "drink": "drink drinks drank drinking sip sips sipping",
    "eat": "eat eats ate eaten eating",
    "fix": "fix fixes fixed fixing",
    "grasp": "grasp grasps grasped grasping grab grabs grabbed grabbing",
    "hold": "hold holds held holding",
    "laugh": "laugh laughs laughed laughing",
    "lie": "lie lies lay lying laying lays",
    "make": "make makes made making",
    "open": "open opens opened opening",
    "photograph": "photograph photographs photographed photographing",
    "play": "play plays played playing",
    "pour": "pour pours poured pouring",
    "put": "put puts putting place places placed placing",
    "run": "run runs ran running",
    "sit": "sit sits sat sitting",
    "smile": "smile smiles smiled smiling",
    "sneeze": "sneeze sneezes sneezed sneezing",
    "snuggle": "snuggle snuggles snuggled snuggling cuddle cuddles cuddled cuddling",
    "stand": "stand stands stood standing",
    "take": "take takes took taken taking pick picks picked picking",
    "talk": "talk talks talked talking",
    "throw": "throw throws threw thrown throwing toss tosses tossed tossing",
    "tidy": "tidy tidies tidied tidying",
    "turn": "turn turns turned turning",
    "undress": "undress undresses undressed undressing",
    "walk": "walk walks walked walking",
    "wash": "wash washes washed washing",
    "watch": "watch watches watched watching look looks looked looking",
    "work": "work works worked working",
}
SCENE_WORDS = {"bedroom", "kitchen", "bathroom", "garage", "hallway", "basement",
               "pantry", "office", "stairs", "staircase", "closet", "entryway",
               "laundry", "living", "dining"}
STOP = set("a an the of on in at to into onto from with and or his her their its "
           "person man woman someone they he she then while is are was were be "
           "some something somewhere it up down out off over by for".split())


def words(text):
    return re.findall(r"[a-z]+", text.lower())


def singular(w):
    if w.endswith("ies") and len(w) > 4:
        return w[:-3] + "y"
    if w.endswith(("ches", "shes", "xes", "sses")):
        return w[:-2]
    if w.endswith("s") and not w.endswith("ss") and len(w) > 3:
        return w[:-1]
    return w


def wilson(k, n, z=1.96):
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


def rate(k, n):
    lo, hi = wilson(k, n)
    return f"{k:4d} / {n:4d} = {k / n:.3f} (95% Wilson {lo:.3f} to {hi:.3f})"


anno_path = Path(sys.argv[1]) if len(sys.argv) > 1 else DATA / "rarft_anno/hi_vtg_charades.json"
records = json.loads(anno_path.read_text(encoding="utf-8"))
pairs = []
for r in records:
    pos = [g for g in r["GRPO"] if g["r"] is True]
    neg = [g for g in r["GRPO"] if g["r"] is False]
    assert len(pos) == 1 and len(neg) == 1, f"unexpected GRPO layout in {r['video']}"
    vid = Path(r["video"]).stem
    pairs.append({"vid": vid, "duration": r["duration"], "window": r["timestamp"],
                  "orig": pos[0]["q"], "edit": neg[0]["q"],
                  "level": neg[0]["difficulty"], "cats": neg[0]["c"]})
print(f"loaded {len(records)} records from {anno_path.name}: {len(pairs)} relevant and "
      f"{len(pairs)} hard-irrelevant queries on {len({p['vid'] for p in pairs})} videos")
print("edit levels:", dict(Counter(p["level"] for p in pairs)))

classes, obj_of, verb_of, obj_name, verb_name = {}, {}, {}, {}, {}
with open(CHARADES / "Charades_v1_classes.txt", encoding="utf-8") as f:
    for line in f:
        code, name = line.strip().split(" ", 1)
        classes[code] = name
with open(CHARADES / "Charades_v1_mapping.txt", encoding="utf-8") as f:
    for line in f:
        code, obj, verb = line.split()
        obj_of[code], verb_of[code] = obj, verb
with open(CHARADES / "Charades_v1_objectclasses.txt", encoding="utf-8") as f:
    for line in f:
        code, name = line.strip().split(" ", 1)
        obj_name[code] = name
with open(CHARADES / "Charades_v1_verbclasses.txt", encoding="utf-8") as f:
    for line in f:
        code, name = line.strip().split(" ", 1)
        verb_name[code] = name
assert set(verb_name.values()) == set(VERB_FORMS), "verb lexicon does not cover the Charades verbs"
verb_forms = {code: set(VERB_FORMS[name].split()) for code, name in verb_name.items()}
obj_words = {code: {singular(w) for w in name.split("/")} for code, name in obj_name.items()}

videos = {}
with open(CHARADES / "Charades_v1_test.csv", encoding="utf-8") as f:
    for row in csv.DictReader(f):
        spans = []
        for item in filter(None, row["actions"].split(";")):
            code, s, e = item.split()
            spans.append((code, float(s), float(e)))
        listed = {singular(w) for o in row["objects"].split(";") for w in words(o)}
        videos[row["id"]] = {"actions": spans, "objects": listed - STOP,
                             "scene": set(words(row["scene"])) & SCENE_WORDS,
                             "length": float(row["length"])}
missing = {p["vid"] for p in pairs} - videos.keys()
assert not missing, f"videos without Charades test labels: {sorted(missing)[:5]}"
print(f"Charades test videos with labels: {len(videos)}; all {len({p['vid'] for p in pairs})} "
      f"HI-Charades videos found")

# Time units: HI-Charades and Charades both use seconds; check they agree.
gap = [abs(p["duration"] - videos[p["vid"]]["length"]) for p in pairs]
print(f"|HI duration - Charades length|: max {max(gap):.2f} s, share > 1 s "
      f"{sum(g > 1 for g in gap) / len(gap):.3f}")
# The audit asks whether an event happens anywhere in the video, so windows are
# not used below; bad ones are counted, not fixed.
bad = [p for p in pairs if not 0 <= p["window"][0] < p["window"][1] <= p["duration"] + 1e-6]
past_label = sum(p["window"][1] > videos[p["vid"]]["length"] + 1e-6 for p in pairs)
print(f"relevant windows outside [0, HI duration] or empty: {len(bad)} of {len(pairs)}; "
      f"ending after the Charades length: {past_label}")


def mentions(text_words, code):
    """True if the text names class `code`: its verb and (unless None) its object."""
    if not verb_forms[verb_of[code]] & set(text_words):
        return False
    return obj_of[code] == "o000" or bool(obj_words[obj_of[code]] & {singular(w) for w in text_words})


# Lexicon check: the original queries came from these labels, so most should match.
orig_hits = sum(any(mentions(words(p["orig"]), c) for c, _, _ in videos[p["vid"]]["actions"])
                for p in pairs)
print(f"original queries that name a labelled action of their own video: {rate(orig_hits, len(pairs))}")

rows = []
for p in pairs:
    v = videos[p["vid"]]
    ow, ew = words(p["orig"]), words(p["edit"])
    new = {singular(w) for w in ew} - {singular(w) for w in ow} - STOP
    action = sorted({classes[c] for c, _, _ in v["actions"]
                     if mentions(ew, c) and not mentions(ow, c)})
    objects = sorted(new & v["objects"])
    scene = sorted(new & v["scene"])
    rows.append({**p, "new_words": sorted(new), "labelled_action": action,
                 "listed_object": objects, "scene": scene,
                 "suspect": bool(action or objects or scene)})

n = len(rows)
print(f"\nhard-irrelevant queries checked: {n}")
print(f"  edit introduces a labelled action of the video:   {rate(sum(bool(r['labelled_action']) for r in rows), n)}")
print(f"  edit introduces an object from the object list:   {rate(sum(bool(r['listed_object']) for r in rows), n)}")
print(f"  edit introduces the video's scene:                {rate(sum(bool(r['scene']) for r in rows), n)}")
print(f"  any of the three (suspect):                       {rate(sum(r['suspect'] for r in rows), n)}")

print("\nsuspect share by edit level (one edit = hardest):")
for level in ("hard", "medium", "easy"):
    sub = [r for r in rows if r["level"] == level]
    print(f"  {level:6s} {rate(sum(r['suspect'] for r in sub), len(sub))}")
print("\nsuspect share by edit category (a query can carry up to three):")
for cat, c in Counter(c for r in rows for c in r["cats"]).most_common():
    sub = [r for r in rows if cat in r["cats"]]
    print(f"  {cat:32s} {rate(sum(r['suspect'] for r in sub), len(sub))}")

with open(OUT / "hivtg_charades_audit.jsonl", "w", encoding="utf-8") as f:
    for r in rows:
        f.write(json.dumps(r) + "\n")
print(f"\nwrote {n} rows to {OUT / 'hivtg_charades_audit.jsonl'}")

suspects = [r for r in rows if r["suspect"]]
random.Random(SEED).shuffle(suspects)
print(f"\n{min(N_SHOW, len(suspects))} random suspects (seed {SEED}) for reading by hand:")
for i, r in enumerate(suspects[:N_SHOW], 1):
    print(f"[{i:02d}] {r['vid']} {r['level']:6s} {'+'.join(c.split('/')[1] for c in r['cats'])}")
    print(f"     original: {r['orig']}")
    print(f"     edited:   {r['edit']}")
    print(f"     new words {r['new_words']} | action {r['labelled_action']} | "
          f"object {r['listed_object']} | scene {r['scene']}")
