import csv
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
SEED, MAX_QUERIES, MAX_PER_CLASS, N_VIEW = 0, 450, 30, 20

# Same lexicon as audit_hivtg_negatives.py: surface forms of the 33 Charades verbs.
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
# Opposite actions on the same object, by Charades class.
REVERSE_PAIRS = [
    ("c008", "c006"), ("c027", "c025"), ("c041", "c039"), ("c048", "c046"), ("c090", "c089"),
    ("c113", "c112"), ("c143", "c142"),                                         # open / close
    ("c001", "c002"), ("c017", "c018"), ("c022", "c023"), ("c028", "c030"), ("c034", "c035"),
    ("c042", "c043"), ("c049", "c050"), ("c054", "c056"), ("c062", "c063"), ("c068", "c069"),
    ("c071", "c073"), ("c077", "c079"), ("c099", "c100"), ("c109", "c110"), ("c116", "c117"),
    ("c119", "c120"),                                                           # put / take
    ("c055", "c057"), ("c104", "c105"), ("c148", "c155"), ("c151", "c154"),     # on/off, dress, sit/stand
]
REVERSE = {a: b for a, b in REVERSE_PAIRS} | {b: a for a, b in REVERSE_PAIRS}
# "Putting on clothes" is dressing, which the lexicon reads as "Putting clothes somewhere".
WEARABLE_PUT_TAKE = {"c001", "c002", "c054", "c055", "c056", "c057"}
WEARING = re.compile(r"\b(put|puts|putting|take|takes|took|taking)\b( \w+){0,2} (on|off)\b")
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


def parse_query(query):  # TimeLens's timelens_data.parse_query, so keys match the runs
    return re.sub(r"\s+", " ", query).strip().strip(".").strip()


bench_path, charades, video_list, out = (Path(a) for a in sys.argv[1:5])
# Optional fifth argument: the folder of an earlier build whose queries and (query, video) items are left out.
exclude = Path(sys.argv[5]) if len(sys.argv) > 5 else None
out.mkdir(parents=True, exist_ok=True)
classes, obj_of, verb_of, obj_name, verb_name = {}, {}, {}, {}, {}
for line in (charades / "Charades_v1_classes.txt").read_text(encoding="utf-8").splitlines():
    code, name = line.strip().split(" ", 1)
    classes[code] = name
for line in (charades / "Charades_v1_mapping.txt").read_text(encoding="utf-8").splitlines():
    code, obj, verb = line.split()
    obj_of[code], verb_of[code] = obj, verb
for line in (charades / "Charades_v1_objectclasses.txt").read_text(encoding="utf-8").splitlines():
    code, name = line.strip().split(" ", 1)
    obj_name[code] = name
for line in (charades / "Charades_v1_verbclasses.txt").read_text(encoding="utf-8").splitlines():
    code, name = line.strip().split(" ", 1)
    verb_name[code] = name
assert set(verb_name.values()) == set(VERB_FORMS), "verb lexicon does not cover the Charades verbs"
assert all(obj_of[a] == obj_of[b] for a, b in REVERSE_PAIRS), "a reverse pair changes the object"
verb_forms = {code: set(VERB_FORMS[name].split()) for code, name in verb_name.items()}
obj_words = {code: {singular(w) for w in name.split("/")} for code, name in obj_name.items()}


def mentions(text_words, code):
    """True if the text names class `code`: its verb and (unless None) its object."""
    if not verb_forms[verb_of[code]] & set(text_words):
        return False
    return obj_of[code] == "o000" or bool(obj_words[obj_of[code]] & {singular(w) for w in text_words})


have = {l.strip()[:-4] for l in video_list.read_text(encoding="utf-8").splitlines() if l.strip().endswith(".mp4")}
videos = {}
with open(charades / "Charades_v1_test.csv", encoding="utf-8") as f:
    for row in csv.DictReader(f):
        if row["id"] not in have:
            continue
        spans = [(c, float(s), float(e)) for c, s, e in (a.split() for a in filter(None, row["actions"].split(";")))]
        videos[row["id"]] = {"actions": spans, "labelled": {c for c, _, _ in spans}, "scene": row["scene"],
                             "text": words(row["script"] + " " + row["descriptions"]),
                             "length": float(row["length"])}
bench = json.loads(bench_path.read_text(encoding="utf-8"))
assert set(bench) <= set(videos), f"{len(set(bench) - set(videos))} benchmark videos lack labels or files"
print(f"{len(bench)} Charades-TimeLens videos, {sum(len(v['queries']) for v in bench.values())} queries; "
      f"{len(videos)} labelled videos in the TimeLens copy")

rng = random.Random(SEED)
order = sorted(videos)
rng.shuffle(order)
kept, reasons = [], Counter()
for vid in sorted(bench):
    v = videos[vid]
    for raw, span in zip(bench[vid]["queries"], bench[vid]["spans"]):
        q = parse_query(raw)
        named = {c for c in classes if mentions(words(q), c)}
        own = {c for c, s, e in v["actions"] if c in named and min(e, span[1]) > max(s, span[0])}
        if len(own) != 1:
            reasons["names no labelled class overlapping its span" if not own else "names two or more"] += 1
            continue
        (target,) = own
        if len({c for c in named if obj_of[c] == obj_of[target]}) > 1 and obj_of[target] != "o000":
            reasons["names two classes on the same object"] += 1
            continue
        if target in WEARABLE_PUT_TAKE and WEARING.search(q.lower()):
            reasons["'put on' or 'take off' clothes or shoes (dressing, not placing)"] += 1
            continue

        def absent(u):
            return not (videos[u]["labelled"] & named) and not any(mentions(videos[u]["text"], c) for c in named)

        candidates = [u for u in order if u != vid and absent(u)]
        obj = obj_of[target]
        tiers = {
            "random": [u for u in candidates if obj == "o000" or not any(obj_of[c] == obj for c in videos[u]["labelled"])],
            "same_object": [u for u in candidates if obj != "o000" and videos[u]["scene"] == v["scene"]
                            and any(obj_of[c] == obj for c in videos[u]["labelled"])
                            and REVERSE.get(target) not in videos[u]["labelled"]],
            "reverse": [u for u in candidates if REVERSE.get(target) in videos[u]["labelled"]],
        }
        # Reverse: same scene when one exists, as for same_object.
        same_scene = [u for u in tiers["reverse"] if videos[u]["scene"] == v["scene"]]
        tiers["reverse"] = same_scene or tiers["reverse"]
        kept.append({"vid": vid, "query": q, "span": span, "duration": bench[vid]["duration"], "target": target,
                     "target_name": classes[target], "named": sorted(named),
                     "negatives": {t: (rng.choice(us) if us else None) for t, us in tiers.items()},
                     "n_candidates": {t: len(us) for t, us in tiers.items()}})
print(f"queries kept: {len(kept)}; dropped: {dict(reasons)}")
print("negatives available:", {t: sum(k["negatives"][t] is not None for k in kept) for t in ("random", "same_object", "reverse")})

if exclude:
    old = json.loads((exclude / "vneg_anno.json").read_text(encoding="utf-8"))
    old_map = json.loads((exclude / "vneg_map.json").read_text(encoding="utf-8"))
    old_queries = {(s["video"][:-4], s["query_text"], tuple(s["timestamp"])) for s in old}
    old_items = {(old[int(key.split(":")[0])]["query_text"], shown[:-4]) for key, shown in old_map.items()}

    def seen(k):
        shown = [k["vid"]] + [u for u in k["negatives"].values() if u]
        return (k["vid"], k["query"], tuple(k["span"])) in old_queries or any((k["query"], u) in old_items for u in shown)

    n_before = len(kept)
    kept = [k for k in kept if not seen(k)]
    print(f"left out {n_before - len(kept)} queries that are in {exclude} or repeat one of its (query, video) items; "
          f"{len(kept)} remain")

# Keep every query with a reverse negative, then fill with same_object ones, up to MAX_QUERIES.
with_rev = [k for k in kept if k["negatives"]["reverse"]]
rest = [k for k in kept if not k["negatives"]["reverse"] and k["negatives"]["same_object"]]
rng.shuffle(with_rev)
rng.shuffle(rest)
chosen, per_class = [], Counter()
for k in with_rev + rest:
    if len(chosen) < MAX_QUERIES and per_class[k["target"]] < MAX_PER_CLASS:
        chosen.append(k)
        per_class[k["target"]] += 1
print(f"chosen {len(chosen)} queries ({len(with_rev)} with a reverse negative) in {len({k['vid'] for k in chosen})} videos; "
      f"target classes: {Counter(k['target_name'] for k in chosen).most_common(8)}")
use = Counter(k["negatives"][t] for k in chosen for t in ("same_object", "reverse") if k["negatives"][t])
print(f"most reused negative videos: {use.most_common(3)}")

samples, video_map, meta = [], {}, {}
for i, k in enumerate(chosen):
    items = [("pos", True, k["vid"])] + [(t, False, k["negatives"][t]) for t in ("random", "same_object", "reverse")
                                         if k["negatives"][t]]
    samples.append({"video": f"{k['vid']}.mp4", "query_text": k["query"], "timestamp": k["span"],
                    "duration": k["duration"],
                    "GRPO": [{"q": k["query"], "r": r, "difficulty": t} for t, r, _ in items]})
    for j, (t, r, u) in enumerate(items):
        video_map[f"{i}:{j}"] = f"{u}.mp4"
        meta[f"{i}:{j}"] = {"tier": t, "shown": u, "target": k["target"], "target_name": k["target_name"],
                            "reverse_class": REVERSE.get(k["target"]), "shown_scene": videos[u]["scene"],
                            "own_scene": videos[k["vid"]]["scene"], "shown_length": videos[u]["length"]}
n_items = Counter(m["tier"] for m in meta.values())
print(f"items: {len(meta)} {dict(n_items)}")

view = []
for t in ("same_object", "reverse"):
    keys = sorted(key for key, m in meta.items() if m["tier"] == t)
    for key in random.Random(SEED + 1).sample(keys, min(N_VIEW, len(keys))):
        i = int(key.split(":")[0])
        view.append({"key": key, "tier": t, "vid": meta[key]["shown"], "query": samples[i]["query_text"],
                     "target_name": meta[key]["target_name"], "length": meta[key]["shown_length"]})
for name, obj in (("vneg_anno.json", samples), ("vneg_map.json", video_map), ("vneg_meta.json", meta),
                  ("vneg_view.json", view)):
    (out / name).write_text(json.dumps(obj, indent=1), encoding="utf-8")
print(f"wrote vneg_anno.json, vneg_map.json, vneg_meta.json and vneg_view.json ({len(view)} to view) to {out}")
for k in chosen[:6]:
    print(f"  {k['vid']} {k['query']!r} [{k['target_name']}] -> {k['negatives']}")
