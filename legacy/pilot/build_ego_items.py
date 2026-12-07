import ast
import csv
import hashlib
import io
import json
import random
import re
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ego_zip, sta_path, charades, out = (Path(a) for a in sys.argv[1:5])
SEED, MAX_QUERIES, MAX_PER_CLASS = int(sys.argv[5]), 300, 20

# Word lists and opposite pairs read from the Charades builder, so the two datasets follow one rule.
builder = ast.parse((Path(__file__).parent / "build_vneg_pairs.py").read_text(encoding="utf-8"))
consts = {t.targets[0].id: ast.literal_eval(t.value) for t in builder.body
          if isinstance(t, ast.Assign) and isinstance(t.targets[0], ast.Name)
          and t.targets[0].id in ("VERB_FORMS", "REVERSE_PAIRS", "WEARABLE_PUT_TAKE")}
assert len(consts) == 3, consts.keys()
REVERSE = {a: b for a, b in consts["REVERSE_PAIRS"]} | {b: a for a, b in consts["REVERSE_PAIRS"]}
WEARING = re.compile(r"\b(put|puts|putting|take|takes|took|taking)\b( \w+){0,2} (on|off)\b")  # as in build_vneg_pairs.py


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


def parse_query(query):  # as in build_vneg_pairs.py (TimeLens's parse_query)
    return re.sub(r"\s+", " ", query).strip().strip(".").strip()


def table(name):
    return dict(l.strip().split(" ", 1) for l in (charades / name).read_text(encoding="utf-8").splitlines())


classes, obj_name, verb_name = table("Charades_v1_classes.txt"), table("Charades_v1_objectclasses.txt"), table("Charades_v1_verbclasses.txt")
obj_of, verb_of = {}, {}
for line in (charades / "Charades_v1_mapping.txt").read_text(encoding="utf-8").splitlines():
    code, obj, verb = line.split()
    obj_of[code], verb_of[code] = obj, verb
verb_forms = {code: set(consts["VERB_FORMS"][name].split()) for code, name in verb_name.items()}
obj_words = {code: {singular(w) for w in name.split("/")} for code, name in obj_name.items()}


def mentions(text_words, code):
    if not verb_forms[verb_of[code]] & set(text_words):
        return False
    return obj_of[code] == "o000" or bool(obj_words[obj_of[code]] & {singular(w) for w in text_words})


def spans(field):
    return [(c, float(s), float(e)) for c, s, e in (a.split() for a in filter(None, field.split(";")))]


third = {}
for split in ("train", "test"):
    with open(charades / f"Charades_v1_{split}.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            third[r["id"]] = spans(r["actions"])
z = zipfile.ZipFile(ego_zip)
assert (z.read("CharadesEgo/Charades_v1_classes.txt").decode("utf-8").split()
        == (charades / "Charades_v1_classes.txt").read_text(encoding="utf-8").split()), "Charades-Ego uses other classes"
ego = {}
for split in ("train", "test"):
    for r in csv.DictReader(io.StringIO(z.read(f"CharadesEgo/CharadesEgo_v1_{split}.csv").decode("utf-8"))):
        if r["egocentric"] != "Yes" or not r["actions"].strip():
            continue
        acts = spans(r["actions"])
        ego[r["id"]] = {"actions": acts, "labelled": {c for c, _, _ in acts}, "scene": r["scene"], "split": split,
                        "text": words(r["script"] + " " + r["descriptions"]), "length": float(r["length"]),
                        "third": r["charades_video"]}
bad = [(k, c, s, e, v["length"]) for k, v in ego.items() for c, s, e in v["actions"] if not 0 <= s <= e <= v["length"] + 0.5]
print(f"{len(ego)} labelled egocentric videos; {len(bad)} labels outside [0, length + 0.5 s], e.g. {bad[:3]}")
sta = defaultdict(list)
for line in sta_path.read_text(encoding="utf-8").splitlines():
    head, sentence = line.split("##")
    vid, s, e = head.split()
    sta[vid].append((float(s), float(e), sentence))
print(f"Charades-STA train: {sum(len(v) for v in sta.values())} sentences on {len(sta)} videos")

rng = random.Random(SEED)
order = sorted(ego)
rng.shuffle(order)
kept, reasons = [], Counter()
for eid in sorted(ego):
    v = ego[eid]
    for s, e, raw in sta.get(v["third"], []):
        q = parse_query(raw)
        named = {c for c in classes if mentions(words(q), c)}
        own = {c for c, a, b in third.get(v["third"], []) if c in named and min(b, e) > max(a, s)}
        if len(own) != 1:
            reasons["names no labelled class overlapping its span" if not own else "names two or more"] += 1
            continue
        (target,) = own
        if len({c for c in named if obj_of[c] == obj_of[target]}) > 1 and obj_of[target] != "o000":
            reasons["names two classes on the same object"] += 1
            continue
        if target in consts["WEARABLE_PUT_TAKE"] and WEARING.search(q.lower()):
            reasons["'put on' or 'take off' clothes or shoes"] += 1
            continue
        here = [(a, b) for c, a, b in v["actions"] if c == target]
        if len(here) != 1:
            reasons["class not labelled exactly once in the egocentric video"] += 1
            continue
        (a, b), = here
        if not 0 <= a < b <= v["length"]:
            reasons["egocentric span outside [0, length]"] += 1
            continue

        def absent(u):
            return not (ego[u]["labelled"] & named) and not any(mentions(ego[u]["text"], c) for c in named)

        candidates = [u for u in order if u != eid and absent(u)]
        obj = obj_of[target]
        tiers = {
            "random": [u for u in candidates if obj == "o000" or not any(obj_of[c] == obj for c in ego[u]["labelled"])],
            "same_object": [u for u in candidates if obj != "o000" and ego[u]["scene"] == v["scene"]
                            and any(obj_of[c] == obj for c in ego[u]["labelled"]) and REVERSE.get(target) not in ego[u]["labelled"]],
            "reverse": [u for u in candidates if REVERSE.get(target) in ego[u]["labelled"]],
        }
        same_scene = [u for u in tiers["reverse"] if ego[u]["scene"] == v["scene"]]
        tiers["reverse"] = same_scene or tiers["reverse"]
        kept.append({"vid": eid, "query": q, "span": [a, b], "duration": v["length"], "target": target,
                     "negatives": {t: (rng.choice(us) if us else None) for t, us in tiers.items()}})
print(f"queries kept: {len(kept)}; dropped: {dict(reasons)}")

with_rev = [k for k in kept if k["negatives"]["reverse"]]
rng.shuffle(with_rev)
chosen, per_class, used = [], Counter(), set()
for k in with_rev:
    if len(chosen) < MAX_QUERIES and per_class[k["target"]] < MAX_PER_CLASS and (k["vid"], k["query"]) not in used:
        chosen.append(k)
        per_class[k["target"]] += 1
        used.add((k["vid"], k["query"]))
assert len(chosen) == MAX_QUERIES, f"only {len(chosen)} queries with a reverse negative"
print(f"chosen {len(chosen)} queries in {len({k['vid'] for k in chosen})} egocentric videos; "
      f"target classes: {Counter(classes[k['target']] for k in chosen).most_common(8)}")

samples, video_map, meta = [], {}, {}
for i, k in enumerate(chosen):
    items = [("pos", True, k["vid"])] + [(t, False, k["negatives"][t]) for t in ("random", "same_object", "reverse")
                                         if k["negatives"][t]]
    samples.append({"video": f"{k['vid']}.mp4", "query_text": k["query"], "timestamp": k["span"], "duration": k["duration"],
                    "GRPO": [{"q": k["query"], "r": r, "difficulty": t} for t, r, _ in items]})
    for j, (t, r, u) in enumerate(items):
        video_map[f"{i}:{j}"] = f"{u}.mp4"
        meta[f"{i}:{j}"] = {"tier": t, "shown": u, "target": k["target"], "target_name": classes[k["target"]],
                            "reverse_class": REVERSE.get(k["target"]), "shown_scene": ego[u]["scene"],
                            "own_scene": ego[k["vid"]]["scene"], "shown_length": ego[u]["length"],
                            "third_person_source": ego[k["vid"]]["third"]}
for key, m in meta.items():  # every negative certified absent by the labels, every own video certified present
    labelled = ego[m["shown"]]["labelled"]
    assert (m["target"] in labelled) == (m["tier"] == "pos"), key
    if m["tier"] == "reverse":
        assert m["reverse_class"] in labelled, key
print(f"items: {len(meta)} {dict(Counter(m['tier'] for m in meta.values()))}; "
      f"videos to extract: {len(set(video_map.values()))}")

out.mkdir(parents=True, exist_ok=True)
sources = {"seed": SEED, "max_queries": MAX_QUERIES, "max_per_class": MAX_PER_CLASS,
           "CharadesEgo.zip": {"url": "https://ai2-public-datasets.s3-us-west-2.amazonaws.com/charades/CharadesEgo.zip",
                               "sha256": hashlib.sha256(ego_zip.read_bytes()).hexdigest()},
           "charades_sta_train.txt": {"url": "https://raw.githubusercontent.com/microsoft/VideoX/"
                                             "1744b2159c3d11694f94dab4fcde8660c685e79a/2D-TAN/data/Charades-STA/charades_sta_train.txt",
                                      "sha256": hashlib.sha256(sta_path.read_bytes()).hexdigest()},
           "build_vneg_pairs.py": hashlib.sha256((Path(__file__).parent / "build_vneg_pairs.py").read_bytes()).hexdigest(),
           "build_ego_items.py": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
# Yes/no lists for the frame-flip score, in the format of build_contrast_items.py and build_flip_other_items.py.
tier_name = {"pos": "own_video", "reverse": "real_reverse", "random": "random", "same_object": "same_object"}
flip = {key: {"shown": f"{m['shown']}.mp4", "tier": tier_name[m["tier"]], "clip": None,
              "action": m["target_name"].lower(), "asks": m["target"]}
        for key, m in meta.items()}
cx_flip = {k: v for k, v in flip.items() if v["tier"] in ("own_video", "real_reverse")}
cx_flip_other = {k: v for k, v in flip.items() if v["tier"] in ("random", "same_object")}
for name, obj in (("vneg_anno.json", samples), ("vneg_map.json", video_map), ("vneg_meta.json", meta),
                  ("sources.json", sources), ("cx_flip.json", cx_flip), ("cx_flip_other.json", cx_flip_other)):
    (out / name).write_text(json.dumps(obj, indent=1), encoding="utf-8")
(out / "videos.txt").write_text("".join(f"{v}\n" for v in sorted(set(video_map.values()))), encoding="utf-8", newline="\n")
print(f"wrote vneg_anno.json, vneg_map.json, vneg_meta.json, sources.json, cx_flip.json ({len(cx_flip)}), "
      f"cx_flip_other.json ({len(cx_flip_other)}) and videos.txt to {out}")
for k in chosen[:6]:
    print(f"  {k['vid']} {k['query']!r} [{classes[k['target']]}] {k['span']} -> {k['negatives']}")
