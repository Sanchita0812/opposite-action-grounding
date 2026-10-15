import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))  # build_vneg_pairs.py sits next to this file
anno_path, meta_path, charades, out = (Path(a) for a in sys.argv[1:5])
sys.argv = [sys.argv[0]]  # build_vneg_pairs.py runs on import only through its __main__-free top level
import csv  # noqa: E402

BASE_VERBS = {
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
# Synonyms seen in viewing, or plain in Charades-TimeLens wording.
EXTRA_VERBS = {
    "eat": "bite bites biting munch munches chew chews snack snacks",
    "watch": "read reads reading view views stare stares staring glance glances",
    "photograph": "picture pictures photo photos selfie selfies snap snaps",
    "hold": "carry carries carried carrying",
    "take": "lift lifts lifted lifting remove removes removed removing fetch fetches fetched grab grabs grabbed",
    "put": "set sets setting lay lays",
    "close": "slam slams slammed",
    "tidy": "fold folds folded folding clean cleans cleaned cleaning organize organizes organized arrange arranges",
    "wash": "rinse rinses rinsed scrub scrubs scrubbed",
}
EXTRA_OBJECTS = {
    "refrigerator": "fridge freezer",
    "closet/cabinet": "cupboard wardrobe armoire pantry drawer locker",
    "television": "tv",
    "phone/camera": "cellphone smartphone",
    "laptop": "computer",
    "cup/glass/bottle": "mug",
    "dish": "plate bowl",
    "clothes": "shirt jacket sweater coat clothing jeans pant sock",
    "blanket": "comforter quilt",
    "bag": "backpack purse",
    "light": "lamp",
    "paper/notebook": "homework note",
}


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
assert set(verb_name.values()) == set(BASE_VERBS), "verb lexicon does not cover the Charades verbs"
assert set(EXTRA_VERBS) <= set(BASE_VERBS) and set(EXTRA_OBJECTS) <= set(obj_name.values()), "unknown key"
verb_forms = {code: set((BASE_VERBS[n] + " " + EXTRA_VERBS.get(n, "")).split()) for code, n in verb_name.items()}
obj_words = {code: {singular(w) for w in n.split("/")} | {singular(w) for w in EXTRA_OBJECTS.get(n, "").split()}
             for code, n in obj_name.items()}


def named(query):
    ws = words(query)
    sw = {singular(w) for w in ws}
    return {c for c in classes if verb_forms[verb_of[c]] & set(ws)
            and (obj_of[c] == "o000" or bool(obj_words[obj_of[c]] & sw))}


with open(charades / "Charades_v1_test.csv", encoding="utf-8") as f:
    labelled = {r["id"]: {a.split()[0] for a in r["actions"].split(";") if a} for r in csv.DictReader(f)}
anno = json.loads(anno_path.read_text(encoding="utf-8"))
meta = json.loads(meta_path.read_text(encoding="utf-8"))
flags = {}
for key, m in meta.items():
    if m["tier"] == "pos":
        continue
    query = anno[int(key.split(":")[0])]["query_text"]
    hit = sorted(classes[c] for c in named(query) & labelled[m["shown"]])
    flags[key] = {"clean": not hit, "labelled_in_shown": hit}
out.write_text(json.dumps(flags, indent=0), encoding="utf-8")
for tier in ("random", "same_object", "reverse"):
    keys = [k for k, m in meta.items() if m["tier"] == tier]
    bad = sum(not flags[k]["clean"] for k in keys)
    print(f"{tier:12s} {len(keys):4d} items, {bad:3d} flagged ({100 * bad / len(keys):.1f}%), {len(keys) - bad} clean")
print(f"wrote {out}")
