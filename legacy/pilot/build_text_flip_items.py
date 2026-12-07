import csv
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
charades, out = Path(sys.argv[1]), Path(sys.argv[2])
SETS = [(name, Path(folder)) for name, folder in zip(sys.argv[3::2], sys.argv[4::2])]  # (name, folder) pairs
SEED = 15

# As build_vneg_pairs.py: the opposite-action class pairs and the surface forms of the Charades verbs.
REVERSE_PAIRS = [
    ("c008", "c006"), ("c027", "c025"), ("c041", "c039"), ("c048", "c046"), ("c090", "c089"),
    ("c113", "c112"), ("c143", "c142"),
    ("c001", "c002"), ("c017", "c018"), ("c022", "c023"), ("c028", "c030"), ("c034", "c035"),
    ("c042", "c043"), ("c049", "c050"), ("c054", "c056"), ("c062", "c063"), ("c068", "c069"),
    ("c071", "c073"), ("c077", "c079"), ("c099", "c100"), ("c109", "c110"), ("c116", "c117"),
    ("c119", "c120"),
    ("c055", "c057"), ("c104", "c105"), ("c148", "c155"), ("c151", "c154"),
]
REVERSE = {a: b for a, b in REVERSE_PAIRS} | {b: a for a, b in REVERSE_PAIRS}
# lemma: (base, third person, past, -ing); the extra surface forms of each lemma follow
FORMS = {
    "awaken": ("awaken", "awakens", "awakened", "awakening"), "close": ("close", "closes", "closed", "closing"),
    "cook": ("cook", "cooks", "cooked", "cooking"), "dress": ("dress", "dresses", "dressed", "dressing"),
    "drink": ("drink", "drinks", "drank", "drinking"), "eat": ("eat", "eats", "ate", "eating"),
    "fix": ("fix", "fixes", "fixed", "fixing"), "grasp": ("grasp", "grasps", "grasped", "grasping"),
    "hold": ("hold", "holds", "held", "holding"), "laugh": ("laugh", "laughs", "laughed", "laughing"),
    "lie": ("lie", "lies", "lay", "lying"), "make": ("make", "makes", "made", "making"),
    "open": ("open", "opens", "opened", "opening"),
    "photograph": ("photograph", "photographs", "photographed", "photographing"),
    "play": ("play", "plays", "played", "playing"), "pour": ("pour", "pours", "poured", "pouring"),
    "put": ("put", "puts", "put", "putting"), "run": ("run", "runs", "ran", "running"),
    "sit": ("sit", "sits", "sat", "sitting"), "smile": ("smile", "smiles", "smiled", "smiling"),
    "sneeze": ("sneeze", "sneezes", "sneezed", "sneezing"),
    "snuggle": ("snuggle", "snuggles", "snuggled", "snuggling"), "stand": ("stand", "stands", "stood", "standing"),
    "take": ("take", "takes", "took", "taking"), "talk": ("talk", "talks", "talked", "talking"),
    "throw": ("throw", "throws", "threw", "throwing"), "tidy": ("tidy", "tidies", "tidied", "tidying"),
    "turn": ("turn", "turns", "turned", "turning"), "undress": ("undress", "undresses", "undressed", "undressing"),
    "walk": ("walk", "walks", "walked", "walking"), "wash": ("wash", "washes", "washed", "washing"),
    "watch": ("watch", "watches", "watched", "watching"), "work": ("work", "works", "worked", "working"),
}
EXTRA = {"shut": ("close", 0), "shuts": ("close", 1), "shutting": ("close", 3), "pick": ("take", 0),
         "picks": ("take", 1), "picked": ("take", 2), "picking": ("take", 3), "taken": ("take", 2),
         "grab": ("grasp", 0), "grabs": ("grasp", 1), "grabbed": ("grasp", 2), "grabbing": ("grasp", 3),
         "place": ("put", 0), "places": ("put", 1), "placed": ("put", 2), "placing": ("put", 3),
         "look": ("watch", 0), "looks": ("watch", 1), "looked": ("watch", 2), "looking": ("watch", 3),
         "sip": ("drink", 0), "sips": ("drink", 1), "sipping": ("drink", 3), "toss": ("throw", 0),
         "tosses": ("throw", 1), "tossed": ("throw", 2), "tossing": ("throw", 3), "eaten": ("eat", 2)}
TENSE_OF = {f: (lemma, i) for lemma, fs in FORMS.items() for i, f in enumerate(fs)} | EXTRA
TENSE_OF["put"] = ("put", 2)  # bare "put" after a singular subject is past; a "to put" is re-read below
# one noun per Charades object, used when an edit names a new object; plural or mass nouns are never chosen as new
NOUN = {"o001": "bag", "o003": "blanket", "o004": "book", "o005": "box", "o006": "broom", "o007": "chair",
        "o008": "cabinet", "o010": "cup", "o011": "dish", "o012": "door", "o020": "laptop", "o023": "mirror",
        "o024": "notebook", "o025": "phone", "o026": "picture", "o027": "pillow", "o028": "refrigerator",
        "o029": "sandwich", "o032": "sofa", "o033": "table", "o034": "television", "o035": "towel",
        "o036": "vacuum", "o037": "window"}
DET = {"a", "an", "the", "his", "her", "their", "my", "some", "this", "that", "its"}
SOURCE = {"from", "off", "out", "into", "onto", "on", "in", "inside", "back", "away", "down", "up", "of"}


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
assert set(verb_name.values()) == set(FORMS), "verb table does not cover the Charades verbs"
obj_words = {code: {singular(w) for w in name.split("/")} for code, name in obj_name.items()}
lemma_forms = {lemma: set(fs) | {f for f, (l, _) in EXTRA.items() if l == lemma} for lemma, fs in FORMS.items()}


def mentions(text_words, code):  # as build_vneg_pairs.py
    if not lemma_forms[verb_name[verb_of[code]]] & set(text_words):
        return False
    return obj_of[code] == "o000" or bool(obj_words[obj_of[code]] & {singular(w) for w in text_words})


videos = {}
with open(charades / "Charades_v1_test.csv", encoding="utf-8") as f:
    for row in csv.DictReader(f):
        spans = [a.split()[0] for a in filter(None, row["actions"].split(";"))]
        videos[row["id"]] = {"labelled": set(spans), "text": words(row["script"] + " " + row["descriptions"])}


def absent(vid, code):  # the certification of every negative in the benchmark: not labelled, not named by the script
    return code not in videos[vid]["labelled"] and not mentions(videos[vid]["text"], code)


def tokens(q):
    return re.findall(r"[A-Za-z]+|[^A-Za-z\s]+", q)


def join(toks):
    s = " ".join(t for t in toks if t)
    s = re.sub(r"\s*([-'])\s*", r"\1", s)
    return re.sub(r"\s+([,.;!?])", r"\1", s)


def fix_article(toks):
    for i in range(len(toks) - 1):
        if toks[i].lower() in ("a", "an"):
            want = "an" if toks[i + 1][:1].lower() in "aeiou" else "a"
            toks[i] = want if toks[i].islower() else want.capitalize()
    return toks


def find_verb(toks, lemma):
    hits = [i for i, t in enumerate(toks) if t.lower() in lemma_forms[lemma]]
    return hits[0] if len(hits) == 1 else None


BLOCK = {"from", "on", "onto", "in", "into", "inside", "of", "to", "with", "at", "under", "behind", "next", "near", "by",
         "over", "and", ","}


def find_object(toks, code, after):
    """The object word of the verb's own noun phrase: no preposition between the verb and it."""
    hits = [i for i, t in enumerate(toks) if i > after and singular(t.lower()) in obj_words[code]]
    if not hits or any(t.lower() in BLOCK for t in toks[after + 1:hits[0]]):
        return None
    return hits[0]


def form(lemma, tense, cap):
    w = FORMS[lemma][tense]
    return w.capitalize() if cap else w


def tense_at(toks, i):
    lemma, tense = TENSE_OF[toks[i].lower()]
    if toks[i].lower() == "put" and i > 0 and toks[i - 1].lower() in ("to", "will", "can", "would", "should", "must"):
        tense = 0
    return tense


# Opposite-direction edits, by the lemma pair. Each returns the new token list or None.
def flip_open_close(toks, v, to_lemma):
    toks[v] = form(to_lemma, tense_at(toks, v), toks[v][0].isupper())
    return toks


CONTAINER = {"cabinet", "closet", "cupboard", "drawer", "box", "bag", "wardrobe", "refrigerator", "fridge", "pocket",
             "basket", "pantry", "bin", "case", "backpack", "purse", "suitcase"}
HAND = {"hand", "hands", "arm", "arms", "lap", "legs"}
NOT_PLACE = {"next", "aside", "behind", "beside", "under", "near", "over", "above", "below", "against", "around"}
CLAUSE_END = {"and", ",", "then", "while", "before", "after", "to", "with"}
PICK = {"take": "pick", "takes": "picks", "took": "picked", "taking": "picking"}


def noun_after(low, i):
    return next((low[k] for k in range(i + 1, min(len(low), i + 5)) if low[k] not in DET and low[k] != "of"), "")


def flip_take_put(toks, v, to_lemma):
    """Take <-> put inside the verb's own clause; None when its place phrase has no clean opposite."""
    low = [t.lower() for t in toks]
    tense, cap = tense_at(toks, v), toks[v][0].isupper()
    end = next((i for i in range(v + 1, len(toks)) if low[i] in CLAUSE_END), len(toks))
    span = range(v + 1, end)
    has = {low[i] for i in span}
    if has & (NOT_PLACE | HAND):
        return None
    out_ = list(toks)
    if to_lemma == "put":  # from take or pick
        if "down" in has:
            return None  # "takes down a laptop"
        out_[v] = form("put", tense, cap)
        for i in span:
            if low[i] == "up":
                out_[i] = "down"
            elif low[i] == "out":
                if i + 1 < end and low[i + 1] in ("of", "from"):
                    out_[i], out_[i + 1] = "into", ""
                else:
                    out_[i] = "away"
            elif low[i] in ("from", "off") and out_[i] == toks[i]:
                out_[i] = "into" if noun_after(low, i) in CONTAINER else "on"
        return [t for t in out_ if t]
    if "from" in has and has & {"into", "onto", "in", "on", "inside"}:
        return None  # a source and a destination
    if "down" in has:  # puts the cup down -> picks the cup up
        out_[v] = PICK[form("take", tense, False)]
        out_[v] = out_[v].capitalize() if cap else out_[v]
        for i in span:
            out_[i] = {"down": "up", "on": "from", "onto": "from"}.get(low[i], out_[i])
        return out_
    out_[v] = form("take", tense, cap)
    particle_out, placed = bool(has & {"away", "back"}), False
    for i in span:
        if low[i] in ("away", "back"):
            out_[i] = "out"
        elif low[i] in ("on", "onto") and not placed:  # only the first place phrase is where it was put
            out_[i], placed = "from", True
        elif low[i] in ("in", "into", "inside") and not placed:
            out_[i], placed = ("from" if particle_out else "out of"), True
    return out_


def flip_sit_stand(toks, v, to_lemma):
    tense = tense_at(toks, v)
    out_ = list(toks)
    out_[v] = form(to_lemma, tense, toks[v][0].isupper())
    nxt = v + 1 < len(toks) and toks[v + 1].lower()
    if to_lemma == "sit":
        if nxt == "up":
            out_[v + 1] = "down"
            if v + 2 < len(toks) and toks[v + 2].lower() == "from":
                out_[v + 2] = "on"
        elif nxt == "from":
            out_[v + 1] = "down on"
        else:
            out_.insert(v + 1, "down")
    else:
        if nxt == "down":
            out_[v + 1] = "up"
            if v + 2 < len(toks) and toks[v + 2].lower() in ("on", "in"):
                out_[v + 2] = "from"
        elif nxt in ("on", "in"):
            out_[v + 1] = "up from"
        else:
            out_.insert(v + 1, "up")
    return out_


def flip_on_off(toks, v):
    low = [t.lower() for t in toks]
    for i in range(v + 1, min(len(toks), v + 5)):
        if low[i] in ("on", "off"):
            out_ = list(toks)
            out_[i] = "off" if low[i] == "on" else "on"
            return out_
    return None


def reverse_edit(q, target):
    toks = tokens(q)
    lemma, to = verb_name[verb_of[target]], verb_name[verb_of[REVERSE[target]]]
    v = find_verb(toks, lemma)
    if v is None:
        return None, f"no single '{lemma}' verb"
    low = [t.lower() for t in toks]
    if {lemma, to} == {"open", "close"}:
        if any(re.match(r"(push|pull|slid)", w) for w in low[max(0, v - 3):v + 4]):
            return None, "'open' or 'close' next to push, pull or slide"
        return join(flip_open_close(list(toks), v, to)), None
    if {lemma, to} == {"take", "put"}:
        if target in ("c055", "c057"):
            return None, "dressing pair"
        if any(re.match(r"(picture|photo|selfie)", w) for w in low):
            return None, "taking pictures"
        new = flip_take_put(list(toks), v, to)
        return (join(new), None) if new else (None, "place phrase without a clean opposite")
    if {lemma, to} == {"sit", "stand"}:
        return join(flip_sit_stand(list(toks), v, to)), None
    if lemma == "turn":
        new = flip_on_off(list(toks), v)
        return (join(new), None) if new else (None, "no on/off after 'turn'")
    if {lemma, to} == {"dress", "undress"}:
        out_ = list(toks)
        out_[v] = form(to, tense_at(toks, v), toks[v][0].isupper())
        return join(out_), None
    return None, f"no rule for {lemma} -> {to}"


def class_tail(code):
    """The words between a class's verb and its object, e.g. 'from' in 'Drinking from a cup/glass/bottle'."""
    name = classes[code].lower().split()
    obj = obj_words[obj_of[code]]
    tail = []
    for w in name[1:]:
        if singular(w.split("/")[0]) in obj or any(singular(x) in obj for x in w.split("/")):
            break
        if w not in DET and w not in ("something", "somewhere", "some"):
            tail.append(w)
    return [] if verb_name[verb_of[code]] == "watch" else tail  # "Watching/Looking at": "watches the book"


# Words after the object that make an edited sentence implausible from its text alone, which would hand a
# text-only reader the answer: the object is referred to again, held on the body, or put in an odd place.
BAD_REST = {"it", "them", "hand", "hands", "pocket", "head", "shoulder", "shoulders", "themself", "themselves",
            "himself", "herself", "knees", "lap", "legs", "pan", "bowl", "handle", "rod", "sink", "toilet", "dryer",
            "machine", "wrap", "use"}


def blocked(toks, v, obj_i):
    low = [t.lower() for t in toks]
    if any(re.match(r"(push|pull|slid|jiggl)", w) for w in low):
        return "push, pull or slide"
    if set(low[obj_i + 1:]) & BAD_REST:
        return "the rest of the sentence depends on the object"
    return None


def verb_edit(q, target, new_code):
    toks = tokens(q)
    lemma = verb_name[verb_of[target]]
    v = find_verb(toks, lemma)
    if v is None:
        return None, f"no single '{lemma}' verb"
    obj_i = find_object(toks, obj_of[target], v)
    if obj_i is None:
        return None, "no object word after the verb"
    if blocked(toks, v, obj_i):
        return None, blocked(toks, v, obj_i)
    tense = tense_at(toks, v)
    new_lemma = verb_name[verb_of[new_code]]
    middle = [t for t in toks[v + 1:obj_i] if t.lower() not in ("up", "down", "out", "away", "back", "off", "on")]
    while middle and middle[0].lower() in SOURCE:  # "picks up from the shelf the cup" style leftovers
        middle = middle[1:]
    rest = toks[obj_i + 1:]
    if lemma in ("take", "put") and rest and rest[0].lower() in SOURCE:  # where it came from or went goes with the old verb
        rest = rest[next((i for i, t in enumerate(rest) if t.lower() in CLAUSE_END), len(rest)):]
    new = toks[:v] + [form(new_lemma, tense, toks[v][0].isupper())] + class_tail(new_code) + middle + [toks[obj_i]] + rest
    return join(fix_article(new)), None


DRESSING = {"c055", "c057", "c148", "c155"}
LARGE = {"o007", "o008", "o012", "o028", "o032", "o033", "o034", "o036", "o037"}  # chair, cabinet, door, fridge, sofa, ...
AFTER_OBJECT = {"from", "on", "onto", "in", "into", "out", "off", "to", "with", "and", "back", "away", "down", "up",
                "over", "under", "next", "behind", "near", "by", "at", "aside", "inside", "then", "while", ",", "."}


def object_edit(q, target, new_code):
    toks = tokens(q)
    lemma = verb_name[verb_of[target]]
    v = find_verb(toks, lemma)
    if v is None:
        return None, f"no single '{lemma}' verb"
    obj_i = find_object(toks, obj_of[target], v)
    if obj_i is None:
        return None, "no object word after the verb"
    if obj_i + 1 < len(toks) and toks[obj_i + 1].lower() not in AFTER_OBJECT:
        return None, "the object word modifies another noun"
    if blocked(toks, v, obj_i):
        return None, blocked(toks, v, obj_i)
    d = next((i for i in range(obj_i - 1, max(v, obj_i - 4), -1) if toks[i].lower() in DET), None)
    if d is None:
        new = toks[:obj_i] + ["a", NOUN[obj_of[new_code]]] + toks[obj_i + 1:]
    else:
        det = "a" if toks[d].lower() == "some" else toks[d]
        new = toks[:d] + [det, NOUN[obj_of[new_code]]] + toks[obj_i + 1:]
    return join(fix_article(new)), None


rows, reasons, samples = [], Counter(), []
for set_name, folder in SETS:
    anno = json.loads((folder / "vneg_anno.json").read_text(encoding="utf-8"))
    meta = json.loads((folder / "vneg_meta.json").read_text(encoding="utf-8"))
    queries = sorted({int(k.split(":")[0]) for k, m in meta.items() if m["tier"] == "reverse"})
    print(f"{set_name}: {len(queries)} queries with a reverse video")
    for qi in queries:
        own = meta[f"{qi}:0"]
        vid, target, q = own["shown"], own["target"], anno[qi]["query_text"]
        assert anno[qi]["video"] == vid + ".mp4" and anno[qi]["GRPO"][0]["q"] == q
        rng = random.Random(SEED * 1000 + qi + (0 if set_name == "held-out" else 500))
        edits = []
        rc = REVERSE[target]
        if absent(vid, rc):
            e, why = reverse_edit(q, target)
            edits.append(("t_reverse", e, rc, why))
        else:
            edits.append(("t_reverse", None, rc, "own video holds the opposite action"))
        obj = obj_of[target]
        same_obj = sorted(c for c in classes if obj != "o000" and obj_of[c] == obj and c not in (target, rc)
                          and verb_name[verb_of[c]] not in (verb_name[verb_of[target]], verb_name[verb_of[rc]])
                          and not classes[c].startswith(("Someone", "Somebody")) and c not in DRESSING
                          and verb_name[verb_of[c]] not in ("photograph", "put", "take")
                          and absent(vid, c))
        if same_obj:
            c = rng.choice(same_obj)
            e, why = verb_edit(q, target, c)
            edits.append(("t_verb", e, c, why))
        else:
            edits.append(("t_verb", None, None, "no other certified verb on this object"))
        other_obj = sorted(c for c in classes if verb_of[c] == verb_of[target] and obj_of[c] not in (obj, "o000")
                           and obj_of[c] in NOUN and classes[c].split()[0] == classes[target].split()[0]
                           and (obj_of[c] in LARGE) == (obj in LARGE) and absent(vid, c))
        if obj != "o000" and other_obj:
            c = rng.choice(other_obj)
            e, why = object_edit(q, target, c)
            edits.append(("t_object", e, c, why))
        else:
            edits.append(("t_object", None, None, "no other certified object for this verb"))
        grpo = [{"q": q, "r": True, "difficulty": "pos"}]
        for kind, e, c, why in edits:
            if e is None or e == q:
                reasons[f"{set_name} {kind}: {why or 'no change'}"] += 1
                continue
            grpo.append({"q": e, "r": False, "difficulty": kind})
            rows.append({"set": set_name, "query": qi, "kind": kind, "video": vid, "original": q, "edited": e,
                         "target": classes[target], "new_class": classes[c]})
        samples.append({"video": vid + ".mp4", "query_text": q, "timestamp": anno[qi]["timestamp"],
                        "duration": anno[qi]["duration"], "set": set_name, "set_query": qi, "GRPO": grpo})

out.mkdir(parents=True, exist_ok=True)
# run_rarft.py keys items as sample:position; the table maps each key back to its held-out query and edit kind
keyed = {}
for s, smp in enumerate(samples):
    for j, g in enumerate(smp["GRPO"]):
        keyed[f"{s}:{j}"] = {"set": smp["set"], "set_query": smp["set_query"], "kind": g["difficulty"], "query": g["q"]}
(out / "tflip_anno.json").write_text(json.dumps(samples, indent=1), encoding="utf-8", newline="\n")
(out / "tflip_keys.json").write_text(json.dumps(keyed, indent=1), encoding="utf-8", newline="\n")
with open(out / "tflip_items.csv", "w", encoding="utf-8", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
# Run: every held-out edit, plus the development set's opposite-action flips (too few on held-out alone).
# Excluded after reading every edited sentence, before any model saw them: no sensible place phrase.
MANUAL_EXCLUDE = {("development", 158, "t_reverse")}
run_keys = [k for k, x in keyed.items() if x["kind"] != "pos" and (x["set"], x["set_query"], x["kind"]) not in MANUAL_EXCLUDE
            and (x["set"] == "held-out" or x["kind"] == "t_reverse")]
assert all((x["set"], x["set_query"], x["kind"]) in {(r["set"], r["query"], r["kind"]) for r in rows} for x in keyed.values()
           if x["kind"] != "pos") and len(MANUAL_EXCLUDE) == sum((x["set"], x["set_query"], x["kind"]) in MANUAL_EXCLUDE
                                                             for x in keyed.values())
(out / "tflip_run_keys.json").write_text(json.dumps(run_keys), encoding="utf-8", newline="\n")
print("edits made:", dict(Counter((r["set"], r["kind"]) for r in rows)))
print("not made:", dict(reasons))
print("to run:", dict(Counter((keyed[k]["set"], keyed[k]["kind"]) for k in run_keys)), f"= {len(run_keys)} items per model")
