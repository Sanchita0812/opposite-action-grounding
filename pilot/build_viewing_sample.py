import ast
import csv
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
heldout, probes_path, charades, video_list, out = (Path(a) for a in sys.argv[1:6])
seed = int(sys.argv[6])
sizes = {g: int(n) for g, n in (x.split("=") for x in sys.argv[7].split(","))}
viewers = sys.argv[8].split(",")
excluded = json.loads(Path(sys.argv[9]).read_text(encoding="utf-8")) if len(sys.argv) > 9 else []
GROUPS = ["pos", "random", "same_object", "reverse", "hrvtg_contradicted", "hrvtg_plain"]
assert set(sizes) <= set(GROUPS), sizes

# Word lists and opposite pairs exactly as hrvtg_label_audit.py reads them, so its 334 of 930 is reproduced.
here = Path(__file__).parent
lists = {t.targets[0].id: ast.literal_eval(t.value)
         for t in ast.parse((here / "flag_vneg_clean.py").read_text(encoding="utf-8")).body
         if isinstance(t, ast.Assign) and isinstance(t.targets[0], ast.Name)
         and t.targets[0].id in ("BASE_VERBS", "EXTRA_VERBS", "EXTRA_OBJECTS")}
assert len(lists) == 3, lists.keys()
pairs = next(ast.literal_eval(t.value) for t in ast.parse((here / "build_vneg_pairs.py").read_text(encoding="utf-8")).body
             if isinstance(t, ast.Assign) and getattr(t.targets[0], "id", "") == "REVERSE_PAIRS")
reverse = {a: b for a, b in pairs} | {b: a for a, b in pairs}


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


def table(name):
    return dict(l.strip().split(" ", 1) for l in (charades / name).read_text(encoding="utf-8").splitlines())


classes, obj_name, verb_name = table("Charades_v1_classes.txt"), table("Charades_v1_objectclasses.txt"), table("Charades_v1_verbclasses.txt")
obj_of, verb_of = {}, {}
for line in (charades / "Charades_v1_mapping.txt").read_text(encoding="utf-8").splitlines():
    code, obj, verb = line.split()
    obj_of[code], verb_of[code] = obj, verb
verb_forms = {c: set((lists["BASE_VERBS"][n] + " " + lists["EXTRA_VERBS"].get(n, "")).split()) for c, n in verb_name.items()}
obj_words = {c: {singular(w) for w in n.split("/")} | {singular(w) for w in lists["EXTRA_OBJECTS"].get(n, "").split()}
             for c, n in obj_name.items()}


def named(query):
    ws = words(query)
    sw = {singular(w) for w in ws}
    return {c for c in classes if verb_forms[verb_of[c]] & set(ws) and (obj_of[c] == "o000" or obj_words[obj_of[c]] & sw)}


labels, length = {}, {}
with open(charades / "Charades_v1_test.csv", encoding="utf-8") as f:
    for r in csv.DictReader(f):
        labels[r["id"]] = [(a.split()[0], float(a.split()[1]), float(a.split()[2])) for a in r["actions"].split(";") if a.strip()]
        length[r["id"]] = float(r["length"])
in_shard = {l.strip().removesuffix(".mp4") for l in video_list.read_text(encoding="utf-8").splitlines() if l.strip()}


def shown_labels(vid):
    return [f"{classes[c]} {s:.1f}-{e:.1f}s" for c, s, e in sorted(labels[vid], key=lambda x: x[1])]


# D-030: "Holding X" is no negative when the shown video takes, puts or throws X; holding is part of handling it.
HANDLING = {"take", "put", "throw", "tidy", "grasp", "dress", "undress", "wash", "fix"}
pools = {g: [] for g in GROUPS}
holding_dropped = []
anno = json.loads((heldout / "vneg_anno.json").read_text(encoding="utf-8"))
vmap = json.loads((heldout / "vneg_map.json").read_text(encoding="utf-8"))
meta = json.loads((heldout / "vneg_meta.json").read_text(encoding="utf-8"))
assert set(vmap) == set(meta), "map and meta disagree on items"
for key, m in meta.items():
    vid = vmap[key].removesuffix(".mp4")
    assert vid == m["shown"] and vid in in_shard and vid in labels, key
    t = m["target"]
    if m["tier"] == "same_object" and verb_name[verb_of[t]] == "hold" and any(
            obj_of[c] == obj_of[t] and verb_name[verb_of[c]] in HANDLING for c, _, _ in labels[vid]):
        holding_dropped.append(key)
        continue
    q = int(key.split(":")[0])
    pools[m["tier"]].append({"source": "ours", "key": key, "query": f"ours:{q}", "video": vid,
                             "sentence": anno[q]["query_text"], "group": m["tier"],
                             "labels_say": "happens" if m["tier"] == "pos" else "absent",
                             "action": m["target_name"], "opposite": classes[m["reverse_class"]] if m["reverse_class"] else None,
                             "video_labels": shown_labels(vid)})

probes = json.loads(probes_path.read_text(encoding="utf-8"))
missing_video = Counter()
for vid, x in probes.items():
    for i, e in enumerate(x["events"]):
        q = e["counterfactuals"].get("action_inversion")
        if not q:
            continue
        own = {c for c in named(e["original_query"]) if c in reverse}
        if len(own) != 1:
            continue
        (a,) = own
        if reverse[a] not in named(q):
            continue
        group = "hrvtg_contradicted" if reverse[a] in {c for c, _, _ in labels[vid]} else "hrvtg_plain"
        if vid not in in_shard:
            missing_video[group] += 1
            continue
        pools[group].append({"source": "hrvtg", "key": f"hrvtg:{vid}:{i}", "query": f"hrvtg:{vid}:{i}", "video": vid,
                             "sentence": q, "group": group,
                             "labels_say": "happens" if group == "hrvtg_contradicted" else "absent",
                             "action": classes[reverse[a]], "opposite": classes[a],
                             "original_query": e["original_query"], "video_labels": shown_labels(vid)})
print("held-out same_object items dropped as holding (D-030):", len(holding_dropped), sorted(holding_dropped))
assert len(holding_dropped) == 14, len(holding_dropped)
print("pools:", {g: len(p) for g, p in pools.items()})
print("HRVTG probes dropped, video not in the shard:", dict(missing_video))
total = len(pools["hrvtg_contradicted"]) + len(pools["hrvtg_plain"]) + sum(missing_video.values())
assert total == 930 and len(pools["hrvtg_contradicted"]) + missing_video["hrvtg_contradicted"] == 334, total

skip_keys = {x["key"] for x in excluded}
used_queries = {x["query"] for x in excluded}
rng = random.Random(seed)
sample = []
for g in GROUPS:
    if g not in sizes:
        continue
    pool = sorted((x for x in pools[g] if x["key"] not in skip_keys), key=lambda x: x["key"])
    picked = []
    for x in rng.sample(pool, len(pool)):
        if len(picked) == sizes[g]:
            break
        if x["query"] not in used_queries:
            picked.append(x)
            used_queries.add(x["query"])
    assert len(picked) == sizes[g], (g, len(picked))
    sample += picked
rng.shuffle(sample)

def shown_sentence(s):
    s = s.strip().rstrip(".").strip()
    return s[0].upper() + s[1:]


width = len(str(len(sample)))
for i, x in enumerate(sample):
    x["item"] = f"V{i + 1:0{width}d}"
    x["viewers"] = sorted({viewers[i % len(viewers)], viewers[(i + 1) % len(viewers)]})
    x["length"] = length[x["video"]]
    x["shown"] = shown_sentence(x["sentence"])

out.mkdir(parents=True, exist_ok=True)
(out / "key.json").write_text(json.dumps(sample, indent=1, ensure_ascii=False), encoding="utf-8")
for v in viewers:
    with open(out / f"items_{v}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["item", "video", "sentence"])
        for x in sample:
            if v in x["viewers"]:
                w.writerow([x["item"], f"{x['video']}.mp4", x["shown"]])
videos = sorted({x["video"] for x in sample})
for v in viewers:  # paths inside the shard for tar -xzf charades_shard_01.tar.gz -T videos_<viewer>.txt; LF lines,
    # since a CRLF list leaves \r in each name for any tar that does not strip it
    mine = sorted({x["video"] for x in sample if v in x["viewers"]})
    (out / f"videos_{v}.txt").write_text("".join(f"charades/{m}.mp4\n" for m in mine), encoding="utf-8", newline="\n")
per_viewer = Counter(v for x in sample for v in x["viewers"])
print(f"{len(sample)} items, {len(videos)} videos;", "per group:", dict(Counter(x["group"] for x in sample)),
      "per viewer:", dict(per_viewer))
