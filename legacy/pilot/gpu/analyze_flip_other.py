import json
import math
import random
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))  # decline_rule.py sits next to this file
from decline_rule import DECLINED, classify  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
heldout, dev_summary, items_path = (Path(a) for a in sys.argv[1:4])
run_dirs = [Path(a) for a in sys.argv[4:]]
DRAWS, LINE = 2000, 10.0
KINDS = ("pos", "random", "same_object", "reverse")
WORDING = {"Time-R1-7B"}  # reported beside the pre-registered rule, as in rounds 2 to 8


def read(path):
    rows = {}
    with open(path, encoding="utf-8") as f:
        for l in f:
            if l.strip():
                (k, v), = json.loads(l).items()
                rows[k] = v
    return rows


def margin(row):
    return row["logit_yes"] - row["logit_no"]


def interval(values):
    s = sorted(values)
    return s[int(0.025 * len(s))], s[int(0.975 * len(s)) - 1]


anno = json.loads((heldout / "vneg_anno.json").read_text(encoding="utf-8"))
meta = json.loads((heldout / "vneg_meta.json").read_text(encoding="utf-8"))
other = json.loads(items_path.read_text(encoding="utf-8"))
dev = json.loads(dev_summary.read_text(encoding="utf-8"))["models"]
by_query = defaultdict(dict)
for k, m in meta.items():
    by_query[int(k.split(":")[0])][m["tier"]] = k
paired = sorted(q for q, d in by_query.items() if "reverse" in d)
assert len(paired) == 295 and all("random" in by_query[q] for q in paired), "each reverse query needs a random video"
scope = {"pos": [by_query[q]["pos"] for q in paired], "reverse": [by_query[q]["reverse"] for q in paired],
         "random": sorted(k for k, it in other.items() if it["tier"] == "random"),
         "same_object": sorted(k for k, it in other.items() if it["tier"] == "same_object")}
videos = defaultdict(list)
for q in by_query:
    videos[anno[q]["video"]].append(q)
video_ids = sorted(videos)
print(f"own and reverse on {len(paired)} pairs, random {len(scope['random'])}, same_object {len(scope['same_object'])}")

summary = {}
for d in run_dirs:
    tag = d.name
    g = read(d / "charades-heldout.jsonl")
    fw = {**read(d / "charades-heldout-yesno.jsonl"), **read(d / "charades-heldout-other-yesno.jsonl")}
    bw = {**read(d / "charades-heldout-yesno-bwd.jsonl"), **read(d / "charades-heldout-other-yesno-bwd.jsonl")}
    keys = [k for ks in scope.values() for k in ks]
    assert len(g) == 1551 and set(keys) <= set(fw) and set(keys) <= set(bw), f"{tag}: rows missing"
    assert len(fw) == len(bw) == 590 + len(other), f"{tag}: yes/no rows {len(fw)}, {len(bw)}"
    off = [k for k in keys if fw[k]["frames_tchw"] != g[k]["frames_tchw"] or bw[k]["frames_tchw"] != g[k]["frames_tchw"]]
    assert not off, f"{tag}: {len(off)} yes/no rows differ from the grounding run's frames, e.g. {off[:3]}"
    assert all(math.isfinite(margin(x[k])) for x in (fw, bw) for k in keys), f"{tag}: a score is not a number"
    assert max(abs(margin(bw[k]) - margin(fw[k])) for k in scope["random"]) > 1e-3, f"{tag}: backwards equals forwards"
    score = {"ABS": {k: -margin(fw[k]) for k in keys}, "FLIP": {k: margin(bw[k]) - margin(fw[k]) for k in keys}}

    out = {}
    for rule_name, wording in (("pre-registered", False), ("wording", True)):
        if wording and tag not in WORDING:
            continue
        cls = {k: classify(g[k]["output"], mixed_by_wording=wording)[0] for k in keys}
        t = {n: dev[tag][rule_name]["B5"][n]["threshold"] for n in ("ABS", "FLIP")}
        dec = {"alone": {k: cls[k] in DECLINED for k in keys}}
        for n in ("ABS", "FLIP"):
            dec[n] = {k: dec["alone"][k] or score[n][k] > t[n] for k in keys}

        def rate(how, ks):
            return 100 * sum(dec[how][k] for k in ks) / len(ks)

        def gap(how, qs):
            return rate(how, [by_query[q]["random"] for q in qs]) - rate(how, [by_query[q]["reverse"] for q in qs])

        rng, draws = random.Random(0), []
        for _ in range(DRAWS):
            qs = [q for v in (rng.choice(video_ids) for _ in video_ids) for q in videos[v] if q in set(paired)]
            draws.append({how: gap(how, qs) for how in ("alone", "FLIP")} | {"change": gap("FLIP", qs) - gap("alone", qs)})
        unread = sum(cls[k] == "no answer" for k in keys)
        print(f"\n=== {tag} ({rule_name} decline rule); unreadable answers {unread}")
        print(f"  declined %       {'own':>6s} {'random':>7s} {'same_obj':>9s} {'reverse':>8s}")
        res = {"thresholds": t, "unread": unread}
        for how in ("alone", "ABS", "FLIP"):
            r = {kind: rate(how, scope[kind]) for kind in KINDS}
            res[f"declined_{how}"] = r
            print(f"  {how:15s} {r['pos']:6.1f} {r['random']:7.1f} {r['same_object']:9.1f} {r['reverse']:8.1f}")
        for kind in ("random", "same_object"):
            print(f"  extra declines on {kind}: ABS {res['declined_ABS'][kind] - res['declined_alone'][kind]:+.1f}, "
                  f"FLIP {res['declined_FLIP'][kind] - res['declined_alone'][kind]:+.1f}")
        for how in ("alone", "FLIP"):
            lo, hi = interval([x[how] for x in draws])
            res[f"gap_{how}"] = [gap(how, paired), lo, hi]
            print(f"  random minus reverse on the {len(paired)} paired queries, {how:5s}: {gap(how, paired):+5.1f} [{lo:+5.1f}, {hi:+5.1f}]")
        lo, hi = interval([x["change"] for x in draws])
        res["gap_change"] = [gap("FLIP", paired) - gap("alone", paired), lo, hi]
        print(f"  change in the gap with FLIP: {res['gap_change'][0]:+5.1f} [{lo:+5.1f}, {hi:+5.1f}]")
        g_lo, g_hi = res["gap_FLIP"][1:]
        res["verdict"] = "gap closed" if g_hi < LINE else "gap remains" if g_lo > LINE else "partly closed"
        print(f"  verdict (10-point line): {res['verdict']}")
        out[rule_name] = res
    summary[tag] = out

verdicts = {t: s["pre-registered"]["verdict"] for t, s in summary.items()}
print(f"\nrule fixed before the run: {verdicts}")
dest = run_dirs[0].parent / "flip_other_summary.json"
dest.write_text(json.dumps({"models": summary, "verdicts": verdicts}, indent=1), encoding="utf-8")
print(f"wrote {dest}")
