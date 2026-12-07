import json
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))  # decline_rule.py sits next to this file
from decline_rule import DECLINED, classify  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ego, runs, dev_summary = (Path(a) for a in sys.argv[1:4])
tags = sys.argv[4:]
DRAWS, LINE = 2000, 10.0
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


anno = json.loads((ego / "vneg_anno.json").read_text(encoding="utf-8"))
meta = json.loads((ego / "vneg_meta.json").read_text(encoding="utf-8"))
dev = json.loads(dev_summary.read_text(encoding="utf-8"))["models"]
by_query = defaultdict(dict)
for k, m in meta.items():
    by_query[int(k.split(":")[0])][m["tier"]] = k
assert len(by_query) == 300 and all({"pos", "random", "reverse"} <= set(d) for d in by_query.values()), "unexpected item layout"
queries = sorted(by_query)
pairs = [(by_query[q]["pos"], by_query[q]["reverse"]) for q in queries]
kinds = {t: sorted(d[t] for d in by_query.values() if t in d) for t in ("pos", "random", "same_object", "reverse")}
videos = defaultdict(list)
for q in queries:
    videos[anno[q]["video"]].append(q)
video_ids = sorted(videos)
print(f"Charades-Ego: {len(queries)} queries on {len(video_ids)} own videos; items {dict((t, len(v)) for t, v in kinds.items())}")

summary = {}
for tag in tags:
    D = runs / tag
    g = read(D / "ego-charades.jsonl")
    fw = {**read(D / "ego-yesno.jsonl"), **read(D / "ego-other-yesno.jsonl")}
    bw = {**read(D / "ego-yesno-bwd.jsonl"), **read(D / "ego-other-yesno-bwd.jsonl")}
    assert set(g) == set(meta) and set(fw) == set(bw) == set(meta), f"{tag}: rows {len(g)}, {len(fw)}, {len(bw)} for {len(meta)} items"
    off = [k for k in meta if fw[k]["frames_tchw"] != g[k]["frames_tchw"] or bw[k]["frames_tchw"] != g[k]["frames_tchw"]]
    assert not off, f"{tag}: {len(off)} yes/no rows differ from the grounding run's frames, e.g. {off[:3]}"
    assert all(math.isfinite(margin(x[k])) for x in (fw, bw) for k in meta), f"{tag}: a score is not a number"
    out = {}
    for rule_name, wording in (("pre-registered", False), ("wording", True)):
        if wording and tag not in WORDING:
            continue
        cls = {k: classify(v["output"], mixed_by_wording=wording)[0] for k, v in g.items()}
        dec = {k: c in DECLINED for k, c in cls.items()}
        t = {n: dev[tag][rule_name]["B5"][n]["threshold"] for n in ("ABS", "FLIP")}
        score = {"ABS": {k: -margin(fw[k]) for k in meta}, "FLIP": {k: margin(bw[k]) - margin(fw[k]) for k in meta}}
        declined = {"alone": dec}
        for n in ("ABS", "FLIP"):
            declined[n] = {k: dec[k] or score[n][k] > t[n] for k in meta}

        def rate(n, ks):
            return 100 * sum(declined[n][k] for k in ks) / len(ks)

        def stats(qs):
            ps = [(by_query[q]["pos"], by_query[q]["reverse"]) for q in qs]
            x = {("gap", n): rate(n, [by_query[q]["random"] for q in qs]) - rate(n, [r for _, r in ps]) for n in declined}
            for n in ("ABS", "FLIP"):
                x[("cost", n)] = rate(n, [o for o, _ in ps]) - rate("alone", [o for o, _ in ps])
                x[("gain", n)] = rate(n, [r for _, r in ps]) - rate("alone", [r for _, r in ps])
            return x

        point, rng, draws = stats(queries), random.Random(0), []
        for _ in range(DRAWS):
            draws.append(stats([q for v in (rng.choice(video_ids) for _ in video_ids) for q in videos[v]]))
        ci = {key: interval([x[key] for x in draws]) for key in point}
        unread = Counter(meta[k]["tier"] for k in meta if cls[k] == "no answer")
        print(f"\n=== {tag} ({rule_name} decline rule); thresholds frozen from Charades development {t}; "
              f"unreadable answers {dict(unread)}")
        print(f"  declined %   {'own':>6s} {'random':>7s} {'same_obj':>9s} {'reverse':>8s}")
        res = {"thresholds": t, "unread": dict(unread)}
        for n in declined:
            r = {kind: rate(n, ks) for kind, ks in kinds.items()}
            res[f"declined {n}"] = r
            print(f"  {n:11s} {r['pos']:6.1f} {r['random']:7.1f} {r['same_object']:9.1f} {r['reverse']:8.1f}")
        for n in ("ABS", "FLIP"):
            res[f"{n} cost"] = [point[("cost", n)], *ci[("cost", n)]]
            res[f"{n} gain"] = [point[("gain", n)], *ci[("gain", n)]]
            print(f"  {n:4s} extra own {point[('cost', n)]:5.1f} [{ci[('cost', n)][0]:5.1f}, {ci[('cost', n)][1]:5.1f}], "
                  f"extra reverse {point[('gain', n)]:+5.1f} [{ci[('gain', n)][0]:+5.1f}, {ci[('gain', n)][1]:+5.1f}]")
        diff = [x[("gain", "FLIP")] - x[("gain", "ABS")] for x in draws]
        res["FLIP-ABS gain"] = [point[("gain", "FLIP")] - point[("gain", "ABS")], *interval(diff)]
        print(f"  FLIP minus ABS gain {res['FLIP-ABS gain'][0]:+5.1f} [{res['FLIP-ABS gain'][1]:+5.1f}, {res['FLIP-ABS gain'][2]:+5.1f}]")
        for n in declined:
            res[f"gap {n}"] = [point[("gap", n)], *ci[("gap", n)]]
            print(f"  random minus reverse, {n:5s}: {point[('gap', n)]:+5.1f} [{ci[('gap', n)][0]:+5.1f}, {ci[('gap', n)][1]:+5.1f}]")
        res["finding transfers"] = ci[("gap", "alone")][0] > LINE
        res["FLIP threshold transfers"] = point[("cost", "FLIP")] <= LINE and ci[("gain", "FLIP")][0] > 0
        print(f"  statements fixed before the run: reverse harder than random by more than 10 points: "
              f"{res['finding transfers']}; FLIP's frozen threshold transfers: {res['FLIP threshold transfers']}")
        out[rule_name] = res
    summary[tag] = out

dest = runs / "ego_summary.json"
dest.write_text(json.dumps({"models": summary}, indent=1), encoding="utf-8")
print(f"\nwrote {dest}")
