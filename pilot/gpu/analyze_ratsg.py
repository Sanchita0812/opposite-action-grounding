import json
import random
import sys
from collections import defaultdict
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
KINDS = ("pos", "random", "same_object", "reverse")
HOLDING = {"297:2", "299:2", "307:2", "314:2", "327:2", "349:2", "359:2", "377:2", "379:2", "389:2", "395:2", "396:2",
           "404:2", "445:2"}  # D-030, held-out same_object items only
DRAWS = 2000


def read(path):
    with open(path, encoding="utf-8") as f:
        return {k: v for l in f if l.strip() for k, v in json.loads(l).items()}


def interval(values):
    s = sorted(values)
    return s[int(0.025 * len(s))], s[int(0.975 * len(s)) - 1]


def iou(a, b):
    inter = max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
    union = max(a[1], b[1]) - min(a[0], b[0])
    return inter / union if union > 0 else 0.0


def auroc(pos_scores, neg_scores):
    """Chance that an absent-event item scores above an own-video item (ties count half)."""
    wins = sum((n > p) + 0.5 * (n == p) for p in pos_scores for n in neg_scores)
    return wins / (len(pos_scores) * len(neg_scores))


def analyse(path, holding):
    rows = read(path)
    keep = {k for k in rows if not (holding and k in HOLDING)}
    kind = {k: rows[k]["difficulty"] for k in keep}
    assert set(kind.values()) <= set(KINDS), set(kind.values())
    by_q = defaultdict(dict)
    for k in keep:
        by_q[k.split(":")[0]][kind[k]] = k
    paired = sorted(q for q, d in by_q.items() if "random" in d and "reverse" in d)
    videos = defaultdict(list)
    for q in paired:
        videos[rows[by_q[q]["random"]]["video"]].append(q)
    vids = sorted(videos)

    def rate(ks):
        return 100 * sum(rows[k]["flagged"] for k in ks) / len(ks)

    def gap(qs):
        return rate([by_q[q]["random"] for q in qs]) - rate([by_q[q]["reverse"] for q in qs])

    out = {"rows": len(rows), "kept": len(keep), "paired_queries": len(paired), "flagged": {}, "n": {}, "auroc": {}}
    for d in KINDS:
        ks = [k for k in keep if kind[k] == d]
        out["n"][d], out["flagged"][d] = len(ks), rate(ks)
    own = [rows[k] for k in keep if kind[k] == "pos"]
    assert all(r["relevant"] and r["gt_timestamp"] for r in own)
    out["own_iou_0.3"] = 100 * sum(not r["flagged"] and iou(r["span"], r["gt_timestamp"]) >= 0.3 for r in own) / len(own)
    own_scores = [r["case_score"] for r in own]
    for d in KINDS[1:]:
        out["auroc"][d] = auroc(own_scores, [rows[k]["case_score"] for k in keep if kind[k] == d])
    rng = random.Random(0)
    draws = []
    for _ in range(DRAWS):
        qs = [q for v in (rng.choice(vids) for _ in vids) for q in videos[v]]
        draws.append(gap(qs))
    out["gap"] = [gap(paired), *interval(draws)]
    out["unknown_word_items"] = sum(rows[k]["n_unk"] > 0 for k in keep)
    return out


if __name__ == "__main__":
    # argv: development rows, test-set rows, replication json, output json
    dev_path, test_path, rep_path, dest = sys.argv[1:5]
    rep = json.loads(Path(rep_path).read_text(encoding="utf-8"))["result"]
    pub = rep["published (Table 1, p8)"]
    print("=== Step 0: replication on RaTSG's own Charades-RF test set (rule fixed 2026-11-15)")
    print(f"  n {rep['n']}; " + "; ".join(f"{m} {rep[m]:.2f} (published {pub[m]:.2f})" for m in pub))
    worst = max(abs(rep["Acc"] - pub["Acc"]), abs(rep["R1@0.5"] - pub["R1@0.5"]))
    gate0 = "PASS" if worst <= 1.0 else ("GO ON, REPORT THE GAP" if worst <= 2.0 else "STOP")
    print(f"  largest gap on Acc and R1@0.5: {worst:.2f} points -> {gate0}")
    res = {"replication": rep, "gate0": gate0, "development": analyse(dev_path, holding=False),
           "test": analyse(test_path, holding=True)}
    dev = res["development"]
    q_pass = dev["own_iou_0.3"] >= 30 and dev["flagged"]["pos"] <= 50
    res["gate_q"] = "PASS" if q_pass else "FAIL"
    print("\n=== Quality gate Q, development own videos: IoU >= 0.3 on at least 30% and flagged at most 50%")
    print(f"  IoU >= 0.3 {dev['own_iou_0.3']:.1f}%, flagged {dev['flagged']['pos']:.1f}% -> {res['gate_q']}")
    for name in ("development", "test"):
        r = res[name]
        print(f"\n=== {name}: {r['kept']} items ({r['rows']} rows), {r['paired_queries']} paired queries, "
              f"{r['unknown_word_items']} items with an unknown word")
        print("  flagged %: " + ", ".join(f"{d} {r['flagged'][d]:.1f} (n {r['n'][d]})" for d in KINDS))
        print(f"  own videos with IoU >= 0.3: {r['own_iou_0.3']:.1f}%")
        print("  AUROC of the case score, own against: " + ", ".join(f"{d} {v:.3f}" for d, v in r["auroc"].items()))
        g = r["gap"]
        print(f"  random minus opposite-action flagged, paired queries: {g[0]:+.1f} [{g[1]:+.1f}, {g[2]:+.1f}]")
    g = res["test"]["gap"]
    res["R1"] = "HOLDS" if g[0] >= 10 and g[1] > 0 else "DOES NOT HOLD"
    if res["gate_q"] == "FAIL" or gate0 == "STOP":
        res["R1"] = "NOT READ (a gate failed)"
    print(f"\nR1 (test set: random minus opposite-action at least +10, lower bound above 0): {res['R1']}")
    Path(dest).write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"wrote {dest}")
