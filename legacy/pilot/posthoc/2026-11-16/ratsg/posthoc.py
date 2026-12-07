import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
HERE = Path(__file__).parent / "runs" / "RaTSG"
HOLDING = {"297:2", "299:2", "307:2", "314:2", "327:2", "349:2", "359:2", "377:2", "379:2", "389:2", "395:2", "396:2",
           "404:2", "445:2"}
KINDS = ("random", "same_object", "reverse")


def read(path):
    with open(path, encoding="utf-8") as f:
        return {k: v for l in f if l.strip() for k, v in json.loads(l).items()}


def interval(v):
    s = sorted(v)
    return s[int(0.025 * len(s))], s[int(0.975 * len(s)) - 1]


print("Post hoc (the pre-registered quality gate failed; nothing here is a pre-registered result)")
for name, file, drop in (("development", "charades-vneg.jsonl", set()), ("test", "charades-heldout.jsonl", HOLDING)):
    rows = {k: r for k, r in read(HERE / file).items() if k not in drop}
    own = sorted(r["case_score"] for r in rows.values() if r["difficulty"] == "pos")
    print(f"\n=== {name}")
    for fa in (5, 10, 20):
        thr = own[int(round(len(own) * (1 - fa / 100))) - 1]  # flag when the score is above this: fa% of own videos flagged
        got = {d: 100 * np.mean([r["case_score"] > thr for r in rows.values() if r["difficulty"] == d]) for d in KINDS}
        real = 100 * np.mean([s > thr for s in own])
        print(f"  at {real:.1f}% false alarms on own videos: flagged random {got['random']:.1f}, same_object "
              f"{got['same_object']:.1f}, opposite-action {got['reverse']:.1f}")
    by_q = defaultdict(dict)
    for k, r in rows.items():
        by_q[k.split(":")[0]][r["difficulty"]] = k
    words = {q: len(rows[d["pos"]]["query"].split()) for q, d in by_q.items()}
    for label, keep in (("6 words or fewer", lambda q: words[q] <= 6), ("more than 6 words", lambda q: words[q] > 6)):
        qs = [q for q in by_q if keep(q)]
        rate = lambda d: 100 * np.mean([rows[by_q[q][d]]["flagged"] for q in qs if d in by_q[q]])
        print(f"  queries of {label} (n {len(qs)}): flagged own {rate('pos'):.1f}, random {rate('random'):.1f}, same_object "
              f"{rate('same_object'):.1f}, opposite-action {rate('reverse'):.1f}")
    paired = sorted(q for q, d in by_q.items() if "same_object" in d and "reverse" in d)
    vids = defaultdict(list)
    for q in paired:
        vids[rows[by_q[q]["pos"]]["video"]].append(q)
    gap = lambda qs: 100 * (np.mean([rows[by_q[q]["same_object"]]["flagged"] for q in qs]) - np.mean([rows[by_q[q]["reverse"]]["flagged"] for q in qs]))
    rng, names = random.Random(0), sorted(vids)
    lo, hi = interval([gap([q for v in (rng.choice(names) for _ in names) for q in vids[v]]) for _ in range(2000)])
    print(f"  same_object minus opposite-action flagged, paired queries (n {len(paired)}): {gap(paired):+.1f} [{lo:+.1f}, {hi:+.1f}]")
    ans = [r for r in rows.values() if r["difficulty"] == "reverse" and not r["flagged"]]
    print(f"  opposite-action videos answered: {len(ans)}; median case score {np.median([r['case_score'] for r in ans]):.2f} "
          f"(own videos answered: {np.median([r['case_score'] for r in rows.values() if r['difficulty'] == 'pos' and not r['flagged']]):.2f})")
