import json
import random
import sys
from collections import defaultdict
from pathlib import Path
from statistics import NormalDist

import numpy as np

SRC = Path(__file__).with_name("c3b_post.py").read_text(encoding="utf-8")
exec(SRC[:SRC.index('print("=== A. Held-out')])  # readers, decline rule and bootstrap of c3b_post.py
dev, ego = Path(sys.argv[6]), Path(sys.argv[7])
Z = NormalDist().inv_cdf
DRAWS = 1000


def z(p, n):  # rates of 0 or 1 moved half an item inward (a standard correction)
    return Z(min(max(p, 0.5 / n), 1 - 0.5 / n))


def sdt(hits, n_h, fas, n_f):
    zh, zf = z(hits / n_h, n_h), z(fas / n_f, n_f)
    return zh - zf, -(zh + zf) / 2


def load(folder, holding):
    meta = json.loads((folder / "vneg_meta.json").read_text(encoding="utf-8"))
    anno = json.loads((folder / "vneg_anno.json").read_text(encoding="utf-8"))
    q = defaultdict(dict)
    for k, m in meta.items():
        if not (holding and k in HOLDING):
            q[int(k.split(":")[0])][m["tier"]] = k
    clusters = defaultdict(list)
    for i in q:
        clusters[anno[i]["video"]].append(i)
    return q, clusters


SETS = {"development": (dev, "charades-vneg", False), "held-out": (heldout, "charades-heldout", True),
        "Charades-Ego": (ego, "ego-charades", False)}
print("Grounding decision as a detector: hit = answers its own video, false alarm = answers a video of the given kind.")
print("d' = how well answering separates own from absent videos; c = threshold (higher = answers less readily).")
for set_name, (folder, run, holding) in SETS.items():
    q, clusters = load(folder, holding)
    ans = {t: {k: four_way(v)[0] == "answered" for k, v in read(runs / t / f"{run}.jsonl").items()} for t in MODELS}
    print(f"\n=== {set_name}")
    for kind in ("random", "same_object", "reverse"):
        qs = [i for i in q if kind in q[i]]
        print(f"  own against {kind} ({len(qs)} paired queries)")
        rows = {}
        for t in MODELS:
            def stat(sel, t=t, kind=kind):
                sel = [i for i in sel if kind in q[i]]
                h = sum(ans[t][q[i]["pos"]] for i in sel)
                f = sum(ans[t][q[i][kind]] for i in sel)
                return sdt(h, len(sel), f, len(sel))
            d, c = stat(qs)
            rng, ids = random.Random(0), sorted(clusters)
            draws = [stat([i for v in (rng.choice(ids) for _ in ids) for i in clusters[v]]) for _ in range(DRAWS)]
            rows[t] = (d, c, draws)
            dl, dh = interval([x[0] for x in draws])
            cl, ch = interval([x[1] for x in draws])
            print(f"    {t:24s} d' {d:5.2f} [{dl:5.2f}, {dh:5.2f}]   c {c:+5.2f} [{cl:+5.2f}, {ch:+5.2f}]")
        for t in MODELS[1:]:
            dd = interval([a[0] - b[0] for a, b in zip(rows[t][2], rows[BASE][2])])
            dc = interval([a[1] - b[1] for a, b in zip(rows[t][2], rows[BASE][2])])
            print(f"      {t:22s} minus base: d' {rows[t][0] - rows[BASE][0]:+5.2f} [{dd[0]:+.2f}, {dd[1]:+.2f}]   "
                  f"c {rows[t][1] - rows[BASE][1]:+5.2f} [{dc[0]:+.2f}, {dc[1]:+.2f}]")
