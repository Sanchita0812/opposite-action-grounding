import json
import random
import sys
from collections import defaultdict
from pathlib import Path
from statistics import NormalDist

sys.path.insert(0, sys.argv[1])
from analyze_plm2 import HOLDING, parse  # noqa: E402

runs, heldout = Path(sys.argv[2]), Path(sys.argv[3])
Z = NormalDist().inv_cdf
meta = json.loads((heldout / "vneg_meta.json").read_text(encoding="utf-8"))
anno = json.loads((heldout / "vneg_anno.json").read_text(encoding="utf-8"))
by_q = defaultdict(dict)
for k, m in meta.items():
    if k not in HOLDING:
        by_q[int(k.split(":")[0])][m["tier"]] = k
paired = sorted(q for q, d in by_q.items() if "random" in d and "reverse" in d)
c = defaultdict(list)
for q in paired:
    c[anno[q]["video"]].append(q)
for name in ("plm", "plm_when", "plm_does"):
    with open(runs / "Perception-LM-8B" / f"charades-heldout-{name}.jsonl", encoding="utf-8") as f:
        rows = {k: v for l in f if l.strip() for k, v in json.loads(l).items()}
    flag = {k: parse(r)[0] == "declined" for k, r in rows.items()}

    def zg(qs):
        n = len(qs)
        r = [min(max(sum(flag[by_q[q][t]] for q in qs) / n, 0.5 / n), 1 - 0.5 / n) for t in ("random", "reverse")]
        return Z(r[0]) - Z(r[1])

    ids, rng = sorted(c), random.Random(0)
    vals = sorted(zg([q for v in (rng.choice(ids) for _ in ids) for q in c[v]]) for _ in range(2000))
    print(f"{name:9s} z {zg(paired):.2f} [{vals[50]:.2f}, {vals[1949]:.2f}]")
