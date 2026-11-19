import json
import random
import sys
from collections import defaultdict
from pathlib import Path
from statistics import NormalDist

import numpy as np

SRC = Path(__file__).with_name("c3b_post.py").read_text(encoding="utf-8")
exec(SRC[:SRC.index('print("=== A. Held-out')])
Z = NormalDist().inv_cdf
DRAWS = 1000


def z(p, n):
    return Z(min(max(p, 0.5 / n), 1 - 0.5 / n))


def sdt(h, nh, f, nf):
    zh, zf = z(h / nh, nh), z(f / nf, nf)
    return zh - zf, -(zh + zf) / 2


H = {t: read(runs / t / "hi-charades.jsonl") for t in (BASE, TIMER1, RARFT)}
ans = {t: {k: four_way(v)[0] == "answered" for k, v in H[t].items()} for t in H}
samples = sorted({int(k.split(":")[0]) for k in H[BASE]})
vcl = defaultdict(list)
for s in samples:
    vcl[H[BASE][f"{s}:0"]["video"]].append(s)


def hi_stat(t, sel):
    return sdt(sum(ans[t][f"{s}:0"] for s in sel), len(sel), sum(ans[t][f"{s}:1"] for s in sel), len(sel))


meta = json.loads((heldout / "vneg_meta.json").read_text(encoding="utf-8"))
anno = json.loads((heldout / "vneg_anno.json").read_text(encoding="utf-8"))
hq = defaultdict(dict)
for k, m in meta.items():
    if k not in HOLDING:
        hq[int(k.split(":")[0])][m["tier"]] = k
hcl = defaultdict(list)
for i in hq:
    if "reverse" in hq[i]:
        hcl[anno[i]["video"]].append(i)
G = {t: {k: four_way(v)[0] == "answered" for k, v in read(runs / t / "charades-heldout.jsonl").items()} for t in (BASE, TIMER1, RARFT)}


def ho_stat(t, sel):
    return sdt(sum(G[t][hq[i]["pos"]] for i in sel), len(sel), sum(G[t][hq[i]["reverse"]] for i in sel), len(sel))


def draws(clusters, fn, seed):
    rng, ids = random.Random(seed), sorted(clusters)
    return [fn([x for v in (rng.choice(ids) for _ in ids) for x in clusters[v]]) for _ in range(DRAWS)]


print("HI-Charades: hit = answers the original query, false alarm = answers the LLM-edited query (same video)")
hi_d = {t: draws(vcl, lambda sel, t=t: hi_stat(t, sel), 0) for t in H}
ho_d = {t: draws(hcl, lambda sel, t=t: ho_stat(t, sel), 1) for t in H}
for t in H:
    d, c = hi_stat(t, samples)
    d2, c2 = ho_stat(t, list(hcl and [i for v in hcl.values() for i in v]))
    print(f"  {t:24s} HI d' {d:5.2f} c {c:+5.2f} | held-out reverse d' {d2:5.2f} c {c2:+5.2f}")
for a, b in ((RARFT, BASE), (RARFT, TIMER1), (TIMER1, BASE)):
    for name, idx in (("d'", 0), ("c", 1)):
        hi_diff = [x[idx] - y[idx] for x, y in zip(hi_d[a], hi_d[b])]
        ho_diff = [x[idx] - y[idx] for x, y in zip(ho_d[a], ho_d[b])]
        pt_hi = hi_stat(a, samples)[idx] - hi_stat(b, samples)[idx]
        allq = [i for v in hcl.values() for i in v]
        pt_ho = ho_stat(a, allq)[idx] - ho_stat(b, allq)[idx]
        dd = interval([x - y for x, y in zip(hi_diff, ho_diff)])
        print(f"  {a} minus {b}, {name:2s}: HI {pt_hi:+.2f} [{interval(hi_diff)[0]:+.2f}, {interval(hi_diff)[1]:+.2f}]; "
              f"held-out reverse {pt_ho:+.2f} [{interval(ho_diff)[0]:+.2f}, {interval(ho_diff)[1]:+.2f}]; "
              f"HI minus held-out {pt_hi - pt_ho:+.2f} [{dd[0]:+.2f}, {dd[1]:+.2f}]")
