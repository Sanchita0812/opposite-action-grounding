import json
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, sys.argv[1])  # pilot/gpu, for decline_rule.py
from decline_rule import DECLINED, REFUSAL_WORDING, SPAN_RE, classify  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
runs, dev, heldout = (Path(a) for a in sys.argv[2:5])
BASE, TIMER1, RARFT, ARROW, QWEN3 = ("Qwen2.5-VL-7B-Instruct", "Time-R1-7B", "RA-RFT-Qwen2.5-VL-7B", "ArrowGEV-7B",
                                    "Qwen3-VL-8B-Instruct")
HOLDING = {"297:2", "299:2", "307:2", "314:2", "327:2", "349:2", "359:2", "377:2", "379:2", "389:2", "395:2", "396:2",
           "404:2", "445:2"}
NOT_PRESENT = re.compile(r"\bnot present\b", re.IGNORECASE)
KINDS = ("pos", "random", "same_object", "reverse")
DRAWS = 2000
FROZEN_FLIP = {ARROW: 1.8751, TIMER1: 1.5, RARFT: 1.4999, QWEN3: 2.7499}  # development, 5 points, log 2026-11-03


def read(path):
    with open(path, encoding="utf-8") as f:
        return {k: v for l in f if l.strip() for k, v in json.loads(l).items()}


def margin(r):
    return r["logit_yes"] - r["logit_no"]


def declined(row, short):
    if short:
        return not SPAN_RE.findall(row["output"]) and bool(NOT_PRESENT.search(row["output"]) or REFUSAL_WORDING.search(row["output"]))
    return classify(row["output"])[0] in DECLINED


def interval(v):
    s = sorted(v)
    return s[int(0.025 * len(s))], s[int(0.975 * len(s)) - 1]


def boot(clusters, stat):
    ids, rng = sorted(clusters), random.Random(0)
    return interval([stat([q for v in (rng.choice(ids) for _ in ids) for q in clusters[v]]) for _ in range(DRAWS)])


def fmt(x, lo, hi):
    return f"{x:+.1f} [{lo:+.1f}, {hi:+.1f}]"


def auroc(pos, neg):
    pos, neg = np.asarray(pos), np.asarray(neg)
    return float(((neg[:, None] > pos[None, :]).sum() + 0.5 * (neg[:, None] == pos[None, :]).sum()) / (len(pos) * len(neg)))


SETS = {}
for name, folder, stem, holding in (("development", dev, "charades-vneg", False), ("test", heldout, "charades-heldout", True)):
    meta = json.loads((folder / "vneg_meta.json").read_text(encoding="utf-8"))
    anno = json.loads((folder / "vneg_anno.json").read_text(encoding="utf-8"))
    by_q = defaultdict(dict)
    for k, m in meta.items():
        if not (holding and k in HOLDING):
            by_q[int(k.split(":")[0])][m["tier"]] = k
    SETS[name] = (meta, anno, by_q, stem)
GROUNDERS = ((BASE, False), (TIMER1, False), (RARFT, False), (ARROW, False), (QWEN3, True), (QWEN3, False))


def label(tag, short):
    return tag + (" (short prompt)" if short else " (RA-RFT prompt)" if tag == QWEN3 else "")


DEC = {}
for name, (meta, anno, by_q, stem) in SETS.items():
    for tag, short in GROUNDERS:
        rows = read(runs / tag / f"{stem}{'-shortprompt' if short else ''}.jsonl")
        DEC[name, tag, short] = {k: declined(r, short) for k, r in rows.items()}

print("=== A. Random minus opposite-action flag rate, paired queries, every grounder (the base's row is new; added after the fact)")
for name, (meta, anno, by_q, stem) in SETS.items():
    paired = sorted(q for q, d in by_q.items() if "random" in d and "reverse" in d)
    cl = defaultdict(list)
    for q in paired:
        cl[anno[q]["video"]].append(q)
    for tag, short in GROUNDERS:
        d = DEC[name, tag, short]
        gap = lambda qs, d=d: 100 * (np.mean([d[by_q[q]["random"]] for q in qs]) - np.mean([d[by_q[q]["reverse"]] for q in qs]))
        rates = " / ".join(f"{100 * np.mean([d[x[k]] for x in by_q.values() if k in x]):.1f}" for k in KINDS)
        print(f"  {name:11s} {label(tag, short):40s} flagged own / random / same_object / opposite {rates}; gap {fmt(gap(paired), *boot(cl, gap))} (n {len(paired)})")

print("\n=== B. The gap by sentence length (6 words or fewer against more), with intervals (post hoc, one cut)")
for name, (meta, anno, by_q, stem) in SETS.items():
    paired = sorted(q for q, d in by_q.items() if "random" in d and "reverse" in d)
    words = {q: len(anno[q]["query_text"].split()) for q in paired}
    cl = defaultdict(list)
    for q in paired:
        cl[anno[q]["video"]].append(q)
    print(f"  {name}: {sum(w <= 6 for w in words.values())} short and {sum(w > 6 for w in words.values())} long paired queries")
    for tag, short in GROUNDERS[:5]:
        d = DEC[name, tag, short]

        def stats(qs, d=d):
            s, l = [q for q in qs if words[q] <= 6], [q for q in qs if words[q] > 6]
            r = lambda g, k: 100 * np.mean([d[by_q[q][k]] for q in g])
            return r(s, "random") - r(s, "reverse"), r(l, "random") - r(l, "reverse"), r(s, "reverse"), r(l, "reverse")

        a, b, rs, rl = stats(paired)
        print(f"    {label(tag, short):36s} opposite flagged short {rs:.1f}, long {rl:.1f}; gap short {fmt(a, *boot(cl, lambda q: stats(q)[0]))}, "
              f"long {fmt(b, *boot(cl, lambda q: stats(q)[1]))}, short minus long {fmt(a - b, *boot(cl, lambda q: stats(q)[0] - stats(q)[1]))}")

meta, anno, by_q, stem = SETS["test"]
paired = sorted(q for q, d in by_q.items() if "reverse" in d)
pcl = defaultdict(list)
for q in paired:
    pcl[anno[q]["video"]].append(q)
YN = {}
for tag in (ARROW, TIMER1, RARFT, QWEN3):
    fw = {**read(runs / tag / "charades-heldout-yesno.jsonl"), **read(runs / tag / "charades-heldout-other-yesno.jsonl")}
    bw = {**read(runs / tag / "charades-heldout-yesno-bwd.jsonl"), **read(runs / tag / "charades-heldout-other-yesno-bwd.jsonl")}
    sh = {**read(runs / tag / "charades-heldout-yesno-shuf.jsonl"), **read(runs / tag / "charades-heldout-other-yesno-shuf.jsonl")}
    YN[tag] = {"plain": {k: -margin(fw[k]) for k in fw}, "FLIP": {k: margin(bw[k]) - margin(fw[k]) for k in fw},
               "SHUF": {k: margin(sh[k]) - margin(fw[k]) for k in fw}}

print("\n=== C. Test set, the gap before and after the reversal contrast at its frozen development threshold")
dmeta, danno, dby, _ = SETS["development"]
dfw = {**read(runs / QWEN3 / "charades-vneg-own-yesno.jsonl"), **read(runs / QWEN3 / "charades-vneg-reverse-yesno.jsonl")}
dbw = read(runs / QWEN3 / "charades-vneg-cx-flip.jsonl")
ddec = DEC["development", QWEN3, True]
dev_pairs = sorted((r.split(":")[0] + ":0", r) for r in dfw if not r.endswith(":0"))
own_scores = sorted((margin(dbw[o]) - margin(dfw[o]) for o, _ in dev_pairs if not ddec[o]), reverse=True)
thr_short = own_scores[int(5 / 100 * len(dev_pairs) + 1e-9)]
after = {}
for tag, short, thr in ((ARROW, False, FROZEN_FLIP[ARROW]), (TIMER1, False, FROZEN_FLIP[TIMER1]), (RARFT, False, FROZEN_FLIP[RARFT]),
                        (QWEN3, False, FROZEN_FLIP[QWEN3]), (QWEN3, True, thr_short)):
    d, s = DEC["test", tag, short], YN[tag]["FLIP"]
    post = {k: d[k] or s[k] > thr for k in s}
    after[tag, short] = post
    g0 = lambda qs, d=d: 100 * (np.mean([d[by_q[q]["random"]] for q in qs]) - np.mean([d[by_q[q]["reverse"]] for q in qs]))
    g1 = lambda qs, p=post: 100 * (np.mean([p[by_q[q]["random"]] for q in qs]) - np.mean([p[by_q[q]["reverse"]] for q in qs]))
    cost = 100 * np.mean([post[by_q[q]["pos"]] and not d[by_q[q]["pos"]] for q in paired])
    print(f"  {label(tag, short):36s} threshold {thr:.4f}; extra false alarms {cost:.1f}; gap alone {fmt(g0(paired), *boot(pcl, g0))}, "
          f"with the contrast {fmt(g1(paired), *boot(pcl, g1))}, change {fmt(g1(paired) - g0(paired), *boot(pcl, lambda q: g1(q) - g0(q)))}")

print("\n=== D. Reversal contrast by action pair (test set, frozen thresholds): opposite-action flags added, per pair")


def family(name):
    n = name.lower()
    for fam, keys in (("open/close", ("opening", "closing")), ("take/put", ("taking", "putting")),
                      ("sit/stand", ("sitting down", "standing up")), ("on/off", ("turning on", "turning off")),
                      ("dress/undress", ("putting on", "taking off", "dressing", "undressing"))):
        if any(n.startswith(k) or f" {k}" in f" {n}" for k in keys):
            return fam
    return "other"


fam = {q: family(meta[by_q[q]["pos"]]["target_name"]) for q in paired}
fam = {q: ("dress/undress" if any(w in meta[by_q[q]["pos"]]["target_name"].lower() for w in ("shoe", "clothes", "dress")) and f == "take/put" else f)
       for q, f in fam.items()}
counts = defaultdict(int)
for f in fam.values():
    counts[f] += 1
print("  pairs:", dict(sorted(counts.items(), key=lambda x: -x[1])))
for tag, short in ((ARROW, False), (TIMER1, False), (RARFT, False), (QWEN3, True)):
    d, post = DEC["test", tag, short], after[tag, short]
    parts = []
    for f in sorted(counts, key=lambda x: -counts[x]):
        qs = [q for q in paired if fam[q] == f]
        if len(qs) < 15:
            continue
        gain = 100 * np.mean([post[by_q[q]["reverse"]] and not d[by_q[q]["reverse"]] for q in qs])
        cost = 100 * np.mean([post[by_q[q]["pos"]] and not d[by_q[q]["pos"]] for q in qs])
        base = 100 * np.mean([d[by_q[q]["reverse"]] for q in qs])
        parts.append(f"{f} (n {len(qs)}): flagged alone {base:.1f}, added {gain:+.1f}, false alarms added {cost:.1f}")
    print(f"  {label(tag, short):30s} " + "; ".join(parts))

print("\n=== E. The field's metrics for each score alone, per kind of absent video (test set; own videos of the 295 paired queries)")
for tag, reader in ((ARROW, "Qwen2.5-VL reader (ArrowGEV's rows)"), (QWEN3, "Qwen3-VL reader")):
    own = [by_q[q]["pos"] for q in paired]
    print(f"  {reader}")
    for score in ("plain", "SHUF", "FLIP"):
        s = YN[tag][score]
        own_s = sorted(s[k] for k in own)
        thr = own_s[int(round(len(own_s) * 0.95)) - 1]
        parts = []
        for kind in KINDS[1:]:
            ks = [d[kind] for d in by_q.values() if kind in d and d[kind] in s]
            cl = defaultdict(list)
            for k in ks:
                cl[meta[k]["shown"]].append(k)
            a = auroc([s[k] for k in own], [s[k] for k in ks])
            ids, rng = sorted(cl), random.Random(0)
            draws = [auroc([s[k] for k in own], [s[k] for v in (rng.choice(ids) for _ in ids) for k in cl[v]]) for _ in range(300)]
            lo, hi = interval(draws)
            parts.append(f"{kind} AUROC {a:.3f} [{lo:.3f}, {hi:.3f}], caught at 5% false alarms {100 * np.mean([s[k] > thr for k in ks]):.1f}%")
        print(f"    {score:5s} " + "; ".join(parts))
