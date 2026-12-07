import csv
import json
import random
import sys
from collections import defaultdict
from pathlib import Path
from statistics import NormalDist

import numpy as np

sys.path.insert(0, sys.argv[4])
import analyze_plm2 as a  # noqa: E402
from decline_rule import iou  # noqa: E402

runs, heldout, flag_csv = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
P = runs / a.PLM
Z = NormalDist().inv_cdf
KINDS = ("pos", "random", "same_object", "reverse")
tier, _ = a.kinds(heldout, a.HOLDING)
anno = json.loads((heldout / "vneg_anno.json").read_text(encoding="utf-8"))
key = {(int(k.split(":")[0]), t): k for k, t in tier.items()}
qs = sorted(q for q, t in key if t == "reverse")
allq = sorted({q for q, t in key})
assert len(qs) == 295
by_video = defaultdict(list)
for q in allq:
    by_video[anno[q]["video"]].append(q)


def boot(stat, pool):
    ids, rng = sorted(by_video), random.Random(0)
    keep = set(pool)
    return a.interval([stat([q for v in (rng.choice(ids) for _ in ids) for q in by_video[v] if q in keep]) for _ in range(a.DRAWS)])


rows = {p: a.read(P / f"charades-heldout-{p}.jsonl") for p in a.PROMPTS}
calls = {p: {k: a.parse(r) for k, r in rows[p].items() if k in tier} for p in rows}
dec = {p: {k: c[0] == "declined" for k, c in calls[p].items()} for p in calls}
bare_n = {k for k, r in rows["plm_does"].items() if k in tier and r["output"].strip().lower() == "n"}
dec["plm_does+n"] = {k: v or k in bare_n for k, v in dec["plm_does"].items()}
print(f"bare n under plm_does: {len(bare_n)}")


def rate(p, t, sel=None):
    ks = [key[(q, t)] for q in (sel if sel is not None else allq) if (q, t) in key]
    return sum(dec[p][k] for k in ks) / len(ks)


def clip(x, n):
    return min(max(x, 0.5 / n), 1 - 0.5 / n)


def zgap(p, far, near):
    def stat(sel):
        n = max(len(sel), 1)
        return Z(clip(rate(p, far, sel), n)) - Z(clip(rate(p, near, sel), n))
    return stat


print("=== 1. three prompts, same 1,537 test items: flag rates, and the gap in rate points and in z units (post hoc)")
for p in ("plm", "plm_when", "plm_does", "plm_does+n"):
    r = {t: 100 * rate(p, t) for t in KINDS}
    g = 100 * (rate(p, "random", qs) - rate(p, "reverse", qs))
    z1, (l1, h1) = zgap(p, "random", "reverse")(qs), boot(zgap(p, "random", "reverse"), qs)
    z2, (l2, h2) = zgap(p, "random", "same_object")(allq), boot(zgap(p, "random", "same_object"), allq)
    z3, (l3, h3) = zgap(p, "same_object", "reverse")(qs), boot(zgap(p, "same_object", "reverse"), qs)
    print(f"  {p:11s} own {r['pos']:.1f} random {r['random']:.1f} same_object {r['same_object']:.1f} reverse {r['reverse']:.1f} | "
          f"random-reverse {g:+.1f} points, z {z1:.2f} [{l1:.2f}, {h1:.2f}] | random-same_object z {z2:.2f} [{l2:.2f}, {h2:.2f}] | "
          f"same_object-reverse z {z3:.2f} [{l3:.2f}, {h3:.2f}]")
for x, y in (("plm", "plm_when"), ("plm_when", "plm_does+n"), ("plm", "plm_does+n")):
    def d(sel, x=x, y=y):
        return zgap(y, "random", "reverse")(sel) - zgap(x, "random", "reverse")(sel)
    lo, hi = boot(d, qs)
    print(f"  z gap {y} minus {x}: {d(qs):+.2f} [{lo:+.2f}, {hi:+.2f}]")
pts = [(Z(rate(p, "random", qs)), Z(rate(p, "reverse", qs))) for p in ("plm", "plm_when", "plm_does+n")]
slope = np.polyfit([x for x, _ in pts], [y for _, y in pts], 1)
print("  z(random), z(reverse) on the 295 paired queries:", [(round(x, 2), round(y, 2)) for x, y in pts], "fitted slope", round(float(slope[0]), 2))

print("=== 2. are the flags nested across prompts? (per kind: flagged under the stricter prompt among those flagged under the laxer)")
for lax, strict in (("plm", "plm_when"), ("plm_when", "plm_does"), ("plm_when", "plm_does+n"), ("plm", "plm_does+n")):
    out = []
    for t in KINDS[1:]:
        ks = [k for k in tier if tier[k] == t]
        a_ = [k for k in ks if dec[lax][k]]
        out.append(f"{t} {sum(dec[strict][k] for k in a_)}/{len(a_)}")
    print(f"  {lax} inside {strict}: " + ", ".join(out))
for t in KINDS[1:]:
    ks = [k for k in tier if tier[k] == t]
    pat = defaultdict(int)
    for k in ks:
        pat[(dec["plm"][k], dec["plm_when"][k], dec["plm_does+n"][k])] += 1
    guttman = sum(v for kk, v in pat.items() if kk in ((0, 0, 0), (0, 0, 1), (0, 1, 1), (1, 1, 1)))
    print(f"  {t}: {guttman} of {len(ks)} items follow one order (flagged by the stricter prompt whenever by a laxer one); patterns {dict(pat)}")

print("=== 3. does each prompt's flag follow the reader's own yes/no margin on the same frames?")
fw = {**a.read(P / "charades-heldout-yesno.jsonl"), **a.read(P / "charades-heldout-other-yesno.jsonl")}
bw = {**a.read(P / "charades-heldout-yesno-bwd.jsonl"), **a.read(P / "charades-heldout-other-yesno-bwd.jsonl")}
sh = {**a.read(P / "charades-heldout-yesno-shuf.jsonl"), **a.read(P / "charades-heldout-other-yesno-shuf.jsonl")}


def auroc(pos, neg):
    if not len(pos) or not len(neg):
        return float("nan")
    pos, neg = np.asarray(pos)[:, None], np.asarray(neg)[None, :]
    return float(((pos > neg) + 0.5 * (pos == neg)).mean())


neg_keys = [k for k in tier if tier[k] != "pos" and k in fw and int(k.split(":")[0]) in set(qs)]
print(f"  absent-event items with a yes/no row (paired queries): {len(neg_keys)}")
for p in ("plm", "plm_when", "plm_does+n"):
    line = []
    for t in ("all absent",) + KINDS[1:]:
        ks = [k for k in neg_keys if t == "all absent" or tier[k] == t]
        d1 = [-a.margin(fw[k]) for k in ks if dec[p][k]]
        d0 = [-a.margin(fw[k]) for k in ks if not dec[p][k]]
        line.append(f"{t} {auroc(d1, d0):.3f} (n {len(d1)}/{len(d0)})")
    flagged = sorted(-a.margin(fw[k]) for k in neg_keys if dec[p][k])
    med = flagged[len(flagged) // 2] if flagged else float("nan")
    print(f"  {p:11s} AUROC of 'reader says no' margin, flagged over answered: " + "; ".join(line) + f"; median margin of flagged {med:+.2f}")
ks = neg_keys
cut = np.quantile([-a.margin(fw[k]) for k in ks], [0.2, 0.4, 0.6, 0.8])
print("  flag rate by fifth of the reader's 'no' margin (lowest to highest), all absent items:")
for p in ("plm", "plm_when", "plm_does+n"):
    bins = defaultdict(list)
    for k in ks:
        bins[int(np.searchsorted(cut, -a.margin(fw[k])))].append(dec[p][k])
    print(f"    {p:11s} " + " ".join(f"{100 * np.mean(bins[i]):5.1f}" for i in range(5)))
print("  same fifths, split by kind, plm_when:")
for t in KINDS[1:]:
    bins = defaultdict(list)
    for k in ks:
        if tier[k] == t:
            bins[int(np.searchsorted(cut, -a.margin(fw[k])))].append(dec["plm_when"][k])
    print(f"    {t:11s} " + " ".join(f"{100 * np.mean(bins[i]):5.1f} (n {len(bins[i])})" if bins[i] else "   -" for i in range(5)))

print("=== 4. grounding under the two question prompts")
own = [k for k in tier if tier[k] == "pos"]
for p in a.PROMPTS:
    sp = [calls[p][k][1] for k in own]
    io = [iou(s, rows[p][k]["gt_timestamp"]) if s is not None else 0.0 for s, k in zip(sp, own)]
    ln = [s[1] - s[0] for s in sp if s is not None]
    print(f"  {p:9s} own IoU >= 0.3 {100 * np.mean([x >= 0.3 for x in io]):.1f}, >= 0.5 {100 * np.mean([x >= 0.5 for x in io]):.1f}, "
          f"mean IoU {np.mean(io):.3f}, median span {np.median(ln):.1f} s")
both = [k for k in own if calls["plm_when"][k][1] is not None and calls["plm_does"][k][1] is not None]
same = sum(calls["plm_when"][k][1] == calls["plm_does"][k][1] for k in both)
mi = np.mean([iou(calls["plm_when"][k][1], calls["plm_does"][k][1]) for k in both])
print(f"  own videos answered under both: {len(both)}; identical span {same}; mean IoU between the two prompts' spans {mi:.3f}")
for t in KINDS[1:]:
    ks2 = [k for k in tier if tier[k] == t and calls["plm_when"][k][1] is not None and calls["plm_does"][k][1] is not None]
    print(f"  {t}: answered under both {len(ks2)}; identical span {sum(calls['plm_when'][k][1] == calls['plm_does'][k][1] for k in ks2)}; "
          f"mean IoU {np.mean([iou(calls['plm_when'][k][1], calls['plm_does'][k][1]) for k in ks2]):.3f}")

print("=== 5. shuffled frames: what is left of the reader's separation without frame order")
pk = {t: [key[(q, t)] for q in qs if (q, t) in key and key[(q, t)] in fw] for t in KINDS}
for name, src in (("forward", fw), ("reversed", bw), ("shuffled", sh)):
    m = {t: [a.margin(src[k]) for k in pk[t]] for t in KINDS}
    print(f"  {name:8s} mean margin own {np.mean(m['pos']):+.2f} random {np.mean(m['random']):+.2f} same_object {np.mean(m['same_object']):+.2f} "
          f"reverse {np.mean(m['reverse']):+.2f} | AUROC own over reverse {auroc(m['pos'], m['reverse']):.3f}, own over same_object "
          f"{auroc(m['pos'], m['same_object']):.3f}, own over random {auroc(m['pos'], m['random']):.3f}")


def au_diff(x, y):
    def stat(sel):
        o, r = [key[(q, "pos")] for q in sel], [key[(q, "reverse")] for q in sel]
        return (auroc([a.margin(x[k]) for k in o], [a.margin(x[k]) for k in r])
                - auroc([a.margin(y[k]) for k in o], [a.margin(y[k]) for k in r]))
    return stat


for n1, x, n2, y in (("forward", fw, "shuffled", sh), ("shuffled", sh, "reversed", bw)):
    s = au_diff(x, y)
    lo, hi = boot(s, qs)
    print(f"  AUROC own over reverse, {n1} minus {n2}: {s(qs):+.3f} [{lo:+.3f}, {hi:+.3f}]")
sc = {"plain": lambda k: -a.margin(fw[k]), "reversed": lambda k: a.margin(bw[k]) - a.margin(fw[k]), "shuffled": lambda k: a.margin(sh[k]) - a.margin(fw[k])}
for n1, n2 in (("reversed", "shuffled"), ("reversed", "plain"), ("shuffled", "plain")):
    def s(sel, n1=n1, n2=n2):
        o, r = [key[(q, "pos")] for q in sel], [key[(q, "reverse")] for q in sel]
        return (auroc([sc[n1](k) for k in r], [sc[n1](k) for k in o]) - auroc([sc[n2](k) for k in r], [sc[n2](k) for k in o]))
    lo, hi = boot(s, qs)
    print(f"  AUROC of the decline score, {n1} minus {n2}: {s(qs):+.3f} [{lo:+.3f}, {hi:+.3f}]")
print("  5% false alarms, flag rate per kind (threshold on the evaluated own videos):")
for n in sc:
    t5 = float(np.quantile([sc[n](k) for k in pk["pos"]], 0.95))
    print(f"    {n:8s} " + ", ".join(f"{t} {100 * np.mean([sc[n](k) > t5 for k in pk[t]]):.1f}" for t in KINDS[1:]))

print("=== 6. the gap in z units for every grounder in Table 1 (from the published test-set rates, point values)")
for r in csv.DictReader(open(flag_csv, encoding="utf-8")):
    u, s, o, w = (float(r[c]) / 100 for c in ("unrelated", "same_object", "opposite", "own"))
    print(f"  {r['grounder']:13s} random-reverse {100 * (u - o):+.1f} points, z {Z(u) - Z(o):.2f}; random-same_object z {Z(u) - Z(s):.2f}; "
          f"same_object-reverse z {Z(s) - Z(o):.2f}; d' reverse against own {Z(o) - Z(w):.2f}; d' random against own {Z(u) - Z(w):.2f}")
