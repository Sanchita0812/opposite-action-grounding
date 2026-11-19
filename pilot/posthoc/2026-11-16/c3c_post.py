import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import NormalDist

import numpy as np

sys.path.insert(0, sys.argv[1])  # pilot/gpu, for decline_rule.py
from decline_rule import DECLINED, REFUSAL_WORDING, SPAN_RE, classify, iou  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
runs, heldout, dev, tflip = (Path(a) for a in sys.argv[2:6])
BASE, TIMER1, RARFT, ARROW, QWEN3 = ("Qwen2.5-VL-7B-Instruct", "Time-R1-7B", "RA-RFT-Qwen2.5-VL-7B", "ArrowGEV-7B",
                                    "Qwen3-VL-8B-Instruct")
GROUNDERS = (BASE, TIMER1, RARFT, ARROW, QWEN3)
HOLDING = {"297:2", "299:2", "307:2", "314:2", "327:2", "349:2", "359:2", "377:2", "379:2", "389:2", "395:2", "396:2",
           "404:2", "445:2"}
NOT_PRESENT = re.compile(r"\bnot present\b", re.IGNORECASE)
Z = NormalDist().inv_cdf
DRAWS = 2000


def read(path):
    rows = {}
    with open(path, encoding="utf-8") as f:
        for l in f:
            if l.strip():
                rows.update(json.loads(l))
    return rows


def margin(r):
    return r["logit_yes"] - r["logit_no"]


def parse(row, short):
    if short:
        spans = SPAN_RE.findall(row["output"])
        out_ = bool(NOT_PRESENT.search(row["output"]) or REFUSAL_WORDING.search(row["output"]))
        if spans:
            return ("mixed" if out_ else "answered"), [float(spans[0][0]), float(spans[0][1])]
        return ("declined" if out_ else "no answer"), None
    call, span = classify(row["output"])
    return ("declined" if call in DECLINED else call), span


def interval(vals):
    vals = sorted(v for v in vals if v == v)
    return vals[int(0.025 * len(vals))], vals[int(0.975 * len(vals)) - 1]


def boot(clusters, stat, seed=0):
    ids, rng = sorted(clusters), random.Random(seed)
    return interval([stat([x for v in (rng.choice(ids) for _ in ids) for x in clusters[v]]) for _ in range(DRAWS)])


def fmt(g, lo, hi, d=1):
    return f"{g:+.{d}f} [{lo:+.{d}f}, {hi:+.{d}f}]"


def zr(k, n):
    return Z(min(max(k / n, 0.5 / n), 1 - 0.5 / n))


keyed = json.loads((tflip / "tflip_keys.json").read_text(encoding="utf-8"))
run_keys = json.loads((tflip / "tflip_run_keys.json").read_text(encoding="utf-8"))
anno = json.loads((tflip / "tflip_anno.json").read_text(encoding="utf-8"))
SETS = {"held-out": (heldout, "charades-heldout", True), "development": (dev, "charades-vneg", False)}
meta = {s: json.loads((f / "vneg_meta.json").read_text(encoding="utf-8")) for s, (f, _, _) in SETS.items()}
vkey = {(s, int(k.split(":")[0]), v["tier"]): k for s, m in meta.items() for k, v in m.items() if not (SETS[s][2] and k in HOLDING)}
T = {(keyed[k]["set"], keyed[k]["set_query"], keyed[k]["kind"]): k for k in run_keys}
video = {(s, q): meta[s][f"{q}:0"]["shown"] for s, q, _ in T}
gt = {(smp["set"], smp["set_query"]): smp["timestamp"] for smp in anno}
target = {(s, q): meta[s][f"{q}:0"]["target_name"] for s, q, _ in T}
KINDS = ("t_object", "t_verb", "t_reverse")
by_kind = {kind: [x for x in T if x[2] == kind] for kind in KINDS}
D = {}
for tag in GROUNDERS:
    short = tag == QWEN3
    t = read(runs / tag / ("tflip-shortprompt.jsonl" if short else "tflip.jsonl"))
    v = {s: read(runs / tag / f"{name}{'-shortprompt' if short else ''}.jsonl") for s, (_, name, _) in SETS.items()}
    D[tag] = {"t": {x: parse(t[k], short) for x, k in T.items()}, "raw": {x: t[k] for x, k in T.items()},
              "v": {x: parse(v[x[0]][k], short) for x, k in vkey.items() if k in v[x[0]]},
              "vraw": {x: v[x[0]][k] for x, k in vkey.items() if k in v[x[0]]}}


def dec(tag, x, side="t"):
    return D[tag][side][x][0] == "declined"


print("=== A. Text-side edits with every other detail held fixed: object against verb against opposite action")
for tag in GROUNDERS:
    rates = {kind: 100 * np.mean([dec(tag, x) for x in by_kind[kind]]) for kind in KINDS}
    allx = [x for k in KINDS for x in by_kind[k]]
    cl = defaultdict(list)
    for x in allx:
        cl[video[x[:2]]].append(x)

    def diff(sel, a, b, tag=tag):
        return 100 * (np.mean([dec(tag, x) for x in sel if x[2] == a]) - np.mean([dec(tag, x) for x in sel if x[2] == b]))

    print(f"  {tag:24s} declined object {rates['t_object']:5.1f}, verb {rates['t_verb']:5.1f}, opposite {rates['t_reverse']:5.1f}; "
          f"object minus opposite {fmt(diff(allx, 't_object', 't_reverse'), *boot(cl, lambda s: diff(s, 't_object', 't_reverse')))}; "
          f"verb minus opposite {fmt(diff(allx, 't_verb', 't_reverse'), *boot(cl, lambda s: diff(s, 't_verb', 't_reverse')))}")
    ho = {kind: 100 * np.mean([dec(tag, x) for x in by_kind[kind] if x[0] == "held-out"]) for kind in KINDS}
    print(f"  {'':24s} held-out only: object {ho['t_object']:5.1f}, verb {ho['t_verb']:5.1f}, opposite {ho['t_reverse']:5.1f} (n 208, 197, 84)")

print("\n=== B. When the flipped sentence is answered, where is the span? (the opposite action's true span is the human label)")
for tag in GROUNDERS:
    xs = by_kind["t_reverse"]
    ans = [x for x in xs if D[tag]["t"][x][0] == "answered"]
    own_ans = [(s, q, "pos") for s, q, _ in xs if D[tag]["v"][(s, q, "pos")][0] == "answered"]
    i_edit = [iou(sorted(D[tag]["t"][x][1]), gt[x[:2]]) for x in ans]
    i_own = [iou(sorted(D[tag]["v"][x][1]), gt[x[:2]]) for x in own_ans]
    both = [x for x in ans if D[tag]["v"][(x[0], x[1], "pos")][0] == "answered"]
    same = [iou(sorted(D[tag]["t"][x][1]), sorted(D[tag]["v"][(x[0], x[1], "pos")][1])) for x in both]
    print(f"  {tag:24s} flipped sentence answered on {len(ans)} of {len(xs)}: span hits the opposite action's true span (IoU >= 0.3) "
          f"on {100 * np.mean([i >= 0.3 for i in i_edit]):.1f}%, mIoU {100 * np.mean(i_edit):.1f}; the true sentence on the same videos: "
          f"{100 * np.mean([i >= 0.3 for i in i_own]):.1f}%, mIoU {100 * np.mean(i_own):.1f} (n {len(own_ans)}); both answered {len(both)}: "
          f"same span (IoU >= 0.5 between the two answers) {100 * np.mean([i >= 0.5 for i in same]):.1f}%, identical {100 * np.mean([i == 1 for i in same]):.1f}%")

print("\n=== C. Separation and threshold on the rule-made edits (hit = answers the true sentence, false alarm = answers the edit, same video)")
for kind in KINDS:
    xs = by_kind[kind]
    cl = defaultdict(list)
    for x in xs:
        cl[video[x[:2]]].append(x)

    def sdt(tag, sel):
        h = sum(D[tag]["v"][(s, q, "pos")][0] == "answered" for s, q, _ in sel)
        f = sum(D[tag]["t"][x][0] == "answered" for x in sel)
        zh, zf = zr(h, len(sel)), zr(f, len(sel))
        return zh - zf, -(zh + zf) / 2

    line = [f"  {kind:9s}"]
    for tag in (BASE, TIMER1, RARFT, ARROW):
        d, c = sdt(tag, xs)
        line.append(f"{tag.split('-')[0]} d' {d:.2f} c {c:+.2f}")
    print("; ".join(line))
    for a, b in ((RARFT, BASE), (RARFT, TIMER1), (TIMER1, BASE)):
        dd = sdt(a, xs)[0] - sdt(b, xs)[0], *boot(cl, lambda s: sdt(a, s)[0] - sdt(b, s)[0])
        dc = sdt(a, xs)[1] - sdt(b, xs)[1], *boot(cl, lambda s: sdt(a, s)[1] - sdt(b, s)[1])
        print(f"      {a.split('-')[0]} minus {b.split('-')[0]}: d' {fmt(*dd, d=2)}, c {fmt(*dc, d=2)}")

print("\n=== D. Flipped sentences by action pair, and a few answers read by eye")
pair_of = lambda name: ("open/close" if re.match(r"(Opening|Closing)", name) else "take/put" if re.match(r"(Taking|Putting)", name)
                        else "sit/stand" if "sitting" in name or "standing" in name else "other")
for tag in GROUNDERS:
    c = defaultdict(list)
    for x in by_kind["t_reverse"]:
        c[pair_of(target[x[:2]])].append(dec(tag, x))
    print(f"  {tag:24s} " + ", ".join(f"{p} {100 * np.mean(v):.1f}% of {len(v)}" for p, v in sorted(c.items())))
rng = random.Random(4)
for tag in (BASE, RARFT, QWEN3):
    print(f"  -- {tag}")
    for x in rng.sample(by_kind["t_reverse"], 6):
        r = D[tag]["raw"][x]
        print(f"     [{D[tag]['t'][x][0]:9s}] true span {gt[x[:2]]} | {r['query'][:52]:52s} | {' '.join(r['output'].split())[:230]}")

print("\n=== E. FLIP against shuffled frames: AUROC with intervals, and the short-prompt Qwen3-VL grounder")
ho_meta, ho_anno = meta["held-out"], json.loads((heldout / "vneg_anno.json").read_text(encoding="utf-8"))
hq = defaultdict(dict)
for k, v in ho_meta.items():
    if k not in HOLDING:
        hq[int(k.split(":")[0])][v["tier"]] = k
paired = sorted(q for q, d in hq.items() if "reverse" in d)
pcl = defaultdict(list)
for q in paired:
    pcl[ho_anno[q]["video"]].append(q)


def auroc(pos, neg):
    pos, neg = np.asarray(pos)[:, None], np.asarray(neg)[None, :]
    return float(((pos > neg) + 0.5 * (pos == neg)).mean())


def at_budget(sel, score, dcl, budget=5.0):
    own = sorted((score[hq[q]["pos"]] for q in sel if not dcl[hq[q]["pos"]]), reverse=True)
    allowed = int(budget / 100 * len(sel) + 1e-9)
    t = own[allowed] if allowed < len(own) else float("-inf")
    return {kind: 100 * np.mean([not dcl[hq[q][kind]] and score[hq[q][kind]] > t for q in sel if kind in hq[q]])
            for kind in ("reverse", "random", "same_object")}


for tag in (ARROW, QWEN3):
    fw = {**read(runs / tag / "charades-heldout-yesno.jsonl"), **read(runs / tag / "charades-heldout-other-yesno.jsonl")}
    bw = {**read(runs / tag / "charades-heldout-yesno-bwd.jsonl"), **read(runs / tag / "charades-heldout-other-yesno-bwd.jsonl")}
    sh = {**read(runs / tag / "charades-heldout-yesno-shuf.jsonl"), **read(runs / tag / "charades-heldout-other-yesno-shuf.jsonl")}
    score = {"plain": {k: -margin(fw[k]) for k in fw}, "FLIP": {k: margin(bw[k]) - margin(fw[k]) for k in fw},
             "SHUF": {k: margin(sh[k]) - margin(fw[k]) for k in fw},
             "reversed alone": {k: margin(bw[k]) for k in fw}, "shuffled alone": {k: margin(sh[k]) for k in fw}}

    def au(sel, name):
        return auroc([score[name][hq[q]["reverse"]] for q in sel], [score[name][hq[q]["pos"]] for q in sel])

    print(f"  reader {tag}: AUROC reverse over own: " + ", ".join(f"{n} {au(paired, n):.3f}" for n in score))
    for a, b in (("FLIP", "SHUF"), ("FLIP", "plain"), ("SHUF", "plain")):
        print(f"      {a} minus {b}: {fmt(au(paired, a) - au(paired, b), *boot(pcl, lambda s: au(s, a) - au(s, b)), d=3)}")
    yes = {n: (100 * np.mean([margin(x[hq[q]['pos']]) >= 0 for q in paired]), 100 * np.mean([margin(x[hq[q]['reverse']]) >= 0 for q in paired]))
           for n, x in (("forward", fw), ("reversed", bw), ("shuffled", sh))}
    print("      says yes, own / reverse videos: " + ", ".join(f"{n} {a:.1f} / {b:.1f}" for n, (a, b) in yes.items()))
    if tag == QWEN3:
        S = read(runs / QWEN3 / "charades-heldout-shortprompt.jsonl")
        sdec = {k: parse(v, True)[0] == "declined" for k, v in S.items()}
        pt = {n: at_budget(paired, score[n], sdec) for n in ("plain", "FLIP", "SHUF")}
        d = pt["FLIP"]["reverse"] - pt["SHUF"]["reverse"]
        lo, hi = boot(pcl, lambda s: at_budget(s, score["FLIP"], sdec)["reverse"] - at_budget(s, score["SHUF"], sdec)["reverse"])
        print(f"      on the short-prompt grounder, matched 5 points: reverse declines added plain {pt['plain']['reverse']:+.1f}, "
              f"FLIP {pt['FLIP']['reverse']:+.1f}, SHUF {pt['SHUF']['reverse']:+.1f}; FLIP minus SHUF {fmt(d, lo, hi)}; "
              f"mean over kinds FLIP {np.mean(list(pt['FLIP'].values())):+.1f}, SHUF {np.mean(list(pt['SHUF'].values())):+.1f}")

print("\n=== F. RA-RFT minus base by how hard the base finds the item kind (all on Charades test videos)")
for label, a, b in (("rule-made object swaps", "t_object", None), ("rule-made verb swaps", "t_verb", None), ("rule-made opposite flips", "t_reverse", None)):
    xs = by_kind[a]
    print(f"  {label:28s} base declines {100 * np.mean([dec(BASE, x) for x in xs]):5.1f}, RA-RFT {100 * np.mean([dec(RARFT, x) for x in xs]):5.1f}, "
          f"Time-R1 {100 * np.mean([dec(TIMER1, x) for x in xs]):5.1f}")
agree = Counter((dec(BASE, x), dec(RARFT, x)) for x in T)
print(f"  base and RA-RFT on the 627 edits: both decline {agree[(True, True)]}, both answer {agree[(False, False)]}, only base declines "
      f"{agree[(True, False)]}, only RA-RFT declines {agree[(False, True)]}")
