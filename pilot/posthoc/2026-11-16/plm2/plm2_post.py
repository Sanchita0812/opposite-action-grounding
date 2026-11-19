import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, sys.argv[1])  # pilot/gpu, for decline_rule.py
from decline_rule import DECLINED, REFUSAL_WORDING, SPAN_RE, classify, iou, wilson  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
runs, heldout = Path(sys.argv[2]), Path(sys.argv[3])
PLM, BASE, ARROW, QWEN3 = "Perception-LM-8B", "Qwen2.5-VL-7B-Instruct", "ArrowGEV-7B", "Qwen3-VL-8B-Instruct"
HOLDING = {"297:2", "299:2", "307:2", "314:2", "327:2", "349:2", "359:2", "377:2", "379:2", "389:2", "395:2", "396:2",
           "404:2", "445:2"}
BRACKET = re.compile(r"\[\s*([0-9]+(?:\.[0-9]+)?)\s*,\s*([0-9]+(?:\.[0-9]+)?)\s*\]")
NOT_PRESENT = re.compile(r"\bnot present\b", re.IGNORECASE)
KINDS = ("random", "same_object", "reverse")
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


def auroc(pos, neg):
    allv = sorted([(v, 1) for v in pos] + [(v, 0) for v in neg])
    rank_sum, i = 0.0, 0
    while i < len(allv):
        j = i
        while j < len(allv) and allv[j][0] == allv[i][0]:
            j += 1
        rank_sum += (i + j + 1) / 2 * sum(lab for _, lab in allv[i:j])
        i = j
    return (rank_sum - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def interval(vals):
    vals = sorted(vals)
    return vals[int(0.025 * len(vals))], vals[int(0.975 * len(vals)) - 1]


meta = json.loads((heldout / "vneg_meta.json").read_text(encoding="utf-8"))
anno = json.loads((heldout / "vneg_anno.json").read_text(encoding="utf-8"))
tier = {k: m["tier"] for k, m in meta.items() if k not in HOLDING}
qs = sorted({int(k.split(":")[0]) for k, t in tier.items() if t == "reverse"})
key = {(int(k.split(":")[0]), t): k for k, t in tier.items()}
own_video = {q: anno[q]["video"] for q in qs}
by_video = defaultdict(list)
for q in qs:
    by_video[own_video[q]].append(q)
videos = sorted(by_video)

print("=== A. The yes/no reader per negative kind, held-out, the 295 queries that have an opposite-action video")
print("    AUROC = how well the score separates own videos from that kind; flagged at 5 = share of that kind flagged when 5% of own videos are")
for tag in (PLM, ARROW, QWEN3):
    fw = {**read(runs / tag / "charades-heldout-yesno.jsonl"), **read(runs / tag / "charades-heldout-other-yesno.jsonl")}
    bw = {**read(runs / tag / "charades-heldout-yesno-bwd.jsonl"), **read(runs / tag / "charades-heldout-other-yesno-bwd.jsonl")}
    score = {"plain": {k: -margin(fw[k]) for k in fw}, "FLIP": {k: margin(bw[k]) - margin(fw[k]) for k in fw}}
    for name, s in score.items():
        parts = []
        for kind in KINDS:
            sel = [q for q in qs if (q, kind) in key and key[(q, kind)] in s]

            def stats(sel_, s=s, kind=kind):
                own = sorted((s[key[(q, "pos")]] for q in sel_), reverse=True)
                t = own[int(0.05 * len(own) + 1e-9)]
                neg = [s[key[(q, kind)]] for q in sel_]
                return auroc(neg, own), 100 * sum(v > t for v in neg) / len(neg)

            a, f = stats(sel)
            rng = random.Random(0)
            cl = defaultdict(list)
            for q in sel:
                cl[own_video[q]].append(q)
            ids = sorted(cl)
            draws = [stats([q for v in (rng.choice(ids) for _ in ids) for q in cl[v]]) for _ in range(DRAWS)]
            lo, hi = interval([d[1] for d in draws])
            parts.append(f"{kind} AUROC {a:.3f}, flagged at 5: {f:.1f} [{lo:.1f}, {hi:.1f}] (n {len(sel)})")
        print(f"  {tag:22s} {name:5s} " + "; ".join(parts))
    says = {kind: 100 * sum(margin(fw[key[(q, kind)]]) > 0 for q in qs if (q, kind) in key) / sum((q, kind) in key for q in qs)
            for kind in ("pos", *KINDS)}
    print(f"  {'':22s} says yes: own {says['pos']:.1f}, random {says['random']:.1f}, same_object {says['same_object']:.1f}, reverse {says['reverse']:.1f}")

print("\n=== B. PerceptionLM: what it sees against what it does (same videos, held-out)")
g = {k: r for k, r in read(runs / PLM / "charades-heldout-plm.jsonl").items() if k in tier}
fw = {**read(runs / PLM / "charades-heldout-yesno.jsonl"), **read(runs / PLM / "charades-heldout-other-yesno.jsonl")}


def call(row):
    m = BRACKET.search(row["output"])
    out_ = bool(NOT_PRESENT.search(row["output"]) or REFUSAL_WORDING.search(row["output"]))
    if not m:
        return ("declined" if out_ else "no answer"), None
    a, b = sorted((float(m.group(1)), float(m.group(2))))
    return ("mixed" if out_ else "answered"), (a, b)


c = {k: call(r) for k, r in g.items()}
for kind in ("pos", *KINDS):
    ks = [key[(q, kind)] for q in qs if (q, kind) in key]
    no = [k for k in ks if margin(fw[k]) <= 0]
    ans_no = sum(c[k][0] != "declined" for k in no)
    dec = sum(c[k][0] == "declined" for k in ks)
    lo, hi = wilson(dec, len(ks))
    print(f"  {kind:11s} n {len(ks)}: its yes/no says no on {100 * len(no) / len(ks):5.1f}%; the grounder declines {100 * dec / len(ks):4.1f}% "
          f"(Wilson {lo:.1f} to {hi:.1f}); of the videos its yes/no calls absent it still gives a span on {100 * ans_no / max(1, len(no)):5.1f}% ({ans_no} of {len(no)})")

print("\n=== C. The spans it writes (frame numbers 0 to 31), by kind, all held-out items")
for kind in ("pos", *KINDS):
    sp = [c[k][1] for k in g if tier[k] == kind and c[k][1]]
    n = len(sp)
    print(f"  {kind:11s} n {n}: starts at frame 0 {100 * sum(a == 0 for a, _ in sp) / n:5.1f}%; ends at frame 31 {100 * sum(b == 31 for _, b in sp) / n:5.1f}%; "
          f"whole video [0, 31] {100 * sum((a, b) == (0, 31) for a, b in sp) / n:4.1f}%; median length {sorted(b - a + 1 for a, b in sp)[n // 2]:.0f} frames; "
          f"most common {Counter(sp).most_common(3)}")
own = [k for k in g if tier[k] == "pos"]
ious = [iou([c[k][1][0] / 32 * g[k]["shown_length"], (c[k][1][1] + 1) / 32 * g[k]["shown_length"]], g[k]["gt_timestamp"]) for k in own if c[k][1]]
print(f"  own videos: IoU >= 0.3 {100 * sum(i >= 0.3 for i in ious) / len(own):.1f}%, >= 0.5 {100 * sum(i >= 0.5 for i in ious) / len(own):.1f}%, "
      f">= 0.7 {100 * sum(i >= 0.7 for i in ious) / len(own):.1f}%, mIoU {100 * sum(ious) / len(own):.1f}")
print("  other grounders on the same own videos, IoU >= 0.3 / 0.5 / mIoU (their own prompts and frames, not a matched comparison):")
for tag, name, short in ((BASE, "charades-heldout", False), ("Time-R1-7B", "charades-heldout", False), ("RA-RFT-Qwen2.5-VL-7B", "charades-heldout", False),
                         (ARROW, "charades-heldout", False), (QWEN3, "charades-heldout-shortprompt", True)):
    rows = read(runs / tag / f"{name}.jsonl")
    vals = []
    for k in own:
        if short:
            s = SPAN_RE.findall(rows[k]["output"])
            span = [float(s[0][0]), float(s[0][1])] if s else None
        else:
            cl_, span = classify(rows[k]["output"])
            span = span if cl_ not in DECLINED else None
        vals.append(iou(sorted(span), rows[k]["gt_timestamp"]) if span else 0.0)
    print(f"    {tag:24s} {100 * sum(v >= 0.3 for v in vals) / len(vals):5.1f} / {100 * sum(v >= 0.5 for v in vals) / len(vals):5.1f} / {100 * sum(vals) / len(vals):5.1f}")

print("\n=== D. Rows read by eye: every answer that is not a bare bracket or a bare 'not present', then 8 per kind at random")
for k, r in g.items():
    t = r["output"].strip()
    if not re.fullmatch(r"\[\s*\d+\s*,\s*\d+\s*\]\.?", t) and not re.fullmatch(r"not present\.?", t, re.I):
        print(f"  {k:6s} {tier[k]:11s} {r['query'][:44]:44s} | {' '.join(t.split())[:110]!r} -> {c[k][0]}")
rng = random.Random(16)
for kind in ("pos", *KINDS):
    for k in rng.sample(sorted(k for k in g if tier[k] == kind), 8):
        r = g[k]
        print(f"  {k:6s} {kind:11s} len {r['shown_length']:5.1f} gt {r['gt_timestamp']} | {r['query'][:44]:44s} | {r['output'].strip()[:30]!r} | yes/no "
              f"{'yes' if k in fw and margin(fw[k]) > 0 else 'no' if k in fw else '-'}")
