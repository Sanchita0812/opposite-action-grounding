import csv
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))  # decline_rule.py sits next to this file
from decline_rule import DECLINED, classify, iou  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
runs, heldout, ego, viewing43, spot_key, spot_answers, out = (Path(a) for a in sys.argv[1:8])
BASE, QWEN3 = "Qwen2.5-VL-7B-Instruct", "Qwen3-VL-8B-Instruct"
RARFT, TIMER1, ARROW = "RA-RFT-Qwen2.5-VL-7B", "Time-R1-7B", "ArrowGEV-7B"
NEG = ("random", "same_object", "reverse")
HOLDING = {"297:2", "299:2", "307:2", "314:2", "327:2", "349:2", "359:2", "377:2", "379:2", "389:2", "395:2", "396:2",
           "404:2", "445:2"}  # D-030, held-out only
DRAWS = 2000


def read(path):
    rows, lines = {}, 0
    with open(path, encoding="utf-8") as f:
        for l in f:
            if l.strip():
                lines += 1
                rows.update(json.loads(l))
    assert lines == len(rows), f"{path}: {lines} lines, {len(rows)} keys"
    return rows


def keys_in_order(path):
    with open(path, encoding="utf-8") as f:
        return [next(iter(json.loads(l))) for l in f if l.strip()]


def margin(r):
    return r["logit_yes"] - r["logit_no"]


def four_way(row, wording=False):  # as analyze_fourway.py
    call, span = classify(row["output"], mixed_by_wording=wording)
    if call in DECLINED:
        return "declined", None
    if call == "no answer":
        return "unparseable", None
    shown = row["frames_tchw"][0] / row["sample_fps"]
    if span[0] >= span[1] or span[0] < 0 or span[1] > shown + 1.0:
        return "degenerate", span
    return "answered", span


def interval(vals):
    vals = sorted(vals)
    return vals[int(0.025 * len(vals))], vals[int(0.975 * len(vals)) - 1]


def draws_by_video(clusters, stat, seed=0):
    ids, rng = sorted(clusters), random.Random(seed)
    return [stat([x for v in (rng.choice(ids) for _ in ids) for x in clusters[v]]) for _ in range(DRAWS)]


def declines(tag, name, wording=False):
    return {k: four_way(v, wording)[0] == "declined" for k, v in read(runs / tag / f"{name}.jsonl").items()}


summary = {}
ho_meta = json.loads((heldout / "vneg_meta.json").read_text(encoding="utf-8"))
ho_anno = json.loads((heldout / "vneg_anno.json").read_text(encoding="utf-8"))
hq = defaultdict(dict)
for k, m in ho_meta.items():
    if k not in HOLDING:
        hq[int(k.split(":")[0])][m["tier"]] = k
ho_clusters = defaultdict(list)
for q in hq:
    ho_clusters[ho_anno[q]["video"]].append(q)

print("=== B1. Held-out, RA-RFT's prompt: each model minus the base Qwen2.5-VL-7B (rule fixed 2026-11-14)")
base_rows = read(runs / BASE / "charades-heldout.jsonl")
assert set(base_rows) >= {k for d in hq.values() for k in d.values()}, "base held-out rows miss items"
dec = {"base": declines(BASE, "charades-heldout"), RARFT: declines(RARFT, "charades-heldout"),
       TIMER1: declines(TIMER1, "charades-heldout"), f"{TIMER1}, wording rule": declines(TIMER1, "charades-heldout", True),
       ARROW: declines(ARROW, "charades-heldout")}
ref = read(runs / ARROW / "charades-heldout.jsonl")
assert all(base_rows[k]["frames_tchw"] == ref[k]["frames_tchw"] and base_rows[k]["shown"] == ref[k]["shown"]
           for k in base_rows), "the base saw other frames or videos than ArrowGEV"
cls = Counter((ho_meta[k]["tier"], four_way(base_rows[k])[0]) for d in hq.values() for k in d.values())
for kind in ("pos", *NEG):
    print(f"  base {kind:11s}: " + ", ".join(f"{c} {cls[(kind, c)]}" for c in ("answered", "declined", "degenerate", "unparseable")))
own = [d["pos"] for d in hq.values()]
good = np.mean([four_way(base_rows[k])[0] == "answered" and iou(sorted(four_way(base_rows[k])[1]), base_rows[k]["gt_timestamp"]) >= 0.3
                for k in own])
print(f"  base own videos: IoU >= 0.3 on {100 * good:.1f}%")
res1 = summary["B1"] = {"declined": {}, "minus_base": {}}
for name, d in dec.items():
    rates = {kind: 100 * np.mean([d[q[kind]] for q in hq.values() if kind in q]) for kind in ("pos", *NEG)}
    res1["declined"][name] = rates
    print(f"  declined {name:26s} own {rates['pos']:5.1f}, random {rates['random']:5.1f}, same_object "
          f"{rates['same_object']:5.1f}, reverse {rates['reverse']:5.1f}")


def paired_diff(a, b, kind, clusters, groups):
    def stat(sel):
        sel = [q for q in sel if kind in groups[q]]
        return 100 * (np.mean([a[groups[q][kind]] for q in sel]) - np.mean([b[groups[q][kind]] for q in sel]))
    draws = draws_by_video(clusters, stat)
    return stat(list(groups)), draws


b1 = True
draws_reverse = {}
for name, other in ((RARFT, "base"), (TIMER1, "base"), (f"{TIMER1}, wording rule", "base"), (ARROW, "base"), (RARFT, TIMER1)):
    parts = []
    for kind in ("pos", *NEG):
        g, dr = paired_diff(dec[name], dec[other], kind, ho_clusters, hq)
        lo, hi = interval(dr)
        res1["minus_base"][f"{name} - {other} | {kind}"] = [g, lo, hi]
        parts.append(f"{kind} {g:+.1f} [{lo:+.1f}, {hi:+.1f}]")
        if kind == "reverse":
            draws_reverse[(name, other)] = (g, dr)
        if name == RARFT and other == "base" and kind in NEG:
            b1 &= hi < 10
    print(f"  {name} minus {other}: " + "; ".join(parts))
res1["holds"] = b1
print(f"  B1 (RA-RFT minus base, upper bound below +10 on random, same_object and reverse): {'HOLDS' if b1 else 'DOES NOT HOLD'}")

print("\n=== B2. HI-Charades (RA-RFT's LLM-edited queries): each model minus the base (rule fixed 2026-11-14)")
hi = {t: read(runs / t / "hi-charades.jsonl") for t in (BASE, RARFT, TIMER1)}
assert set(hi[BASE]) == set(hi[RARFT]) == set(hi[TIMER1]), "HI-Charades rows cover other items"
assert all(hi[BASE][k]["frames_tchw"] == hi[RARFT][k]["frames_tchw"] for k in hi[BASE]), "the base saw other frames"
hdec = {"base": {k: four_way(v)[0] == "declined" for k, v in hi[BASE].items()},
        RARFT: {k: four_way(v)[0] == "declined" for k, v in hi[RARFT].items()},
        TIMER1: {k: four_way(v)[0] == "declined" for k, v in hi[TIMER1].items()},
        f"{TIMER1}, wording rule": {k: four_way(v, True)[0] == "declined" for k, v in hi[TIMER1].items()}}
samples = defaultdict(dict)
for k, v in hi[BASE].items():
    samples[int(k.split(":")[0])]["edit" if not v["relevant"] else "orig"] = k
assert all(set(s) == {"edit", "orig"} for s in samples.values()), "a sample lacks its original or its edit"
hi_clusters = defaultdict(list)
for s, d in samples.items():
    hi_clusters[hi[BASE][d["orig"]]["video"]].append(s)
viewing = json.loads(viewing43.read_text(encoding="utf-8"))["rows"]
false_neg = set()
for r in viewing:
    if r["verdict"] in ("Y", "L"):
        hits = [k for k, v in hi[BASE].items() if not v["relevant"] and v["video"] == f"{r['vid']}.mp4" and v["query"] == r["edit"]]
        assert len(hits) <= 1
        false_neg.update(hits)
print(f"  {len(samples)} samples with video; viewed false negatives matched to rows: {len(false_neg)}")
res2 = summary["B2"] = {"declined": {}, "minus": {}}
levels = Counter(hi[BASE][d["edit"]]["difficulty"] for d in samples.values())
for name, d in hdec.items():
    r = {"originals": 100 * np.mean([d[s["orig"]] for s in samples.values()]),
         "edits": 100 * np.mean([d[s["edit"]] for s in samples.values()]),
         "edits without the viewed false negatives": 100 * np.mean([d[s["edit"]] for s in samples.values() if s["edit"] not in false_neg])}
    r.update({f"edits, {lv}": 100 * np.mean([d[s["edit"]] for s in samples.values() if hi[BASE][s["edit"]]["difficulty"] == lv])
              for lv in levels})
    res2["declined"][name] = r
    print(f"  declined {name:26s} " + ", ".join(f"{k} {v:.1f}" for k, v in r.items()))
b2 = False
draws_edit = {}
for name, other in ((RARFT, "base"), (TIMER1, "base"), (f"{TIMER1}, wording rule", "base"), (RARFT, TIMER1)):
    parts = []
    for side in ("orig", "edit"):
        g, dr = paired_diff(hdec[name], hdec[other], side, hi_clusters, samples)
        lo, hi_ = interval(dr)
        res2["minus"][f"{name} - {other} | {side}"] = [g, lo, hi_]
        parts.append(f"{'originals' if side == 'orig' else 'edits'} {g:+.1f} [{lo:+.1f}, {hi_:+.1f}]")
        if side == "edit":
            draws_edit[(name, other)] = (g, dr)
            if name == RARFT and other == "base":
                b2 = g >= 10 and lo > 0
    print(f"  {name} minus {other}: " + "; ".join(parts))
res2["holds"] = b2
print(f"  B2 (RA-RFT minus base on edits at least +10, lower bound above 0): {'HOLDS' if b2 else 'DOES NOT HOLD'}")
for pair in ((RARFT, "base"), (RARFT, TIMER1)):
    g = draws_edit[pair][0] - draws_reverse[pair][0]
    lo, hi_ = interval([a - b for a, b in zip(draws_edit[pair][1], draws_reverse[pair][1])])
    res2[f"difference of differences {pair[0]} - {pair[1]}"] = [g, lo, hi_]
    print(f"  difference of differences, {pair[0]} minus {pair[1]}: (HI edits) minus (held-out reverse) {g:+.1f} [{lo:+.1f}, {hi_:+.1f}]")
summary["composite"] = b1 and b2
print(f"  composite claim (B1 and B2): {'HOLDS' if b1 and b2 else 'DOES NOT HOLD'}")

print("\n=== B3. Descriptive: Charades-Ego, and the base's reader against its decider on held-out")
ego_meta = json.loads((ego / "vneg_meta.json").read_text(encoding="utf-8"))
ego_anno = json.loads((ego / "vneg_anno.json").read_text(encoding="utf-8"))
eq = defaultdict(dict)
for k, m in ego_meta.items():
    eq[int(k.split(":")[0])][m["tier"]] = k
ego_clusters = defaultdict(list)
for q in eq:
    ego_clusters[ego_anno[q]["video"]].append(q)
edec = {"base": declines(BASE, "ego-charades"), RARFT: declines(RARFT, "ego-charades"), TIMER1: declines(TIMER1, "ego-charades"),
        ARROW: declines(ARROW, "ego-charades")}
res3 = summary["B3"] = {"ego_declined": {}, "ego_minus_base": {}}
for name, d in edec.items():
    rates = {kind: 100 * np.mean([d[q[kind]] for q in eq.values() if kind in q]) for kind in ("pos", *NEG)}
    res3["ego_declined"][name] = rates
    print(f"  Charades-Ego declined {name:22s} own {rates['pos']:5.1f}, random {rates['random']:5.1f}, same_object "
          f"{rates['same_object']:5.1f}, reverse {rates['reverse']:5.1f} (label-based)")
for name in (RARFT, TIMER1, ARROW):
    parts = []
    for kind in ("pos", *NEG):
        g, dr = paired_diff(edec[name], edec["base"], kind, ego_clusters, eq)
        lo, hi_ = interval(dr)
        res3["ego_minus_base"][f"{name} | {kind}"] = [g, lo, hi_]
        parts.append(f"{kind} {g:+.1f} [{lo:+.1f}, {hi_:+.1f}]")
    print(f"  Charades-Ego {name} minus base: " + "; ".join(parts))
spot = {x["item"]: x for x in json.loads(spot_key.read_text(encoding="utf-8"))}
seen = {r["item"]: r["answer"] for r in csv.DictReader(open(spot_answers, encoding="utf-8"))}
for label, want in (("reverse, viewer no", "no"), ("reverse, viewer yes", "yes")):
    ks = [spot[i]["key"] for i in spot if spot[i]["group"] == "reverse" and seen[i] == want]
    print(f"  viewed Charades-Ego {label} ({len(ks)}): declined " + ", ".join(f"{n} {sum(d[k] for k in ks)}" for n, d in edec.items()))
yn = {**read(runs / BASE / "charades-heldout-yesno.jsonl"), **read(runs / BASE / "charades-heldout-other-yesno.jsonl")}
rev = [q["reverse"] for q in hq.values() if "reverse" in q]
says_no = [k for k in rev if margin(yn[k]) < 0]
res3["base_answers_when_reader_says_no"] = float(np.mean([not dec["base"][k] for k in says_no]))
print(f"  held-out reverse videos the base's own yes/no calls absent: {len(says_no)} of {len(rev)}; it answers "
      f"{100 * res3['base_answers_when_reader_says_no']:.1f}% of them")

print("\n=== R. Same-batch reruns against the original rows (rule fixed 2026-11-14)")
res4 = summary["R"] = {}
all_same = True
for tag, name in ((ARROW, "ego-charades"), (QWEN3, "ego-charades"), (RARFT, "hi-charades")):
    new, old = read(runs / tag / f"{name}-batchrerun.jsonl"), read(runs / tag / f"{name}.jsonl")
    order = keys_in_order(runs / tag / f"{name}.jsonl")
    original_batches = {frozenset(order[b:b + 8]) for b in range(0, len(order), 8)}
    groups = defaultdict(set)
    for k, v in new.items():
        groups[tuple(v["batch"])].add(k)
    assert len(new) == 104 and all(frozenset(g) in original_batches for g in groups.values()), \
        f"{tag} {name}: the rerun's batches are not whole batches of the original run"
    assert all(new[k]["frames_tchw"] == old[k]["frames_tchw"] for k in new), f"{tag} {name}: other frames"
    same = sum(new[k]["output"] == old[k]["output"] for k in new)
    changed = [k for k in new if four_way(new[k])[0] != four_way(old[k])[0]]
    all_same &= same == len(new)
    res4[f"{tag} {name}"] = {"batches": len(groups), "same_text": same, "class_changed": len(changed)}
    print(f"  {tag:22s} {name:13s} {len(groups)} whole original batches; same output text {same} of {len(new)}; "
          f"four-way class changed on {len(changed)}" + (f" ({changed[:5]})" if changed else ""))
res4["holds"] = all_same
print(f"  R (all 312 outputs identical): {'HOLDS' if all_same else 'DOES NOT HOLD'}")
out.write_text(json.dumps(summary, indent=1, default=float), encoding="utf-8")
print(f"\nwrote {out}")
