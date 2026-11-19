import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, sys.argv[1])  # pilot/gpu, for decline_rule.py
from decline_rule import DECLINED, classify, iou  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
runs, dev, heldout, ego = (Path(a) for a in sys.argv[2:6])
Q3, BASE = "Qwen3-VL-8B-Instruct", "Qwen2.5-VL-7B-Instruct"
TUNES = ("Time-R1-7B", "RA-RFT-Qwen2.5-VL-7B", "ArrowGEV-7B")
KINDS = ("pos", "random", "same_object", "reverse")
HOLDING = {"297:2", "299:2", "307:2", "314:2", "327:2", "349:2", "359:2", "377:2", "379:2", "389:2", "395:2", "396:2",
           "404:2", "445:2"}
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


def four_way(row, plain=False, wording=False):
    if wording:  # Time-R1's second rule, as in rounds 2 to 8
        call, span = classify(row["output"], mixed_by_wording=True)
    elif plain:
        text = row["output"].strip().lower().rstrip(".")
        call, span = classify(f"<answer>{row['output']}</answer>")
        call = "declined" if text == "not present" else call
    if not (plain or wording):
        call, span = classify(row["output"])
    if call in DECLINED:
        return "declined", None
    if call == "no answer":
        return "unparseable", None
    shown = row["frames_tchw"][0] / row["sample_fps"]
    if span[0] >= span[1] or span[0] < 0 or span[1] > shown + 1.0:
        return "degenerate", span
    return "answered", span


def auroc(pos, neg):
    if not pos or not neg:
        return float("nan")
    pos, neg = np.asarray(pos)[:, None], np.asarray(neg)[None, :]
    return float(((pos > neg) + 0.5 * (pos == neg)).mean())


def interval(vals):
    vals = sorted(v for v in vals if v == v)
    return vals[int(0.025 * len(vals))], vals[int(0.975 * len(vals)) - 1]


def boot(clusters, stat, seed=0):
    ids, rng = sorted(clusters), random.Random(seed)
    return interval([stat([x for v in (rng.choice(ids) for _ in ids) for x in clusters[v]]) for _ in range(DRAWS)])


def by_query(meta, holding=False):
    out = defaultdict(dict)
    for k, m in meta.items():
        if not (holding and k in HOLDING):
            out[int(k.split(":")[0])][m["tier"]] = k
    return out


print("=== A. Why grounding text changed across sessions: the rerun's batches against the original run's batches")
ego_anno = json.loads((ego / "vneg_anno.json").read_text(encoding="utf-8"))
ego_map = json.loads((ego / "vneg_map.json").read_text(encoding="utf-8"))
order = [f"{i}:{j}" for i, s in enumerate(ego_anno) for j, _ in enumerate(s["GRPO"])]


def batches(keys):
    keys = sorted(keys, key=lambda k: (ego_map[k], k))
    return {k: frozenset(keys[b:b + 8]) for b in range(0, len(keys), 8) for k in keys[b:b + 8]}


b_all, b_104 = batches(order), batches(order[:104])
same_batch = {k for k in b_104 if b_104[k] == b_all[k]}
for tag in ("ArrowGEV-7B", Q3):
    new, old = read(runs / tag / "ego-charades-rerun1.jsonl"), read(runs / tag / "ego-charades.jsonl")
    assert set(new) == set(b_104), "the rerun's items are not the first 104 of the annotation file"
    for label, ks in (("same batch mates as the original run", same_batch), ("other batch mates", set(new) - same_batch)):
        ks = sorted(ks)
        text = sum(new[k]["output"] == old[k]["output"] for k in ks)
        cls = sum(four_way(new[k])[0] == four_way(old[k])[0] for k in ks)
        print(f"  {tag:22s} {label:38s} n {len(ks):3d}: same text {text}, same four-way class {cls}")
    for k in sorted(new):
        a, b = four_way(old[k]), four_way(new[k])
        if a[0] != b[0]:
            print(f"    class changed {k} ({new[k]['difficulty']}): original {a[0]} {a[1]} -> rerun {b[0]} {b[1]}")
    both = [k for k in new if four_way(new[k])[0] == four_way(old[k])[0] == "answered"]
    d = [max(abs(four_way(new[k])[1][0] - four_way(old[k])[1][0]), abs(four_way(new[k])[1][1] - four_way(old[k])[1][1])) for k in both]
    print(f"    answered in both ({len(both)}): boundary moved by at most 1 s on {sum(x <= 1 for x in d)}, median move {np.median(d):.2f} s, largest {max(d):.1f} s")

print("\n=== B. Development set, RA-RFT's prompt: the base model beside the models trained from it")
meta = json.loads((dev / "vneg_meta.json").read_text(encoding="utf-8"))
anno = json.loads((dev / "vneg_anno.json").read_text(encoding="utf-8"))
bq = by_query(meta)
keys = sorted(meta)
G = {t: read(runs / t / "charades-vneg.jsonl") for t in (BASE, *TUNES, Q3)}
G["Qwen3-VL short prompt"] = read(runs / Q3 / "charades-vneg-shortprompt.jsonl")
G["Time-R1-7B, wording rule"] = G["Time-R1-7B"]
cls = {t: {k: four_way(G[t][k], plain=t.endswith("short prompt"), wording=t.endswith("wording rule")) for k in keys} for t in G}
dec = {t: {k: cls[t][k][0] == "declined" for k in keys} for t in G}
clusters = defaultdict(list)
for q in bq:
    clusters[anno[q]["video"]].append(q)
print("  declined, percent (R1) | own video quality")
for t in G:
    rates = {kind: 100 * np.mean([dec[t][k] for k in keys if meta[k]["tier"] == kind]) for kind in KINDS}
    own = [k for k in keys if meta[k]["tier"] == "pos"]
    ious = [iou(sorted(cls[t][k][1]), G[t][k]["gt_timestamp"]) if cls[t][k][0] == "answered" else 0.0 for k in own]
    ans = [x for k, x in zip(own, ious) if cls[t][k][0] == "answered"]
    c = Counter(cls[t][k][0] for k in keys)
    print(f"  {t:26s} own {rates['pos']:5.1f}  random {rates['random']:5.1f}  same_object {rates['same_object']:5.1f}  reverse {rates['reverse']:5.1f}"
          f" | IoU>=0.3 {100 * np.mean([x >= 0.3 for x in ious]):5.1f}  IoU>=0.5 {100 * np.mean([x >= 0.5 for x in ious]):5.1f}"
          f"  mIoU over all {100 * np.mean(ious):5.1f}  over answered {100 * np.mean(ans):5.1f} | degenerate {c['degenerate']}, unparseable {c['unparseable']}")
print("  model minus base, points, paired queries, video bootstrap")
for t in (*TUNES, "Time-R1-7B, wording rule"):
    parts = []
    for kind in KINDS:
        qs = [q for q in bq if kind in bq[q]]

        def stat(sel, kind=kind, t=t):
            return 100 * (np.mean([dec[t][bq[q][kind]] for q in sel if kind in bq[q]]) - np.mean([dec[BASE][bq[q][kind]] for q in sel if kind in bq[q]]))

        lo, hi = boot(clusters, stat)
        parts.append(f"{kind} {stat(qs):+5.1f} [{lo:+.1f}, {hi:+.1f}]")
    print(f"  {t:22s} " + "; ".join(parts))
print("  RA-RFT minus Time-R1 (what refusal training added to the model it started from)")
parts = []
for kind in KINDS:
    def stat(sel, kind=kind):
        return 100 * (np.mean([dec["RA-RFT-Qwen2.5-VL-7B"][bq[q][kind]] for q in sel if kind in bq[q]])
                      - np.mean([dec["Time-R1-7B"][bq[q][kind]] for q in sel if kind in bq[q]]))
    lo, hi = boot(clusters, stat)
    parts.append(f"{kind} {stat(list(bq)):+5.1f} [{lo:+.1f}, {hi:+.1f}]")
print("  " + "; ".join(parts))
print("  random minus reverse (paired queries)")
for t in G:
    def stat(sel, t=t):
        sel = [q for q in sel if "reverse" in bq[q] and "random" in bq[q]]
        return 100 * (np.mean([dec[t][bq[q]["random"]] for q in sel]) - np.mean([dec[t][bq[q]["reverse"]] for q in sel]))
    lo, hi = boot(clusters, stat)
    print(f"    {t:26s} {stat(list(bq)):+5.1f} [{lo:+.1f}, {hi:+.1f}]")
print("  answer-or-decline agreement with the base, per kind (the yes/no agreement is 96.8 to 98.2%)")
for t in TUNES:
    print(f"    {t:22s} " + ", ".join(f"{kind} {100 * np.mean([dec[t][k] == dec[BASE][k] for k in keys if meta[k]['tier'] == kind]):.1f}%" for kind in KINDS))

print("\n=== C. Reader against decider on the development set: each model's own yes/no against its own answer-or-decline")
YN = {BASE: ("charades-vneg-yesno-fwd",)}
YN.update({t: ("charades-vneg-own-yesno", "charades-vneg-reverse-yesno") for t in (*TUNES, Q3)})
yn = {t: {k: v for f in fs for k, v in read(runs / t / f"{f}.jsonl").items()} for t, fs in YN.items()}
yn["Qwen3-VL short prompt"] = yn[Q3]
yn["Time-R1-7B, wording rule"] = yn["Time-R1-7B"]
own_k = [k for k in yn[BASE] if k.endswith(":0")]
rev_k = [k for k in yn[BASE] if not k.endswith(":0")]
assert all(meta[k]["tier"] == "reverse" for k in rev_k) and len(rev_k) == 450
for t in G:
    m = {k: margin(yn[t][k]) for k in yn[t]}
    no_rev = [k for k in rev_k if m[k] < 0]
    yes_rev = [k for k in rev_k if m[k] >= 0]
    yes_own = [k for k in own_k if m[k] >= 0]
    no_own = [k for k in own_k if m[k] < 0]
    a_rev = auroc([-m[k] for k in rev_k if dec[t][k]], [-m[k] for k in rev_k if not dec[t][k]])
    a_own = auroc([-m[k] for k in own_k if dec[t][k]], [-m[k] for k in own_k if not dec[t][k]])
    print(f"  {t:26s} reverse: reader says no on {len(no_rev)}, of those answered {100 * np.mean([not dec[t][k] for k in no_rev]):5.1f}%;"
          f" says yes on {len(yes_rev)}, of those declined {100 * np.mean([dec[t][k] for k in yes_rev]):5.1f}%"
          f" | own: says yes on {len(yes_own)}, declined {100 * np.mean([dec[t][k] for k in yes_own]):5.1f}%;"
          f" says no on {len(no_own)}, declined {100 * np.mean([dec[t][k] for k in no_own]):5.1f}%"
          f" | decline follows the yes/no: AUROC reverse {a_rev:.3f}, own {a_own:.3f}")

print("\n=== D. Base grounding outputs read by eye (answer part only)")
gb = G[BASE]


def answer_part(text):
    i = text.find("<answer>")
    return " ".join(text[i:].split())[:260] if i >= 0 else "(no answer tag) " + " ".join(text.split())[-200:]


for label, sel in (("own video, declined", lambda k: meta[k]["tier"] == "pos" and cls[BASE][k][0] == "declined"),
                   ("reverse, answered", lambda k: meta[k]["tier"] == "reverse" and cls[BASE][k][0] == "answered"),
                   ("reverse, declined", lambda k: meta[k]["tier"] == "reverse" and cls[BASE][k][0] == "declined"),
                   ("unparseable", lambda k: cls[BASE][k][0] == "unparseable"),
                   ("hit the token limit", lambda k: gb[k]["hit_max_tokens"])):
    ks = [k for k in keys if sel(k)]
    rng = random.Random(1)
    print(f"  -- {label}: {len(ks)}" + (f"; classes {dict(Counter(cls[BASE][k][0] for k in ks))}" if label.startswith("hit") else ""))
    for k in (ks if len(ks) <= 7 else rng.sample(ks, 7)):
        print(f"     {k:6s} {gb[k]['query'][:55]:55s} gt {gb[k]['gt_timestamp']} | {answer_part(gb[k]['output'])}")
raw = Counter(classify(gb[k]["output"])[0] for k in keys)
print("  raw classes before the four-way step:", dict(raw))

print("\n=== E. Held-out, Qwen3-VL short prompt: same_object against reverse, and the yes/no signals on top of this grounder")
ho_meta = json.loads((heldout / "vneg_meta.json").read_text(encoding="utf-8"))
ho_anno = json.loads((heldout / "vneg_anno.json").read_text(encoding="utf-8"))
hq = by_query(ho_meta, holding=True)
S = read(runs / Q3 / "charades-heldout-shortprompt.jsonl")
O = read(runs / Q3 / "charades-heldout.jsonl")
sdec = {k: four_way(S[k], plain=True)[0] == "declined" for k in S}
odec = {k: classify(O[k]["output"])[0] in DECLINED for k in O}
hcl = defaultdict(list)
for q in hq:
    hcl[ho_anno[q]["video"]].append(q)
for a, b in (("random", "reverse"), ("same_object", "reverse"), ("random", "same_object")):
    def stat(sel, a=a, b=b):
        sel = [q for q in sel if a in hq[q] and b in hq[q]]
        return 100 * (np.mean([sdec[hq[q][a]] for q in sel]) - np.mean([sdec[hq[q][b]] for q in sel]))
    lo, hi = boot(hcl, stat)
    print(f"  {a} minus {b}: {stat(list(hq)):+.1f} [{lo:+.1f}, {hi:+.1f}] ({sum(a in d and b in d for d in hq.values())} queries)")
both = sum(sdec[k] and odec[k] for k in S)
print(f"  declined under the short prompt {sum(sdec.values())}, under RA-RFT's prompt {sum(odec.values())}, under both {both}; "
      f"declined only under the short prompt {sum(sdec[k] and not odec[k] for k in S)}")
fw = {**read(runs / Q3 / "charades-heldout-yesno.jsonl"), **read(runs / Q3 / "charades-heldout-other-yesno.jsonl")}
bw = {**read(runs / Q3 / "charades-heldout-yesno-bwd.jsonl"), **read(runs / Q3 / "charades-heldout-other-yesno-bwd.jsonl")}
t16 = {**read(runs / Q3 / "charades-heldout-tai-yesno-b1.6.jsonl"), **read(runs / Q3 / "charades-heldout-other-tai-yesno-b1.6.jsonl")}
dfw = {**read(runs / Q3 / "charades-vneg-own-yesno.jsonl"), **read(runs / Q3 / "charades-vneg-reverse-yesno.jsonl")}
dbw = read(runs / Q3 / "charades-vneg-cx-flip.jsonl")
dt16 = read(runs / Q3 / "charades-vneg-tai-yesno-b1.6.jsonl")
ddec = {k: dec["Qwen3-VL short prompt"][k] for k in dfw}
score_dev = {"plain yes/no": {k: -margin(dfw[k]) for k in dfw}, "FLIP": {k: margin(dbw[k]) - margin(dfw[k]) for k in dfw},
             "TAI-A 1.6": {k: -margin(dt16[k]) for k in dfw}}
score_ho = {"plain yes/no": {k: -margin(fw[k]) for k in fw}, "FLIP": {k: margin(bw[k]) - margin(fw[k]) for k in fw},
            "TAI-A 1.6": {k: -margin(t16[k]) for k in fw}}
dev_pairs = sorted((r.split(":")[0] + ":0", r) for r in dfw if not r.endswith(":0"))
ho_pairs = sorted((d["pos"], d["reverse"]) for d in hq.values() if "reverse" in d)
paired = sorted(q for q, d in hq.items() if "reverse" in d)
pcl = defaultdict(list)
for q in paired:
    pcl[ho_anno[q]["video"]].append(q)
rev_ho = [r for _, r in ho_pairs]
own_ho = [o for o, _ in ho_pairs]
for name in score_ho:
    s = score_ho[name]
    print(f"  short-prompt decline follows {name:12s}: AUROC on reverse videos {auroc([s[k] for k in rev_ho if sdec[k]], [s[k] for k in rev_ho if not sdec[k]]):.3f},"
          f" on own videos {auroc([s[k] for k in own_ho if sdec[k]], [s[k] for k in own_ho if not sdec[k]]):.3f}")
print("  threshold frozen on the development short-prompt grounder at 5 points of own-video cost, applied to held-out:")
for name in score_ho:
    own_scores = sorted((score_dev[name][o] for o, _ in dev_pairs if not ddec[o]), reverse=True)
    allowed = int(5 / 100 * len(dev_pairs) + 1e-9)
    thr = own_scores[allowed]
    dev_gain = 100 * sum(1 for _, r in dev_pairs if not ddec[r] and score_dev[name][r] > thr) / len(dev_pairs)

    def cg(sel, name=name, thr=thr):
        ps = [(hq[q]["pos"], hq[q]["reverse"]) for q in sel]
        return (100 * np.mean([not sdec[o] and score_ho[name][o] > thr for o, _ in ps]),
                100 * np.mean([not sdec[r] and score_ho[name][r] > thr for _, r in ps]))

    c, g = cg(paired)
    clo, chi = boot(pcl, lambda sel: cg(sel)[0])
    glo, ghi = boot(pcl, lambda sel: cg(sel)[1])
    after = {kind: 100 * np.mean([sdec[d[kind]] or score_ho[name][d[kind]] > thr for d in hq.values()
                                  if kind in d and d[kind] in score_ho[name]]) for kind in KINDS}
    print(f"    {name:12s} dev in-sample gain {dev_gain:+5.1f}; held-out cost {c:.1f} [{clo:.1f}, {chi:.1f}], reverse gain {g:+.1f} [{glo:+.1f}, {ghi:+.1f}];"
          f" declined after the check: own {after['pos']:.1f}, random {after['random']:.1f}, same_object {after['same_object']:.1f}, reverse {after['reverse']:.1f}")

print("  matched own-video cost on held-out (threshold set per draw at the budget), short-prompt grounder:")


def at_budget(sel, name, budget):
    ps = [(hq[q]["pos"], hq[q]["reverse"]) for q in sel if "reverse" in hq[q]]
    own = sorted((score_ho[name][o] for o, _ in ps if not sdec[o]), reverse=True)
    allowed = int(budget / 100 * len(ps) + 1e-9)
    thr = own[allowed] if allowed < len(own) else float("-inf")
    gains = {"reverse": 100 * np.mean([not sdec[r] and score_ho[name][r] > thr for _, r in ps])}
    for kind in ("random", "same_object"):
        ks = [hq[q][kind] for q in sel if "reverse" in hq[q] and kind in hq[q]]
        gains[kind] = 100 * np.mean([not sdec[k] and score_ho[name][k] > thr for k in ks])
    gains["macro"] = float(np.mean([gains[k] for k in ("random", "same_object", "reverse")]))
    return gains


for budget in (5.0, 10.0):
    for name in score_ho:
        g_ = at_budget(paired, name, budget)
        print(f"    budget {budget:.0f}: {name:12s} reverse {g_['reverse']:+.1f}, random {g_['random']:+.1f}, same_object {g_['same_object']:+.1f}, macro {g_['macro']:+.1f}")
    for other in ("plain yes/no", "TAI-A 1.6"):
        for what in ("reverse", "macro"):
            def stat(sel, other=other, what=what, budget=budget):
                return at_budget(sel, "FLIP", budget)[what] - at_budget(sel, other, budget)[what]
            lo, hi = boot(pcl, stat)
            print(f"    budget {budget:.0f}: FLIP minus {other:12s} on {what:7s} {stat(paired):+.1f} [{lo:+.1f}, {hi:+.1f}]")
