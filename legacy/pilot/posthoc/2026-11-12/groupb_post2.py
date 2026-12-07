import json
import math
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, sys.argv[1])  # pilot/gpu, for decline_rule.py
from decline_rule import DECLINED, classify  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
runs = Path(sys.argv[2])
QWEN = ("ArrowGEV-7B", "Time-R1-7B", "RA-RFT-Qwen2.5-VL-7B", "Qwen3-VL-8B-Instruct")
KINDS = ("pos", "random", "same_object", "reverse")
HOLDING = {"297:2", "299:2", "307:2", "314:2", "327:2", "349:2", "359:2", "377:2", "379:2", "389:2", "395:2", "396:2",
           "404:2", "445:2"}  # D-030, held-out only
SPAN_ONLY = re.compile(r"^(\d+(?:\.\d+)?) to (\d+(?:\.\d+)?)$")
DRAWS = 2000


def read(path):
    with open(path, encoding="utf-8") as f:
        return {k: v for l in f if l.strip() for k, v in json.loads(l).items()}


def margin(r):
    return r["logit_yes"] - r["logit_no"]


def auroc(pos, neg):
    pos, neg = np.asarray(pos), np.asarray(neg)
    return float(((pos[:, None] > neg[None, :]) + 0.5 * (pos[:, None] == neg[None, :])).mean())


def boot(clusters, stat, seed=0):
    by = defaultdict(list)
    for k, c in clusters.items():
        by[c].append(k)
    ids, rng, vals = sorted(by), random.Random(seed), []
    for _ in range(DRAWS):
        vals.append(stat([k for c in (rng.choice(ids) for _ in ids) for k in by[c]]))
    vals = sorted(v for v in vals if not math.isnan(v))
    return vals[int(0.025 * len(vals))], vals[int(0.975 * len(vals)) - 1]


def four_way(row):  # as analyze_fourway.py
    call, span = classify(row["output"])
    if call in DECLINED:
        return "declined", None
    if call == "no answer":
        return "unparseable", None
    shown_length = row["frames_tchw"][0] / row["sample_fps"]
    if span[0] >= span[1] or span[0] < 0 or span[1] > shown_length + 1.0:
        return "degenerate", span
    return "answered", span


def short_way(row):
    m = SPAN_ONLY.match(row["output"].strip())
    if not m:
        assert row["output"].strip().lower().rstrip(".") == "not present", row["output"]
        return "declined", None
    span = [float(m.group(1)), float(m.group(2))]
    shown_length = row["frames_tchw"][0] / row["sample_fps"]
    if span[0] >= span[1] or span[1] > shown_length + 1.0:
        return "degenerate", span
    return "answered", span


g_ref = read(runs / "ArrowGEV-7B" / "charades-vneg.jsonl")
own_video = {k: v["video"] for k, v in g_ref.items()}

print("=== 1. The direct yes/no on the development set, five models on the same 450 own and 450 opposite-action videos")
print("       (the grounder is not involved; Molmo2-O-7B is the only one outside the Qwen family)")
fwd, bwd = {}, {}
for tag in QWEN:
    fwd[tag] = {**read(runs / tag / "charades-vneg-own-yesno.jsonl"), **read(runs / tag / "charades-vneg-reverse-yesno.jsonl")}
    bwd[tag] = read(runs / tag / "charades-vneg-cx-flip.jsonl")
M = runs / "Molmo2-O-7B"
fwd["Molmo2-O-7B"] = read(M / "charades-vneg-molmo2-yesno-forward.jsonl")
bwd["Molmo2-O-7B"] = read(M / "charades-vneg-molmo2-yesno-reverse_frames.jsonl")
pos_only = read(M / "charades-vneg-molmo2-yesno-reverse_positions.jsonl")
keys = sorted(fwd["ArrowGEV-7B"])
tier = {k: fwd["ArrowGEV-7B"][k]["tier"] for k in keys}
yn_video = {k: own_video[k] for k in keys}
for tag in fwd:
    assert sorted(fwd[tag]) == keys == sorted(bwd[tag]) and all(fwd[tag][k]["tier"] == tier[k] for k in keys), tag
    f = {k: margin(fwd[tag][k]) for k in keys}
    b = {k: margin(bwd[tag][k]) for k in keys}

    def au(score, ks):
        own = [score(k) for k in ks if tier[k] == "own_video"]
        rev = [score(k) for k in ks if tier[k] == "real_reverse"]
        return auroc(rev, own)

    a_abs, a_flip = au(lambda k: -f[k], keys), au(lambda k: b[k] - f[k], keys)
    ci_abs = boot(yn_video, lambda ks: au(lambda k: -f[k], ks))
    ci_flip = boot(yn_video, lambda ks: au(lambda k: b[k] - f[k], ks))
    ci_d = boot(yn_video, lambda ks: au(lambda k: b[k] - f[k], ks) - au(lambda k: -f[k], ks))
    yes = {t: 100 * np.mean([f[k] >= 0 for k in keys if tier[k] == t]) for t in ("own_video", "real_reverse")}
    yes_b = {t: 100 * np.mean([b[k] >= 0 for k in keys if tier[k] == t]) for t in ("own_video", "real_reverse")}
    print(f"  {tag:22s} says yes: own {yes['own_video']:.1f}%, opposite {yes['real_reverse']:.1f}% | frames reversed: own {yes_b['own_video']:.1f}%, "
          f"opposite {yes_b['real_reverse']:.1f}% | AUROC plain {a_abs:.3f} [{ci_abs[0]:.3f}, {ci_abs[1]:.3f}], contrast {a_flip:.3f} "
          f"[{ci_flip[0]:.3f}, {ci_flip[1]:.3f}], contrast minus plain {a_flip - a_abs:+.3f} [{ci_d[0]:+.3f}, {ci_d[1]:+.3f}]")
f = {k: margin(fwd["Molmo2-O-7B"][k]) for k in keys}
p = {k: margin(pos_only[k]) for k in keys}
b = {k: margin(bwd["Molmo2-O-7B"][k]) for k in keys}
own = [k for k in keys if tier[k] == "own_video"]
rev = [k for k in keys if tier[k] == "real_reverse"]
a_pos = auroc([p[k] - f[k] for k in rev], [p[k] - f[k] for k in own])
ci = boot(yn_video, lambda ks: auroc([p[k] - f[k] for k in ks if tier[k] == "real_reverse"], [p[k] - f[k] for k in ks if tier[k] == "own_video"]))
print(f"  Molmo2-O-7B, only the time tags reversed (frames untouched): AUROC of that contrast {a_pos:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]; "
      f"flips the answer on {100 * np.mean([(p[k] >= 0) != (f[k] >= 0) for k in keys]):.1f}% of items, real frame reversal on "
      f"{100 * np.mean([(b[k] >= 0) != (f[k] >= 0) for k in keys]):.1f}%")
for tag in QWEN[:3]:
    other = [np.corrcoef([margin(fwd[tag][k]) for k in keys], [margin(fwd[o][k]) for k in keys])[0, 1] for o in ("Qwen3-VL-8B-Instruct", "Molmo2-O-7B")]
    print(f"  item-level correlation of the plain margin, {tag} with Qwen3-VL {other[0]:.3f}, with Molmo2 {other[1]:.3f}")
print(f"  Qwen3-VL with Molmo2 {np.corrcoef([margin(fwd['Qwen3-VL-8B-Instruct'][k]) for k in keys], [margin(fwd['Molmo2-O-7B'][k]) for k in keys])[0, 1]:.3f}")

print("\n=== 2. Qwen3-VL-8B on the development set: RA-RFT's prompt against the short prompt, same frames")
q_old = read(runs / "Qwen3-VL-8B-Instruct" / "charades-vneg.jsonl")
q_new = read(runs / "Qwen3-VL-8B-Instruct" / "charades-vneg-shortprompt.jsonl")
ways = {"RA-RFT prompt": {k: four_way(v) for k, v in q_old.items()}, "short prompt": {k: short_way(v) for k, v in q_new.items()}}
kind = {k: v["difficulty"] for k, v in q_old.items()}
for name, w in ways.items():
    for reading, declined in (("declined only", ("declined",)), ("declined or empty span", ("declined", "degenerate"))):
        rate = {d: 100 * np.mean([w[k][0] in declined for k in w if kind[k] == d]) for d in KINDS}

        def gap(ks, a="random", b="reverse", w=w, declined=declined):
            by = {d: [w[k][0] in declined for k in ks if kind[k] == d] for d in (a, b)}
            return 100 * (np.mean(by[a]) - np.mean(by[b])) if by[a] and by[b] else float("nan")

        g1, g2 = boot(own_video, gap), boot(own_video, lambda ks: gap(ks, "same_object", "reverse"))
        print(f"  {name:13s} {reading:22s} own {rate['pos']:5.1f} random {rate['random']:5.1f} same_object {rate['same_object']:5.1f} reverse {rate['reverse']:5.1f} | "
              f"random minus reverse {rate['random'] - rate['reverse']:+.1f} [{g1[0]:+.1f}, {g1[1]:+.1f}], same_object minus reverse "
              f"{rate['same_object'] - rate['reverse']:+.1f} [{g2[0]:+.1f}, {g2[1]:+.1f}]")
    deg = sum(w[k][0] == "degenerate" for k in w)
    unp = sum(w[k][0] == "unparseable" for k in w)
    print(f"  {name:13s} empty or out-of-range spans {deg}, unparseable {unp} of {len(w)}")
agree = defaultdict(int)
for k in q_old:
    agree[(kind[k], ways["RA-RFT prompt"][k][0] == "declined", ways["short prompt"][k][0] == "declined")] += 1
for d in KINDS:
    n = sum(v for (dd, _, _), v in agree.items() if dd == d)
    print(f"  {d:11s} declined under both {agree[(d, True, True)]}, only RA-RFT's prompt {agree[(d, True, False)]}, only the short prompt "
          f"{agree[(d, False, True)]}, neither {agree[(d, False, False)]} (of {n})")

yn_f, yn_b = fwd["Qwen3-VL-8B-Instruct"], bwd["Qwen3-VL-8B-Instruct"]
print("  does the decline follow the model's own yes/no? AUROC of each readout for 'declined', opposite-action videos only")
for name, w in ways.items():
    rv = [k for k in keys if tier[k] == "real_reverse"]
    d = [k for k in rv if w[k][0] == "declined"]
    a = [k for k in rv if w[k][0] != "declined"]
    print(f"    {name:13s} declined {len(d)}, answered {len(a)}: plain yes/no {auroc([-margin(yn_f[k]) for k in d], [-margin(yn_f[k]) for k in a]):.3f}, "
          f"reversal contrast {auroc([margin(yn_b[k]) - margin(yn_f[k]) for k in d], [margin(yn_b[k]) - margin(yn_f[k]) for k in a]):.3f}")
print("  extra declines a yes/no score adds on top of each prompt's grounder, 5 points of own-video cost (in sample)")
pairs = sorted((k.split(":")[0] + ":0", k) for k in keys if tier[k] == "real_reverse")
for name, w in ways.items():
    out = []
    for label, score in (("plain yes/no", lambda k: -margin(yn_f[k])), ("FLIP", lambda k: margin(yn_b[k]) - margin(yn_f[k]))):
        vals = sorted((score(o) for o, _ in pairs if w[o][0] != "declined"), reverse=True)
        t = vals[int(0.05 * len(pairs) + 1e-9)]
        gain = 100 * sum(1 for _, r in pairs if w[r][0] != "declined" and score(r) > t) / len(pairs)
        out.append(f"{label} +{gain:.1f}")
    base = 100 * np.mean([w[r][0] == "declined" for _, r in pairs])
    print(f"    {name:13s} grounder alone declines {base:.1f}% of opposite-action videos; " + ", ".join(out))

print("\n=== 3. Where do spans for absent events start? Share of answered spans starting in the first 0.5 s, by kind")
sets = {"development": "charades-vneg.jsonl", "held-out": "charades-heldout.jsonl", "Charades-Ego": "ego-charades.jsonl"}
for set_name, file in sets.items():
    for tag in QWEN:
        rows = read(runs / tag / file)
        if set_name == "held-out":
            rows = {k: v for k, v in rows.items() if k not in HOLDING}
        parts = []
        for d in KINDS:
            spans = [s for s in (four_way(v) for v in rows.values() if v["difficulty"] == d) if s[0] == "answered"]
            parts.append(f"{d} {100 * np.mean([s[1][0] <= 0.5 for s in spans]):4.1f}% of {len(spans):3d}")
        print(f"  {set_name:12s} {tag:22s} " + ", ".join(parts))
parts = []
for d in KINDS:
    spans = [s for k, s in ways["short prompt"].items() if kind[k] == d and s[0] == "answered"]
    parts.append(f"{d} {100 * np.mean([s[1][0] <= 0.5 for s in spans]):4.1f}% of {len(spans):3d}")
print(f"  development  Qwen3-VL-8B, short prompt " + ", ".join(parts))
truth = [v["gt_timestamp"][0] <= 0.5 for v in g_ref.values() if v["difficulty"] == "pos"]
print(f"  for scale: the true event starts in the first 0.5 s on {100 * np.mean(truth):.1f}% of development own videos")
