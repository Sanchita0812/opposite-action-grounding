import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, sys.argv[1])  # pilot/gpu, for decline_rule.py
from decline_rule import ANSWER_RE, DECLINED, THINK_RE, classify, iou  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
runs, heldout, text_scores, viewing43 = (Path(a) for a in sys.argv[2:6])
BASE, RARFT, TIMER1, ARROW = "Qwen2.5-VL-7B-Instruct", "RA-RFT-Qwen2.5-VL-7B", "Time-R1-7B", "ArrowGEV-7B"
MODELS = (BASE, TIMER1, RARFT, ARROW)
KINDS = ("pos", "random", "same_object", "reverse")
HOLDING = {"297:2", "299:2", "307:2", "314:2", "327:2", "349:2", "359:2", "377:2", "379:2", "389:2", "395:2", "396:2",
           "404:2", "445:2"}
DRAWS = 2000
# opposite-action word pairs, as analyze_reversals.py (put on / take off left out there after reading the matches)
PAIRS = {
    "open/close": ([r"(?<!\ban )(?<!\bthe )open(s|ed|ing)?"], [r"clos(e|es|ed|ing)", r"shut(s|ting)?"]),
    "pick up/put down": ([r"(pick(s|ed|ing)?)( \w+){0,2} up"], [r"(put(s|ting)?|set(s|ting)?|plac(e|es|ed|ing))( \w+){0,2} down"]),
    "take out/put away": ([r"(tak(e|es|ing)|took)( \w+){0,2} out"], [r"(put(s|ting)?)( \w+){0,2} (away|back)"]),
    "turn on/turn off": ([r"(turn(s|ed|ing)?|switch(es|ed|ing)?)( \w+){0,2} on"], [r"(turn(s|ed|ing)?|switch(es|ed|ing)?)( \w+){0,2} off"]),
    "sit/stand": ([r"sit(s|ting)?", r"sat"], [r"stand(s|ing)?", r"stood", r"(get(s|ting)?|got) up"]),
    "enter/leave": ([r"enter(s|ed|ing)?", r"(walk(s|ed|ing)?|come(s)?|came|coming) (in|into)"],
                    [r"leav(e|es|ing)", r"left the", r"exit(s|ed|ing)?", r"(walk(s|ed|ing)?|go(es)?|went|going) out"]),
}
COMPILED = {p: tuple(re.compile(r"\b(" + "|".join(forms) + r")\b") for forms in sides) for p, sides in PAIRS.items()}


def read(path):
    rows = {}
    with open(path, encoding="utf-8") as f:
        for l in f:
            if l.strip():
                rows.update(json.loads(l))
    return rows


def margin(r):
    return r["logit_yes"] - r["logit_no"]


def four_way(row):
    call, span = classify(row["output"])
    if call in DECLINED:
        return "declined", None
    if call == "no answer":
        return "unparseable", None
    shown = row["frames_tchw"][0] / row["sample_fps"]
    if span[0] >= span[1] or span[0] < 0 or span[1] > shown + 1.0:
        return "degenerate", span
    return "answered", span


def sides(q):
    text = " ".join(re.findall(r"[a-z]+", q.lower()))
    out = {}
    for p, (a, b) in COMPILED.items():
        ha, hb = bool(a.search(text)), bool(b.search(text))
        if ha != hb:
            out[p] = "a" if ha else "b"
    return out


def interval(vals):
    vals = sorted(v for v in vals if v == v)
    return vals[int(0.025 * len(vals))], vals[int(0.975 * len(vals)) - 1]


def boot(clusters, stat, seed=0):
    ids, rng = sorted(clusters), random.Random(seed)
    return interval([stat([x for v in (rng.choice(ids) for _ in ids) for x in clusters[v]]) for _ in range(DRAWS)])


def auroc(pos, neg):
    if not pos or not neg:
        return float("nan")
    pos, neg = np.asarray(pos)[:, None], np.asarray(neg)[None, :]
    return float(((pos > neg) + 0.5 * (pos == neg)).mean())


def echo(row):  # the answer is the prompt's own example span
    m = ANSWER_RE.search(THINK_RE.sub("", row["output"]))
    return bool(m and re.fullmatch(r"\s*12\.54\s*to\s*17\.83\s*", m.group(1)))


print("=== A. Held-out, RA-RFT's prompt: the four Qwen2.5-VL models side by side")
meta = json.loads((heldout / "vneg_meta.json").read_text(encoding="utf-8"))
anno = json.loads((heldout / "vneg_anno.json").read_text(encoding="utf-8"))
hq = defaultdict(dict)
for k, m in meta.items():
    if k not in HOLDING:
        hq[int(k.split(":")[0])][m["tier"]] = k
keys = sorted(k for d in hq.values() for k in d.values())
G = {t: read(runs / t / "charades-heldout.jsonl") for t in MODELS}
cls = {t: {k: four_way(G[t][k]) for k in keys} for t in MODELS}
dec = {t: {k: cls[t][k][0] == "declined" for k in keys} for t in MODELS}
hcl = defaultdict(list)
for q in hq:
    hcl[anno[q]["video"]].append(q)
own = [d["pos"] for d in hq.values()]
for t in MODELS:
    ious = [iou(sorted(cls[t][k][1]), G[t][k]["gt_timestamp"]) if cls[t][k][0] == "answered" else 0.0 for k in own]
    c = Counter(cls[t][k][0] for k in keys)
    n_echo = sum(echo(G[t][k]) for k in own)
    print(f"  {t:24s} own videos: IoU>=0.3 {100 * np.mean([x >= 0.3 for x in ious]):5.1f}, IoU>=0.5 {100 * np.mean([x >= 0.5 for x in ious]):5.1f}, "
          f"mIoU {100 * np.mean(ious):5.1f}; answers copying the prompt's example {n_echo}; all items: degenerate {c['degenerate']}, unparseable {c['unparseable']}")
print("  how much each training step moved declines, by kind (points, paired, video bootstrap)")
for label, a, b in (("grounding training: Time-R1 minus base", TIMER1, BASE), ("refusal training: RA-RFT minus Time-R1", RARFT, TIMER1),
                    ("both: RA-RFT minus base", RARFT, BASE), ("reversal training: ArrowGEV minus base", ARROW, BASE)):
    parts = []
    for kind in KINDS:
        def stat(sel, kind=kind, a=a, b=b):
            sel = [q for q in sel if kind in hq[q]]
            return 100 * (np.mean([dec[a][hq[q][kind]] for q in sel]) - np.mean([dec[b][hq[q][kind]] for q in sel]))
        lo, hi = boot(hcl, stat)
        parts.append(f"{kind} {stat(list(hq)):+5.1f} [{lo:+.1f}, {hi:+.1f}]")
    print(f"    {label:40s} " + "; ".join(parts))
print("  does training hit reverse videos harder than random ones? (reverse change minus random change, paired queries)")
for label, a, b in (("Time-R1 minus base", TIMER1, BASE), ("RA-RFT minus Time-R1", RARFT, TIMER1), ("RA-RFT minus base", RARFT, BASE),
                    ("ArrowGEV minus base", ARROW, BASE)):
    def stat(sel, a=a, b=b):
        sel = [q for q in sel if "reverse" in hq[q] and "random" in hq[q]]
        d = lambda t, kind: np.mean([dec[t][hq[q][kind]] for q in sel])
        return 100 * ((d(a, "reverse") - d(b, "reverse")) - (d(a, "random") - d(b, "random")))
    lo, hi = boot(hcl, stat)
    print(f"    {label:24s} {stat(list(hq)):+5.1f} [{lo:+.1f}, {hi:+.1f}]")
print("  answer-or-decline agreement with the base, reverse items: "
      + ", ".join(f"{t} {100 * np.mean([dec[t][d['reverse']] == dec[BASE][d['reverse']] for d in hq.values() if 'reverse' in d]):.1f}%" for t in MODELS[1:]))
yn = {t: {**read(runs / t / "charades-heldout-yesno.jsonl"), **read(runs / t / "charades-heldout-other-yesno.jsonl")} for t in MODELS}
rev = [d["reverse"] for d in hq.values() if "reverse" in d]
own_p = [d["pos"] for d in hq.values() if "reverse" in d]
print("  each model's own yes/no against its own answer-or-decline (reverse videos; own videos of the same queries)")
for t in MODELS:
    no_rev = [k for k in rev if margin(yn[t][k]) < 0]
    yes_own = [k for k in own_p if margin(yn[t][k]) >= 0]
    a = auroc([-margin(yn[t][k]) for k in rev if dec[t][k]], [-margin(yn[t][k]) for k in rev if not dec[t][k]])
    print(f"    {t:24s} says no on {len(no_rev)} of {len(rev)} reverse videos and answers {100 * np.mean([not dec[t][k] for k in no_rev]):5.1f}% of those;"
          f" says yes on {len(yes_own)} own videos and declines {100 * np.mean([dec[t][k] for k in yes_own]):5.1f}%; decline follows the yes/no, AUROC {a:.3f}")

print("\n=== B. HI-Charades: which edits does refusal training help on?")
H = {t: read(runs / t / "hi-charades.jsonl") for t in (BASE, TIMER1, RARFT)}
hdec = {t: {k: four_way(v)[0] == "declined" for k, v in H[t].items()} for t in H}
samples = sorted({int(k.split(":")[0]) for k in H[BASE]})
edit = {s: f"{s}:1" for s in samples}
orig = {s: f"{s}:0" for s in samples}
assert all(not H[BASE][edit[s]]["relevant"] and H[BASE][orig[s]]["relevant"] for s in samples)
vcl = defaultdict(list)
for s in samples:
    vcl[H[BASE][orig[s]]["video"]].append(s)


def report(label, sel):
    sel = set(sel)
    if len(sel) < 20:
        print(f"    {label:52s} n {len(sel):4d}: too few")
        return
    rates = {t: 100 * np.mean([hdec[t][edit[s]] for s in sel]) for t in H}

    def stat(ss, a, b):
        ss = [s for s in ss if s in sel]
        return 100 * (np.mean([hdec[a][edit[s]] for s in ss]) - np.mean([hdec[b][edit[s]] for s in ss])) if ss else float("nan")

    g1, (l1, h1) = stat(samples, RARFT, BASE), boot(vcl, lambda ss: stat(ss, RARFT, BASE))
    g2, (l2, h2) = stat(samples, RARFT, TIMER1), boot(vcl, lambda ss: stat(ss, RARFT, TIMER1))
    g3, (l3, h3) = stat(samples, TIMER1, BASE), boot(vcl, lambda ss: stat(ss, TIMER1, BASE))
    print(f"    {label:52s} n {len(sel):4d}: declined base {rates[BASE]:5.1f}, Time-R1 {rates[TIMER1]:5.1f}, RA-RFT {rates[RARFT]:5.1f} | "
          f"RA-RFT minus base {g1:+5.1f} [{l1:+.1f}, {h1:+.1f}], Time-R1 minus base {g3:+5.1f} [{l3:+.1f}, {h3:+.1f}], RA-RFT minus Time-R1 {g2:+5.1f} [{l2:+.1f}, {h2:+.1f}]")


cats = {s: tuple(H[BASE][edit[s]]["categories"]) for s in samples}
level = {s: H[BASE][edit[s]]["difficulty"] for s in samples}
print("  by what the edit changed (one-element edits only, so the category is the whole change)")
single = [s for s in samples if len(cats[s]) == 1]
for c, _ in Counter(cats[s][0] for s in single).most_common():
    report(f"only {c}", [s for s in single if cats[s][0] == c])
print("  all edits, by whether an action element was changed")
report("an Action category among the changes", [s for s in samples if any(c.startswith("Action") for c in cats[s])])
report("no Action category (objects, scenes, attributes)", [s for s in samples if not any(c.startswith("Action") for c in cats[s])])
print("  edits that turn the original into its opposite action (word pairs of 2026-10-09: open/close, pick up/put down, ...)")
flip = []
for s in samples:
    so, se = sides(H[BASE][orig[s]]["query"]), sides(H[BASE][edit[s]]["query"])
    if any(p in se and se[p] != so[p] for p in so):
        flip.append(s)
report("opposite-action edits", flip)
report("one-element Action edits that are not opposite-action", [s for s in single if cats[s][0].startswith("Action") and s not in set(flip)])
for s in flip[:6]:
    print(f"      e.g. {H[BASE][orig[s]]['query']!r} -> {H[BASE][edit[s]]['query']!r} ({level[s]}, {list(cats[s])})")

print("\n=== C. HI-Charades: does the training gain follow what the text alone gives away?")
ts = json.loads(text_scores.read_text(encoding="utf-8"))
for score in ("in_domain", "from_train"):
    vals = sorted(ts[edit[s]][score] for s in samples)
    cut = (vals[len(vals) // 3], vals[2 * len(vals) // 3])
    third = {s: sum(ts[edit[s]][score] > c for c in cut) for s in samples}
    print(f"  text-only score '{score}' (higher = looks more like an edit), edits split in thirds")
    for i, name in enumerate(("least edit-looking third", "middle third", "most edit-looking third")):
        report(name, [s for s in samples if third[s] == i])

    def trend(ss, score=score, third=third):
        top = [s for s in ss if third[s] == 2]
        low = [s for s in ss if third[s] == 0]
        g = lambda sel: np.mean([hdec[RARFT][edit[s]] for s in sel]) - np.mean([hdec[BASE][edit[s]] for s in sel])
        return 100 * (g(top) - g(low))

    lo, hi = boot(vcl, trend)
    print(f"    gain in the most edit-looking third minus gain in the least: {trend(samples):+.1f} [{lo:+.1f}, {hi:+.1f}]")
    for t in H:
        a = auroc([ts[edit[s]][score] for s in samples if hdec[t][edit[s]]], [ts[edit[s]][score] for s in samples if not hdec[t][edit[s]]])
        print(f"    {t:24s} declines on edits follow the text-only score: AUROC {a:.3f}")

print("\n=== D. HI-Charades: scores under our decline rule, and the edits that do happen in the video")


def f1(tp, fp, fn):
    p, r = (tp / (tp + fp) if tp + fp else 0.0), (tp / (tp + fn) if tp + fn else 0.0)
    return 0.0 if p + r == 0 else 200 * p * r / (p + r)


for t in H:
    ans = {k: four_way(v)[0] == "answered" for k, v in H[t].items()}
    tp = sum(ans[orig[s]] for s in samples)
    fn = len(samples) - tp
    tn = sum(hdec[t][edit[s]] for s in samples)
    fp = len(samples) - tn
    ious = [iou(sorted(four_way(H[t][orig[s]])[1]), H[t][orig[s]]["gt_timestamp"]) if ans[orig[s]] else 0.0 for s in samples]
    n_echo = sum(echo(H[t][orig[s]]) for s in samples)
    print(f"  {t:24s} F1 original {f1(tp, fp, fn):.1f}, F1 edited {f1(tn, fn, fp):.1f}, average {(f1(tp, fp, fn) + f1(tn, fn, fp)) / 2:.1f}; "
          f"originals: mIoU {100 * np.mean(ious):.1f}, IoU>=0.5 {100 * np.mean([x >= 0.5 for x in ious]):.1f}, copies of the prompt's example {n_echo}")
viewing = json.loads(viewing43.read_text(encoding="utf-8"))["rows"]
present = []
for r in viewing:
    if r["verdict"] in ("Y", "L"):
        present += [k for k, v in H[BASE].items() if not v["relevant"] and v["video"] == f"{r['vid']}.mp4" and v["query"] == r["edit"]]
print(f"  the {len(present)} edits viewed as happening in the video (declining them is wrong): declined "
      + ", ".join(f"{t} {sum(hdec[t][k] for k in present)}" for t in H))
