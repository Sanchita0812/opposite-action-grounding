import csv
import json
import math
import sys
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
key_path, answer_paths = Path(sys.argv[1]), [Path(a) for a in sys.argv[2:]]
key = {x["item"]: x for x in json.loads(key_path.read_text(encoding="utf-8"))}
out = answer_paths[0].parent
ANSWERS = ("yes", "no", "cant_tell")
GROUPS = ["pos", "random", "same_object", "reverse", "hrvtg_contradicted", "hrvtg_plain"]
SPAN_SLACK = 0.5  # the TimeLens files run 0.02 to 0.18 s past the Charades length (8 files, 2026-11-03)

# First-round answers come from the two assigned viewers; a third answer is allowed only on an item they split.
first, third = {}, {}
for path in answer_paths:
    for r in csv.DictReader(open(path, encoding="utf-8")):
        i, v = r["item"], r["viewer"]
        assert i in key, f"unknown item {i} in {path}"
        assert r["answer"] in ANSWERS, r
        if r["answer"] == "yes":
            s, e = float(r["start"]), float(r["end"])
            assert 0 <= s <= e <= key[i]["length"] + SPAN_SLACK, r
        book = first if v in key[i]["viewers"] else third
        assert (i, v) not in book, f"{(i, v)} answered twice"
        book[(i, v)] = r["answer"]
missing = {(i, v) for i, x in key.items() for v in x["viewers"]} - set(first)
assert not missing, f"{len(missing)} assigned items unanswered, e.g. {sorted(missing)[:5]}"
viewers = sorted({v for _, v in first})
split = {i for i, x in key.items() if len({first[(i, v)] for v in x["viewers"]}) > 1}
for i, v in third:
    assert i in split, f"{i} was not split, so {v} should not have answered it"
print(f"{len(first)} first-round answers from {len(viewers)} viewers on {len(key)} items; "
      f"{len(split)} split, {len(third)} third answers")

verdict = {}
for i, x in key.items():
    given = [first[(i, v)] for v in x["viewers"]]
    extra = [a for (j, _), a in third.items() if j == i]
    assert len(extra) <= 1, i
    if i not in split:
        verdict[i] = given[0]
    elif not extra:
        verdict[i] = "split"
    else:
        answer, votes = Counter(given + extra).most_common(1)[0]
        verdict[i] = answer if votes >= 2 else "unresolved"


def wilson(k, n, z=1.96):
    p, d = k / n, 1 + z * z / n
    mid, half = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * (mid - half), 100 * (mid + half)


def kappa(pairs):
    po = sum(a == b for a, b in pairs) / len(pairs)
    ca, cb = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    pe = sum(ca[k] * cb[k] for k in ANSWERS) / len(pairs) ** 2
    return po, (po - pe) / (1 - pe) if pe < 1 else float("nan")


groups = defaultdict(list)
for i, x in key.items():
    groups[x["group"]].append(i)
summary = {}
print("\nper group, item verdicts; 'agree' is the share matching the labels among items with a yes or no verdict")
print(f"{'group':20s} {'labels':8s} {'n':>4s} {'yes':>4s} {'no':>4s} {'cant':>5s} {'unres':>6s} {'split':>6s}  agree")
for g in GROUPS:
    if g not in groups:
        continue
    c = Counter(verdict[i] for i in groups[g])
    say = key[groups[g][0]]["labels_say"]
    decided = c["yes"] + c["no"]
    agree = c["yes" if say == "happens" else "no"]
    line = f"{g:20s} {say:8s} {len(groups[g]):4d} {c['yes']:4d} {c['no']:4d} {c['cant_tell']:5d} {c['unresolved']:6d} {c['split']:6d}"
    if decided:
        lo, hi = wilson(agree, decided)
        line += f"  {agree}/{decided} = {100 * agree / decided:.1f}% [{lo:.1f}, {hi:.1f}]"
        summary[g] = {"counts": dict(c), "agree": agree, "decided": decided, "wilson": [lo, hi]}
    print(line)

pending = sum(verdict[i] == "split" for i in key)
print("\nrules fixed before viewing (log 2026-11-03)" + (f"; PROVISIONAL, {pending} split items await the third viewer" if pending else ""))
if "reverse" in summary:
    s = summary["reverse"]
    print(f"  Q1 reverse absent: {100 * s['agree'] / s['decided']:.1f}% of {s['decided']} -> "
          f"{'PASS' if s['agree'] / s['decided'] >= 0.90 else 'FAIL'} (needs at least 90%)")
if "hrvtg_contradicted" in summary:
    s = summary["hrvtg_contradicted"]
    print(f"  Q2 HRVTG contradicted probes seen to happen: {100 * s['agree'] / s['decided']:.1f}% of {s['decided']}, "
          f"lower bound {s['wilson'][0]:.1f}% -> {'FINDING' if s['wilson'][0] > 10 else 'NO FINDING'} (needs above 10%)")
own = [(v, first[(i, v)]) for i in groups.get("pos", []) for v in key[i]["viewers"]]
for v in viewers:
    mine = [a for w, a in own if w == v]
    if mine:
        print(f"  own-video controls, {v}: yes on {sum(a == 'yes' for a in mine)} of {len(mine)}")

if len(viewers) > 1:
    print("\nagreement before the third viewer: same answer, and Cohen's kappa over the three answers")
    for a, b in combinations(viewers, 2):
        pairs = [(first[(i, a)], first[(i, b)]) for i, x in key.items() if a in x["viewers"] and b in x["viewers"]]
        if pairs:
            po, k = kappa(pairs)
            print(f"  {a} and {b}: {len(pairs)} items, same {100 * po:.1f}%, kappa {k:.2f}")
    for g in GROUPS:
        pairs = [tuple(first[(i, v)] for v in key[i]["viewers"]) for i in groups.get(g, [])]
        if pairs:
            po, k = kappa(pairs)
            print(f"  {g}: {len(pairs)} items, same {100 * po:.1f}%, kappa {k:.2f} (pairs pooled)")

# Lists for the third round, in the format of the first: the viewer who has not seen the item watches it.
todo = defaultdict(list)
for i in sorted(key):
    if verdict[i] == "split":
        (v,) = [w for w in viewers if w not in key[i]["viewers"]]
        todo[v].append(key[i])
for v, xs in todo.items():
    with open(out / f"third_items_{v}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["item", "video", "sentence"])
        for x in xs:
            w.writerow([x["item"], f"{x['video']}.mp4", x["shown"]])
    (out / f"third_videos_{v}.txt").write_text("".join(f"charades/{x['video']}.mp4\n" for x in xs), encoding="utf-8", newline="\n")
    print(f"third round for {v}: {len(xs)} items written")

(out / "viewing_summary.json").write_text(json.dumps({"verdict": verdict, "groups": summary}, indent=1), encoding="utf-8")
