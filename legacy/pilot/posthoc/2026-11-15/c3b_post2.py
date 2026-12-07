import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

SRC = Path(__file__).with_name("c3b_post.py").read_text(encoding="utf-8")
HEAD = SRC[:SRC.index('print("=== A. Held-out')]
exec(HEAD)  # the readers, the decline rule and the bootstrap of c3b_post.py
dev = Path(sys.argv[6])

H = {t: read(runs / t / "hi-charades.jsonl") for t in (BASE, TIMER1, RARFT)}
hdec = {t: {k: four_way(v)[0] == "declined" for k, v in H[t].items()} for t in H}
samples = sorted({int(k.split(":")[0]) for k in H[BASE]})
edit, orig = {s: f"{s}:1" for s in samples}, {s: f"{s}:0" for s in samples}
vcl = defaultdict(list)
for s in samples:
    vcl[H[BASE][orig[s]]["video"]].append(s)
cats = {s: tuple(H[BASE][edit[s]]["categories"]) for s in samples}
level = {s: H[BASE][edit[s]]["difficulty"] for s in samples}


def gain(ss, sel, a=RARFT, b=BASE):
    ss = [s for s in ss if s in sel]
    return 100 * (np.mean([hdec[a][edit[s]] for s in ss]) - np.mean([hdec[b][edit[s]] for s in ss])) if ss else float("nan")


flip = set()
for s in samples:
    so, se = sides(H[BASE][orig[s]]["query"]), sides(H[BASE][edit[s]]["query"])
    if any(p in se and se[p] != so[p] for p in so):
        flip.add(s)
pure = {s for s in flip if cats[s] == ("Action/FineGrainedAction",)}
print(f"1. one-element opposite-action edits (only the action word flips): n {len(pure)}")
for t in H:
    print(f"   declined {t:24s} {sum(hdec[t][edit[s]] for s in pure)} of {len(pure)} ({100 * np.mean([hdec[t][edit[s]] for s in pure]):.1f}%)")
lo, hi = boot(vcl, lambda ss: gain(ss, pure))
print(f"   RA-RFT minus base {gain(samples, pure):+.1f} [{lo:+.1f}, {hi:+.1f}]")
for s in sorted(pure)[:8]:
    print(f"     {H[BASE][orig[s]]['query']!r} -> {H[BASE][edit[s]]['query']!r}")

single = {s for s in samples if len(cats[s]) == 1}
obj, act = {s for s in single if cats[s][0] == "Object/ObjectExistence"}, {s for s in single if cats[s][0] == "Action/FineGrainedAction"}
lo, hi = boot(vcl, lambda ss: gain(ss, obj) - gain(ss, act))
print(f"2. one-element edits: RA-RFT-minus-base gain on object edits minus gain on action edits {gain(samples, obj) - gain(samples, act):+.1f} [{lo:+.1f}, {hi:+.1f}]")

ts = json.loads(text_scores.read_text(encoding="utf-8"))
print("3. inside each edit level: gain in the most edit-looking third minus the least ('from_train' score, thirds cut inside the level)")
for lv in ("hard", "medium", "easy"):
    ss_lv = [s for s in samples if level[s] == lv]
    vals = sorted(ts[edit[s]]["from_train"] for s in ss_lv)
    c1, c2 = vals[len(vals) // 3], vals[2 * len(vals) // 3]
    low, top = {s for s in ss_lv if ts[edit[s]]["from_train"] <= c1}, {s for s in ss_lv if ts[edit[s]]["from_train"] > c2}
    lo, hi = boot(vcl, lambda ss: gain(ss, top) - gain(ss, low))
    print(f"   {lv:7s} n {len(ss_lv)}: least {gain(samples, low):+.1f}, most {gain(samples, top):+.1f}, difference {gain(samples, top) - gain(samples, low):+.1f} [{lo:+.1f}, {hi:+.1f}]")

print("4. development set: does each training step hit reverse videos harder than random ones? (reverse change minus random change)")
meta = json.loads((dev / "vneg_meta.json").read_text(encoding="utf-8"))
anno = json.loads((dev / "vneg_anno.json").read_text(encoding="utf-8"))
dq = defaultdict(dict)
for k, m in meta.items():
    dq[int(k.split(":")[0])][m["tier"]] = k
D = {t: {k: four_way(v)[0] == "declined" for k, v in read(runs / t / "charades-vneg.jsonl").items()} for t in MODELS}
dcl = defaultdict(list)
for q in dq:
    dcl[anno[q]["video"]].append(q)
for label, a, b in (("Time-R1 minus base", TIMER1, BASE), ("RA-RFT minus Time-R1", RARFT, TIMER1), ("RA-RFT minus base", RARFT, BASE),
                    ("ArrowGEV minus base", ARROW, BASE)):
    def stat(sel, a=a, b=b):
        sel = [q for q in sel if "reverse" in dq[q] and "random" in dq[q]]
        d = lambda t, kind: np.mean([D[t][dq[q][kind]] for q in sel])
        return 100 * ((d(a, "reverse") - d(b, "reverse")) - (d(a, "random") - d(b, "random")))
    lo, hi = boot(dcl, stat)
    print(f"   {label:24s} {stat(list(dq)):+5.1f} [{lo:+.1f}, {hi:+.1f}]")
