import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))  # analyze_plm2.py sits next to this file
from analyze_plm2 import HOLDING, PLM, parse  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
runs, heldout = Path(sys.argv[1]), Path(sys.argv[2])
DRAWS = 2000
plm = runs / PLM


def read(path):
    rows, lines = {}, 0
    with open(path, encoding="utf-8") as f:
        for l in f:
            if l.strip():
                lines += 1
                rows.update(json.loads(l))
    assert lines == len(rows), f"{path}: {lines} lines, {len(rows)} keys"
    return rows


def margin(r):
    return r["logit_yes"] - r["logit_no"]


meta = json.loads((heldout / "vneg_meta.json").read_text(encoding="utf-8"))
anno = json.loads((heldout / "vneg_anno.json").read_text(encoding="utf-8"))
hq = defaultdict(dict)
for k, v in meta.items():
    if k not in HOLDING:
        hq[int(k.split(":")[0])][v["tier"]] = k
paired = sorted(q for q, d in hq.items() if "reverse" in d)
assert len(paired) == 295, len(paired)
clusters = defaultdict(list)
for q in paired:
    clusters[anno[q]["video"]].append(q)

fw = {**read(plm / "charades-heldout-yesno.jsonl"), **read(plm / "charades-heldout-other-yesno.jsonl")}
bw = {**read(plm / "charades-heldout-yesno-bwd.jsonl"), **read(plm / "charades-heldout-other-yesno-bwd.jsonl")}
sh = {**read(plm / "charades-heldout-yesno-shuf.jsonl"), **read(plm / "charades-heldout-other-yesno-shuf.jsonl")}
assert set(fw) == set(bw) == set(sh), "the three yes/no runs hold different items"
assert all(sh[k]["shuffle_frames"] and sorted(sh[k]["shuffle_order"]) == list(range(32)) for k in sh), "shuffled rows"
assert all(sh[k]["frames_tchw"] == fw[k]["frames_tchw"] and sh[k]["action"] == fw[k]["action"] for k in sh), "rows differ"
needed = {hq[q][kind] for q in paired for kind in ("pos", "reverse", "random", "same_object") if kind in hq[q]}
assert needed <= set(fw), f"{len(needed - set(fw))} paired items have no yes/no row"
print(f"rows: forward {len(fw)}, reversed {len(bw)}, shuffled {len(sh)}; shuffled order differs from forward on "
      f"{sum(sh[k]['shuffle_order'] != list(range(32)) for k in sh)} of {len(sh)}; margin moved on "
      f"{sum(abs(margin(sh[k]) - margin(fw[k])) > 1e-6 for k in sh)}")

ground = read(plm / "charades-heldout-plm_does.jsonl")
dec = {k: parse(r)[0] == "declined" for k, r in ground.items()}
score = {"plain": {k: -margin(fw[k]) for k in fw}, "reversed": {k: margin(bw[k]) - margin(fw[k]) for k in fw},
         "shuffled": {k: margin(sh[k]) - margin(fw[k]) for k in fw}}


def at_budget(sel, s, budget):
    own = sorted((s[hq[q]["pos"]] for q in sel if not dec[hq[q]["pos"]]), reverse=True)
    allowed = int(budget / 100 * len(sel) + 1e-9)
    t = own[allowed] if allowed < len(own) else float("-inf")
    out = {kind: 100 * np.mean([not dec[hq[q][kind]] and s[hq[q][kind]] > t for q in sel if kind in hq[q]])
           for kind in ("reverse", "random", "same_object")}
    out["macro"] = float(np.mean(list(out.values())))
    return out


def boot(stat):
    ids, rng = sorted(clusters), random.Random(0)
    vals = sorted(stat([q for v in (rng.choice(ids) for _ in ids) for q in clusters[v]]) for _ in range(DRAWS))
    return vals[int(0.025 * DRAWS)], vals[int(0.975 * DRAWS) - 1]


def auroc(pos, neg):
    pos, neg = np.asarray(pos)[:, None], np.asarray(neg)[None, :]
    return float(((pos > neg) + 0.5 * (pos == neg)).mean())


print("\n=== F3-PLM: reversed against shuffled frames, test set, matched false alarms (rule fixed 2026-11-17)")
summary = {}
for budget in (5.0, 10.0):
    pt = {n: at_budget(paired, s, budget) for n, s in score.items()}
    diff = pt["reversed"]["reverse"] - pt["shuffled"]["reverse"]
    lo, hi = boot(lambda sel: at_budget(sel, score["reversed"], budget)["reverse"]
                  - at_budget(sel, score["shuffled"], budget)["reverse"])
    summary[budget] = {"added": pt, "reversed_minus_shuffled": [diff, lo, hi]}
    print(f"  at {budget:.0f} points: opposite-action flags added: plain {pt['plain']['reverse']:+.1f}, reversed "
          f"{pt['reversed']['reverse']:+.1f}, shuffled {pt['shuffled']['reverse']:+.1f}; reversed minus shuffled "
          f"{diff:+.1f} [{lo:+.1f}, {hi:+.1f}]; mean over kinds: plain {pt['plain']['macro']:+.1f}, reversed "
          f"{pt['reversed']['macro']:+.1f}, shuffled {pt['shuffled']['macro']:+.1f}")
d, lo, hi = summary[5.0]["reversed_minus_shuffled"]
holds = bool(d >= 10 and lo > 0)
print(f"  F3-PLM (reversed minus shuffled at 5 points at least +10, lower bound above 0): "
      f"{'HOLDS' if holds else 'DOES NOT HOLD'}")
au = {n: 1 - auroc([s[hq[q]["pos"]] for q in paired], [s[hq[q]["reverse"]] for q in paired]) for n, s in score.items()}
print("  AUROC, opposite-action over original videos: " + ", ".join(f"{n} {v:.3f}" for n, v in au.items()))
summary.update(holds=holds, auroc=au)
out = plm / "f3_plm_summary.json"
out.write_text(json.dumps({str(k): v for k, v in summary.items()}, indent=1), encoding="utf-8")
print("summary:", out.name)
