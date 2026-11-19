import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))  # decline_rule.py sits next to this file
from decline_rule import REFUSAL_WORDING, iou  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
runs, heldout, gate_queries, out = (Path(a) for a in sys.argv[1:5])
GATE_ONLY = sys.argv[5:] == ["gate-only"]  # the notebook decides the gate without printing any held-out result
PLM = "Perception-LM-8B"
N_FRAMES, DRAWS, BUDGET = 32, 2000, 5.0
BRACKET = re.compile(r"\[\s*([0-9]+(?:\.[0-9]+)?)\s*,\s*([0-9]+(?:\.[0-9]+)?)\s*\]")  # lmms-eval rtloc_utils, spaces allowed
NOT_PRESENT = re.compile(r"\bnot present\b", re.IGNORECASE)
HOLDING = {"297:2", "299:2", "307:2", "314:2", "327:2", "349:2", "359:2", "377:2", "379:2", "389:2", "395:2", "396:2",
           "404:2", "445:2"}  # D-030, held-out only


def read(path):
    rows, lines = {}, 0
    with open(path, encoding="utf-8") as f:
        for l in f:
            if l.strip():
                lines += 1
                rows.update(json.loads(l))
    assert lines == len(rows), f"{path}: {lines} lines, {len(rows)} keys"
    return rows


def parse(row):
    """Call and spans in seconds for prompt "plm" (log 2026-11-15): frames a..b -> [a / 32 L, (b + 1) / 32 L]."""
    text, length = row["output"], row["shown_length"]
    m = BRACKET.search(text)
    out_ = bool(NOT_PRESENT.search(text) or REFUSAL_WORDING.search(text))
    if not m:
        return ("declined" if out_ else "no answer"), None, None
    a, b = sorted((float(m.group(1)), float(m.group(2))))
    if not 0 <= a <= b <= N_FRAMES - 1:
        return "invalid", None, None
    return ("mixed" if out_ else "answered"), [a / N_FRAMES * length, (b + 1) / N_FRAMES * length], \
        [a / N_FRAMES * length, b / N_FRAMES * length]


def margin(r):
    return r["logit_yes"] - r["logit_no"]


def auroc(pos, neg):
    """P(score of a reverse item > score of an own item), ties half (Mann-Whitney U from mid-ranks)."""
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
    vals = sorted(v for v in vals if v == v)
    return vals[int(0.025 * len(vals))], vals[int(0.975 * len(vals)) - 1]


def boot(clusters, stat, seed=0):
    ids, rng = sorted(clusters), random.Random(seed)
    return interval([stat([x for v in (rng.choice(ids) for _ in ids) for x in clusters[v]]) for _ in range(DRAWS)])


def fmt(g, lo, hi, d=1):
    return f"{g:+.{d}f} [{lo:+.{d}f}, {hi:+.{d}f}]"


summary = {}
print("=== PerceptionLM-8B gate 2, prompt \"plm\" (rules of 2026-11-11, items and reading of 2026-11-15)")
picked = set(json.loads(gate_queries.read_text(encoding="utf-8")))
g = read(runs / PLM / "charades-vneg-plmgate2-ground-plm.jsonl")
y = read(runs / PLM / "charades-vneg-plmgate2-yesno.jsonl")
assert {int(k.split(":")[0]) for k in g} == {int(k.split(":")[0]) for k in y} == picked and len(g) == len(y) == 20, "gate rows"
assert all(r["frames_tchw"][0] == N_FRAMES and r["prompt"] == "plm" for r in g.values()), "not 32 frames or not prompt plm"
own = [k for k, r in g.items() if r["relevant"]]
calls = {k: parse(r) for k, r in g.items()}
g1 = sum(calls[k][0] in ("answered", "mixed", "declined") for k in own)
g2 = sum(calls[k][1] is not None and iou(calls[k][1], g[k]["gt_timestamp"]) >= 0.3 for k in own)
g2_alt = sum(calls[k][2] is not None and iou(calls[k][2], g[k]["gt_timestamp"]) >= 0.3 for k in own)
g3 = sum(r["yes_no_mass"] > 0.5 for r in y.values())
passed = g1 >= 9 and g2 >= 4 and g3 >= 18
summary["gate"] = {"G1": g1, "G2": g2, "G2_alt_scale": g2_alt, "G3": g3, "passed": passed,
                   "calls": dict(Counter(c[0] for c in calls.values()))}
print(f"  G1 valid span or decline on own videos {g1} of {len(own)} (need 9); G2 IoU >= 0.3 {g2} of {len(own)} (need 4; "
      f"other time scale {g2_alt}); G3 yes/no mass above 0.5 {g3} of 20 (need 18) -> {'PASSED' if passed else 'FAILED'}")
print(f"  calls: {summary['gate']['calls']}; reverse videos declined "
      f"{sum(calls[k][0] == 'declined' for k, r in g.items() if not r['relevant'])} of {len(g) - len(own)}")
print("  G4, every row (Claude reads them before any held-out row is analysed):")
for k in sorted(g, key=lambda k: tuple(map(int, k.split(":")))):
    r, (c, s, _) = g[k], calls[k]
    hit = f"IoU {iou(s, r['gt_timestamp']):.2f}" if s and r["relevant"] else ""
    print(f"    {k:6s} {r['difficulty']:8s} gt {r['gt_timestamp']} len {r['shown_length']:.1f} | {r['query'][:48]:48s} | "
          f"{' '.join(r['output'].split())[:70]!r} -> {c} {[round(x, 1) for x in s] if s else ''} {hit}")
for k in sorted(y, key=lambda k: tuple(map(int, k.split(":")))):
    r = y[k]
    print(f"    yes/no {k:6s} {r['tier']:12s} {r['action'][:40]:40s} -> {r['choice']} (mass {r['yes_no_mass']:.2f}, top {r['top_token']!r})")

ho = runs / PLM / "charades-heldout-plm.jsonl"
if GATE_ONLY or not ho.exists():
    print("\nheld-out rows not read" + (" (gate only)" if GATE_ONLY else ": none yet; they start only when the gate passes"))
    out.write_text(json.dumps(summary, indent=1), encoding="utf-8")
    raise SystemExit(0)

print("\n=== Held-out, prompt \"plm\" (statements P1 and P3 of 2026-11-15)")
meta = json.loads((heldout / "vneg_meta.json").read_text(encoding="utf-8"))
anno = json.loads((heldout / "vneg_anno.json").read_text(encoding="utf-8"))
rows = read(ho)
assert set(rows) == set(meta) and len(rows) == 1551, f"held-out grounding rows {len(rows)}"
assert all(r["prompt"] == "plm" and r["frames_tchw"][0] == N_FRAMES for r in rows.values())
rows = {k: r for k, r in rows.items() if k not in HOLDING}  # D-030: same_object videos that hold the action
call = {k: parse(r) for k, r in rows.items()}
dec = {k: call[k][0] == "declined" for k in rows}
tier = {k: meta[k]["tier"] for k in rows}
own_video = {k: anno[int(k.split(":")[0])]["video"] for k in rows}
res = summary["heldout"] = {}
for t in ("pos", "random", "same_object", "reverse"):
    ks = [k for k in rows if tier[k] == t]
    c = Counter(call[k][0] for k in ks)
    res[t] = {"n": len(ks), "declined": 100 * sum(dec[k] for k in ks) / len(ks), "calls": dict(c)}
    print(f"  {t:11s} n {len(ks):3d}: declined {res[t]['declined']:5.1f}%; calls {dict(c)}")
own_keys = [k for k in rows if tier[k] == "pos"]
for i, name in ((1, "frames a to b (primary)"), (2, "frames a to b as points")):
    hits = sum(call[k][i] is not None and iou(call[k][i], rows[k]["gt_timestamp"]) >= 0.3 for k in own_keys)
    res[f"own_iou03_scale{i}"] = 100 * hits / len(own_keys)
    print(f"  own videos at IoU >= 0.3, {name}: {100 * hits / len(own_keys):.1f}%")
grounder_ok = res["pos"]["declined"] <= 40
qs = sorted({int(k.split(":")[0]) for k in rows if tier[k] == "reverse"} & {int(k.split(":")[0]) for k in rows if tier[k] == "random"})
kk = {(int(k.split(":")[0]), tier[k]): k for k in rows}
cl = defaultdict(list)
for q in qs:
    cl[own_video[kk[(q, "pos")]]].append(q)


def gap(sel):
    return 100 * (sum(dec[kk[(q, "random")]] for q in sel) - sum(dec[kk[(q, "reverse")]] for q in sel)) / len(sel)


p1, (lo, hi) = gap(qs), boot(cl, gap)
p1_holds = p1 >= 10 and lo > 0
res["P1"] = {"n": len(qs), "gap": [p1, lo, hi], "holds": p1_holds, "read_as_grounder": grounder_ok}
print(f"  P1 random minus reverse declines (n {len(qs)}): {fmt(p1, lo, hi)} -> {'HOLDS' if p1_holds else 'DOES NOT HOLD'}; "
      + ("read as a grounder result (own-video declines at most 40%)" if grounder_ok
         else "own-video declines above 40%: reported as 'PLM declines most queries', not as a grounder result"))

print("\n  yes/no reader, held-out own and reverse videos")
fw, bw = read(runs / PLM / "charades-heldout-yesno.jsonl"), read(runs / PLM / "charades-heldout-yesno-bwd.jsonl")
fo, bo = read(runs / PLM / "charades-heldout-other-yesno.jsonl"), read(runs / PLM / "charades-heldout-other-yesno-bwd.jsonl")
assert len(fw) == len(bw) == 590 and set(fw) == set(bw) and len(fo) == len(bo) == 792 and set(fo) == set(bo), "yes/no rows"
assert all(bw[k]["reverse_frames"] and not fw[k]["reverse_frames"] for k in fw), "forward and reversed runs mixed up"
assert all(fw[k]["shown"] == rows[k]["shown"] for k in fw) and all(fo[k]["shown"] == rows[k]["shown"] for k in fo), "videos differ"
yn = {**fw, **fo}
yb = {**bw, **bo}
score = {"plain": {k: -margin(yn[k]) for k in yn}, "FLIP": {k: margin(yb[k]) - margin(yn[k]) for k in yn}}
pairs = sorted((f"{q}:0", kk[(q, "reverse")]) for q in sorted({int(k.split(":")[0]) for k in fw}))
assert len(pairs) == 295 and all(o in fw and r in fw for o, r in pairs)
pcl = defaultdict(list)
for o, r in pairs:
    pcl[own_video[o]].append((o, r))


def auc_of(name, sel):
    return auroc([score[name][r] for _, r in sel], [score[name][o] for o, _ in sel])


a_plain, a_flip = auc_of("plain", pairs), auc_of("FLIP", pairs)
d, (dlo, dhi) = a_flip - a_plain, boot(pcl, lambda s: auc_of("FLIP", s) - auc_of("plain", s))
p3_holds = dlo > 0
res["P3"] = {"auroc_plain": a_plain, "auroc_flip": a_flip, "diff": [d, dlo, dhi], "holds": p3_holds}
print(f"  P3 AUROC reverse over own: plain {a_plain:.3f}, FLIP {a_flip:.3f}; FLIP minus plain {fmt(d, dlo, dhi, 3)} -> "
      f"{'HOLDS' if p3_holds else 'DOES NOT HOLD'}")
says = {n: (100 * sum(margin(src[o]) > 0 for o, _ in pairs) / len(pairs), 100 * sum(margin(src[r]) > 0 for _, r in pairs) / len(pairs))
        for n, src in (("forward", yn), ("reversed", yb))}
print("  says yes, own / reverse videos: " + ", ".join(f"{n} {a:.1f} / {b:.1f}" for n, (a, b) in says.items()))


def best_gain(sel, s):  # as analyze_heldout_flip.py: reverse videos newly declined at <= BUDGET points of own videos
    own_s = sorted((s[o] for o, _ in sel if not dec[o]), reverse=True)
    allowed = int(BUDGET / 100 * len(sel) + 1e-9)
    t = own_s[allowed] if allowed < len(own_s) else float("-inf")
    return 100 * sum(1 for _, r in sel if not dec[r] and s[r] > t) / len(sel)


gains = {n: best_gain(pairs, score[n]) for n in score}
gd, (glo, ghi) = gains["FLIP"] - gains["plain"], boot(pcl, lambda s: best_gain(s, score["FLIP"]) - best_gain(s, score["plain"]))
res["matched_cost"] = {**gains, "FLIP-plain": [gd, glo, ghi]}
print(f"  reverse declines added at {BUDGET:.0f} points of own-video cost (thresholds set on these rows, not D-031's frozen "
      f"protocol): plain {gains['plain']:+.1f}, FLIP {gains['FLIP']:+.1f}, FLIP minus plain {fmt(gd, glo, ghi)}")
rev_keys = [r for _, r in pairs]
follow = {n: auroc([score[n][r] for r in rev_keys if dec[r]], [score[n][r] for r in rev_keys if not dec[r]])
          for n in score} if 0 < sum(dec[r] for r in rev_keys) < len(rev_keys) else {}
res["decline_follows"] = follow
print("  the grounder's decline on reverse videos, AUROC by score: " + ", ".join(f"{n} {v:.3f}" for n, v in follow.items()))
words = {k: len(rows[k]["query"].split()) for k in rows}
for name, sel in (("6 words or fewer", lambda k: words[k] <= 6), ("longer", lambda k: words[k] > 6)):
    rates = [100 * sum(dec[k] for k in rows if tier[k] == t and sel(k)) / max(1, sum(1 for k in rows if tier[k] == t and sel(k)))
             for t in ("pos", "random", "same_object", "reverse")]
    print(f"  {name:16s} declined own / random / same_object / reverse: " + " / ".join(f"{x:.1f}" for x in rates))
out.write_text(json.dumps(summary, indent=1), encoding="utf-8")
print(f"\nwrote {out}")
