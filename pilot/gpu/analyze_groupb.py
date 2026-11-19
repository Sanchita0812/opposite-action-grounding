import json
import math
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))  # decline_rule.py sits next to this file
from decline_rule import DECLINED, REFUSAL_WORDING, SPAN_RE, classify, iou  # noqa: E402

NOT_PRESENT = re.compile(r"\bnot present\b", re.IGNORECASE)


def parse_plain(text):
    """The short prompt's parser, as analyze_molmo2_pilot.py's "plain" branch."""
    spans = SPAN_RE.findall(text)
    out = bool(NOT_PRESENT.search(text) or REFUSAL_WORDING.search(text))
    if spans:
        return ("mixed" if out else "answered"), [float(spans[0][0]), float(spans[0][1])]
    return ("declined" if out else "no answer"), None

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
runs, ego_anno_path, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
PAPER = {"ArrowGEV-7B": 0.7, "Time-R1-7B": 0.7, "RA-RFT-Qwen2.5-VL-7B": 0.7, "Qwen3-VL-8B-Instruct": 0.4}
CHOSEN = {"ArrowGEV-7B": 0.35, "Time-R1-7B": 1.4, "RA-RFT-Qwen2.5-VL-7B": 1.4, "Qwen3-VL-8B-Instruct": 0.8}  # 2026-11-10
SCALES = (0.25, 0.5, 1.0, 2.0, 4.0)
LAMBDAS = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, math.inf)
SHARES = (0.25, 0.5, 0.75)
BUDGET, DRAWS = 5.0, 2000
NEG = ("random", "same_object", "reverse")
HOLDING = {"297:2", "299:2", "307:2", "314:2", "327:2", "349:2", "359:2", "377:2", "379:2", "389:2", "395:2", "396:2",
           "404:2", "445:2"}  # D-030, held-out only
TIER = {"own_video": "pos", "real_reverse": "reverse", "random": "random", "same_object": "same_object"}


def read(path):
    with open(path, encoding="utf-8") as f:
        return {k: v for l in f if l.strip() for k, v in json.loads(l).items()}


def margin(r):
    return r["logit_yes"] - r["logit_no"]


def strength(tag, s):
    return round(PAPER[tag] * s, 4)


def fit(y, f, c):
    A = np.column_stack([np.ones(len(y)), f, c])
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    return coef


def r2(y, pred):
    return 1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum()


def member(lam):  # s_lambda = -m_fwd + lambda (m_bwd - m_fwd); FLIP alone when lambda is infinite
    return (lambda f, b: b - f) if lam == math.inf else (lambda f, b: -f + lam * (b - f))


class Set:
    """One dataset for one model: forward and backward yes/no margins, the grounder's declines, kinds and clusters."""

    def __init__(self, fw, bw, ground, holding=False, cluster=None):
        assert set(fw) == set(bw), "forward and backward rows cover different items"
        self.keys = sorted(k for k in fw if not (holding and k in HOLDING))
        assert all(fw[k]["frames_tchw"] == bw[k]["frames_tchw"] for k in self.keys), "frames differ between directions"
        self.f = {k: margin(fw[k]) for k in self.keys}
        self.b = {k: margin(bw[k]) for k in self.keys}
        self.kind = {k: TIER[fw[k]["tier"]] for k in self.keys}
        self.dec = {k: classify(ground[k]["output"])[0] in DECLINED for k in self.keys}
        self.cluster = {k: (cluster[k.split(":")[0]] if cluster else ground[k]["video"]) for k in self.keys}
        self.own = [k for k in self.keys if self.kind[k] == "pos"]

    def threshold(self, score, budget, own):
        vals = sorted((score[k] for k in own if not self.dec[k]), reverse=True)
        allowed = int(budget / 100 * len(own) + 1e-9)
        return vals[allowed] if allowed < len(vals) else -math.inf

    def extra(self, rule, keys):
        return 100 * sum(1 for k in keys if not self.dec[k] and rule(k)) / len(keys)

    def gains(self, rule, keys=None):
        keys = keys or self.keys
        by = defaultdict(list)
        for k in keys:
            by[self.kind[k]].append(k)
        g = {kind: self.extra(rule, ks) for kind, ks in by.items()}
        g["macro"] = sum(g[n] for n in NEG if n in g) / sum(n in g for n in NEG)
        return g

    def single(self, lam, keys=None, t=None):
        keys = keys or self.keys
        own = [k for k in keys if self.kind[k] == "pos"]
        s = {k: member(lam)(self.f[k], self.b[k]) for k in keys}
        t = self.threshold(s, BUDGET, own) if t is None else t
        return self.gains(lambda k: s[k] > t, keys), t

    def two(self, share, keys=None, t=None):
        keys = keys or self.keys
        own = [k for k in keys if self.kind[k] == "pos"]
        e = {k: -self.f[k] for k in keys}
        d = {k: self.b[k] - self.f[k] for k in keys}
        t1, t2 = t if t else (self.threshold(e, share * BUDGET, own), self.threshold(d, (1 - share) * BUDGET, own))
        return self.gains(lambda k: e[k] > t1 or d[k] > t2, keys), (t1, t2)

    def scored(self, score, keys=None):
        keys = keys or self.keys
        own = [k for k in keys if self.kind[k] == "pos"]
        t = self.threshold(score, BUDGET, own)
        return self.gains(lambda k: score[k] > t, keys)


def boot(st, stat, seed=0):
    by = defaultdict(list)
    for k in st.keys:
        by[st.cluster[k]].append(k)
    ids, rng, vals = sorted(by), random.Random(seed), []
    for _ in range(DRAWS):
        vals.append(stat([k for c in (rng.choice(ids) for _ in ids) for k in by[c]]))
    vals.sort()
    return vals[int(0.025 * len(vals))], vals[int(0.975 * len(vals)) - 1]


ego_anno = json.loads(ego_anno_path.read_text(encoding="utf-8"))
ego_cluster = {str(i): s["video"] for i, s in enumerate(ego_anno)}
summary = {"models": {}}
counts = defaultdict(int)
print("=== development readout first: the wider TAI sweep (fairness) and the fits within development")
for tag in PAPER:
    D = runs / tag
    yn = {**read(D / "charades-vneg-own-yesno.jsonl"), **read(D / "charades-vneg-reverse-yesno.jsonl")}
    fl = read(D / "charades-vneg-cx-flip.jsonl")
    res = summary["models"][tag] = {"dev_fit": {}, "ego_fit": {}}
    line = []
    for s in SCALES:
        a = read(D / f"charades-vneg-tai-yesno-b{strength(tag, s):g}.jsonl")
        ks = sorted(a)
        assert len(ks) == 900 and {a[k]["tai_beta"] for k in ks} == {strength(tag, s)}, f"{tag} development {s}x"
        assert all(a[k]["frames_tchw"] == fl[k]["frames_tchw"] for k in ks), f"{tag} development {s}x: frames differ"
        y, f, c = (np.array(v) for v in ([margin(a[k]) for k in ks], [margin(yn[k]) for k in ks],
                                         [margin(yn[k]) - margin(fl[k]) for k in ks]))
        coef = fit(y, f, c)
        res["dev_fit"][str(s)] = {"a": coef[1], "b": coef[2], "b_over_beta": coef[2] / strength(tag, s),
                                  "r2": r2(y, np.column_stack([np.ones(len(y)), f, c]) @ coef)}
        line.append(f"{s:g}x R2 {res['dev_fit'][str(s)]['r2']:.3f} b/beta {coef[2] / strength(tag, s):+.2f}")
    print(f"  {tag:22s} " + "; ".join(line))
print("  (the 5-strength choice by select_tai_beta.py is run beside this script; a new choice reruns held-out TAI-A later)")

print("\n=== Charades-Ego, the pre-registered tests")
for tag in PAPER:
    D, res = runs / tag, summary["models"][tag]
    # T1: development fit at the chosen strength, applied to Charades-Ego
    yn = {**read(D / "charades-vneg-own-yesno.jsonl"), **read(D / "charades-vneg-reverse-yesno.jsonl")}
    fl = read(D / "charades-vneg-cx-flip.jsonl")
    a_dev = read(D / f"charades-vneg-tai-yesno-b{CHOSEN[tag]:g}.jsonl")
    ks = sorted(a_dev)
    coef = fit(np.array([margin(a_dev[k]) for k in ks]), np.array([margin(yn[k]) for k in ks]),
               np.array([margin(yn[k]) - margin(fl[k]) for k in ks]))
    efw = {**read(D / "ego-yesno.jsonl"), **read(D / "ego-other-yesno.jsonl")}
    ebw = {**read(D / "ego-yesno-bwd.jsonl"), **read(D / "ego-other-yesno-bwd.jsonl")}
    eg = read(D / "ego-charades.jsonl")
    ego = Set(efw, ebw, eg, cluster=ego_cluster)
    tai = {}
    chosen_scale = round(CHOSEN[tag] / PAPER[tag], 4)
    ego_scales = sorted({0.5, chosen_scale, 4.0})  # log amendment 2026-11-11: three strengths on Charades-Ego
    for s in ego_scales:
        b = strength(tag, s)
        rows = {**read(D / f"ego-tai-yesno-b{b:g}.jsonl"), **read(D / f"ego-other-tai-yesno-b{b:g}.jsonl")}
        assert set(rows) == set(efw) and {r["tai_beta"] for r in rows.values()} == {b}, f"{tag} Charades-Ego TAI {s}x"
        assert all(rows[k]["frames_tchw"] == efw[k]["frames_tchw"] for k in rows), f"{tag} Charades-Ego TAI {s}x: frames"
        tai[s] = {k: margin(r) for k, r in rows.items()}
    k_all = ego.keys
    y = np.array([tai[chosen_scale][k] for k in k_all])
    f = np.array([ego.f[k] for k in k_all])
    c = np.array([ego.f[k] - ego.b[k] for k in k_all])
    pred = np.column_stack([np.ones(len(y)), f, c]) @ coef
    t1 = {"r2": r2(y, pred), "same_sign": float(np.mean((y >= 0) == (pred >= 0))), "a": coef[1], "b": coef[2]}
    t1["pass"] = t1["r2"] >= 0.80 and t1["same_sign"] >= 0.90
    res["T1"] = t1
    counts["T1"] += t1["pass"]
    # T1b: fits within Charades-Ego at each strength
    for s in ego_scales:
        ys = np.array([tai[s][k] for k in k_all])
        cs = fit(ys, f, c)
        res["ego_fit"][str(s)] = {"r2": r2(ys, np.column_stack([np.ones(len(ys)), f, c]) @ cs), "b": cs[2],
                                  "b_over_beta": cs[2] / strength(tag, s)}
    e5, e40 = res["ego_fit"]["0.5"], res["ego_fit"]["4.0"]
    res["T1b"] = {"pass": e40["r2"] < e5["r2"] and e40["b_over_beta"] < e5["b_over_beta"]}
    counts["T1b"] += res["T1b"]["pass"]
    # T2: choose on the Charades held-out set, test on Charades-Ego at matched cost
    hfw = {**read(D / "charades-heldout-yesno.jsonl"), **read(D / "charades-heldout-other-yesno.jsonl")}
    hbw = {**read(D / "charades-heldout-yesno-bwd.jsonl"), **read(D / "charades-heldout-other-yesno-bwd.jsonl")}
    ho = Set(hfw, hbw, read(D / "charades-heldout.jsonl"), holding=True)
    best_lam = max(LAMBDAS, key=lambda lam: ho.single(lam)[0]["macro"])
    best_share = max(SHARES, key=lambda sh: ho.two(sh)[0]["macro"])
    g_single, g_two = ego.single(best_lam)[0], ego.two(best_share)[0]
    lo, hi = boot(ego, lambda ks: ego.two(best_share, ks)[0]["macro"] - ego.single(best_lam, ks)[0]["macro"])
    frozen_single = ego.single(best_lam, t=ho.single(best_lam)[1])[0]
    frozen_two = ego.two(best_share, t=ho.two(best_share)[1])[0]
    own_cost = lambda rule_gains: rule_gains.get("pos", float("nan"))  # noqa: E731
    res["T2"] = {"best_lambda": best_lam, "best_share": best_share, "single": g_single, "two": g_two,
                 "diff": g_two["macro"] - g_single["macro"], "ci": [lo, hi], "pass": lo > 0,
                 "frozen_single": frozen_single, "frozen_two": frozen_two}
    counts["T2"] += lo > 0
    # T3: TAI-A against its own family point lambda* = b / a
    lam_star = coef[2] / coef[1]
    g_tai = ego.scored({k: -tai[chosen_scale][k] for k in k_all})
    g_pt = ego.single(lam_star)[0]
    diffs = {n: g_tai[n] - g_pt[n] for n in NEG}
    res["T3"] = {"lambda_star": lam_star, "tai": g_tai, "point": g_pt, "diffs": diffs,
                 "pass": all(abs(v) <= 3 for v in diffs.values())}
    counts["T3"] += res["T3"]["pass"]
    # T4: the plain yes/no at the same matched cost
    res["T4"] = ego.single(0.0)[0]

    fmt = lambda g: " ".join(f"{n[:4]} {g[n]:+5.1f}" for n in ("pos",) + NEG) + f" macro {g['macro']:+5.1f}"  # noqa: E731
    print(f"\n{tag}")
    print(f"  T1  development fit a {coef[1]:+.2f} b {coef[2]:+.2f} -> Charades-Ego R2 {t1['r2']:.3f}, same yes/no "
          f"{100 * t1['same_sign']:.1f}%: {'pass' if t1['pass'] else 'FAIL'}")
    print("  T1b fits within Charades-Ego: " + "; ".join(f"{s:g}x R2 {res['ego_fit'][str(s)]['r2']:.3f} b/beta "
                                                       f"{res['ego_fit'][str(s)]['b_over_beta']:+.2f}" for s in ego_scales)
          + f": {'pass' if res['T1b']['pass'] else 'FAIL'}")
    print(f"  T2  chosen on held-out: lambda {best_lam:g}, OR share {best_share:g}. Charades-Ego, matched 5 points:")
    print(f"      best single {fmt(g_single)}")
    print(f"      OR rule     {fmt(g_two)}")
    print(f"      OR minus single, macro {res['T2']['diff']:+.1f} [{lo:+.1f}, {hi:+.1f}]: {'pass' if lo > 0 else 'FAIL'}")
    print(f"      frozen held-out thresholds: single {fmt(frozen_single)} | OR {fmt(frozen_two)}")
    print(f"  T3  TAI-A {fmt(g_tai)} | point lambda* {lam_star:.2f} {fmt(g_pt)}: {'pass' if res['T3']['pass'] else 'FAIL'}")
    print(f"  T4  plain yes/no {fmt(res['T4'])}")

print("\n=== verdicts (each needs >= 3 of 4 models)")
for t in ("T1", "T1b", "T2", "T3"):
    summary[t] = {"models_passing": counts[t], "holds": counts[t] >= 3}
    print(f"  {t}: {counts[t]} of 4 -> {'HOLDS' if counts[t] >= 3 else 'does not hold'}")

print("\n=== Qwen3-VL-8B, short prompt, Charades development (supplementary rule)")
q = read(runs / "Qwen3-VL-8B-Instruct" / "charades-vneg-shortprompt.jsonl")
cls, ious = {}, []
for k, v in q.items():
    call, span = parse_plain(v["output"])
    shown = v["frames_tchw"][0] / v["sample_fps"]
    if call in ("answered", "mixed") and span and (span[0] >= span[1] or span[0] < 0 or span[1] > shown + 1.0):
        call = "degenerate"
    cls[k] = call
    if v["difficulty"] == "pos":
        ious.append(iou(sorted(span), v["gt_timestamp"]) if call in ("answered", "mixed") else 0.0)
own = [k for k in q if q[k]["difficulty"] == "pos"]
own_answers = [k for k in own if cls[k] in ("answered", "mixed", "degenerate")]
deg_share = sum(cls[k] == "degenerate" for k in own_answers) / max(len(own_answers), 1)
good = sum(i >= 0.3 for i in ious) / len(own)
for d in ("pos", "random", "same_object", "reverse"):
    ks = [k for k in q if q[k]["difficulty"] == d]
    c = defaultdict(int)
    for k in ks:
        c[cls[k]] += 1
    print(f"  {d:12s} n {len(ks):4d} " + ", ".join(f"{x} {c[x]}" for x in sorted(c)) +
          f"; declined {100 * c['declined'] / len(ks):.1f}%")
rule = deg_share <= 0.05 and good >= 0.40
summary["qwen3_short"] = {"degenerate_share_of_own_answers": deg_share, "own_iou_0.3": good, "enters_paper": rule}
print(f"  degenerate {100 * deg_share:.1f}% of own answers; IoU >= 0.3 on {100 * good:.1f}% of own videos: "
      f"{'enters the paper as a supplementary row' if rule else 'reported in one sentence only'}")

print("\n=== Molmo2-O-7B yes/no, Charades development (mechanism check)")
M = runs / "Molmo2-O-7B"
mf, mr, mp = (read(M / f"charades-vneg-molmo2-yesno-{c}.jsonl") for c in ("forward", "reverse_frames", "reverse_positions"))
ks = sorted(mf)
assert set(mr) == set(mp) == set(ks) and len(ks) == 900, "Molmo2 rows"


def auroc(score):
    pos = [score[k] for k in ks if mf[k]["tier"] == "real_reverse"]
    neg = [score[k] for k in ks if mf[k]["tier"] == "own_video"]
    return sum((p > n) + 0.5 * (p == n) for p in pos for n in neg) / (len(pos) * len(neg))


def ranks(v):
    order = sorted(range(len(v)), key=v.__getitem__)
    r = [0] * len(v)
    for i, j in enumerate(order):
        r[j] = i
    return np.array(r, dtype=float)


flip = {k: margin(mr[k]) - margin(mf[k]) for k in ks}
pos_ = {k: margin(mp[k]) - margin(mf[k]) for k in ks}
rho = float(np.corrcoef(ranks([flip[k] for k in ks]), ranks([pos_[k] for k in ks]))[0, 1])
au = {"ABS": auroc({k: -margin(mf[k]) for k in ks}), "FLIP": auroc(flip), "POS": auroc(pos_)}
summary["molmo2"] = {"auroc": au, "spearman_pos_flip": rho,
                     "prediction_holds": rho >= 0.7 and abs(au["POS"] - au["FLIP"]) <= 0.05}
print(f"  AUROC own against reverse: ABS {au['ABS']:.3f}, FLIP {au['FLIP']:.3f}, POS {au['POS']:.3f}; "
      f"Spearman(POS, FLIP) {rho:.3f}; prediction {'holds' if summary['molmo2']['prediction_holds'] else 'fails'}")
out.write_text(json.dumps(summary, indent=1, default=float), encoding="utf-8")
print(f"\nwrote {out}")
