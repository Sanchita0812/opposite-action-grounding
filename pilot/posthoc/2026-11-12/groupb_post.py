import json
import math
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, sys.argv[1])  # pilot/gpu, for decline_rule.py
from decline_rule import DECLINED, classify  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
runs, ego_anno_path = Path(sys.argv[2]), Path(sys.argv[3])
PAPER = {"ArrowGEV-7B": 0.7, "Time-R1-7B": 0.7, "RA-RFT-Qwen2.5-VL-7B": 0.7, "Qwen3-VL-8B-Instruct": 0.4}
CHOSEN3 = {"ArrowGEV-7B": 0.35, "Time-R1-7B": 1.4, "RA-RFT-Qwen2.5-VL-7B": 1.4, "Qwen3-VL-8B-Instruct": 0.8}  # 2026-11-10
CHOSEN5 = {"ArrowGEV-7B": 0.35, "Time-R1-7B": 1.4, "RA-RFT-Qwen2.5-VL-7B": 1.4, "Qwen3-VL-8B-Instruct": 1.6}  # 2026-11-12
EGO_BETAS = {"ArrowGEV-7B": (0.35, 2.8), "Time-R1-7B": (0.35, 1.4, 2.8), "RA-RFT-Qwen2.5-VL-7B": (0.35, 1.4, 2.8),
             "Qwen3-VL-8B-Instruct": (0.2, 0.8, 1.6)}
SCALES = (0.25, 0.5, 1.0, 2.0, 4.0)
GRID = (0.0, 0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 16.0, math.inf)
NEG = ("random", "same_object", "reverse")
TIER = {"own_video": "pos", "real_reverse": "reverse", "random": "random", "same_object": "same_object"}
BUDGET, DRAWS = 5.0, 2000


def read(path):
    with open(path, encoding="utf-8") as f:
        return {k: v for l in f if l.strip() for k, v in json.loads(l).items()}


def margin(r):
    return r["logit_yes"] - r["logit_no"]


def design(f, c):
    return np.column_stack([np.ones(len(f)), f, c])


def fit(y, f, c):
    return np.linalg.lstsq(design(f, c), y, rcond=None)[0]


def r2(y, pred):
    return 1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum()


def member(lam, f, b):  # s_lambda = -m_fwd + lambda (m_bwd - m_fwd); FLIP alone when lambda is infinite
    return b - f if lam == math.inf else -f + lam * (b - f)


def auroc(pos, neg):
    pos, neg = np.asarray(pos), np.asarray(neg)
    return float(((pos[:, None] > neg[None, :]) + 0.5 * (pos[:, None] == neg[None, :])).mean())


class Set:
    def __init__(self, fw, bw, ground, cluster):
        self.keys = sorted(fw)
        assert set(fw) == set(bw) and all(fw[k]["frames_tchw"] == bw[k]["frames_tchw"] for k in self.keys)
        self.f = {k: margin(fw[k]) for k in self.keys}
        self.b = {k: margin(bw[k]) for k in self.keys}
        self.kind = {k: TIER[fw[k]["tier"]] for k in self.keys}
        self.dec = {k: classify(ground[k]["output"])[0] in DECLINED for k in self.keys}
        self.cluster = {k: cluster(k) for k in self.keys}

    def gains(self, score, keys=None, budget=BUDGET):
        keys = keys or self.keys
        own = [k for k in keys if self.kind[k] == "pos"]
        vals = sorted((score[k] for k in own if not self.dec[k]), reverse=True)
        allowed = int(budget / 100 * len(own) + 1e-9)
        t = vals[allowed] if allowed < len(vals) else -math.inf
        by = defaultdict(list)
        for k in keys:
            by[self.kind[k]].append(k)
        g = {kind: 100 * sum(1 for k in ks if not self.dec[k] and score[k] > t) / len(ks) for kind, ks in by.items()}
        g["macro"] = sum(g[n] for n in NEG if n in g) / sum(n in g for n in NEG)
        return g

    def lam(self, lam):
        return {k: member(lam, self.f[k], self.b[k]) for k in self.keys}

    def boot(self, stat, seed=0):
        by = defaultdict(list)
        for k in self.keys:
            by[self.cluster[k]].append(k)
        ids, rng, vals = sorted(by), random.Random(seed), []
        for _ in range(DRAWS):
            vals.append(stat([k for c in (rng.choice(ids) for _ in ids) for k in by[c]]))
        vals.sort()
        return vals[int(0.025 * DRAWS)], vals[int(0.975 * DRAWS) - 1]


ego_anno = json.loads(ego_anno_path.read_text(encoding="utf-8"))
dev, ego, dev_tai, ego_tai = {}, {}, {}, {}
for tag in PAPER:
    D = runs / tag
    g_dev = read(D / "charades-vneg.jsonl")
    yn = {**read(D / "charades-vneg-own-yesno.jsonl"), **read(D / "charades-vneg-reverse-yesno.jsonl")}
    dev[tag] = Set(yn, read(D / "charades-vneg-cx-flip.jsonl"), g_dev, lambda k: g_dev[k]["video"])
    dev_tai[tag] = {s: {k: margin(r) for k, r in read(D / f"charades-vneg-tai-yesno-b{round(PAPER[tag] * s, 4):g}.jsonl").items()}
                    for s in SCALES}
    efw = {**read(D / "ego-yesno.jsonl"), **read(D / "ego-other-yesno.jsonl")}
    ebw = {**read(D / "ego-yesno-bwd.jsonl"), **read(D / "ego-other-yesno-bwd.jsonl")}
    ego[tag] = Set(efw, ebw, read(D / "ego-charades.jsonl"), lambda k: ego_anno[int(k.split(":")[0])]["video"])
    ego_tai[tag] = {b: {k: margin(r) for part in ("ego", "ego-other")
                        for k, r in read(D / f"{part}-tai-yesno-b{b:g}.jsonl").items()} for b in EGO_BETAS[tag]}


def arrays(st, tai):
    ks = st.keys
    f = np.array([st.f[k] for k in ks])
    return np.array([tai[k] for k in ks]), f, f - np.array([st.b[k] for k in ks])


def dev_fit(tag, beta):
    return fit(*arrays(dev[tag], dev_tai[tag][round(beta / PAPER[tag], 4)]))


print("=== 1. How strict is T1? Charades-Ego TAI margin at the 2026-11-10 strength, predicted with development coefficients")
for tag in PAPER:
    y_d, f_d, c_d = arrays(dev[tag], dev_tai[tag][round(CHOSEN3[tag] / PAPER[tag], 4)])
    y, f, c = arrays(ego[tag], ego_tai[tag][CHOSEN3[tag]])
    plain_only = np.polyfit(f_d, y_d, 1)
    coef = fit(y_d, f_d, c_d)
    shift_coef = np.polyfit(c_d, y_d - f_d, 1)
    print(f"  {tag:22s} R2: TAI = plain {r2(y, f):.3f}; plain refit {r2(y, np.polyval(plain_only, f)):.3f}; plain + contrast "
          f"{r2(y, design(f, c) @ coef):.3f} | TAI minus plain against the contrast: corr {np.corrcoef(y - f, c)[0, 1]:+.3f}, "
          f"R2 from the development line {r2(y - f, np.polyval(shift_coef, c)):.3f}")

print("\n=== 2. TAI at every Charades-Ego strength against its own point on the line, lambda* = b/a from the development fit at that strength")
print("       (matched 5 points of own-video cost; T3 pre-registered only the 2026-11-10 strength)")
for tag in PAPER:
    print(f"  {tag}")
    st = ego[tag]
    for beta in EGO_BETAS[tag]:
        coef = dev_fit(tag, beta)
        lam = coef[2] / coef[1]
        g_t = st.gains({k: -v for k, v in ego_tai[tag][beta].items()})
        g_p = st.gains(st.lam(lam))
        y, f, c = arrays(st, ego_tai[tag][beta])
        resid = y - design(f, c) @ coef
        own = [i for i, k in enumerate(st.keys) if st.kind[k] == "pos"]
        rev = [i for i, k in enumerate(st.keys) if st.kind[k] == "reverse"]
        au = [auroc(-v[rev], -v[own]) for v in (y, design(f, c) @ coef, resid)]
        lo, hi = st.boot(lambda ks, b=beta, l=lam: st.gains({k: -ego_tai[tag][b][k] for k in ks}, ks)["reverse"]
                         - st.gains({k: member(l, st.f[k], st.b[k]) for k in ks}, ks)["reverse"])
        print(f"    beta {beta:5g} lambda* {lam:4.2f} R2 {r2(y, design(f, c) @ coef):.3f}: TAI / line random {g_t['random']:4.1f} / {g_p['random']:4.1f}, "
              f"same_object {g_t['same_object']:4.1f} / {g_p['same_object']:4.1f}, reverse {g_t['reverse']:4.1f} / {g_p['reverse']:4.1f} "
              f"(TAI minus line {g_t['reverse'] - g_p['reverse']:+.1f} [{lo:+.1f}, {hi:+.1f}]) | AUROC own against reverse: TAI {au[0]:.3f}, "
              f"its line {au[1]:.3f}, what the line misses {au[2]:.3f}")

print("\n=== 3. Is the TAI baseline tuned fairly? Reverse gain at 5 points")
print("   development (in sample for both sides): TAI at five strengths against the line's members")
choice = {}
for tag in PAPER:
    st = dev[tag]
    tai = {round(PAPER[tag] * s, 4): st.gains({k: -v for k, v in dev_tai[tag][s].items()})["reverse"] for s in SCALES}
    fam = {lam: st.gains(st.lam(lam))["reverse"] for lam in GRID}
    choice[tag] = max(GRID, key=fam.get)
    assert max(tai, key=tai.get) == CHOSEN5[tag] or tai[CHOSEN5[tag]] == max(tai.values()), f"{tag}: sweep choice differs"
    print(f"  {tag:22s} TAI " + ", ".join(f"{b:g}: {v:.1f}" for b, v in tai.items()) + f" | line: lambda 0 {fam[0.0]:.1f}, 1 {fam[1.0]:.1f}, "
          f"FLIP alone {fam[math.inf]:.1f}, best {choice[tag]:g} {fam[choice[tag]]:.1f}")
print("   Charades-Ego (new data; strength and lambda both chosen on development; thresholds matched at 5 points on Charades-Ego)")
for tag in PAPER:
    st = ego[tag]
    tai = {k: -v for k, v in ego_tai[tag][CHOSEN5[tag]].items()}
    g_t, rows = st.gains(tai), []
    for name, lam in (("plain yes/no", 0.0), ("FLIP alone", math.inf), (f"development's best lambda {choice[tag]:g}", choice[tag])):
        s = st.lam(lam)
        g = st.gains(s)
        d = {n: st.boot(lambda ks, s=s, n=n: st.gains(s, ks)[n] - st.gains(tai, ks)[n]) for n in ("reverse", "macro")}
        rows.append(f"{name}: reverse {g['reverse']:.1f} (minus TAI {g['reverse'] - g_t['reverse']:+.1f} [{d['reverse'][0]:+.1f}, {d['reverse'][1]:+.1f}]), "
                    f"macro {g['macro']:.1f} (minus TAI {g['macro'] - g_t['macro']:+.1f} [{d['macro'][0]:+.1f}, {d['macro'][1]:+.1f}])")
    print(f"  {tag:22s} TAI at {CHOSEN5[tag]:g}: random {g_t['random']:.1f}, same_object {g_t['same_object']:.1f}, reverse {g_t['reverse']:.1f}, macro {g_t['macro']:.1f}")
    for r in rows:
        print(f"      {r}")

print("\n=== 4. How far does steering strength buy contrast weight? lambda* = b/a by strength (development fits)")
for tag in PAPER:
    parts = []
    for s in SCALES:
        coef = dev_fit(tag, round(PAPER[tag] * s, 4))
        y, f, c = arrays(dev[tag], dev_tai[tag][s])
        parts.append(f"{round(PAPER[tag] * s, 4):g}: {coef[2] / coef[1]:.2f} (a {coef[1]:.2f}, R2 {r2(y, design(f, c) @ coef):.3f})")
    print(f"  {tag:22s} " + ", ".join(parts))
