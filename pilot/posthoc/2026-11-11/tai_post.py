import json
import os
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
R = os.environ["TR_DATA"] + "/pilot_outputs/2026-11-11/runs/"
BETAS = {"ArrowGEV-7B": (0.35, 0.7, 1.4), "Time-R1-7B": (0.35, 0.7, 1.4), "RA-RFT-Qwen2.5-VL-7B": (0.35, 0.7, 1.4),
         "Qwen3-VL-8B-Instruct": (0.2, 0.4, 0.8)}


def read(p):
    return {k: v for l in open(p, encoding="utf-8") if l.strip() for k, v in json.loads(l).items()}


def m(r):
    return r["logit_yes"] - r["logit_no"]


def fit(y, X):
    A = np.column_stack([np.ones(len(y))] + X)
    c, *_ = np.linalg.lstsq(A, y, rcond=None)
    return c, 1 - ((y - A @ c) ** 2).sum() / ((y - y.mean()) ** 2).sum()


print("=== 1. development, three strengths: m_TAI ~ c + a*m_fwd + b*(m_fwd - m_bwd)")
for t, betas in BETAS.items():
    yn = {**read(R + t + "/charades-vneg-own-yesno.jsonl"), **read(R + t + "/charades-vneg-reverse-yesno.jsonl")}
    fl = read(R + t + "/charades-vneg-cx-flip.jsonl")
    for b in betas:
        a = read(R + t + f"/charades-vneg-tai-yesno-b{b:g}.jsonl")
        ks = [k for k in a if k in fl and k in yn]
        assert all(yn[k]["action"] == a[k]["action"] == fl[k]["action"] and yn[k]["shown"] == a[k]["shown"] for k in ks)
        f = np.array([m(yn[k]) for k in ks])
        r = np.array([m(fl[k]) for k in ks])
        y = np.array([m(a[k]) for k in ks])
        c, r2 = fit(y, [f, f - r])
        _, r21 = fit(y, [f])
        print(f"{t:22s} beta {b:<5g} n {len(ks)}  a {c[1]:+.2f}  b {c[2]:+.2f}  b/beta {c[2] / b:+.2f}  R2 {r2:.3f} "
              f"(plain margin alone {r21:.3f})  corr(m_fwd, m_bwd) {np.corrcoef(f, r)[0, 1]:.2f}")

print()
print("=== 1b. held-out, chosen strength, by video kind")
for t in BETAS:
    fw = {**read(R + t + "/charades-heldout-yesno.jsonl"), **read(R + t + "/charades-heldout-other-yesno.jsonl")}
    bw = {**read(R + t + "/charades-heldout-yesno-bwd.jsonl"), **read(R + t + "/charades-heldout-other-yesno-bwd.jsonl")}
    a = {**read(R + t + "/charades-heldout-tai-yesno.jsonl"), **read(R + t + "/charades-heldout-other-tai-yesno.jsonl")}
    ks = sorted(a)
    f = np.array([m(fw[k]) for k in ks])
    r = np.array([m(bw[k]) for k in ks])
    y = np.array([m(a[k]) for k in ks])
    c, r2 = fit(y, [f, f - r])
    _, r21 = fit(y, [f])
    tiers = np.array([a[k]["tier"] for k in ks])
    print(f"{t:22s} beta {a[ks[0]]['tai_beta']:<5g} n {len(ks)}  a {c[1]:+.2f}  b {c[2]:+.2f}  R2 {r2:.3f} (plain alone {r21:.3f})")
    for tier in sorted(set(tiers)):
        s = tiers == tier
        print(f"      {tier:14s} n {s.sum():4d}  mean m_fwd {f[s].mean():+.2f}  mean contrast (m_fwd - m_bwd) {(f[s] - r[s]).mean():+.2f}  "
              f"mean TAI shift (m_TAI - m_fwd) {(y[s] - f[s]).mean():+.2f}  corr(shift, contrast) {np.corrcoef(y[s] - f[s], f[s] - r[s])[0, 1]:+.2f}")
