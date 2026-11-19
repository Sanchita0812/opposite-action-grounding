import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "gpu"))
from decline_rule import DECLINED, classify  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
R = os.environ["TR_DATA"] + "/pilot_outputs/2026-11-11/runs/"
TAGS = ("ArrowGEV-7B", "Time-R1-7B", "RA-RFT-Qwen2.5-VL-7B", "Qwen3-VL-8B-Instruct")
HOLDING = {"297:2", "299:2", "307:2", "314:2", "327:2", "349:2", "359:2", "377:2", "379:2", "389:2", "395:2", "396:2",
           "404:2", "445:2"}
LAMBDAS = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, float("inf"))


def read(p):
    return {k: v for l in open(p, encoding="utf-8") if l.strip() for k, v in json.loads(l).items()}


def m(r):
    return r["logit_yes"] - r["logit_no"]


def threshold(pairs, score, declined, budget=5.0):  # analyze_tai.py's best_gain: the development threshold at 5 points
    own = sorted((score[o] for o, _ in pairs if not declined[o]), reverse=True)
    allowed = int(budget / 100 * len(pairs) + 1e-9)
    return own[allowed] if allowed < len(own) else float("-inf")


print("decline score s = ABS + lambda * FLIP, ABS = -(yes - no) forwards, FLIP = (yes - no) backwards minus forwards")
print("threshold fixed on development at 5 points of own-video cost; held-out extra declines in points")
for t in TAGS:
    yn = {**read(R + t + "/charades-vneg-own-yesno.jsonl"), **read(R + t + "/charades-vneg-reverse-yesno.jsonl")}
    fl, gd = read(R + t + "/charades-vneg-cx-flip.jsonl"), read(R + t + "/charades-vneg.jsonl")
    dev_pairs = sorted((k.split(":")[0] + ":0", k) for k in fl if not k.endswith(":0"))
    dec_dev = {k: classify(gd[k]["output"])[0] in DECLINED for k in fl}
    fw = {**read(R + t + "/charades-heldout-yesno.jsonl"), **read(R + t + "/charades-heldout-other-yesno.jsonl")}
    bw = {**read(R + t + "/charades-heldout-yesno-bwd.jsonl"), **read(R + t + "/charades-heldout-other-yesno-bwd.jsonl")}
    g = read(R + t + "/charades-heldout.jsonl")
    dec = {k: classify(g[k]["output"])[0] in DECLINED for k in fw}
    kinds = {}
    for k, v in fw.items():
        if k not in HOLDING:
            kinds.setdefault(v["tier"], []).append(k)
    beta = json.load(open(R + t + "/tai-beta-choice.json"))["chosen_beta"]
    print(f"\n{t} (TAI's chosen strength {beta:g}; its fitted mix is in the earlier table)")
    print(f"   {'lambda':>8s} {'own (cost)':>11s} {'reverse':>8s} {'random':>7s} {'same_obj':>9s}")
    for lam in LAMBDAS:
        def score(f, r, lam=lam):
            return (r - f) if lam == float("inf") else -f + lam * (r - f)
        sd = {k: score(m(yn[k]), m(fl[k])) for k in fl}
        thr = threshold(dev_pairs, sd, dec_dev)
        sh = {k: score(m(fw[k]), m(bw[k])) for k in fw}
        extra = {tier: 100 * sum(1 for k in ks if not dec[k] and sh[k] > thr) / len(ks) for tier, ks in kinds.items()}
        label = "FLIP only" if lam == float("inf") else ("plain yes/no" if lam == 0 else f"{lam:g}")
        print(f"   {label:>12s} {extra['own_video']:7.1f} {extra['real_reverse']:8.1f} {extra['random']:7.1f} {extra['same_object']:9.1f}")
