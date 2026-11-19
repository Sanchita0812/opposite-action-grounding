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


def read(p):
    return {k: v for l in open(p, encoding="utf-8") if l.strip() for k, v in json.loads(l).items()}


def m(r):
    return r["logit_yes"] - r["logit_no"]


def thr(own_keys, score, declined, budget):  # the threshold that adds at most `budget` points of own-video declines
    vals = sorted((score[k] for k in own_keys if not declined[k]), reverse=True)
    allowed = int(budget / 100 * len(own_keys) + 1e-9)
    return vals[allowed] if allowed < len(vals) else float("-inf")


print("exploratory, post hoc: thresholds on development own videos only; held-out extra declines in points")
print("ONE = one score on the line (ABS + lambda*FLIP) at 5 points; TWO = decline if ABS > t1 OR FLIP > t2, each at 2.5 points")
for t in TAGS:
    yn = {**read(R + t + "/charades-vneg-own-yesno.jsonl"), **read(R + t + "/charades-vneg-reverse-yesno.jsonl")}
    fl, gd = read(R + t + "/charades-vneg-cx-flip.jsonl"), read(R + t + "/charades-vneg.jsonl")
    dev_own = [k for k in fl if k.endswith(":0")]
    ddec = {k: classify(gd[k]["output"])[0] in DECLINED for k in fl}
    fw = {**read(R + t + "/charades-heldout-yesno.jsonl"), **read(R + t + "/charades-heldout-other-yesno.jsonl")}
    bw = {**read(R + t + "/charades-heldout-yesno-bwd.jsonl"), **read(R + t + "/charades-heldout-other-yesno-bwd.jsonl")}
    g = read(R + t + "/charades-heldout.jsonl")
    hdec = {k: classify(g[k]["output"])[0] in DECLINED for k in fw}
    kinds = {}
    for k, v in fw.items():
        if k not in HOLDING:
            kinds.setdefault(v["tier"], []).append(k)
    absd = {k: -m(yn[k]) for k in fl}
    flpd = {k: m(fl[k]) - m(yn[k]) for k in fl}
    absh = {k: -m(fw[k]) for k in fw}
    flph = {k: m(bw[k]) - m(fw[k]) for k in fw}

    def report(name, rule):
        e = {tier: 100 * sum(1 for k in ks if not hdec[k] and rule(k)) / len(ks) for tier, ks in kinds.items()}
        print(f"   {name:22s} own {e['own_video']:5.1f}  reverse {e['real_reverse']:+5.1f}  random {e['random']:+5.1f}  "
              f"same_obj {e['same_object']:+5.1f}")
    print(t)
    for lam in (0.0, 1.0, 4.0):
        sd = {k: absd[k] + lam * flpd[k] for k in fl}
        tt = thr(dev_own, sd, ddec, 5.0)
        report(f"ONE lambda {lam:g}", lambda k, lam=lam, tt=tt: absh[k] + lam * flph[k] > tt)
    tt = thr(dev_own, flpd, ddec, 5.0)
    report("ONE FLIP only", lambda k, tt=tt: flph[k] > tt)
    t1, t2 = thr(dev_own, absd, ddec, 2.5), thr(dev_own, flpd, ddec, 2.5)
    report("TWO, 2.5 + 2.5", lambda k: absh[k] > t1 or flph[k] > t2)
