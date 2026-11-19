import json
import os
import sys
from collections import Counter, defaultdict

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "gpu"))
from decline_rule import ANSWER_RE, DECLINED, SPAN_RE, THINK_RE, classify  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
R = os.environ["TR_DATA"] + "/pilot_outputs/2026-11-11/runs/"
TAGS = ("ArrowGEV-7B", "Time-R1-7B", "RA-RFT-Qwen2.5-VL-7B", "Qwen3-VL-8B-Instruct")
EXAMPLE = "12.54 to 17.83"  # the span RA-RFT's prompt shows as its example


def read(p):
    return {k: v for l in open(p, encoding="utf-8") if l.strip() for k, v in json.loads(l).items()}


def m(r):
    return r["logit_yes"] - r["logit_no"]


def design(f, r):
    return np.column_stack([np.ones(len(f)), f, f - r])


print("=== 2. coefficients fitted on development, tested on held-out (chosen strength)")
for t in TAGS:
    beta = json.load(open(R + t + "/tai-beta-choice.json"))["chosen_beta"]
    yn = {**read(R + t + "/charades-vneg-own-yesno.jsonl"), **read(R + t + "/charades-vneg-reverse-yesno.jsonl")}
    fl, a = read(R + t + "/charades-vneg-cx-flip.jsonl"), read(R + t + f"/charades-vneg-tai-yesno-b{beta:g}.jsonl")
    ks = sorted(a)
    c, *_ = np.linalg.lstsq(design(np.array([m(yn[k]) for k in ks]), np.array([m(fl[k]) for k in ks])),
                            np.array([m(a[k]) for k in ks]), rcond=None)
    fw = {**read(R + t + "/charades-heldout-yesno.jsonl"), **read(R + t + "/charades-heldout-other-yesno.jsonl")}
    bw = {**read(R + t + "/charades-heldout-yesno-bwd.jsonl"), **read(R + t + "/charades-heldout-other-yesno-bwd.jsonl")}
    ah = {**read(R + t + "/charades-heldout-tai-yesno.jsonl"), **read(R + t + "/charades-heldout-other-tai-yesno.jsonl")}
    hk = sorted(ah)
    y = np.array([m(ah[k]) for k in hk])
    pred = design(np.array([m(fw[k]) for k in hk]), np.array([m(bw[k]) for k in hk])) @ c
    r2 = 1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    same_side = np.mean((y >= 0) == (pred >= 0))
    print(f"{t:22s} beta {beta:<5g} development fit a {c[1]:+.2f} b {c[2]:+.2f}; held-out R2 {r2:.3f} on {len(hk)} items; "
          f"same yes/no as TAI on {100 * same_side:.1f}%; rank correlation {np.corrcoef(np.argsort(np.argsort(y)), np.argsort(np.argsort(pred)))[0, 1]:.3f}")

print()
print("=== 3. TAI inside the grounder (TAI-B): how many answers change at all")
for t in TAGS:
    g, gt = read(R + t + "/charades-heldout.jsonl"), read(R + t + "/charades-heldout-tai.jsonl")
    same_text = sum(g[k]["output"] == gt[k]["output"] for k in g)
    cg = {k: classify(g[k]["output"])[0] in DECLINED for k in g}
    ct = {k: classify(gt[k]["output"])[0] in DECLINED for k in g}
    flips = Counter((g[k]["difficulty"], "answer->decline" if ct[k] else "decline->answer") for k in g if cg[k] != ct[k])
    print(f"{t:22s} identical text on {same_text} of {len(g)} ({100 * same_text / len(g):.1f}%); decision changed on "
          f"{sum(flips.values())}: {dict(sorted(flips.items()))}")

print()
print("=== 4. answers that copy the prompt's example span, and spans outside the video (plain held-out grounding runs)")
for t in TAGS:
    g = read(R + t + "/charades-heldout.jsonl")
    n, copied, outside, zero, answered = Counter(), Counter(), Counter(), Counter(), Counter()
    for k, v in g.items():
        d = v["difficulty"]
        n[d] += 1
        call, span = classify(v["output"])
        if call in DECLINED or span is None:
            continue
        answered[d] += 1
        ans = ANSWER_RE.search(THINK_RE.sub("", v["output"])).group(1)
        copied[d] += EXAMPLE in ans
        outside[d] += max(span) > v["duration"] + 0.5
        zero[d] += span[1] <= span[0]
    print(t)
    for d in ("pos", "random", "same_object", "reverse"):
        print(f"   {d:12s} answered {answered[d]:4d} of {n[d]:4d}; copied the example {copied[d]:3d} ({100 * copied[d] / max(answered[d], 1):4.1f}% of answers); "
              f"span past the video's end {outside[d]:3d} ({100 * outside[d] / max(answered[d], 1):4.1f}%); empty or backwards span {zero[d]:3d}")
