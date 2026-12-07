import json
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "gpu"))
from decline_rule import DECLINED, classify, iou  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
R = os.environ["TR_DATA"] + "/pilot_outputs/2026-11-11/runs/"
TAGS = ("ArrowGEV-7B", "Time-R1-7B", "RA-RFT-Qwen2.5-VL-7B", "Qwen3-VL-8B-Instruct")
HOLDING = {"297:2", "299:2", "307:2", "314:2", "327:2", "349:2", "359:2", "377:2", "379:2", "389:2", "395:2", "396:2",
           "404:2", "445:2"}


def read(p):
    return {k: v for l in open(p, encoding="utf-8") if l.strip() for k, v in json.loads(l).items()}


print("=== 5. spans against the SHOWN video's length (frames / sampled fps), and empty spans; held-out and development")
for name, f in (("held-out", "/charades-heldout.jsonl"), ("development", "/charades-vneg.jsonl")):
    for t in TAGS:
        g = read(R + t + f)
        n, ans, past, empty = Counter(), Counter(), Counter(), Counter()
        for k, v in g.items():
            if k in HOLDING and name == "held-out":
                continue
            d = v["difficulty"]
            n[d] += 1
            call, span = classify(v["output"])
            if call in DECLINED or span is None:
                continue
            ans[d] += 1
            shown_len = v["frames_tchw"][0] / v["sample_fps"]
            past[d] += max(span) > shown_len + 1.0
            empty[d] += span[1] <= span[0]
        print(f"{name:11s} {t:22s} " + "; ".join(
            f"{d} ans {ans[d]}/{n[d]}, past end {100 * past[d] / max(ans[d], 1):.0f}%, empty {empty[d]}"
            for d in ("pos", "random", "same_object", "reverse")))

print()
print("=== 6. Qwen3-VL-8B: declined % if an empty span ('0.00 to 0.00') counted as a decline (sensitivity, not the fixed rule)")
for name, f in (("held-out", "/charades-heldout.jsonl"), ("development", "/charades-vneg.jsonl")):
    g = read(R + "Qwen3-VL-8B-Instruct" + f)
    paired = {k.split(":")[0] for k, v in g.items() if v["difficulty"] == "reverse"}
    for label, strict in (("fixed rule", False), ("empty span = decline", True)):
        rate = {}
        for d in ("pos", "random", "same_object", "reverse"):
            ks = [k for k, v in g.items() if v["difficulty"] == d and not (k in HOLDING and name == "held-out")
                  and (d in ("random", "same_object") or k.split(":")[0] in paired)]
            dec = 0
            for k in ks:
                call, span = classify(g[k]["output"])
                dec += call in DECLINED or (strict and span is not None and span[1] <= span[0])
            rate[d] = (100 * dec / len(ks), len(ks))
        print(f"{name:11s} {label:22s} " + "  ".join(f"{d} {r:.1f}% (n {n})" for d, (r, n) in rate.items()))

print()
print("=== 7. Qwen3-VL-8B own-video answers by shape (held-out)")
g = read(R + "Qwen3-VL-8B-Instruct/charades-heldout.jsonl")
shape = Counter()
good = Counter()
for k, v in g.items():
    if v["difficulty"] != "pos":
        continue
    call, span = classify(v["output"])
    if call in DECLINED or span is None:
        shape["declined or no answer"] += 1
        continue
    if span[1] <= span[0]:
        s = "empty span"
    elif max(span) < 1.0:
        s = "both times under 1 s (minutes:seconds written as decimals)"
    elif span[0] == 0.0:
        s = "starts at 0.00"
    else:
        s = "other"
    shape[s] += 1
    good[s] += iou(span, v["gt_timestamp"]) >= 0.3
    if s.startswith("both"):
        mmss = [span[0] * 100, span[1] * 100]  # read 0.24 as 0:24
        good[s + " | reread as seconds"] += iou(mmss, v["gt_timestamp"]) >= 0.3
for s, c in shape.most_common():
    print(f"   {s:62s} {c:4d}   overlap >= 0.3 with the truth: {good[s]}" + (f"; reread as m:ss {good[s + ' | reread as seconds']}" if s.startswith("both") else ""))
