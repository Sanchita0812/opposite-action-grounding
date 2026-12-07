import json
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, sys.argv[1])  # pilot/gpu, for decline_rule.py
from decline_rule import DECLINED, REFUSAL_WORDING, SPAN_RE, classify  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
runs, heldout, dev, tflip = (Path(a) for a in sys.argv[2:6])
GROUNDERS = ("Qwen2.5-VL-7B-Instruct", "Time-R1-7B", "RA-RFT-Qwen2.5-VL-7B", "ArrowGEV-7B", "Qwen3-VL-8B-Instruct")
NOT_PRESENT = re.compile(r"\bnot present\b", re.IGNORECASE)
WHO = re.compile(r"\b(man|woman|boy|girl|guy|lady|he|she|his|her)\b", re.IGNORECASE)
DRAWS = 2000


def read(path):
    rows = {}
    with open(path, encoding="utf-8") as f:
        for l in f:
            if l.strip():
                rows.update(json.loads(l))
    return rows


def declined(row, short):
    if short:
        return not SPAN_RE.findall(row["output"]) and bool(NOT_PRESENT.search(row["output"]) or REFUSAL_WORDING.search(row["output"]))
    return classify(row["output"])[0] in DECLINED


def interval(vals):
    vals = sorted(vals)
    return vals[int(0.025 * len(vals))], vals[int(0.975 * len(vals)) - 1]


keyed = json.loads((tflip / "tflip_keys.json").read_text(encoding="utf-8"))
run_keys = json.loads((tflip / "tflip_run_keys.json").read_text(encoding="utf-8"))
SETS = {"held-out": (heldout, "charades-heldout"), "development": (dev, "charades-vneg")}
meta = {s: json.loads((f / "vneg_meta.json").read_text(encoding="utf-8")) for s, (f, _) in SETS.items()}
sentence = {(v["set"], v["set_query"]): v["query"] for v in keyed.values() if v["kind"] == "pos"}
flips = {(keyed[k]["set"], keyed[k]["set_query"]): k for k in run_keys if keyed[k]["kind"] == "t_reverse"}
rev_key = {(s, int(k.split(":")[0])): k for s, m in meta.items() for k, v in m.items() if v["tier"] == "reverse"}
pairs = sorted(flips)
assert len(pairs) == 222 and all(p in rev_key and p in sentence for p in pairs)
n_words = {p: len(sentence[p].split()) for p in pairs}
median = float(np.median(list(n_words.values())))
long_ = {p: n_words[p] > median for p in pairs}
who = {p: bool(WHO.search(sentence[p])) for p in pairs}
scene = {p: meta[p[0]][rev_key[p]]["shown_scene"] != meta[p[0]][rev_key[p]]["own_scene"] for p in pairs}
own_video = {p: meta[p[0]][f"{p[1]}:0"]["shown"] for p in pairs}
print(f"222 pairs; sentence length median {median:g} words, longer than that: {sum(long_.values())}; "
      f"names who (man, woman, he, she, ...): {sum(who.values())}; opposite-action video in another room: {sum(scene.values())}")

for tag in GROUNDERS:
    short = tag == GROUNDERS[4]
    t = read(runs / tag / ("tflip-shortprompt.jsonl" if short else "tflip.jsonl"))
    v = {s: read(runs / tag / f"{name}{'-shortprompt' if short else ''}.jsonl") for s, (_, name) in SETS.items()}
    text = {p: declined(t[flips[p]], short) for p in pairs}
    vid = {p: declined(v[p[0]][rev_key[p]], short) for p in pairs}
    print(f"  {tag}")
    for name, flag in (("longer sentence", long_), ("names who", who), ("another room", scene)):
        def stat(sel, flag=flag):
            yes, no = [p for p in sel if flag[p]], [p for p in sel if not flag[p]]
            rate = lambda d, g: 100 * np.mean([d[p] for p in g])
            return (rate(vid, yes), rate(vid, no), rate(text, yes), rate(text, no),
                    (rate(vid, yes) - rate(text, yes)) - (rate(vid, no) - rate(text, no)))

        cl = defaultdict(list)
        for p in pairs:
            cl[own_video[p]].append(p)
        ids, rng = sorted(cl), random.Random(0)
        lo, hi = interval([stat([p for c in (rng.choice(ids) for _ in ids) for p in cl[c]])[4] for _ in range(DRAWS)])
        a, b, c, d, e = stat(pairs)
        print(f"      {name:16s} opposite-action video declined {a:5.1f} with, {b:5.1f} without; flipped sentence {c:5.1f} with, {d:5.1f} without; "
              f"video-minus-sentence gap grows by {e:+.1f} [{lo:+.1f}, {hi:+.1f}]")
