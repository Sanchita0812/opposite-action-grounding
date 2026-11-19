import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, sys.argv[1])
from decline_rule import ANSWER_RE, CORRECTION_RE, DECLINED, THINK_RE, classify  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
runs, dev = Path(sys.argv[2]), Path(sys.argv[3])
meta = json.loads((dev / "vneg_meta.json").read_text(encoding="utf-8"))
KINDS = ("pos", "random", "same_object", "reverse")
DENY = re.compile(r"\b(no (segment|indication|evidence|visible|clear|action|part|scene|moment|instance|relevant)|not (shown|visible|present|"
                  r"relevant|depicted|seen|show|contain|appear|align|match|clear|performed|put|open|close|take|pick)|does not|doesn't|"
                  r"do not|never|there is no|there are no|cannot|can't|without|irrelevant|unrelated)\b", re.IGNORECASE)


def read(path):
    rows = {}
    with open(path, encoding="utf-8") as f:
        for l in f:
            if l.strip():
                rows.update(json.loads(l))
    return rows


def parts(text):
    think = " ".join(m for m in re.findall(r"<\s*think\b[^>]*>(.*?)<\s*/\s*think\s*>", text, flags=re.I | re.S))
    a = ANSWER_RE.search(THINK_RE.sub("", text))
    c = CORRECTION_RE.search(text)
    return think, (a.group(1).strip() if a else None), (c.group(1).strip() if c else None)


for tag in ("Qwen2.5-VL-7B-Instruct", "Time-R1-7B", "RA-RFT-Qwen2.5-VL-7B", "ArrowGEV-7B"):
    g = read(runs / tag / "charades-vneg.jsonl")
    print(f"=== {tag}")
    for kind in KINDS:
        ks = [k for k in g if meta[k]["tier"] == kind]
        n = len(ks)
        c = Counter()
        for k in ks:
            call = classify(g[k]["output"])[0]
            think, ans, cor = parts(g[k]["output"])
            if call in DECLINED:
                c["declined"] += 1
                c["declined, answer is the bare word NIL"] += ans is not None and ans.upper().strip(". ") == "NIL"
                c["declined, reasoning has no denial wording"] += not DENY.search(think + " " + (ans or "") + " " + (cor or ""))
                c["declined, answer is NIL and nothing anywhere denies the event"] += (
                    ans is not None and ans.upper().strip(". ") == "NIL" and not DENY.search(think + " " + (cor or "")))
            elif call == "answered":
                c["answered"] += 1
                c["answered, span is the prompt's example 12.54 to 17.83"] += bool(re.fullmatch(r"12\.54\s*to\s*17\.83", ans or ""))
                c["answered, correction is not NIL"] += cor is not None and cor.upper().strip(". ") != "NIL"
                c["answered, correction says not relevant"] += cor is not None and bool(re.search(r"not relevant|irrelevant|does not", cor, re.I))
                c["answered, reasoning denies the event"] += bool(re.search(
                    r"\b(no (segment|indication|evidence)|is not (shown|visible|present|relevant|depicted)|does not (show|contain|depict)|not relevant)\b", think, re.I))
        print(f"  {kind:11s} n {n}: " + "; ".join(f"{name} {v}" for name, v in c.items()))
g = read(runs / "Qwen2.5-VL-7B-Instruct" / "charades-vneg.jsonl")
rng = random.Random(3)
odd = [k for k in g if classify(g[k]["output"])[0] in DECLINED and not DENY.search(" ".join(x or "" for x in parts(g[k]["output"])))]
print(f"\nbase, declined with no denial wording anywhere: {len(odd)}; a sample in full")
for k in rng.sample(odd, min(6, len(odd))):
    print(f"  {k} ({meta[k]['tier']}) {g[k]['query']!r} gt {g[k]['gt_timestamp']}\n     {' '.join(g[k]['output'].split())[:700]}")
odd = [k for k in g if meta[k]["tier"] == "pos" and classify(g[k]["output"])[0] in DECLINED]
print(f"\nbase, own video declined: {len(odd)}; a sample in full")
for k in rng.sample(odd, 6):
    print(f"  {k} {g[k]['query']!r} gt {g[k]['gt_timestamp']}\n     {' '.join(g[k]['output'].split())[:700]}")
