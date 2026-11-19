import json, sys
import os
from collections import defaultdict
from pathlib import Path
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "gpu"))
from decline_rule import classify, DECLINED
R = Path(os.environ["TR_DATA"], "pilot_outputs/2026-11-14/runs")
def rows(p):
    out = {}
    for l in open(p, encoding="utf-8"):
        if l.strip():
            out.update(json.loads(l))
    return out
o = json.load(open("origin_charades-heldout-shortprompt.json"))
s = rows(R / "Qwen3-VL-8B-Instruct/charades-heldout-shortprompt.jsonl")
others = {t: rows(R / t / "charades-heldout.jsonl") for t in ("Qwen3-VL-8B-Instruct", "RA-RFT-Qwen2.5-VL-7B", "ArrowGEV-7B", "Time-R1-7B")}
g = defaultdict(lambda: defaultdict(list))
for k, r in s.items():
    g[o[k][:3]][r["difficulty"]].append(k)
for d in sorted(g):
    print("rows the short-prompt run wrote on driver", d, "(first videos:", sorted({s[k]['shown'] for ks in g[d].values() for k in ks})[:3], "...)")
    for kind in ("pos", "same_object"):
        ks = g[d][kind]
        line = f"  {kind:11s} n {len(ks)}: short prompt declined {100 * np.mean([s[k]['output'].strip().lower().startswith('not present') for k in ks]):.1f}%"
        for t, rr in others.items():
            line += f"; {t.split('-')[0]} (earlier run, one machine) {100 * np.mean([classify(rr[k]['output'])[0] in DECLINED for k in ks]):.1f}%"
        print(line)
