import json
import os
from collections import defaultdict
from pathlib import Path
import numpy as np
R = Path(os.environ["TR_DATA"], "pilot_outputs/2026-11-14/runs")
def rows(p):
    out = {}
    for l in open(p, encoding="utf-8"):
        if l.strip():
            out.update(json.loads(l))
    return out
m = lambda r: r["logit_yes"] - r["logit_no"]
print("base development yes/no against ArrowGEV's, by the machine type that wrote the row")
o = json.load(open("origin_charades-vneg-yesno-fwd.json"))
b = rows(R / "Qwen2.5-VL-7B-Instruct/charades-vneg-yesno-fwd.jsonl")
a = {**rows(R / "ArrowGEV-7B/charades-vneg-own-yesno.jsonl"), **rows(R / "ArrowGEV-7B/charades-vneg-reverse-yesno.jsonl")}
g = defaultdict(list)
for k in b:
    g[o[k][:3]].append(k)
for d, ks in sorted(g.items()):
    x, y = np.array([m(b[k]) for k in ks]), np.array([m(a[k]) for k in ks])
    print(f"  driver {d}: n {len(ks)}, same choice {100 * np.mean((x >= 0) == (y >= 0)):.1f}%, correlation {np.corrcoef(x, y)[0, 1]:.4f}, mean |difference| {np.mean(np.abs(x - y)):.3f}, mean difference {np.mean(x - y):+.3f}")
print("Qwen3-VL TAI at 1.6 against TAI at 0.8 on the same held-out items")
o = json.load(open("origin_charades-heldout-tai-yesno-b1.6.json"))
t16, t08 = rows(R / "Qwen3-VL-8B-Instruct/charades-heldout-tai-yesno-b1.6.jsonl"), rows(R / "Qwen3-VL-8B-Instruct/charades-heldout-tai-yesno.jsonl")
g = defaultdict(list)
for k in t16:
    g[o[k][:3]].append(k)
for d, ks in sorted(g.items()):
    x, y = np.array([m(t16[k]) for k in ks]), np.array([m(t08[k]) for k in ks])
    tr = np.array([t16[k]["tai_tau_rel"] / t08[k]["tai_tau_rel"] for k in ks])
    print(f"  driver {d}: n {len(ks)}, correlation {np.corrcoef(x, y)[0, 1]:.4f}, same choice {100 * np.mean((x >= 0) == (y >= 0)):.1f}%, tau_rel ratio to the 0.8 run min {tr.min():.6f} max {tr.max():.6f}")
print("Qwen3-VL short prompt, held-out: declined by kind, by machine type")
o = json.load(open("origin_charades-heldout-shortprompt.json"))
s = rows(R / "Qwen3-VL-8B-Instruct/charades-heldout-shortprompt.jsonl")
g = defaultdict(lambda: defaultdict(list))
for k, r in s.items():
    g[o[k][:3]][r["difficulty"]].append(r["output"].strip().lower().startswith("not present"))
for d in sorted(g):
    print(f"  driver {d}: " + ", ".join(f"{kind} {100 * np.mean(v):.1f}% of {len(v)}" for kind, v in sorted(g[d].items())))
