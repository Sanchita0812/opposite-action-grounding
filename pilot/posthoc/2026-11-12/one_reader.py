import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

sys.path.insert(0, sys.argv[1])  # pilot/gpu, for decline_rule.py
from decline_rule import DECLINED, classify  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
runs = Path(sys.argv[2])
TUNES = ("ArrowGEV-7B", "Time-R1-7B", "RA-RFT-Qwen2.5-VL-7B")
HOLDING = {"297:2", "299:2", "307:2", "314:2", "327:2", "349:2", "359:2", "377:2", "379:2", "389:2", "395:2", "396:2",
           "404:2", "445:2"}  # D-030, held-out only
SETS = {"development": (("charades-vneg-own-yesno.jsonl", "charades-vneg-reverse-yesno.jsonl"), "charades-vneg.jsonl"),
        "held-out": (("charades-heldout-yesno.jsonl", "charades-heldout-other-yesno.jsonl"), "charades-heldout.jsonl"),
        "Charades-Ego": (("ego-yesno.jsonl", "ego-other-yesno.jsonl"), "ego-charades.jsonl")}


def read(path):
    with open(path, encoding="utf-8") as f:
        return {k: v for l in f if l.strip() for k, v in json.loads(l).items()}


for name, (yn_files, ground_file) in SETS.items():
    yes, dec, tier = {}, {}, None
    for tag in TUNES:
        yn = {k: v for f in yn_files for k, v in read(runs / tag / f).items() if not (name == "held-out" and k in HOLDING)}
        g = read(runs / tag / ground_file)
        yes[tag] = {k: v["logit_yes"] >= v["logit_no"] for k, v in yn.items()}
        dec[tag] = {k: classify(g[k]["output"])[0] in DECLINED for k in yn}
        tier = {k: v["tier"] for k, v in yn.items()}
    keys = sorted(tier)
    assert all(sorted(yes[t]) == keys for t in TUNES)
    print(f"=== {name}: {len(keys)} items with a yes/no row")
    for a, b in combinations(TUNES, 2):
        same_yes = 100 * np.mean([yes[a][k] == yes[b][k] for k in keys])
        same_dec = 100 * np.mean([dec[a][k] == dec[b][k] for k in keys])
        rev = [k for k in keys if tier[k] == "real_reverse"]
        same_dec_rev = 100 * np.mean([dec[a][k] == dec[b][k] for k in rev])
        print(f"  {a} and {b}: same yes/no on {same_yes:.1f}% of items; same answer-or-decline on {same_dec:.1f}% "
              f"({same_dec_rev:.1f}% of the {len(rev)} opposite-action videos)")
    for t in ("own_video", "real_reverse"):
        ks = [k for k in keys if tier[k] == t]
        print(f"  {t:12s} says yes: " + ", ".join(f"{tag} {100 * np.mean([yes[tag][k] for k in ks]):.1f}%" for tag in TUNES)
              + " | declines: " + ", ".join(f"{tag} {100 * np.mean([dec[tag][k] for k in ks]):.1f}%" for tag in TUNES))
    rev = [k for k in keys if tier[k] == "real_reverse"]
    all_no = [k for k in rev if not any(yes[tag][k] for tag in TUNES)]
    print(f"  opposite-action videos where all three say no to the yes/no: {len(all_no)}; of these, still answered with a span by "
          + ", ".join(f"{tag} {100 * np.mean([not dec[tag][k] for k in all_no]):.1f}%" for tag in TUNES))
