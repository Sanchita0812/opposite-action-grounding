import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, sys.argv[1])
from decline_rule import DECLINED, REFUSAL_WORDING, SPAN_RE, classify  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
runs = Path(sys.argv[2])
GROUNDERS = ("Qwen2.5-VL-7B-Instruct", "Time-R1-7B", "RA-RFT-Qwen2.5-VL-7B", "ArrowGEV-7B", "Qwen3-VL-8B-Instruct")
HOLDING = {"297:2", "299:2", "307:2", "314:2", "327:2", "349:2", "359:2", "377:2", "379:2", "389:2", "395:2", "396:2",
           "404:2", "445:2"}
NOT_PRESENT = re.compile(r"\bnot present\b", re.IGNORECASE)
TIERS = ("pos", "random", "same_object", "reverse")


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


print("Post hoc: declined own / random / same_object / reverse by sentence length (6 words or fewer against more), all queries of each set")
for name, folder, drop in (("held-out", sys.argv[3], HOLDING), ("development", sys.argv[4], set())):
    meta = json.loads((Path(folder) / "vneg_meta.json").read_text(encoding="utf-8"))
    for tag in GROUNDERS:
        short = tag == GROUNDERS[4]
        stem = {"held-out": "charades-heldout", "development": "charades-vneg"}[name] + ("-shortprompt" if short else "")
        rows = {k: r for k, r in read(runs / tag / f"{stem}.jsonl").items() if k not in drop}
        words = {k.split(":")[0]: len(r["query"].split()) for k, r in rows.items() if meta[k]["tier"] == "pos"}
        out = []
        for long_ in (False, True):
            rates = []
            for tier in TIERS:
                sel = [declined(r, short) for k, r in rows.items() if meta[k]["tier"] == tier and (words[k.split(":")[0]] > 6) == long_]
                rates.append(f"{100 * np.mean(sel):5.1f}")
            n = sum((w > 6) == long_ for w in words.values())
            out.append(f"{'long ' if long_ else 'short'} (n {n}) " + " / ".join(rates))
        print(f"  {name:11s} {tag:24s} " + "   ".join(out))
