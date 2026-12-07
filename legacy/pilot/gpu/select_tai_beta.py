import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))  # decline_rule.py sits next to this file
from decline_rule import DECLINED, classify  # noqa: E402

grounding, out = Path(sys.argv[1]), Path(sys.argv[2])
paper_beta = float(sys.argv[3])
runs = {float(b): Path(p) for b, p in (a.split("=", 1) for a in sys.argv[4:])}  # beta=rows.jsonl
BUDGET = 5.0


def read(path):
    rows = {}
    with open(path, encoding="utf-8") as f:
        for l in f:
            if l.strip():
                (k, v), = json.loads(l).items()
                rows[k] = v
    return rows


def best_gain(pairs, score, declined, budget):  # as analyze_contrast.py and analyze_tai.py
    own = sorted((score[o] for o, _ in pairs if not declined[o]), reverse=True)
    allowed = int(budget / 100 * len(pairs) + 1e-9)
    t = own[allowed] if allowed < len(own) else float("-inf")
    return 100 * sum(1 for _, r in pairs if not declined[r] and score[r] > t) / len(pairs), t


g = read(grounding)
gains = {}
keys = None
for beta, path in sorted(runs.items()):
    rows = read(path)
    assert keys is None or set(rows) == keys, f"beta {beta}: its rows cover other items"
    keys = set(rows)
    assert len(rows) == 900 and all(math.isfinite(v["logit_yes"] - v["logit_no"]) for v in rows.values()), f"beta {beta}: bad rows"
    assert {v["tai_beta"] for v in rows.values()} == {beta}, f"{path} was not run with beta {beta}"
    pairs = sorted((r.split(":")[0] + ":0", r) for r in rows if not r.endswith(":0"))
    assert len(pairs) == 450 and all(o in rows for o, _ in pairs), f"beta {beta}: own and reverse keys do not pair up"
    declined = {k: classify(g[k]["output"])[0] in DECLINED for k in rows}
    gains[beta] = best_gain(pairs, {k: -(v["logit_yes"] - v["logit_no"]) for k, v in rows.items()}, declined, BUDGET)[0]
assert paper_beta in gains, f"the sweep must include the paper's beta {paper_beta}"
top = max(gains.values())
tied = [b for b, v in gains.items() if v == top]
# Rule fixed in the log on 2026-11-09: the largest development gain at 5 points of own-video cost; ties go to the
# paper's value, then to the value closest to it on a log scale.
chosen = paper_beta if paper_beta in tied else min(tied, key=lambda b: abs(math.log(b / paper_beta)))
out.write_text(json.dumps({"chosen_beta": chosen, "development_gain_at_5": {str(b): v for b, v in gains.items()},
                           "paper_beta": paper_beta, "rule": "largest development gain at 5 points of own-video cost; "
                           "ties to the paper's value, then the closest on a log scale"}, indent=1))
print(f"development gains at 5 points: {gains}; chosen beta {chosen}")
