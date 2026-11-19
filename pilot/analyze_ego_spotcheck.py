import csv
import json
import math
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "gpu"))  # decline_rule.py
from decline_rule import DECLINED, classify  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
key_path, answers_path, runs = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
MODELS = ("ArrowGEV-7B", "Time-R1-7B", "RA-RFT-Qwen2.5-VL-7B", "Qwen3-VL-8B-Instruct")


def wilson(k, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


key = json.loads(key_path.read_text(encoding="utf-8"))
answers = {r["item"]: r for r in csv.DictReader(open(answers_path, encoding="utf-8"))}
assert set(answers) == {x["item"] for x in key}, f"answers cover {len(answers)} of {len(key)} items"
assert all(r["answer"] in ("yes", "no", "cant_tell") for r in answers.values()), Counter(r["answer"] for r in answers.values())

summary = {"by_group": {}}
for g in ("reverse", "pos", "random"):
    items = [x for x in key if x["group"] == g]
    c = Counter(answers[x["item"]]["answer"] for x in items)
    summary["by_group"][g] = dict(c) | {"n": len(items)}
    print(f"{g:8s} n {len(items):2d}: yes {c['yes']:2d}, no {c['no']:2d}, can't tell {c['cant_tell']:2d}")
rev = [x for x in key if x["group"] == "reverse"]
decided = [x for x in rev if answers[x["item"]]["answer"] in ("yes", "no")]
k_yes = sum(answers[x["item"]]["answer"] == "yes" for x in decided)
lo, hi = wilson(k_yes, len(decided))
summary["R"] = {"yes": k_yes, "decided": len(decided), "share": k_yes / len(decided), "wilson": [lo, hi]}
print(f"\nR, reverse items where the viewer saw the queried action: {k_yes} of {len(decided)} = {100 * k_yes / len(decided):.1f}% "
      f"(Wilson {100 * lo:.1f} to {100 * hi:.1f}%)")
own = summary["by_group"]["pos"]
print(f"own-video controls answered yes: {own.get('yes', 0)} of {own['n']}")


def rate(rows, kind):
    ks = [k for k, v in rows.items() if v["difficulty"] == kind]
    return 100 * sum(classify(rows[k]["output"])[0] in DECLINED for k in ks) / len(ks)


print(f"\ncorrected gap per model (fixed rule R1): random declines - reverse declines / (1 - u), u = {100 * hi:.1f}%")
passing = 0
summary["models"] = {}
for m in MODELS:
    with open(runs / m / "ego-charades.jsonl", encoding="utf-8") as f:
        rows = {k: v for l in f if l.strip() for k, v in json.loads(l).items()}
    r_rand, r_rev = rate(rows, "random"), rate(rows, "reverse")
    corrected = r_rand - r_rev / (1 - hi)
    passing += corrected >= 10
    summary["models"][m] = {"random": r_rand, "reverse": r_rev, "gap": r_rand - r_rev, "corrected_gap": corrected}
    print(f"  {m:22s} random {r_rand:5.1f}  reverse {r_rev:5.1f}  gap {r_rand - r_rev:+5.1f}  corrected {corrected:+5.1f}")
summary["finding_survives"] = passing >= 3
summary["absolute_rates_quotable"] = k_yes / len(decided) <= 0.10
print(f"\nstatement fixed before the viewing (corrected gap >= 10 for >= 3 of 4 models): "
      f"{'SURVIVES' if passing >= 3 else 'DOES NOT SURVIVE'} ({passing} of 4)")
print(f"absolute Charades-Ego rates quotable (R <= 10%): {'yes' if summary['absolute_rates_quotable'] else 'no'}")
out = answers_path.with_name("ego_spotcheck_summary.json")
out.write_text(json.dumps(summary, indent=1), encoding="utf-8")
print(f"wrote {out}")
