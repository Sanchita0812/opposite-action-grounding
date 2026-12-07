import json
import sys
from collections import Counter
from pathlib import Path

cases, verdicts, key = (json.loads(Path(p).read_text(encoding="utf-8")) for p in sys.argv[1:4])
actions = {c["case"]: c["actions"] for c in cases}
seen = {r["case"]: r for r in verdicts["rows"]}
assert set(seen) == set(actions) == {k["case"] for k in key}, "cases, verdicts and key differ"

rows = []
for k in key:
    v = seen[k["case"]]
    named = {"1": actions[k["case"]][0], "2": actions[k["case"]][1]}.get(v["verdict"])
    labelled = k["opposite"] if k["tier"] == "reverse" else k["target"]  # A and reverse controls: the opposite
    if named == labelled:
        reading = "labelled action only"
    elif named == k["model_chose"]:
        reading = "model's choice only"
    else:
        reading = v["verdict"]  # both, neither or cannot tell
    rows.append({**k, "verdict": v["verdict"], "confidence": v["confidence"], "note": v["note"], "reading": reading})

summary = {}
for s, label in (("A", "A: reverse clip, labels say the opposite is inside, model chose the queried action"),
                 ("B", "B: own-video clip, labels say the queried action is inside, model chose the opposite"),
                 ("C", "C: controls, labels and model agree")):
    group = [r for r in rows if r["sample"] == s]
    c = Counter(r["reading"] for r in group)
    clear = sum(r["reading"] == "labelled action only" and r["confidence"] == "clear" for r in group)
    share = 100 * c["labelled action only"] / len(group)
    print(f"{label}\n  n={len(group)}: " + ", ".join(f"{k} {n}" for k, n in c.most_common())
          + f"\n  labelled action only {share:.0f}% ({clear} of them clear)")
    summary[s] = {"n": len(group), "readings": dict(c), "labelled_only_pct": share, "labelled_only_clear": clear}
    for r in sorted(group, key=lambda r: r["case"]):
        print(f"    case {r['case']:2d} {r['tier']:8s} {r['reading']:22s} | query {r['target']!r} | {r['note'][:90]}")

ab = {s: summary[s]["labelled_only_pct"] for s in ("A", "B")}
bad_controls = summary["C"]["n"] - summary["C"]["readings"].get("labelled action only", 0)
print("\nreading fixed before viewing:")
for s, pct in ab.items():
    print(f"  {s}: {pct:.0f}% labelled action only -> " + ("errors there are real" if pct >= 70
          else f"direction rates quoted with {100 - pct:.0f}% beside them"))
print(f"  controls not showing the labelled action alone: {bad_controls} of {summary['C']['n']} -> "
      + ("viewing cannot decide" if bad_controls >= 3 else "viewing usable"))
out = Path(sys.argv[2]).with_name("dircheck_view_scored.json")
out.write_text(json.dumps({"summary": summary, "rows": rows}, indent=1), encoding="utf-8")
print(f"wrote {out}")
