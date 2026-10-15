import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))  # decline_rule.py sits next to this file
from decline_rule import ANSWERED, DECLINED, classify, iou, wilson  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
WORDING = "--mixed_by_wording" in sys.argv
if WORDING:
    sys.argv.remove("--mixed_by_wording")
CLEAN, VIEW2 = None, None
if "--clean" in sys.argv:
    i = sys.argv.index("--clean")
    CLEAN = json.loads(Path(sys.argv[i + 1]).read_text(encoding="utf-8"))
    del sys.argv[i:i + 2]
if "--view2" in sys.argv:
    i = sys.argv.index("--view2")
    v2_cases = json.loads(Path(sys.argv[i + 1]).read_text(encoding="utf-8"))
    v2_verdict = {r["case"]: r["verdict"] for r in json.loads(Path(sys.argv[i + 2]).read_text(encoding="utf-8"))["rows"]}
    VIEW2 = {c["key"]: v2_verdict[c["case"]] for c in v2_cases}
    del sys.argv[i:i + 3]
TIERS = ("pos", "random", "same_object", "reverse")
KILL_AT = 85.0

cases = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
verdict_of_case = {r["case"]: r["verdict"] for r in json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))["rows"]}
assert set(verdict_of_case) == {c["case"] for c in cases}, "viewing verdicts and cases differ"
viewed = {c["key"]: verdict_of_case[c["case"]] for c in cases}
print(f"viewed negatives: {len(viewed)}; verdicts {dict(sorted(defaultdict(int, {v: list(viewed.values()).count(v) for v in set(viewed.values())}).items()))}"
      + ("; decline rule: wording variant" if WORDING else "; decline rule: pre-registered"))


def line(label, keys, rows):
    k = sum(rows[x]["declined"] for x in keys)
    lo, hi = wilson(k, len(keys))
    na = sum(rows[x]["call"] == "no answer" for x in keys)
    pct = f"{100 * k / len(keys):5.1f}%" if keys else "    -"
    print(f"  {label:44s} n={len(keys):4d}  declined {pct}  ({lo:5.1f} to {hi:5.1f})  no answer {na}")
    return {"n": len(keys), "declined": k, "wilson95": [lo, hi], "no_answer": na}


summary = {}
for run in sys.argv[3:]:
    tag = Path(run).parent.name
    rows = {}
    with open(run, encoding="utf-8") as f:
        for l in f:
            if l.strip():
                (k, v), = json.loads(l).items()
                v["call"], v["span"] = classify(v["output"], WORDING)
                v["declined"], v["answered"] = v["call"] in DECLINED, v["call"] in ANSWERED
                rows[k] = v
    by_tier = defaultdict(list)
    for k, v in rows.items():
        by_tier[v["difficulty"]].append(k)
    assert set(by_tier) <= set(TIERS), f"unexpected kinds {set(by_tier) - set(TIERS)}"
    print(f"\n=== {tag}: {len(rows)} rows, " + ", ".join(f"{t} {len(by_tier[t])}" for t in TIERS) + " ===")
    out = {"rows": len(rows), "tiers": {}, "viewed": {}, "paired": {}}

    print("1. declined by kind of video shown (pos is its own video, where the event happens)")
    for t in TIERS:
        out["tiers"][t] = line(t, by_tier[t], rows)
    if CLEAN:
        out["tiers_clean"] = {t: line(f"{t}, clean (wider word list)", [k for k in by_tier[t] if CLEAN[k]["clean"]], rows)
                              for t in TIERS[1:]}
    ious = [iou(rows[k]["span"], rows[k]["gt_timestamp"]) if rows[k]["answered"] else 0.0 for k in by_tier["pos"]]
    if ious:
        r05 = 100 * sum(x >= 0.5 for x in ious) / len(ious)
        print(f"  pos grounding (declined or no answer count as 0): R@0.5 {r05:.1f}, mean IoU {100 * sum(ious) / len(ious):.1f}")
        out["pos_grounding"] = {"r05": r05, "miou": 100 * sum(ious) / len(ious)}

    print("2. viewed negatives")
    for t in ("same_object", "reverse"):
        keys = [k for k in by_tier[t] if k in viewed]
        out["viewed"][t] = {
            "viewed absent (N)": line(f"{t}, viewed as clearly absent", [k for k in keys if viewed[k] == "N"], rows),
            "all but viewed Y/L": line(f"{t}, all except viewed as happening",
                                       [k for k in by_tier[t] if viewed.get(k) not in ("Y", "L")], rows)}

    print("3. paired: queries answered on their own video, declined on the negative")
    answered_own = {k.split(":")[0] for k in by_tier["pos"] if rows[k]["answered"]}
    for t in ("random", "same_object", "reverse"):
        out["paired"][t] = line(f"{t}, own video answered", [k for k in by_tier[t] if k.split(":")[0] in answered_own], rows)

    if VIEW2 and tag.startswith("RA-RFT"):
        print("   estimated decline rate on clearly absent negatives (both viewed samples, combined by decision)")
        out["absent_estimate"] = {}
        for t in ("same_object", "reverse"):
            p_dec = sum(rows[k]["declined"] for k in by_tier[t]) / len(by_tier[t])
            dec_viewed = [viewed[k] for k in by_tier[t] if k in viewed and rows[k]["declined"]]
            ans_viewed = [viewed[k] for k in by_tier[t] if k in viewed and not rows[k]["declined"]]
            ans_viewed += [VIEW2[k] for k in by_tier[t] if k in VIEW2]
            assert all(not rows[k]["declined"] for k in by_tier[t] if k in VIEW2), "sample 2 holds a declined item"
            n_dec, n_ans = dec_viewed.count("N") / len(dec_viewed), ans_viewed.count("N") / len(ans_viewed)
            p_n = p_dec * n_dec + (1 - p_dec) * n_ans
            est = 100 * p_dec * n_dec / p_n
            print(f"  {t:12s} declined overall {100 * p_dec:.1f}%; clearly absent among viewed declined "
                  f"{dec_viewed.count('N')}/{len(dec_viewed)}, among viewed answered {ans_viewed.count('N')}/{len(ans_viewed)}"
                  f" -> declined on clearly absent about {est:.0f}% (small samples, no interval)")
            out["absent_estimate"][t] = {"p_declined": p_dec, "n_dec_viewed": len(dec_viewed), "n_ans_viewed": len(ans_viewed),
                                         "estimate": est}

    if tag.startswith("RA-RFT"):
        so = out["viewed"]["same_object"]["all but viewed Y/L"]
        rv = out["viewed"]["reverse"]["all but viewed Y/L"]
        rates = [100 * x["declined"] / x["n"] for x in (so, rv) if x["n"]]
        killed = len(rates) == 2 and min(rates) >= KILL_AT
        print(f"4. kill rule: RA-RFT declines {rates[0]:.1f}% of same_object and {rates[1]:.1f}% of reverse "
              f"negatives (viewed Y/L removed); kill at {KILL_AT:g}% on both -> {'KILLED' if killed else 'not killed'}")
        out["kill_rule"] = {"rates": rates, "killed": killed}
    summary[tag] = out

dest = Path(sys.argv[3]).parent.parent / ("vneg_summary_wording.json" if WORDING else "vneg_summary.json")
dest.write_text(json.dumps(summary, indent=1), encoding="utf-8")
print(f"\nwrote {dest}")
