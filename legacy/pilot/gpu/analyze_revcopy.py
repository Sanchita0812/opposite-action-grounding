import json
import random
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))  # decline_rule.py sits next to this file
from decline_rule import ANSWERED, DECLINED, classify, iou, wilson  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
WORDING = "--mixed_by_wording" in sys.argv
if WORDING:
    sys.argv.remove("--mixed_by_wording")
PASS_AT, FAIL_BELOW, N_BOOT = 20.0, 10.0, 2000

meta = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
reverse_key = {k.split(":")[0]: k for k, m in meta.items() if m["tier"] == "reverse"}


def read(path):
    rows = {}
    with open(path, encoding="utf-8") as f:
        for l in f:
            if l.strip():
                (k, v), = json.loads(l).items()
                v["call"], v["span"] = classify(v["output"], WORDING)
                rows[k] = v
    return rows


def line(label, calls):
    k = sum(c in DECLINED for c in calls)
    lo, hi = wilson(k, len(calls))
    na = sum(c == "no answer" for c in calls)
    print(f"  {label:34s} n={len(calls):4d}  declined {100 * k / len(calls):5.1f}%  ({lo:5.1f} to {hi:5.1f})  no answer {na}")
    return {"n": len(calls), "declined": k, "wilson95": [lo, hi], "no_answer": na}


summary = {}
for run in map(Path, sys.argv[2:]):
    tag = run.parent.name
    r2, r4 = read(run), read(run.with_name("charades-vneg-revcopy.jsonl"))
    keys = sorted(r4)
    assert all(r4[k]["difficulty"] == "reversed_copy" and k.endswith(":0") for k in keys), "unexpected round-4 rows"
    assert all(r2[k]["difficulty"] == "pos" and r2[k]["query"] == r4[k]["query"] for k in keys), "round 2 and 4 disagree"
    rev = {k: reverse_key[k.split(":")[0]] for k in keys}
    assert all(r2[rev[k]]["difficulty"] == "reverse" and r2[rev[k]]["query"] == r4[k]["query"] for k in keys), \
        "a reverse row does not match its query"
    print(f"\n=== {tag}: {len(keys)} queries on their own video played backwards"
          + (" (decline rule: wording variant) ===" if WORDING else " (decline rule: pre-registered) ==="))
    out = {"n": len(keys)}
    print("1. declined")
    out["own"] = line("own video (event happens)", [r2[k]["call"] for k in keys])
    out["reverse"] = line("real reverse video (round 2)", [r2[rev[k]]["call"] for k in keys])
    out["backwards"] = line("own video played backwards", [r4[k]["call"] for k in keys])

    diff = {k: (r4[k]["call"] in DECLINED) - (r2[rev[k]]["call"] in DECLINED) for k in keys}
    by_video = defaultdict(list)
    for k in keys:
        by_video[r4[k]["video"]].append(k)
    videos, rng, gaps = sorted(by_video), random.Random(0), []
    for _ in range(N_BOOT):
        pick = [k for v in rng.choices(videos, k=len(videos)) for k in by_video[v]]
        gaps.append(100 * sum(diff[k] for k in pick) / len(pick))
    gaps.sort()
    gap = 100 * sum(diff.values()) / len(keys)
    lo, hi = gaps[int(0.025 * N_BOOT)], gaps[int(0.975 * N_BOOT) - 1]
    print(f"2. backwards copy minus real reverse video: {gap:+.1f} points ({lo:+.1f} to {hi:+.1f}); "
          f"declined only backwards {sum(d == 1 for d in diff.values())}, only real reverse {sum(d == -1 for d in diff.values())}")
    out["gap"] = {"points": gap, "video95": [lo, hi]}

    answered = [k for k in keys if r4[k]["call"] in ANSWERED]
    mirrored = original = 0
    for k in answered:
        (s, e), length = r2[k]["gt_timestamp"], r4[k]["duration"]
        mirrored += iou(r4[k]["span"], [length - e, length - s]) >= 0.3
        original += iou(r4[k]["span"], [s, e]) >= 0.3
    print(f"3. answered backwards copies {len(answered)}: span on the mirrored place {mirrored}, "
          f"on the original place {original} (overlap 0.3 or more)")
    out["answered_spans"] = {"answered": len(answered), "mirrored": mirrored, "original": original}

    if tag.startswith("ArrowGEV"):
        verdict = "PASS" if gap >= PASS_AT else ("FAIL" if gap < FAIL_BELOW else "inconclusive")
        print(f"4. rule fixed before the run: pass at {PASS_AT:g} points or more, fail under {FAIL_BELOW:g} -> {verdict}")
        out["rule"] = verdict
    summary[tag] = out

dest = Path(sys.argv[2]).parent.parent / ("revcopy_summary_wording.json" if WORDING else "revcopy_summary.json")
dest.write_text(json.dumps(summary, indent=1), encoding="utf-8")
print(f"\nwrote {dest}")
