import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))  # decline_rule.py sits next to this file
from decline_rule import ANSWERED, DECLINED, classify, wilson  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
PASS_AT, FAIL_AT = 50.0, 30.0


def read(path):
    rows = {}
    with open(path, encoding="utf-8") as f:
        for l in f:
            if l.strip():
                (k, v), = json.loads(l).items()
                rows[k] = v
    return rows


def both_right(keys, fwd, bwd):
    n = len(keys)
    k = sum(fwd[x]["says_target"] and not bwd[x]["says_target"] for x in keys)
    lo, hi = wilson(k, n)
    return k, n, 100 * k / n if n else float("nan"), lo, hi


summary = {}
for fwd_path in map(Path, sys.argv[1:]):
    tag = fwd_path.parent.name
    fwd, bwd = read(fwd_path), read(fwd_path.with_name(fwd_path.name.replace("-fwd.", "-bwd.")))
    r4 = read(fwd_path.with_name("charades-vneg-revcopy.jsonl"))
    clip_keys = set(read(fwd_path.with_name("charades-vneg-revcopy-dircheck-fwd.jsonl")))
    assert set(fwd) == set(bwd) == set(r4), f"{tag}: rounds 4 and 6 cover different queries"
    off = [k for k in fwd if fwd[k]["frames_tchw"] != r4[k]["frames_tchw"] or bwd[k]["frames_tchw"] != r4[k]["frames_tchw"]]
    assert not off, f"{tag}: {len(off)} rows differ from round 4's frames, e.g. {off[:3]}"
    calls = {k: classify(r4[k]["output"])[0] for k in r4}
    answered = [k for k in fwd if calls[k] in ANSWERED]
    print(f"=== {tag}: {len(fwd)} whole videos, frames equal to round 4 in every row; answered in round 4: {len(answered)}")

    k, n, pct, lo, hi = both_right(answered, fwd, bwd)
    verdict = ("PASS: asked directly it tells the direction it ignored" if pct >= PASS_AT else
               "FAIL: it does not tell the direction of the whole video" if pct <= FAIL_AT else "inconclusive")
    print(f"1. backwards copies it answered in round 4: right both ways {k}/{n} = {pct:.1f}% ({lo:.1f} to {hi:.1f})")
    print(f"   rule fixed before the run: pass at {PASS_AT:g}% or more, fail at {FAIL_AT:g}% or less -> {verdict}")
    out = {"answered_in_round4": {"right_both": k, "n": n, "pct": pct, "wilson95": [lo, hi], "verdict": verdict}}

    keys = sorted(fwd)
    right_f = sum(fwd[x]["says_target"] for x in keys)
    right_b = sum(not bwd[x]["says_target"] for x in keys)
    same = sum(fwd[x]["choice"] == bwd[x]["choice"] for x in keys)
    p_a = 100 * sum((fwd[x]["choice"] == "A") + (bwd[x]["choice"] == "A") for x in keys) / (2 * len(keys))
    k, n, pct, lo, hi = both_right(keys, fwd, bwd)
    print(f"2. all {n}: right forward {right_f}, right backwards {right_b}, right both ways {k} = {pct:.1f}% "
          f"({lo:.1f} to {hi:.1f}); same pick both ways {same}; 'A' chosen {p_a:.1f}%")
    out["all"] = {"n": n, "right_forward": right_f, "right_backwards": right_b, "right_both": k, "pct": pct,
                  "wilson95": [lo, hi], "same_pick": same, "pct_A": p_a}

    k, n, pct, lo, hi = both_right(sorted(clip_keys), fwd, bwd)
    print(f"3. the round-5 clip subset: right both ways {k}/{n} = {pct:.1f}% ({lo:.1f} to {hi:.1f})")
    out["clip_subset"] = {"right_both": k, "n": n, "pct": pct, "wilson95": [lo, hi]}

    seen = [x for x in keys if not bwd[x]["says_target"]]
    missed = [x for x in keys if bwd[x]["says_target"]]
    d_seen = sum(calls[x] in DECLINED for x in seen)
    d_missed = sum(calls[x] in DECLINED for x in missed)
    print(f"4. round-4 declines where the backwards pick is right {d_seen}/{len(seen)} = {100 * d_seen / len(seen):.1f}%, "
          f"where it is wrong {d_missed}/{len(missed)} = {100 * d_missed / max(1, len(missed)):.1f}%")
    out["declines_by_pick"] = {"pick_right": [d_seen, len(seen)], "pick_wrong": [d_missed, len(missed)]}
    summary[tag] = out

dest = Path(sys.argv[1]).parent.parent / "wholevideo_dircheck_summary.json"
dest.write_text(json.dumps(summary, indent=1), encoding="utf-8")
print(f"\nwrote {dest}")
