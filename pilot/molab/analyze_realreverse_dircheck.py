import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))  # decline_rule.py sits next to this file
from decline_rule import DECLINED, classify, wilson  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
MIN_GAIN, GAIN_PER_COST = 15.0, 2.0


def read(path):
    rows = {}
    with open(path, encoding="utf-8") as f:
        for l in f:
            if l.strip():
                (k, v), = json.loads(l).items()
                rows[k] = v
    return rows


summary, works = {}, 0
for path in map(Path, sys.argv[1:]):
    tag = path.parent.name
    rev, r2 = read(path), read(path.with_name("charades-vneg.jsonl"))
    own = read(path.with_name("charades-vneg-revcopy-wholevideo-fwd.jsonl"))
    assert len(rev) == len(own) == 237, f"{tag}: expected 237 rows each, got {len(rev)} and {len(own)}"
    assert all(r2[k]["difficulty"] == "reverse" for k in rev), f"{tag}: a round-7 row is not a round-2 reverse item"
    assert {k.split(":")[0] for k in rev} == {k.split(":")[0] for k in own}, f"{tag}: rounds 6 and 7 cover different queries"
    off = [k for k in rev if rev[k]["frames_tchw"] != r2[k]["frames_tchw"]]
    assert not off, f"{tag}: {len(off)} rows differ from round 2's frames, e.g. {off[:3]}"
    n = len(rev)
    rev_before = sum(classify(r2[k]["output"])[0] in DECLINED for k in rev)
    rev_after = sum(classify(r2[k]["output"])[0] in DECLINED or not rev[k]["says_target"] for k in rev)
    own_before = sum(classify(r2[k]["output"])[0] in DECLINED for k in own)
    own_after = sum(classify(r2[k]["output"])[0] in DECLINED or not own[k]["says_target"] for k in own)
    g, c = 100 * (rev_after - rev_before) / n, 100 * (own_after - own_before) / n
    verdict = "works" if g >= MIN_GAIN and g >= GAIN_PER_COST * c else ("fails" if g < c else "weak")
    works += verdict == "works"
    right = sum(not rev[k]["says_target"] for k in rev)
    lo, hi = wilson(right, n)
    seen = [k for k in rev if not rev[k]["says_target"]]
    missed = [k for k in rev if rev[k]["says_target"]]
    d_seen = sum(classify(r2[k]["output"])[0] in DECLINED for k in seen)
    d_missed = sum(classify(r2[k]["output"])[0] in DECLINED for k in missed)
    print(f"=== {tag}: {n} real reverse videos, frames equal to round 2 in every row")
    print(f"  direct answer right (the opposite action) {right}/{n} = {100 * right / n:.1f}% ({lo:.1f} to {hi:.1f}); "
          f"'A' chosen {100 * sum(v['choice'] == 'A' for v in rev.values()) / n:.1f}%")
    print(f"  real reverse declined {100 * rev_before / n:.1f}% -> {100 * rev_after / n:.1f}% (G = {g:+.1f}); "
          f"own video declined {100 * own_before / n:.1f}% -> {100 * own_after / n:.1f}% (C = {c:+.1f}) -> {verdict}")
    print(f"  round-2 declines where the direct answer is right {d_seen}/{len(seen)} = {100 * d_seen / len(seen):.1f}%, "
          f"where it is wrong {d_missed}/{len(missed)} = {100 * d_missed / max(1, len(missed)):.1f}%")
    summary[tag] = {"n": n, "direct_right": right, "wilson95": [lo, hi], "reverse_declined": [rev_before, rev_after],
                    "own_declined": [own_before, own_after], "G": g, "C": c, "verdict": verdict,
                    "declines_by_answer": {"right": [d_seen, len(seen)], "wrong": [d_missed, len(missed)]}}

overall = "works on real videos" if works >= 3 else "does not work on real videos"
print(f"\nrule fixed before the run: works for {works} of {len(summary)} models -> the cheap method {overall}")
dest = Path(sys.argv[1]).parent.parent / "realreverse_dircheck_summary.json"
dest.write_text(json.dumps({"models": summary, "works_for": works, "overall": overall}, indent=1), encoding="utf-8")
print(f"wrote {dest}")
