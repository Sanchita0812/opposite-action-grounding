import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))  # decline_rule.py sits next to this file
from decline_rule import wilson  # noqa: E402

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


summary = {}
for fwd_path in map(Path, sys.argv[1:]):
    tag = fwd_path.parent.name
    fwd, bwd = read(fwd_path), read(fwd_path.with_name(fwd_path.name.replace("-fwd.", "-bwd.")))
    assert set(fwd) == set(bwd), f"{tag}: the forward and backwards runs cover different clips"
    assert all(fwd[k]["clip"] == bwd[k]["clip"] and fwd[k]["A"] == bwd[k]["A"] for k in fwd), f"{tag}: clips differ"
    n = len(fwd)
    right_f = sum(fwd[k]["says_target"] for k in fwd)
    right_b = sum(not bwd[k]["says_target"] for k in fwd)
    both = sum(fwd[k]["says_target"] and not bwd[k]["says_target"] for k in fwd)
    same = sum(fwd[k]["choice"] == bwd[k]["choice"] for k in fwd)
    p_a = 100 * sum((fwd[k]["choice"] == "A") + (bwd[k]["choice"] == "A") for k in fwd) / (2 * n)
    pct, (lo, hi) = 100 * both / n, wilson(both, n)
    verdict = ("PASS: it sees the direction of the clips it answered" if pct >= PASS_AT else
               "FAIL: it does not see the direction" if pct <= FAIL_AT else "inconclusive")
    print(f"=== {tag}: {n} clips it answered in its backwards copies")
    print(f"  right forward (the queried action) {right_f}/{n}; right backwards (its opposite) {right_b}/{n}")
    print(f"  right both ways {both}/{n} = {pct:.1f}% ({lo:.1f} to {hi:.1f}); same pick both ways {same}/{n}; "
          f"'A' chosen {p_a:.1f}%")
    print(f"  rule fixed before the run: pass at {PASS_AT:g}% or more, fail at {FAIL_AT:g}% or less -> {verdict}")
    summary[tag] = {"n": n, "right_forward": right_f, "right_backwards": right_b, "right_both": both,
                    "wilson95": [lo, hi], "same_pick": same, "pct_A": p_a, "verdict": verdict}

dest = Path(sys.argv[1]).parent.parent / ("revcopy_dircheck_lowres_summary.json" if "-lowres-" in sys.argv[1]
                                          else "revcopy_dircheck_summary.json")
dest.write_text(json.dumps(summary, indent=1), encoding="utf-8")
print(f"\nwrote {dest}")
