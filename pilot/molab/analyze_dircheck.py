import json
import random
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))  # decline_rule.py sits next to this file
from decline_rule import ANSWERED, DECLINED, classify, iou, wilson  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
CLEAN = None
if "--clean" in sys.argv:
    i = sys.argv.index("--clean")
    CLEAN = json.loads(Path(sys.argv[i + 1]).read_text(encoding="utf-8"))
    del sys.argv[i:i + 2]
TIERS = ("pos", "random", "same_object", "reverse")
EXPECT_REV, EXPECT_POS, KILL_REV, KILL_POS = 15.0, 5.0, 5.0, 10.0
N_BOOT = 2000

meta = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))


def read(path):
    rows = {}
    with open(path, encoding="utf-8") as f:
        for l in f:
            if l.strip():
                (k, v), = json.loads(l).items()
                rows[k] = v
    return rows


def rise_interval(keys, rows, flipped):
    """95% interval of the rise in points, resampling the queries' own videos."""
    by_video = defaultdict(list)
    for k in keys:
        by_video[rows[k]["video"]].append(k)
    videos = sorted(by_video)
    rng = random.Random(0)
    rises = []
    for _ in range(N_BOOT):
        pick = [k for v in rng.choices(videos, k=len(videos)) for k in by_video[v]]
        rises.append(100 * sum(k in flipped for k in pick) / len(pick))
    rises.sort()
    return rises[int(0.025 * N_BOOT)], rises[int(0.975 * N_BOOT) - 1]


def lead(c):
    """How far the opposite action's letter score is above the queried action's."""
    return c["logit_B"] - c["logit_A"] if c["target_letter"] == "A" else c["logit_A"] - c["logit_B"]


def line(label, keys, rows, flipped):
    n = len(keys)
    before = sum(rows[k]["declined"] for k in keys)
    after = before + sum(k in flipped for k in keys)
    (b_lo, b_hi), (a_lo, a_hi) = wilson(before, n), wilson(after, n)
    r_lo, r_hi = rise_interval(keys, rows, flipped)
    rise = 100 * (after - before) / n
    print(f"  {label:38s} n={n:4d}  declined {100 * before / n:5.1f}% ({b_lo:5.1f} to {b_hi:5.1f}) -> "
          f"{100 * after / n:5.1f}% ({a_lo:5.1f} to {a_hi:5.1f})  rise {rise:+5.1f} ({r_lo:+5.1f} to {r_hi:+5.1f})")
    return {"n": n, "declined_before": before, "declined_after": after, "rise": rise, "rise95_video": [r_lo, r_hi]}


summary = {}
for run in map(Path, sys.argv[2:]):
    tag = run.parent.name
    rows, check = read(run), read(run.with_name("charades-vneg-dircheck.jsonl"))
    for v in rows.values():
        v["call"], v["span"] = classify(v["output"], True)
        v["declined"] = v["call"] in DECLINED
    answered = {k for k, v in rows.items() if v["call"] in ANSWERED}
    unchecked = answered - set(check)
    assert set(check) <= answered, f"{len(set(check) - answered)} checked items were not answered in round 2"
    assert all(min(rows[k]["span"]) >= meta[k]["shown_length"] for k in unchecked), "an answer inside the video was not checked"
    for k, c in check.items():
        assert c["tier"] == rows[k]["difficulty"] and c["shown"] == rows[k]["shown"], f"{k}: round-2 and round-3 rows differ"
        assert 0 <= c["clip"][0] < c["clip"][1] <= meta[k]["shown_length"] + 0.01, f"{k}: clip {c['clip']} outside the video"
    flipped = {k for k, c in check.items() if not c["says_target"]}
    by_tier = defaultdict(list)
    for k, v in rows.items():
        by_tier[v["difficulty"]].append(k)
    assert set(by_tier) == set(TIERS), f"unexpected kinds {set(by_tier)}"
    print(f"\n=== {tag}: {len(rows)} round-2 rows, {len(answered)} answered, {len(check)} checked, {len(unchecked)} not "
          f"checked (span starts after the video), {len(flipped)} turned into declines ===")
    out = {"rows": len(rows), "answered": len(answered), "checked": len(check), "unchecked": len(unchecked), "tiers": {}}

    print("1. declined by kind of video shown, round 2 alone -> with the direction check")
    for t in TIERS:
        out["tiers"][t] = line(t, by_tier[t], rows, flipped)
    if CLEAN:
        out["tiers_clean"] = {t: line(f"{t}, clean (wider word list)", [k for k in by_tier[t] if CLEAN[k]["clean"]],
                                      rows, flipped) for t in TIERS[1:]}

    print("2. own video (the event happens)")
    pos_checked = [k for k in by_tier["pos"] if k in check]
    n_target = sum(check[k]["says_target"] for k in pos_checked)
    print(f"  the check picks the queried action in {n_target}/{len(pos_checked)} checked answers")
    good = {k for k in pos_checked if iou(rows[k]["span"], rows[k]["gt_timestamp"]) >= 0.5}
    out["pos_checked"] = {"picks_target": [n_target, len(pos_checked)]}
    for label, keys in (("overlap 0.5 or more", good), ("overlap below 0.5", set(pos_checked) - good)):
        n_flip = sum(k in flipped for k in keys)
        print(f"  span {label:20s} declined by the check {n_flip}/{len(keys)}")
        out["pos_checked"][label] = [n_flip, len(keys)]

    print("3. letter bias")
    first = [c for c in check.values() if c["target_letter"] == "A"]
    second = [c for c in check.values() if c["target_letter"] == "B"]
    p_a = 100 * sum(c["choice"] == "A" for c in check.values()) / len(check)
    p_first, p_second = (100 * sum(c["says_target"] for c in g) / len(g) for g in (first, second))
    print(f"  'A' chosen in {p_a:.1f}% of {len(check)}; queried action chosen {p_first:.1f}% when listed first "
          f"(n={len(first)}), {p_second:.1f}% when listed second (n={len(second)})")
    out["letters"] = {"p_A": p_a, "target_first": [p_first, len(first)], "target_second": [p_second, len(second)]}

    if tag.startswith("RA-RFT"):
        rev, pos = out["tiers"]["reverse"]["rise"], out["tiers"]["pos"]["rise"]
        killed = rev < KILL_REV or pos > KILL_POS
        met = rev >= EXPECT_REV and pos <= EXPECT_POS
        verdict = "KILLED" if killed else ("expected result met" if met else "not killed, expected result not met")
        print(f"4. rule fixed before the run: reverse declines rise {rev:+.1f} points (expected 15 or more, kill below 5); "
              f"own-video declines rise {pos:+.1f} (expected 5 or less, kill above 10) -> {verdict}")
        out["rule"] = {"reverse_rise": rev, "pos_rise": pos, "killed": killed, "expected_met": met}

    print("5. post hoc: decline only when the opposite leads by more than m (m set on half the own videos)")
    dev = {k for k, v in rows.items() if random.Random(f"0:{v['video']}").random() < 0.5}
    dev_pos = [k for k in by_tier["pos"] if k in dev]
    m = next(x for x in sorted({0.0} | {lead(c) for c in check.values() if lead(c) > 0})
             if 100 * sum(k in check and lead(check[k]) > x for k in dev_pos) / len(dev_pos) <= EXPECT_POS)
    flipped_m = {k for k, c in check.items() if lead(c) > m}
    print(f"  m = {m:.3f} from {len(dev_pos)} own-video items in the first half; the other half:")
    out["margin"] = {"m": m, "n_dev_pos": len(dev_pos),
                     "tiers": {t: line(f"{t}, other half", [k for k in by_tier[t] if k not in dev], rows, flipped_m)
                               for t in TIERS}}
    summary[tag] = out

dest = Path(sys.argv[2]).parent.parent / "dircheck_summary.json"
dest.write_text(json.dumps(summary, indent=1), encoding="utf-8")
print(f"\nwrote {dest}")
