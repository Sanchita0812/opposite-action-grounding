import json
import random
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))  # decline_rule.py sits next to this file
from decline_rule import DECLINED, classify  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
BUDGETS, DRAWS = (5.0, 10.0), 2000
RULES = ("ABS", "CON", "RND", "FLIP", "TWO")
WORDING = {"Time-R1-7B"}  # reported beside the pre-registered rule, as in rounds 2 to 8


def read(path):
    rows = {}
    with open(path, encoding="utf-8") as f:
        for l in f:
            if l.strip():
                (k, v), = json.loads(l).items()
                rows[k] = v
    return rows


def margin(row):
    return row["logit_yes"] - row["logit_no"]


def best_gain(pairs, score, declined, budget):
    """Largest share of reverse videos newly declined while at most `budget` points of own videos are."""
    own = sorted((score[o] for o, _ in pairs if not declined[o]), reverse=True)
    allowed = int(budget / 100 * len(pairs) + 1e-9)
    t = own[allowed] if allowed < len(own) else float("-inf")
    return 100 * sum(1 for _, r in pairs if not declined[r] and score[r] > t) / len(pairs), t


anno = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
summary = {}
for run in map(Path, sys.argv[2:]):
    tag, d = run.parent.name, run.parent
    r2 = read(run)
    q = {**read(d / "charades-vneg-own-yesno.jsonl"), **read(d / "charades-vneg-reverse-yesno.jsonl")}
    cx, fl = read(d / "charades-vneg-cx-yesno.jsonl"), read(d / "charades-vneg-cx-flip.jsonl")
    tw = {**read(d / "charades-vneg-revcopy-wholevideo-fwd.jsonl"), **read(d / "charades-vneg-own-both-twoway.jsonl"),
          **read(d / "charades-vneg-reverse-wholevideo.jsonl"), **read(d / "charades-vneg-reverse-both-twoway.jsonl")}
    both = {k.split(":")[0] for k in read(d / "charades-vneg-own-both-twoway.jsonl")}
    assert len(q) == 900 and len(cx) == 1800 and len(fl) == 900 and len(tw) == 900, f"{tag}: unexpected row counts"
    assert set(fl) == set(q) == set(tw) and set(cx) == {f"{k}|{s}" for k in q for s in ("opposite", "control")}, f"{tag}: key sets differ"
    off = [k for k, v in {**cx, **fl}.items() if v["frames_tchw"] != r2[k.split("|")[0]]["frames_tchw"]]
    assert not off, f"{tag}: {len(off)} rows differ from round 2's frames, e.g. {off[:3]}"
    pairs = [(o, r) for r in sorted(q) if not r.endswith(":0") for o in [r.split(":")[0] + ":0"]]
    assert len(pairs) == 450 and all(o in q for o, _ in pairs), f"{tag}: own and reverse keys do not pair up"

    other = lambda row: "logit_" + ("B" if row["target_letter"] == "A" else "A")  # noqa: E731
    score = {
        "ABS": {k: -margin(q[k]) for k in q},
        "CON": {k: margin(cx[f"{k}|opposite"]) - margin(q[k]) for k in q},
        "RND": {k: margin(cx[f"{k}|control"]) - margin(q[k]) for k in q},
        "FLIP": {k: margin(fl[k]) - margin(q[k]) for k in q},
        "TWO": {k: tw[k][other(tw[k])] - tw[k]["logit_" + tw[k]["target_letter"]] for k in q},
    }
    by_video = defaultdict(list)
    for o, r in pairs:
        by_video[anno[int(o.split(":")[0])]["video"]].append((o, r))
    videos = sorted(by_video)

    out = {}
    for rule_name, wording in (("pre-registered", False), ("wording", True)):
        if wording and tag not in WORDING:
            continue
        declined = {k: classify(r2[k]["output"], mixed_by_wording=wording)[0] in DECLINED for k in q}
        base_own = 100 * sum(declined[o] for o, _ in pairs) / 450
        base_rev = 100 * sum(declined[r] for _, r in pairs) / 450
        print(f"=== {tag} ({rule_name} decline rule): grounder alone declines {base_own:.1f}% of own and "
              f"{base_rev:.1f}% of real reverse videos")
        res = {"base_own": base_own, "base_rev": base_rev}
        draws = []
        rng = random.Random(0)
        for _ in range(DRAWS):
            ps = [p for v in (rng.choice(videos) for _ in videos) for p in by_video[v]]
            draws.append({(n, b): best_gain(ps, score[n], declined, b)[0] for n in RULES for b in BUDGETS})
        for b in BUDGETS:
            g = {n: best_gain(pairs, score[n], declined, b) for n in RULES}
            line = ", ".join(f"{n} {g[n][0]:+5.1f}" for n in RULES)
            print(f"  own-video cost <= {b:.0f} points -> reverse declines gained: {line}")
            res[f"B{b:.0f}"] = {n: {"gain": g[n][0], "threshold": g[n][1]} for n in RULES}
            for other_rule in ("ABS", "RND", "FLIP"):
                diffs = sorted(x[("CON", b)] - x[(other_rule, b)] for x in draws)
                lo, hi = diffs[int(0.025 * DRAWS)], diffs[int(0.975 * DRAWS) - 1]
                res[f"B{b:.0f}"][f"CON-{other_rule}"] = [g["CON"][0] - g[other_rule][0], lo, hi]
                print(f"    CON minus {other_rule:4s} {g['CON'][0] - g[other_rule][0]:+5.1f} points [{lo:+5.1f}, {hi:+5.1f}]")
        wins = {o: all(res[f"B{b:.0f}"][f"CON-{o}"][1] > 0 for b in BUDGETS) for o in ("ABS", "RND")}
        res["passes"] = wins["ABS"] and wins["RND"]
        res["fails_abs_at_5"] = res["B5"]["CON-ABS"][1] <= 0
        t5 = res["B5"]
        for n in ("ABS", "CON"):
            t = t5[n]["threshold"]
            hit = sum(1 for o, _ in pairs if o.split(":")[0] in both and (declined[o] or score[n][o] > t))
            n_both = sum(1 for o, _ in pairs if o.split(":")[0] in both)
            print(f"  own videos that also show the opposite, at the 5-point threshold: {n} declines "
                  f"{100 * hit / n_both:.1f}% of {n_both}")
            res[f"own_both_declined_{n}"] = 100 * hit / n_both
        print(f"  verdict: CON {'PASSES' if res['passes'] else 'does not pass'} "
              f"(beats ABS: {wins['ABS']}, beats RND: {wins['RND']})")
        out[rule_name] = res
    summary[tag] = out

pre = {t: s["pre-registered"] for t, s in summary.items()}
n_pass = sum(s["passes"] for s in pre.values())
n_fail_abs = sum(s["fails_abs_at_5"] for s in pre.values())
flip_ge = sum(s[f"B{b:.0f}"]["CON-FLIP"][0] <= 0 for s in pre.values() for b in BUDGETS[:1])
verdict = ("method candidate" if n_pass >= 3 else "dropped" if n_fail_abs >= 2 else "inconclusive")
print(f"\nrule fixed before the run: CON passes for {n_pass} of {len(pre)} models; fails against ABS at 5 points for "
      f"{n_fail_abs}; FLIP matches or beats CON at 5 points for {flip_ge} -> {verdict}")
dest = Path(sys.argv[2]).parent.parent / "contrast_summary.json"
dest.write_text(json.dumps({"models": summary, "passes": n_pass, "verdict": verdict}, indent=1), encoding="utf-8")
print(f"wrote {dest}")
