import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))  # decline_rule.py sits next to this file
from decline_rule import DECLINED, classify  # noqa: E402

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


def pct(n, d):
    return 100 * n / d


forms, summary = {"two_way": 0, "yes_no": 0}, {}
for run in map(Path, sys.argv[1:]):
    tag, d = run.parent.name, run.parent
    r2, r4 = read(run), read(d / "charades-vneg-revcopy.jsonl")
    tw_own = {**read(d / "charades-vneg-revcopy-wholevideo-fwd.jsonl"), **read(d / "charades-vneg-own-both-twoway.jsonl")}
    tw_rev = {**read(d / "charades-vneg-reverse-wholevideo.jsonl"), **read(d / "charades-vneg-reverse-both-twoway.jsonl")}
    tw_back = read(d / "charades-vneg-revcopy-wholevideo-bwd.jsonl")
    yn_own, yn_rev = read(d / "charades-vneg-own-yesno.jsonl"), read(d / "charades-vneg-reverse-yesno.jsonl")
    yn_back = read(d / "charades-vneg-revcopy-yesno.jsonl")
    both = set(read(d / "charades-vneg-own-both-twoway.jsonl"))
    assert len(tw_own) == len(tw_rev) == len(yn_own) == len(yn_rev) == 450 and len(yn_back) == len(tw_back) == 237 \
        and len(both) == 213, f"{tag}: unexpected row counts"
    assert set(tw_own) == set(yn_own) and set(tw_rev) == set(yn_rev) and set(yn_back) == set(tw_back) == set(r4), f"{tag}: sets differ"
    round8 = [read(d / f"charades-vneg-{n}.jsonl") for n in ("own-both-twoway", "reverse-both-twoway", "own-yesno",
                                                             "reverse-yesno", "revcopy-yesno")]
    off = [k for rows in round8 for k in rows if rows[k]["frames_tchw"] != r2[k]["frames_tchw"]]
    assert not off, f"{tag}: {len(off)} round-8 rows differ from round 2's frames, e.g. {off[:3]}"
    declined2 = {k: classify(v["output"])[0] in DECLINED for k, v in r2.items()}
    declined4 = {k: classify(v["output"])[0] in DECLINED for k, v in r4.items()}

    out = {}
    print(f"=== {tag}: 450 own and 450 real reverse videos (213 own videos also show the opposite); frames equal to round 2")
    for form, own, rev, back in (("two_way", tw_own, tw_rev, tw_back), ("yes_no", yn_own, yn_rev, yn_back)):
        own_before, rev_before = sum(declined2[k] for k in own), sum(declined2[k] for k in rev)
        own_after = sum(declined2[k] or not own[k]["says_target"] for k in own)
        rev_after = sum(declined2[k] or not rev[k]["says_target"] for k in rev)
        both_before = sum(declined2[k] for k in both)
        both_after = sum(declined2[k] or not own[k]["says_target"] for k in both)
        back_before, back_after = sum(declined4[k] for k in back), sum(declined4[k] or not back[k]["says_target"] for k in back)
        g, c = pct(rev_after - rev_before, 450), pct(own_after - own_before, 450)
        verdict = "works" if g >= MIN_GAIN and g >= GAIN_PER_COST * c else ("fails" if g < c else "weak")
        forms[form] += verdict == "works"
        print(f"  {form:7s} real reverse declined {pct(rev_before, 450):5.1f}% -> {pct(rev_after, 450):5.1f}% (G {g:+5.1f}); "
              f"own video {pct(own_before, 450):5.1f}% -> {pct(own_after, 450):5.1f}% (C {c:+5.1f}) -> {verdict}")
        print(f"          own videos that also show the opposite: {pct(both_before, 213):5.1f}% -> {pct(both_after, 213):5.1f}%; "
              f"backwards copies: {pct(back_before, 237):5.1f}% -> {pct(back_after, 237):5.1f}%")
        out[form] = {"G": g, "C": c, "verdict": verdict, "reverse": [rev_before, rev_after], "own": [own_before, own_after],
                     "own_both": [both_before, both_after], "backwards": [back_before, back_after]}
    print(f"  yes/no says yes on own videos {pct(sum(v['says_target'] for v in yn_own.values()), 450):.1f}%, "
          f"on real reverse videos {pct(sum(v['says_target'] for v in yn_rev.values()), 450):.1f}%, "
          f"on backwards copies {pct(sum(v['says_target'] for v in yn_back.values()), 237):.1f}%")
    summary[tag] = out

mean_c = {f: sum(summary[t][f]["C"] for t in summary) / len(summary) for f in forms}
working = [f for f in forms if forms[f] >= 3]
lead = (max(working, key=lambda f: (forms[f], -mean_c[f])) if working else "training")
print(f"\nrule fixed before the run: two_way works for {forms['two_way']}, yes_no for {forms['yes_no']} of {len(summary)} models; "
      f"mean C two_way {mean_c['two_way']:.1f}, yes_no {mean_c['yes_no']:.1f} -> the proposal leads with: {lead}")
dest = Path(sys.argv[1]).parent.parent / "round8_summary.json"
dest.write_text(json.dumps({"models": summary, "works_for": forms, "mean_C": mean_c, "lead": lead}, indent=1), encoding="utf-8")
print(f"wrote {dest}")
