import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))  # analyze_plm2.py and decline_rule.py sit next to this file
import analyze_plm2 as a  # noqa: E402
from decline_rule import iou  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
runs, heldout, out = (Path(x) for x in sys.argv[1:4])
KINDS = ("pos", "random", "same_object", "reverse")
tier, _ = a.kinds(heldout, a.HOLDING)
anno = json.loads((heldout / "vneg_anno.json").read_text(encoding="utf-8"))
qs = sorted({int(k.split(":")[0]) for k, t in tier.items() if t == "reverse"})
key = {(int(k.split(":")[0]), t): k for k, t in tier.items()}
by_video = {}
for q in qs:
    by_video.setdefault(anno[q]["video"], []).append(q)


def boot(stat):
    import random
    ids, rng = sorted(by_video), random.Random(0)
    return a.interval([stat([q for v in (rng.choice(ids) for _ in ids) for q in by_video[v]]) for _ in range(a.DRAWS)])


summary = {}
dec = {}
print("=== R-PLM: PerceptionLM's runner-up prompt on the test set (rule of 2026-11-17)")
for p in ("plm_when", "plm_does"):
    rows = a.read(runs / a.PLM / f"charades-heldout-{p}.jsonl")
    assert len(rows) == 1551 and all(r["prompt"] == p and r["frames_tchw"][0] == a.N_FRAMES for r in rows.values()), f"{p}: rows"
    calls = {k: a.parse(r) for k, r in rows.items() if k in tier}
    dec[p] = {k: c[0] == "declined" for k, c in calls.items()}
    rates = {t: 100 * sum(dec[p][k] for k in calls if tier[k] == t) / sum(1 for k in calls if tier[k] == t) for t in KINDS}
    unread = {t: sum(calls[k][0] in ("no answer", "invalid") for k in calls if tier[k] == t) for t in KINDS}
    own = [k for k in calls if tier[k] == "pos"]
    io = 100 * sum(calls[k][1] is not None and iou(calls[k][1], rows[k]["gt_timestamp"]) >= 0.3 for k in own) / len(own)

    def gap(sel, p=p):
        return 100 * sum(dec[p][key[(q, "random")]] - dec[p][key[(q, "reverse")]] for q in sel) / len(sel)

    g, (lo, hi) = gap(qs), boot(gap)
    summary[p] = {"rates": rates, "unread": unread, "own_iou03": io, "gap": [g, lo, hi]}
    print(f"  {p:9s} declined own / random / same_object / reverse {rates['pos']:.1f} / {rates['random']:.1f} / "
          f"{rates['same_object']:.1f} / {rates['reverse']:.1f}; own IoU >= 0.3 {io:.1f}; unreadable {unread}; "
          f"random minus reverse {a.fmt(g, lo, hi)}")
    if p == "plm_when":
        forms = Counter(" ".join(rows[k]["output"].split())[:30] for k in calls if calls[k][0] in ("no answer", "invalid"))
        print(f"            unreadable forms: {forms.most_common(6)}")
w = summary["plm_when"]
holds = w["gap"][0] >= 10 and w["gap"][1] > 0
readable = w["rates"]["pos"] <= 40 and w["rates"]["random"] >= 30
summary["R_PLM"] = {"holds": holds, "read_as_grounder": readable}


def diff(sel):
    return sum(100 * (dec["plm_when"][key[(q, "random")]] - dec["plm_when"][key[(q, "reverse")]]
                      - dec["plm_does"][key[(q, "random")]] + dec["plm_does"][key[(q, "reverse")]]) for q in sel) / len(sel)


d, (dlo, dhi) = diff(qs), boot(diff)
summary["gap_when_minus_does"] = [d, dlo, dhi]
print(f"\n  gap under plm_when minus gap under plm_does, paired: {a.fmt(d, dlo, dhi)}")
print(f"  R-PLM: {'HOLDS' if holds else 'DOES NOT HOLD'}; "
      + ("read as a grounder result" if readable else
         "not read as a grounder result: " + ("declines most own videos" if w["rates"]["pos"] > 40 else "declines too few random videos")))
out.write_text(json.dumps(summary, indent=1), encoding="utf-8")
print(f"wrote {out}")
