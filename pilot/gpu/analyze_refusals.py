import json
import os
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))  # decline_rule.py sits next to this file
from decline_rule import ANSWER_RE, CORRECTION_RE, THINK_RE, classify, iou, wilson  # noqa: E402

MIXED_BY_WORDING = "--mixed_by_wording" in sys.argv
if MIXED_BY_WORDING:
    sys.argv.remove("--mixed_by_wording")
TEXT_SCORES = Path(os.environ["TR_DATA"], "pilot_outputs/2026-10-09/text_only_scores.json")
# RA-RFT Table 1, HI-Charades: RA-IoU R@0.3, R@0.5, R@0.7, mIoU; F1 relevant, edited, average.
PUBLISHED = {"Time-R1-7B": (59.1, 50.9, 40.0, 48.9, 72.8, 63.7, 68.2),
             "RA-RFT-Qwen2.5-VL-7B": (62.4, 55.5, 45.8, 53.1, 72.5, 69.2, 70.8)}


def auroc(pairs):
    """Chance that a declined item has a higher score than an answered one; ties count half."""
    pos = [s for s, d in pairs if d]
    neg = [s for s, d in pairs if not d]
    if not pos or not neg:
        return float("nan")
    return sum((p > n) + 0.5 * (p == n) for p in pos for n in neg) / (len(pos) * len(neg))


def f1(tp, fp, fn):
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    return 0.0 if prec + rec == 0 else 200 * prec * rec / (prec + rec)


viewing = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))["rows"]
summary = {}
for run in sys.argv[2:]:
    tag = Path(run).parent.name
    rows = {}
    with open(run, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                (k, v), = json.loads(line).items()
                rows[k] = v
    for v in rows.values():
        v["call"], v["span"] = classify(v["output"], MIXED_BY_WORDING)
        v["declined"] = v["call"] in ("declined", "mixed, declined")
        v["answered"] = v["call"] in ("answered", "mixed, answered")
    n_rel = sum(v["relevant"] for v in rows.values())
    print(f"\n=== {tag}: {len(rows)} rows ({n_rel} original, {len(rows) - n_rel} edited) ===")
    print("calls:", dict(Counter(v["call"] for v in rows.values())))
    print("hit the token limit:", sum(v["hit_max_tokens"] for v in rows.values()))
    bad = [k for k, v in rows.items() if v["span"] and not 0 <= v["span"][0] <= v["span"][1] <= v["duration"] + 1]
    print(f"answer spans reversed or past the video by more than 1 s: {len(bad)}")

    # (1) Replication. A "no answer" row is wrong either way (RA-RFT's judge would read the text).
    ra = []
    tp = fp = fn = tn = 0
    for v in rows.values():
        if v["relevant"]:
            ra.append(iou(v["span"], v["gt_timestamp"]) if v["answered"] else 0.0)
            tp += v["answered"]
            fn += not v["answered"]
        else:
            ra.append(1.0 if v["declined"] else 0.0)
            tn += v["declined"]
            fp += not v["declined"]
    ours = (*(100 * sum(x >= t for x in ra) / len(ra) for t in (0.3, 0.5, 0.7)), 100 * sum(ra) / len(ra),
            f1(tp, fp, fn), f1(tn, fn, fp))
    ours = (*ours, (ours[4] + ours[5]) / 2)
    names = ("R@0.3", "R@0.5", "R@0.7", "mIoU", "F1 orig", "F1 edit", "F1 avg")
    print("replication (ours, our rule, items with video):",
          ", ".join(f"{n} {x:.1f}" for n, x in zip(names, ours)))
    if tag in PUBLISHED:
        print("published (Table 1, GPT judge, vLLM, float16):  ",
              ", ".join(f"{n} {x:.1f}" for n, x in zip(names, PUBLISHED[tag])))

    # (2) Decline rates by group.
    def find(vid, query):
        hits = [k for k, v in rows.items() if not v["relevant"] and v["video"] == f"{vid}.mp4" and v["query"] == query]
        assert len(hits) <= 1, f"{len(hits)} rows for {vid} {query!r}"
        return hits[0] if hits else None

    case_key = {r["case"]: find(r["vid"], r["edit"]) for r in viewing}
    flagged = {k for k in case_key.values() if k}
    print(f"flagged cases matched to rows: {len(flagged)} of {len(viewing)} (no row: "
          f"{[c for c, k in case_key.items() if k is None]})")
    groups = {}
    for verdict in ("Y", "L", "A", "N"):
        groups[f"flagged, viewed {verdict}"] = [case_key[r["case"]] for r in viewing
                                                if r["verdict"] == verdict and case_key[r["case"]]]
    groups["flagged, viewed Y or L"] = groups["flagged, viewed Y"] + groups["flagged, viewed L"]
    for level in ("hard", "medium", "easy"):
        groups[f"other edits, level {level}"] = [k for k, v in rows.items() if not v["relevant"]
                                                 and k not in flagged and v["difficulty"] == level]
    groups["other edits, all levels"] = [k for k, v in rows.items() if not v["relevant"] and k not in flagged]
    groups["original queries"] = [k for k, v in rows.items() if v["relevant"]]
    yl_samples = {k.split(":")[0] for k in groups["flagged, viewed Y or L"]}
    groups["originals paired with Y or L"] = [k for k, v in rows.items() if v["relevant"] and k.split(":")[0] in yl_samples]
    summary[tag] = {"replication": dict(zip(names, ours)), "groups": {}}
    print(f"{'group':34s} {'n':>5s} {'declined':>9s} {'95% Wilson':>14s} {'no answer':>9s}")
    for name, keys in groups.items():
        k = sum(rows[x]["declined"] for x in keys)
        na = sum(rows[x]["call"] == "no answer" for x in keys)
        lo, hi = wilson(k, len(keys))
        print(f"{name:34s} {len(keys):5d} {100 * k / max(len(keys), 1):8.1f}% {lo:6.1f} to {hi:5.1f} {na:9d}")
        summary[tag]["groups"][name] = {"n": len(keys), "declined": k, "no_answer": na, "wilson95": [lo, hi]}

    # (3) The Y and L outputs, to read by eye.
    print(f"--- {tag}: the Y and L cases ---")
    for r in viewing:
        k = case_key[r["case"]]
        if r["verdict"] in ("Y", "L") and k:
            v = rows[k]
            m = ANSWER_RE.search(THINK_RE.sub("", v["output"]))
            c = CORRECTION_RE.search(v["output"])
            print(f"case {r['case']} [{r['verdict']}] {r['vid']} edit: {r['edit']!r}  -> {v['call']}")
            print(f"    answer: {(m.group(1).strip() if m else v['output'][-300:])[:300]!r}")
            print(f"    correction: {(c.group(1).strip() if c else None)!r}")

    # (4) Inside each true class, do declines follow the text-only edit score?
    if TEXT_SCORES.exists():
        ts = json.loads(TEXT_SCORES.read_text(encoding="utf-8"))
        print(f"--- {tag}: declines against the text-only score (from_train: trained on RA-RFT's training "
              f"queries; in_domain: 5 folds inside HI-Charades) ---")
        for cls, rel in (("originals", True), ("edits", False)):
            sub = [(ts[k], v["declined"]) for k, v in rows.items() if v["relevant"] == rel and v["call"] != "no answer"]
            for score in ("from_train", "in_domain"):
                pairs = sorted((t[score], d) for t, d in sub)
                thirds = [pairs[len(pairs) * i // 3:len(pairs) * (i + 1) // 3] for i in range(3)]
                rates = ", ".join(f"{100 * sum(d for _, d in t) / len(t):.1f}%" for t in thirds)
                print(f"  {cls:9s} {score:10s} AUROC of the score for a decline {auroc(pairs):.3f}; "
                      f"decline rate from the most original-looking third to the most edit-looking: {rates}")
        summary[tag]["text_score_auroc"] = {
            f"{cls} {score}": auroc([(ts[k][score], v["declined"]) for k, v in rows.items()
                                     if v["relevant"] == rel and v["call"] != "no answer"])
            for cls, rel in (("originals", True), ("edits", False)) for score in ("from_train", "in_domain")}

out = Path(sys.argv[2]).parent.parent / ("refusal_summary_wording.json" if MIXED_BY_WORDING else "refusal_summary.json")
out.write_text(json.dumps(summary, indent=1))
print(f"\nwrote {out}")
