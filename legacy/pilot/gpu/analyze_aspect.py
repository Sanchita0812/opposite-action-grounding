import json
import random
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
EDGE, N_BOOT, SEED = 1.0, 2000, 0
BINS = ((0, 2), (2, 5), (5, 10), (10, 1e9))
SUBJECT = r"(a |an |the |one |another )?(\w+ )?(person|man|woman|boy|girl|guy|lady|people|someone|kid|child)"
ONGOING = re.compile(r"\b(is|are|was|were)\s+\w+ing\b|^" + SUBJECT + r"\s+\w+ing\b")
CHANGE = re.compile(r"\b(opens?|opened|closes?|closed|shuts?|turns?|turned|switch(es|ed)?|picks?|picked|puts?|"
                    r"takes?|took|sits? down|sat down|stands? up|stood up|gets? up|got up|wakes? up|woke up|"
                    r"lies? down|lay down|enters?|entered|leaves?|left|exits?|exited|throws?|threw|drops?|"
                    r"dropped|grabs?|grabbed|starts?|started|stops?|stopped|pours?|poured|places?|placed)\b")


def aspect(q):
    q = q.lower()
    return "ongoing" if ONGOING.search(q) else "change" if CHANGE.search(q) else "other"


def boot_ci(pairs):
    by_vid = defaultdict(list)
    for vid, v in pairs:
        by_vid[vid].append(v)
    vids = list(by_vid)
    rng = random.Random(SEED)
    means = sorted(statistics.mean(x for v in rng.choices(vids, k=len(vids)) for x in by_vid[v]) for _ in range(N_BOOT))
    return means[int(0.025 * N_BOOT)], means[int(0.975 * N_BOOT) - 1]


def line(rows):
    es = [abs(r["timestamps"][0][0] - r["gt"][0]) for r in rows]
    ee = [abs(r["timestamps"][0][1] - r["gt"][1]) for r in rows]
    diff = [(r["vid"], e - s) for r, s, e in zip(rows, es, ee)]
    lo, hi = boot_ci(diff) if len({v for v, _ in diff}) > 1 else (float("nan"), float("nan"))
    ss = statistics.mean(r["timestamps"][0][0] - r["gt"][0] for r in rows)
    se = statistics.mean(r["timestamps"][0][1] - r["gt"][1] for r in rows)
    return (f"n={len(rows):4d} start {statistics.mean(es):.2f} s, end {statistics.mean(ee):.2f} s, "
            f"end minus start {statistics.mean(d for _, d in diff):+.2f} ({lo:+.2f} to {hi:+.2f}); "
            f"signed start {ss:+.2f}, end {se:+.2f}")


first = True
for path in sys.argv[1:]:
    tag = Path(path).parent.name
    rows = []
    with open(path, encoding="utf-8") as f:
        for l in f:
            (key, val), = json.loads(l).items()
            vid, query, span = key.split(">>>")
            rows.append({"vid": vid, "query": query, "gt": json.loads(span), **val})
    rows = [r for r in rows if r["parse_ok"] and r["timestamps"][0][0] < r["timestamps"][0][1]
            and r["gt"][0] >= EDGE and r["gt"][1] <= r["duration"] - EDGE]
    for r in rows:
        r["aspect"] = aspect(r["query"])
        r["length"] = r["gt"][1] - r["gt"][0]
    if first:
        for a in ("ongoing", "change", "other"):
            ex = [r["query"] for r in rows if r["aspect"] == a][:6]
            lengths = [r["length"] for r in rows if r["aspect"] == a]
            print(f"{a}: {len(lengths)} interior queries, median true length {statistics.median(lengths):.0f} s; e.g. {ex}")
        first = False
    print(f"\n=== {tag} (interior events) ===")
    for a in ("ongoing", "change", "other"):
        print(f"  {a:8s} all lengths: {line([r for r in rows if r['aspect'] == a])}")
    for lo_len, hi_len in BINS:
        for a in ("ongoing", "change"):
            sub = [r for r in rows if r["aspect"] == a and lo_len < r["length"] <= hi_len]
            if len(sub) >= 20:
                print(f"  {a:8s} true length ({lo_len:g}, {hi_len:g}] s: {line(sub)}")
    # Added after the split above: a pull toward a typical length would make short spans too long
    # and long spans too short.
    for lo_len, hi_len in BINS:
        sub = [r for r in rows if lo_len < r["length"] <= hi_len]
        pl = [r["timestamps"][0][1] - r["timestamps"][0][0] for r in sub]
        print(f"  true length ({lo_len:g}, {hi_len:g}] s: n={len(sub):4d}, mean true {statistics.mean(r['length'] for r in sub):5.1f} s, "
              f"mean predicted {statistics.mean(pl):5.1f} s, median predicted {statistics.median(pl):4.1f} s")
