import json
import random
import statistics
import sys
from collections import defaultdict
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

EDGE = 1.0
N_BOOT = 2000
SEED = 0
PUBLISHED = {  # TimeLens README, Charades-TimeLens: R1@0.3, R1@0.5, R1@0.7, mIoU
    "TimeLens-8B": (76.6, 63.0, 35.2, 55.2),
    "Qwen3-VL-8B-Instruct": (69.2, 53.4, 27.5, 48.3),
    "Qwen2.5-VL-7B-Instruct": (59.7, 37.8, 16.6, 39.3),
}


def iou(a, b):  # TimeLens's timelens/utils.py iou
    return max(min(a[1], b[1]) - max(a[0], b[0]), 0) / (max(a[1], b[1]) - min(a[0], b[0]))


def load(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            (key, val), = json.loads(line).items()
            vid, query, span = key.split(">>>")
            rows.append({"vid": vid, "query": query, "gt": json.loads(span), **val})
    return rows


def boot_ci(pairs, n=N_BOOT, seed=SEED):
    """Mean of per-query values, resampling videos with replacement."""
    by_vid = defaultdict(list)
    for vid, v in pairs:
        by_vid[vid].append(v)
    vids = list(by_vid)
    rng = random.Random(seed)
    means = []
    for _ in range(n):
        vals = [x for v in (rng.choice(vids) for _ in vids) for x in by_vid[v]]
        means.append(sum(vals) / len(vals))
    means.sort()
    return means[int(0.025 * n)], means[int(0.975 * n) - 1]


def summarize(rows, label):
    es = [abs(r["timestamps"][0][0] - r["gt"][0]) for r in rows]
    ee = [abs(r["timestamps"][0][1] - r["gt"][1]) for r in rows]
    diff = [(r["vid"], e - s) for r, s, e in zip(rows, es, ee)]
    lo, hi = boot_ci(diff)
    worse = sum(e > s for s, e in zip(es, ee))
    better = sum(e < s for s, e in zip(es, ee))
    sign_s = statistics.mean(r["timestamps"][0][0] - r["gt"][0] for r in rows)
    sign_e = statistics.mean(r["timestamps"][0][1] - r["gt"][1] for r in rows)
    print(f"  {label}: n={len(rows)}")
    print(f"    start error: mean {statistics.mean(es):.2f} s, median {statistics.median(es):.1f} s; "
          f"signed mean {sign_s:+.2f} s")
    print(f"    end error:   mean {statistics.mean(ee):.2f} s, median {statistics.median(ee):.1f} s; "
          f"signed mean {sign_e:+.2f} s")
    print(f"    end minus start: {statistics.mean(d for _, d in diff):+.2f} s "
          f"(95% video bootstrap {lo:+.2f} to {hi:+.2f})")
    print(f"    end worse on {worse} ({worse / len(rows):.1%}), start worse on {better} "
          f"({better / len(rows):.1%}), tied {len(rows) - worse - better}")
    return {"n": len(rows), "start_mean": statistics.mean(es), "end_mean": statistics.mean(ee),
            "start_median": statistics.median(es), "end_median": statistics.median(ee),
            "start_signed": sign_s, "end_signed": sign_e,
            "diff_mean": statistics.mean(d for _, d in diff), "diff_ci": [lo, hi],
            "end_worse": worse, "start_worse": better}


bench = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
n_bench = sum(len(v["spans"]) for v in bench.values())
report = {}
for path in sys.argv[2:]:
    tag = Path(path).parent.name
    rows = load(path)
    print(f"\n=== {tag}: {len(rows)} rows (benchmark has {n_bench})")
    assert len(rows) == len({(r["vid"], r["query"], tuple(r["gt"])) for r in rows}), "duplicate rows"
    for r in rows:
        assert abs(r["duration"] - bench[r["vid"][:-4]]["duration"]) < 1e-6, f"duration mismatch {r['vid']}"
    ious = [iou(r["gt"], r["timestamps"][0]) if r["parse_ok"] else 0.0 for r in rows]
    rec = [100 * sum(i >= t for i in ious) / len(rows) for t in (0.3, 0.5, 0.7)]
    miou = 100 * sum(ious) / len(rows)
    pub = PUBLISHED.get(tag)
    print(f"  replication: R1@0.3 {rec[0]:.1f}, R1@0.5 {rec[1]:.1f}, R1@0.7 {rec[2]:.1f}, mIoU {miou:.1f}"
          + (f"  | published {pub[0]}, {pub[1]}, {pub[2]}, {pub[3]}" if pub else "")
          + ("" if len(rows) == n_bench else "  | PARTIAL RUN, not comparable"))
    failed = [r for r in rows if not r["parse_ok"]]
    multi = sum(len(r["raw_timestamps"]) > 1 for r in rows)
    parsed = [r for r in rows if r["parse_ok"]]
    invalid = [r for r in parsed if r["timestamps"][0][0] >= r["timestamps"][0][1]]
    outside = [r for r in parsed if r["timestamps"][0][0] < 0 or r["timestamps"][0][1] > r["duration"] + 1]
    print(f"  parse failures {len(failed)}; answers with more than one span {multi} (first used, as TimeLens); "
          f"start >= end {len(invalid)}; outside the video by more than 1 s {len(outside)} (kept)")
    valid = [r for r in parsed if r["timestamps"][0][0] < r["timestamps"][0][1]]
    interior = [r for r in valid if r["gt"][0] >= EDGE and r["gt"][1] <= r["duration"] - EDGE]
    report[tag] = {
        "rows": len(rows), "replication": {"r03": rec[0], "r05": rec[1], "r07": rec[2], "miou": miou},
        "parse_failures": len(failed), "invalid": len(invalid), "outside": len(outside),
        "all_valid": summarize(valid, "all valid rows"),
        "interior": summarize(interior, f"interior events (>= {EDGE:g} s from both video edges)"),
    }
out = Path(sys.argv[2]).parent.parent / "boundary_summary.json"
out.write_text(json.dumps(report, indent=1))
print(f"\nwrote {out}")
