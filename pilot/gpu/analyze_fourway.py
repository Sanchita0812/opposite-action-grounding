import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))  # decline_rule.py sits next to this file
from decline_rule import DECLINED, classify  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
KINDS = ("pos", "random", "same_object", "reverse")
CLASSES = ("answered", "declined", "degenerate", "unparseable")
HOLDING = {"297:2", "299:2", "307:2", "314:2", "327:2", "349:2", "359:2", "377:2", "379:2", "389:2", "395:2", "396:2",
           "404:2", "445:2"}  # D-030, held-out same_object items only
DRAWS = 2000


def four_way(row):
    """Pre-registered 2026-11-11: declined, unparseable, degenerate (empty, backwards or outside the shown video) or answered."""
    call, span = classify(row["output"])
    if call in DECLINED:
        return "declined"
    if call == "no answer":
        return "unparseable"
    shown_length = row["frames_tchw"][0] / row["sample_fps"]
    if span[0] >= span[1] or span[0] < 0 or span[1] > shown_length + 1.0:
        return "degenerate"
    return "answered"


def read(path):
    with open(path, encoding="utf-8") as f:
        return {k: v for l in f if l.strip() for k, v in json.loads(l).items()}


def interval(values):
    s = sorted(values)
    return s[int(0.025 * len(s))], s[int(0.975 * len(s)) - 1]


def analyse(name, path, holding):
    rows = read(path)
    cls = {k: four_way(v) for k, v in rows.items()}
    kind = {k: v["difficulty"] for k, v in rows.items()}
    keep = {k for k in rows if not (holding and k in HOLDING)}
    by_q = defaultdict(dict)
    for k in keep:
        by_q[k.split(":")[0]][kind[k]] = k
    paired = sorted(q for q, d in by_q.items() if "random" in d and "reverse" in d)
    videos = defaultdict(list)
    for q in paired:
        videos[rows[by_q[q]["random"]]["video"]].append(q)
    vids = sorted(videos)

    def rate(ks, reading):
        hits = sum(cls[k] == "declined" or (reading == "R2" and cls[k] == "degenerate") for k in ks)
        return 100 * hits / len(ks)

    def gap(qs, reading):
        return rate([by_q[q]["random"] for q in qs], reading) - rate([by_q[q]["reverse"] for q in qs], reading)

    out = {"rows": len(rows), "kept": len(keep), "paired_queries": len(paired), "classes": {}, "declined": {}, "gap": {}}
    for d in KINDS:
        ks = [k for k in keep if kind[k] == d]
        out["classes"][d] = {c: sum(cls[k] == c for k in ks) for c in CLASSES} | {"n": len(ks)}
        out["declined"][d] = {r: rate(ks, r) if ks else float("nan") for r in ("R1", "R2")}
    rng = random.Random(0)
    for r in ("R1", "R2"):
        draws = []
        for _ in range(DRAWS):
            qs = [q for v in (rng.choice(vids) for _ in vids) for q in videos[v]]
            draws.append(gap(qs, r))
        out["gap"][r] = [gap(paired, r), *interval(draws)]
    return out


if __name__ == "__main__":
    # argv: output json, then name=path pairs per set and model, e.g. "heldout|ArrowGEV-7B=.../charades-heldout.jsonl"
    dest, specs = Path(sys.argv[1]), sys.argv[2:]
    summary = defaultdict(dict)
    for spec in specs:
        label, path = spec.split("=", 1)
        dataset, model = label.split("|")
        summary[dataset][model] = analyse(label, path, holding=dataset == "heldout")
    for dataset, models in summary.items():
        print(f"\n=== {dataset}")
        print(f"  {'model':22s} {'kind':12s} {'n':>5s} " + " ".join(f"{c:>11s}" for c in CLASSES) + "   declined R1   R2")
        for model, res in models.items():
            for d in KINDS:
                c = res["classes"][d]
                print(f"  {model:22s} {d:12s} {c['n']:5d} " + " ".join(f"{c[x]:11d}" for x in CLASSES)
                      + f"   {res['declined'][d]['R1']:6.1f} {res['declined'][d]['R2']:6.1f}")
        print("  random minus reverse declined, paired queries, 95% video bootstrap")
        passes, n_models = Counter(), len(models)
        for model, res in list(models.items()):
            line = []
            for r in ("R1", "R2"):
                g, lo, hi = res["gap"][r]
                ok = g >= 10 and lo > 0
                passes[r] += ok
                line.append(f"{r} {g:+5.1f} [{lo:+5.1f}, {hi:+5.1f}]{' ok' if ok else ' --'}")
            print(f"  {model:22s} ({res['paired_queries']} queries)  " + "   ".join(line))
        for r in ("R1", "R2"):
            verdict = "holds" if passes[r] >= 3 else "does not hold"
            print(f"  T5 statement under {r} (gap >= 10, lower bound > 0, >= 3 of {n_models} models): {verdict} ({passes[r]})")
            summary[dataset][f"T5 {r}"] = {"models_passing": passes[r], "holds": passes[r] >= 3}
    dest.write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(f"\nwrote {dest}")
