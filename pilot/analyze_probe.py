import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

PILOT = Path(__file__).parent
RNG = np.random.default_rng(0)
KEEP_POSITIVES = 0.95


def half(vid):
    return "dev" if int(hashlib.md5(vid.encode()).hexdigest(), 16) % 2 == 0 else "test"


def merged_iou(pred, gt, duration):
    """IoU of the union of predicted spans with the union of true spans, on a 0.1 s grid."""
    grid = np.arange(0, duration + 0.1, 0.1)
    p = np.zeros_like(grid, dtype=bool)
    g = np.zeros_like(grid, dtype=bool)
    for s, e in pred:
        lo, hi = sorted((s, e))
        p |= (grid >= lo) & (grid < hi)
    for s, e in gt:
        g |= (grid >= s) & (grid < e)
    union = (p | g).sum()
    return float((p & g).sum() / union) if union else 0.0


def auroc_ci(labels, scores, groups, n_boot=1000):
    labels, scores, groups = map(np.asarray, (labels, scores, groups))
    point = roc_auc_score(labels, scores)
    ids = np.unique(groups)
    index = {g: np.flatnonzero(groups == g) for g in ids}
    boots = []
    for _ in range(n_boot):
        take = np.concatenate([index[g] for g in RNG.choice(ids, len(ids))])
        if len(set(labels[take])) == 2:
            boots.append(roc_auc_score(labels[take], scores[take]))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return point, lo, hi


def ece(probs, labels, bins=10):
    probs, labels = np.asarray(probs), np.asarray(labels)
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (probs >= lo) & ((probs < hi) if hi < 1 else (probs <= hi))
        if mask.any():
            total += mask.mean() * abs(probs[mask].mean() - labels[mask].mean())
    return total


def augrc(confidence, error):
    """Area under the generalised risk-coverage curve (Traub et al. 2024): accept in
    order of falling confidence; generalised risk = errors accepted / all items."""
    order = np.argsort(-np.asarray(confidence), kind="stable")
    err = np.asarray(error, dtype=float)[order]
    n = len(err)
    return float(np.mean(np.cumsum(err) / n))


def report(name):
    queries = {json.loads(l)["id"]: json.loads(l) for l in open(PILOT / "out/probe_queries.jsonl", encoding="utf-8")}
    rows = [json.loads(l) for l in open(PILOT / f"out/probe_{name}.jsonl", encoding="utf-8")]
    # NA-VMR's out-of-domain file repeats some (sentence, video) rows; keep the first copy.
    unique = {}
    for r in rows:
        unique.setdefault(r["id"], r)
    print(f"dropped {len(rows) - len(unique)} repeated query ids")
    rows = list(unique.values())
    for r in rows:
        q = queries[r["id"]]
        r.update(kind=q["kind"], tier=q["tier"], vid=q["vid"], pair=q["pair"], gt=q["gt"],
                 duration=q["duration"], split=half(q["vid"]))
        gap = abs(r["decoded_seconds"] - q["duration"])
        assert gap < 1.5, f"decoded length {r['decoded_seconds']:.1f} s vs annotated {q['duration']:.1f} s: {r['id']}"
    print(f"\n######## {name}: {len(rows)} queries, model {rows[0]['model']}")

    print("\n-- answer status by kind (ok = spans, empty = [], fail = unparseable, own row)")
    for pass_name in ("ground", "ground_perm"):
        table = defaultdict(Counter)
        for r in rows:
            table[r["kind"]][r[pass_name]["status"]] += 1
        for kind, c in sorted(table.items()):
            n = sum(c.values())
            print(f"  {pass_name:11s} {kind:18s} n={n:4d}  ok {c['ok'] / n:.3f}  empty {c['empty'] / n:.3f}  fail {c['fail'] / n:.3f}")
    low_mass = [r for r in rows if r["exists"]["mass"] < 0.9]
    print(f"  yes/no probe: queries where yes+no tokens carry < 90% of the mass: {len(low_mass)}")

    for r in rows:
        if r["kind"] in ("pos_timelens", "pos_legacy"):
            ok = r["ground"]["status"] == "ok"
            r["iou"] = merged_iou(r["ground"]["spans"], r["gt"], r["duration"]) if ok else 0.0
    for kind, label in (("pos_timelens", "Charades-TimeLens (cleaned spans)"),
                        ("pos_legacy", "legacy Charades-STA spans")):
        pos = [r for r in rows if r["kind"] == kind]
        if not pos:
            continue
        ious = np.array([r["iou"] for r in pos])
        print(f"\n-- grounding on {label} positives (n={len(pos)}, low-res pilot budget):"
              f" mIoU {100 * ious.mean():.1f}, R@0.5 {100 * (ious >= 0.5).mean():.1f}, R@0.7 {100 * (ious >= 0.7).mean():.1f}")
        rho_p = spearmanr([r["exists"]["p_yes"] for r in pos], ious)
        rho_l = spearmanr([r["ground"]["mean_logp"] for r in pos], ious)
        print(f"   does a score predict localisation quality on positives? Spearman with IoU:"
              f" P(yes) {rho_p.statistic:.3f} (p={rho_p.pvalue:.3g}), mean token log-prob {rho_l.statistic:.3f} (p={rho_l.pvalue:.3g})")

    for split in ("dev", "test"):
        part = [r for r in rows if r["split"] == split]
        pairs = defaultdict(dict)
        for r in part:
            if r["kind"] in ("pos_legacy", "neg_in_domain"):
                pairs[r["pair"]][r["kind"]] = r
        print(f"\n==== {split.upper()} half: {len(part)} queries")
        paired = [(r["pos_legacy"], r["neg_in_domain"]) for r in pairs.values() if len(r) == 2]
        exist_rows = [r for r in part if r["kind"] in ("pos_legacy", "neg_in_domain")]
        labels = [int(r["kind"] == "pos_legacy") for r in exist_rows]
        groups = [r["vid"] for r in exist_rows]
        if len(set(labels)) < 2:
            print("  fewer than two classes in this half; skipped")
            continue
        for score_name, getter in (("P(yes)", lambda r: r["exists"]["p_yes"]),
                                   ("grounding mean log-prob", lambda r: r["ground"]["mean_logp"])):
            a, lo, hi = auroc_ci(labels, [getter(r) for r in exist_rows], groups)
            print(f"  AUROC positive vs in-domain negative, {score_name}: {a:.3f} (video bootstrap {lo:.3f} to {hi:.3f}), n={len(exist_rows)}")
        if paired:
            wins = np.mean([p["exists"]["p_yes"] > n["exists"]["p_yes"] for p, n in paired])
            print(f"  same sentence, own video vs moved video: P(yes) higher in own video for {wins:.3f} of {len(paired)} pairs")
        by_tier = defaultdict(list)
        for p, n in paired:
            by_tier[p["tier"]].append((p["exists"]["p_yes"], n["exists"]["p_yes"]))
        for tier, vals in sorted(by_tier.items()):
            if len(vals) >= 8:
                pos_s, neg_s = zip(*vals)
                a = roc_auc_score([1] * len(pos_s) + [0] * len(neg_s), list(pos_s) + list(neg_s))
                print(f"    tier {tier:40s} pairs={len(vals):3d}  AUROC {a:.3f}")
        ood = [r for r in part if r["kind"] == "neg_out_of_domain"]
        pos_rows = [r for r in part if r["kind"] == "pos_legacy"]
        if ood and pos_rows:
            a = roc_auc_score([1] * len(pos_rows) + [0] * len(ood),
                              [r["exists"]["p_yes"] for r in pos_rows + ood])
            print(f"  AUROC positive vs out-of-domain negative, P(yes): {a:.3f} (n_ood={len(ood)})")
        probs = [r["exists"]["p_yes"] for r in exist_rows]
        print(f"  ECE of raw P(yes) as P(event present), 10 bins, this mix ({np.mean(labels):.2f} positive): {ece(probs, labels):.3f}")

        # Same sentences on both sides (legacy positives, their moved negatives), so
        # wording cannot help; positives are scored on legacy spans, which are noisy.
        mix = [r for r in part if r["kind"] in ("pos_legacy", "neg_in_domain")]
        error = np.array([int(r["iou"] < 0.5) if r["kind"] == "pos_legacy" else int(r["ground"]["status"] != "empty")
                          for r in mix])
        conf_p = np.array([r["exists"]["p_yes"] for r in mix])
        conf_l = np.array([r["ground"]["mean_logp"] for r in mix])
        print(f"  selective grounding on the paired set, n={len(mix)}: error = span with IoU < 0.5 on a positive,"
              f" or any span on a negative; risk when answering everything {error.mean():.3f}")
        print(f"    AUGRC (lower is better): P(yes) {augrc(conf_p, error):.4f}, log-prob {augrc(conf_l, error):.4f},"
              f" random {np.mean(error) / 2:.4f}, oracle {augrc(-error, error):.4f}")
        if split == "dev":
            dev_pos = [r["exists"]["p_yes"] for r in part if r["kind"] == "pos_legacy"]
            threshold = float(np.quantile(dev_pos, 1 - KEEP_POSITIVES))
            print(f"  fitted on dev: P(yes) threshold keeping {KEEP_POSITIVES:.0%} of positives = {threshold:.4f}")
        else:
            for kind in ("pos_legacy", "neg_in_domain", "neg_out_of_domain"):
                vals = [r["exists"]["p_yes"] for r in part if r["kind"] == kind]
                if vals:
                    print(f"  test, dev threshold applied: {kind:18s} accepted {np.mean(np.array(vals) >= threshold):.3f} (n={len(vals)})")
            hard = [r["exists"]["p_yes"] for r in part if r["kind"] == "neg_in_domain"
                    and r["tier"] in ("same object", "same object and verb, different action")]
            easy = [r["exists"]["p_yes"] for r in part if r["kind"] == "neg_in_domain"
                    and r["tier"] in ("nothing shared", "same verb")]
            print(f"  test rejection rate, easy in-domain negatives {np.mean(np.array(easy) < threshold):.3f} (n={len(easy)}),"
                  f" hard (shared object) {np.mean(np.array(hard) < threshold):.3f} (n={len(hard)})")


def compare(name_a, name_b, n_boot=2000):
    """Existence AUROC of two models on the identical paired queries; bootstrap over pairs."""
    runs = []
    for name in (name_a, name_b):
        rows = {json.loads(l)["id"]: json.loads(l) for l in open(PILOT / f"out/probe_{name}.jsonl", encoding="utf-8")}
        runs.append(rows)
    queries = {json.loads(l)["id"]: json.loads(l) for l in open(PILOT / "out/probe_queries.jsonl", encoding="utf-8")}
    pairs = sorted({q["pair"] for i, q in queries.items() if q["pair"] and all(f"{q['pair']}_{s}" in r for r in runs for s in ("pos", "neg"))})
    print(f"\n######## {name_a} vs {name_b} on {len(pairs)} identical sentence pairs")

    def auc(run, chosen):
        scores = [run[f"{p}_pos"]["exists"]["p_yes"] for p in chosen] + [run[f"{p}_neg"]["exists"]["p_yes"] for p in chosen]
        return roc_auc_score([1] * len(chosen) + [0] * len(chosen), scores)

    a, b = auc(runs[0], pairs), auc(runs[1], pairs)
    diffs = []
    for _ in range(n_boot):
        chosen = list(RNG.choice(pairs, len(pairs)))
        diffs.append(auc(runs[0], chosen) - auc(runs[1], chosen))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    print(f"  existence AUROC: {name_a} {a:.3f}, {name_b} {b:.3f}, difference {a - b:+.3f} (pair bootstrap {lo:+.3f} to {hi:+.3f})")
    for kind in ("pos", "neg"):
        for run_name, run in zip((name_a, name_b), runs):
            empty = np.mean([run[f"{p}_{kind}"]["ground_perm"]["status"] == "empty" for p in pairs])
            print(f"  [] under the permissive prompt, {kind}: {run_name} {empty:.3f}")


for out_name in sys.argv[1:]:
    report(out_name)
if len(sys.argv) == 3:
    compare(sys.argv[1], sys.argv[2])
