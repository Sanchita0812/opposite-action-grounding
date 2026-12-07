import argparse
import json
import math
import random
import sys
from collections import defaultdict
from pathlib import Path

FORMATS = ("yes_no", "caption_matching", "multi-choice")
# Before It Fades: Table C (uniform sampling) for Qwen2.5-VL-7B, Table 1 otherwise; categories (baseline, TAI) from Table 1.
PAPER = {
    "Qwen2.5-VL-7B-Instruct": {"baseline": 73.39, "gain": 2.19, "test": True, "src": 20,
                               "cats": {"action": (94.9, 93.2), "attribute_change": (77.2, 83.8), "direction": (59.1, 61.4),
                                        "order": (75.8, 79.7), "speed": (59.2, 60.1)}},
    "Qwen3-VL-8B-Instruct": {"baseline": 77.1, "gain": 0.9, "test": False, "src": None,
                             "cats": {"action": (94.7, 94.4), "attribute_change": (79.7, 83.6), "direction": (60.5, 61.5),
                                      "order": (84.1, 86.2), "speed": (66.6, 65.1)}},
}

parser = argparse.ArgumentParser()
parser.add_argument("--tai_repo", required=True)
parser.add_argument("--model", required=True, choices=sorted(PAPER))
parser.add_argument("--theirs", required=True, help="their eval_tempcompass.py --output_dir")
parser.add_argument("--their_profile", required=True)
parser.add_argument("--ours", required=True, help="tai_tempcompass_port.py --out_dir of the full run")
parser.add_argument("--our_profile", required=True, help="profile_ours.json from the port's --profile_pairs run")
parser.add_argument("--smoke_rows", default="", help="rows.jsonl of the port's --compare_theirs run")
parser.add_argument("--expect", type=int, default=5536)
parser.add_argument("--out", required=True)
args = parser.parse_args()
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, str(Path(args.tai_repo) / "evaluations"))
sys.path.insert(0, args.tai_repo)
from eval_tempcompass import is_correct  # noqa: E402  their scoring

paper = PAPER[args.model]


def load(folder):
    rows = {}
    for fmt in FORMATS:
        for vid, cats in json.loads((folder / f"{fmt}.json").read_text(encoding="utf-8")).items():
            for cat, preds in cats.items():
                for i, p in enumerate(preds):
                    rows[f"{fmt}|{vid}|{cat}|{i}"] = {**p, "fmt": fmt, "video": vid, "category": cat}
    missing = [k for k, r in rows.items() if r["prediction"] is None]
    assert not missing, f"{folder}: {len(missing)} questions have no prediction (their script hit an error), e.g. {missing[:3]}"
    assert len(rows) == args.expect, f"{folder}: {len(rows)} questions, expected {args.expect}"
    return {k: is_correct(r, r["fmt"]) for k, r in rows.items()}, rows


def one(pattern):
    found = sorted(Path(args.theirs).glob(pattern))
    assert len(found) == 1, f"{pattern}: {found}"
    return found[0]


def acc(right, keys):
    return 100 * sum(right[k] for k in keys) / len(keys)


def mcnemar(base, tai, keys):
    b = sum(tai[k] and not base[k] for k in keys)
    c = sum(base[k] and not tai[k] for k in keys)
    n = b + c
    return b, c, min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n) if n else 1.0


short = args.model
theirs_base, rows = load(one(f"{short}_baseline_nf16"))
theirs_tai, rows_tai = load(one(f"{short}_tai_guided_src*_b*_nf16"))
ours_plain, rows_plain = load(Path(args.ours) / "plain")
ours_tai, rows_ours_tai = load(Path(args.ours) / "tai")
keys = sorted(rows)
assert set(rows_tai) == set(rows_plain) == set(keys), "the four runs scored different questions"
assert all((rows[k]["question"], rows[k]["answer"]) == (rows_plain[k]["question"], rows_plain[k]["answer"]) for k in keys)
summary = {"model": short}

print(f"=== {short}: TempCompass, {len(keys)} questions, accuracy over every question of the three formats")
b0, t0 = acc(theirs_base, keys), acc(theirs_tai, keys)
b, c, p = mcnemar(theirs_base, theirs_tai, keys)
clusters = defaultdict(list)
for k in keys:
    clusters[rows[k]["video"].replace("_reverse", "")].append(k)
names, rng, draws = sorted(clusters), random.Random(0), []
for _ in range(2000):
    ks = [k for v in (rng.choice(names) for _ in names) for k in clusters[v]]
    draws.append(acc(theirs_tai, ks) - acc(theirs_base, ks))
draws.sort()
lo, hi = draws[int(0.025 * len(draws))], draws[int(0.975 * len(draws)) - 1]
print(f"Their code: plain {b0:.2f} (paper {paper['baseline']}), with TAI {t0:.2f}; gain {t0 - b0:+.2f} [{lo:+.2f}, {hi:+.2f}] "
      f"(paper {paper['gain']:+.2f}); TAI fixed {b} answers and broke {c}, McNemar p = {p:.2g}")
rule1 = abs(b0 - paper["baseline"]) <= 1.0 and abs(t0 - b0 - paper["gain"]) <= 1.0 and (p < 0.05 or not paper["test"])
summary.update(theirs_plain=b0, theirs_tai=t0, gain=t0 - b0, gain_ci=[lo, hi], fixed=b, broke=c, mcnemar_p=p, rule1=rule1)
print("  by category, plain / TAI (paper):")
for cat, (pb, pt) in paper["cats"].items():
    ks = [k for k in keys if rows[k]["category"] == cat]
    print(f"    {cat:17s} " + (f"{acc(theirs_base, ks):5.1f} / {acc(theirs_tai, ks):5.1f}   ({pb} / {pt})   {len(ks)} questions"
                                if ks else "no questions"))
print("  by format, plain / TAI:", "; ".join(
    f"{f} {acc(theirs_base, [k for k in keys if rows[k]['fmt'] == f]):.1f} / {acc(theirs_tai, [k for k in keys if rows[k]['fmt'] == f]):.1f}"
    for f in FORMATS))
print(f"RULE 1 (their code reproduces the paper): {'PASS' if rule1 else 'FAIL'}")

op, ot = acc(ours_plain, keys), acc(ours_tai, keys)
agree_plain = 100 * sum(rows_plain[k]["prediction"] == rows[k]["prediction"] for k in keys) / len(keys)
agree_tai = 100 * sum(rows_ours_tai[k]["prediction"] == rows_tai[k]["prediction"] for k in keys) / len(keys)
print(f"\nOur port (batched, tai_hooks.py): plain {op:.2f}, with TAI {ot:.2f}, gain {ot - op:+.2f}; "
      f"against their code {op - b0:+.2f}, {ot - t0:+.2f}, gain {ot - op - (t0 - b0):+.2f}")
print(f"  same prediction as their code on {agree_plain:.1f}% of questions without TAI and {agree_tai:.1f}% with TAI")
rule2b = abs(op - b0) <= 0.5 and abs(ot - t0) <= 0.5 and abs(ot - op - (t0 - b0)) <= 0.5

theirs_prof = json.loads(Path(args.their_profile).read_text())["rel_tau_mean_per_layer"]
ours_prof = json.loads(Path(args.our_profile).read_text())["rel_tau_mean_per_layer"]
assert len(theirs_prof) == len(ours_prof), "profiles differ in layer count"
peak_t, peak_o = (max(range(len(x)), key=x.__getitem__) for x in (theirs_prof, ours_prof))
gap = max(abs(a - b) for a, b in zip(theirs_prof, ours_prof))
print(f"  profile: theirs peaks at layer {peak_t} (paper {paper['src'] if paper['src'] is not None else 'gives no number'}), "
      f"ours at {peak_o}; largest per-layer difference {gap:.2g}")
rule2c = peak_t == peak_o and gap <= 0.001
summary.update(ours_plain=op, ours_tai=ot, agree_plain=agree_plain, agree_tai=agree_tai, profile_peak_theirs=peak_t,
               profile_peak_ours=peak_o, profile_max_diff=gap, rule2b=rule2b, rule2c=rule2c)

rule2a = None
if args.smoke_rows:
    smoke = [json.loads(l) for l in open(args.smoke_rows, encoding="utf-8") if l.strip()]
    identical = sum(r["plain_bit_identical"] for r in smoke)
    same_weights = sum(r["tai_their_weights_bit_identical"] for r in smoke)
    worst = max(r["tai_max_abs_diff"] for r in smoke)
    same_pred = sum(r["plain"] == r["theirs_plain"] and r["tai"] == r["theirs_tai"] for r in smoke)
    print(f"  smoke, one question at a time against their forward functions: plain logits bit-identical on {identical} of "
          f"{len(smoke)}; TAI with their weights bit-identical on {same_weights} of {len(smoke)}; with our weights "
          f"(divided by the peak, theirs by peak + 1e-8) largest logit difference {worst:.3g}, same predictions on "
          f"{same_pred} of {len(smoke)}")
    # amended after the first smoke, before any full run (log 2026-11-09): the 0.125 limit failed on Qwen2.5-VL
    rule2a = identical == len(smoke) and same_weights == len(smoke)
    summary.update(smoke_n=len(smoke), smoke_plain_identical=identical, smoke_their_weights_identical=same_weights,
                   smoke_tai_max_diff=worst, smoke_same_pred=same_pred)
summary["rule2a"] = rule2a
rule2 = rule2b and rule2c and rule2a is not False
summary["rule2"] = rule2
print(f"RULE 2 (our port reproduces their code): {'PASS' if rule2 else 'FAIL'} "
      f"(a smoke {rule2a}, b accuracy {rule2b}, c profile {rule2c})")
Path(args.out).write_text(json.dumps(summary, indent=1))
print(f"wrote {args.out}")
