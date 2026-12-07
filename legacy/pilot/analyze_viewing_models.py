import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "gpu"))  # decline_rule.py
from decline_rule import DECLINED, classify  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
key_path, verdict_path, heldout, runs = (Path(a) for a in sys.argv[1:5])
extra = [tuple(a.split("=", 1)) for a in sys.argv[5:]]  # label=rows.jsonl, descriptive rows with the same keys
MODELS = ("ArrowGEV-7B", "Time-R1-7B", "RA-RFT-Qwen2.5-VL-7B", "Qwen3-VL-8B-Instruct")
HOLDING = {"297:2", "299:2", "307:2", "314:2", "327:2", "349:2", "359:2", "377:2", "379:2", "389:2", "395:2", "396:2",
           "404:2", "445:2"}  # D-030
DRAWS = 2000

key = [x for x in json.loads(key_path.read_text(encoding="utf-8")) if x["source"] == "ours"]
verdict = json.loads(verdict_path.read_text(encoding="utf-8"))["verdict"]
meta = json.loads((heldout / "vneg_meta.json").read_text(encoding="utf-8"))
assert len(key) == 210 and all(x["item"] in verdict for x in key), "the viewing summary does not cover our 210 items"
assert all(meta[x["key"]]["tier"] == x["group"] for x in key), "a study item's kind differs from the held-out set"
pending = Counter(verdict[x["item"]] for x in key if verdict[x["item"]] not in ("yes", "no"))
by = defaultdict(lambda: defaultdict(list))
for x in key:
    by[x["group"]][verdict[x["item"]]].append(x["key"])
print("study items by kind and verdict: " + "; ".join(f"{g} " + ", ".join(f"{v} {len(ks)}" for v, ks in sorted(d.items()))
                                                    for g, d in sorted(by.items())))
if pending:
    print(f"NOTE: {sum(pending.values())} items without a yes or no verdict are left out: {dict(pending)}")
viewed_random = by["random"]["yes"] + by["random"]["no"]
random_yes = len(by["random"]["yes"]) / len(viewed_random)
use_all_random = random_yes <= 0.10
all_random = sorted(k for k, m in meta.items() if m["tier"] == "random")
all_reverse = sorted(k for k, m in meta.items() if m["tier"] == "reverse")
all_same = sorted(k for k, m in meta.items() if m["tier"] == "same_object" and k not in HOLDING)
assert len(all_random) == 450 and len(all_reverse) == 295 and len(all_same) == 342
random_side = all_random if use_all_random else by["random"]["no"]
print(f"viewed random items showing the action: {len(by['random']['yes'])} of {len(viewed_random)} ({100 * random_yes:.1f}%) -> "
      f"random side = {'all 450 held-out random items' if use_all_random else 'viewed random items with verdict no'}")


def declined(rows, rule):
    out = {}
    for k, r in rows.items():
        call, span = classify(r["output"])
        if rule == "R2" and call not in DECLINED and call != "no answer":
            shown = r["frames_tchw"][0] / r["sample_fps"]
            out[k] = span[0] >= span[1] or span[0] < 0 or span[1] > shown + 1.0
        else:
            out[k] = call in DECLINED
    return out


def rate(dec, ks):
    return 100 * sum(dec[k] for k in ks) / len(ks) if ks else float("nan")


def boot(dec, video, a, b, seed=0):
    rng, vals = random.Random(seed), []
    groups = []
    for side in (a, b):
        g = defaultdict(list)
        for k in side:
            g[video[k]].append(k)
        groups.append((sorted(g), g))
    for _ in range(DRAWS):
        drawn = [[k for v in (rng.choice(ids) for _ in ids) for k in g[v]] for ids, g in groups]
        vals.append(rate(dec, drawn[0]) - rate(dec, drawn[1]))
    vals.sort()
    return vals[int(0.025 * DRAWS)], vals[int(0.975 * DRAWS) - 1]


def readout(name, rows, counted):
    res = {}
    video = {k: r["video"] for k, r in rows.items()}
    for rule in ("R1", "R2"):
        dec = declined(rows, rule)
        clean_no = by["reverse"]["no"]
        v1 = rate(dec, random_side) - rate(dec, clean_no)
        lo, hi = boot(dec, video, random_side, clean_no)
        label = rate(dec, all_random) - rate(dec, all_reverse)
        res[rule] = {"V1": [v1, lo, hi], "V2_label_gap": label, "V2_inflation": label - v1,
                     "V3_reverse_yes": rate(dec, by["reverse"]["yes"]),
                     "same_object_clean_gap": rate(dec, random_side) - rate(dec, by["same_object"]["no"]),
                     "same_object_label_gap": rate(dec, all_random) - rate(dec, all_same),
                     "same_object_yes": rate(dec, by["same_object"]["yes"])}
        r = res[rule]
        print(f"  {name:28s} {rule}: V1 clean gap {v1:+5.1f} [{lo:+5.1f}, {hi:+5.1f}] | label-based {label:+5.1f} "
              f"(inflation {label - v1:+5.1f}) | declines on reverse seen to happen {r['V3_reverse_yes']:5.1f}% "
              f"({len(by['reverse']['yes'])}) | same_object clean {r['same_object_clean_gap']:+5.1f}, label "
              f"{r['same_object_label_gap']:+5.1f}")
    res["passes"] = res["R1"]["V1"][0] >= 10 and res["R1"]["V1"][1] > 0
    if counted:
        print(f"  {'':28s} V1 under R1 {'holds' if res['passes'] else 'does not hold'} for this grounder")
    return res


def read(path):
    with open(path, encoding="utf-8") as f:
        return {k: v for l in f if l.strip() for k, v in json.loads(l).items()}


summary = {"random_side": "all" if use_all_random else "viewed_no", "pending": dict(pending), "models": {}}
print("\nV1 to V3 per grounder (decline rule R1, R2 beside; random side as above)")
n_pass = 0
for m in MODELS:
    rows = read(runs / m / "charades-heldout.jsonl")
    summary["models"][m] = readout(m, rows, True)
    n_pass += summary["models"][m]["passes"]
for label, path in extra:
    summary["models"][label] = readout(label, read(Path(path)), False)
summary["V1_holds"] = n_pass >= 3
print(f"\nstatement fixed 2026-11-13 (V1 >= 10 points, lower bound above 0, for >= 3 of 4 grounders): "
      f"{'HOLDS' if n_pass >= 3 else 'DOES NOT HOLD'} ({n_pass} of 4)" + ("; PROVISIONAL, items await verdicts" if pending else ""))
out = verdict_path.with_name("viewing_models_summary.json")
out.write_text(json.dumps(summary, indent=1), encoding="utf-8")
print(f"wrote {out}")
