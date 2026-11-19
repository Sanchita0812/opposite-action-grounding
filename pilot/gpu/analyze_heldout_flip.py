import csv
import json
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))  # decline_rule.py sits next to this file
from decline_rule import DECLINED, classify  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
heldout, dev_summary, pilot_map, charades = (Path(a) for a in sys.argv[1:5])
run_dirs = [Path(a) for a in sys.argv[5:]]
BUDGETS, DRAWS, MAX_COST = (5.0, 10.0), 2000, 10.0
RULES = ("ABS", "FLIP")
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


def frozen(pairs, score, declined, t):
    """Own videos (cost) and reverse videos (gain) newly declined at a fixed threshold, in points of the pairs."""
    cost = sum(1 for o, _ in pairs if not declined[o] and score[o] > t)
    gain = sum(1 for _, r in pairs if not declined[r] and score[r] > t)
    return 100 * cost / len(pairs), 100 * gain / len(pairs)


def interval(values):
    s = sorted(values)
    return s[int(0.025 * len(s))], s[int(0.975 * len(s)) - 1]


anno = json.loads((heldout / "vneg_anno.json").read_text(encoding="utf-8"))
meta = json.loads((heldout / "vneg_meta.json").read_text(encoding="utf-8"))
dev = json.loads(dev_summary.read_text(encoding="utf-8"))["models"]
seen = {v.removesuffix(".mp4") for v in json.loads(pilot_map.read_text(encoding="utf-8")).values()}
labelled = {}
with open(charades / "Charades_v1_test.csv", encoding="utf-8") as f:
    for r in csv.DictReader(f):
        labelled[r["id"]] = {a.split()[0] for a in r["actions"].split(";") if a.strip()}
pairs = sorted((k.split(":")[0] + ":0", k) for k, m in meta.items() if m["tier"] == "reverse")
assert len(pairs) == 295 and all(meta[o]["tier"] == "pos" for o, _ in pairs), "own and reverse keys do not pair up"
own_shows_opposite = {o for o, _ in pairs if meta[o]["reverse_class"] in labelled[meta[o]["shown"]]}
unseen = [(o, r) for o, r in pairs if meta[o]["shown"] not in seen]
by_video = defaultdict(list)
for o, r in pairs:
    by_video[anno[int(o.split(":")[0])]["video"]].append((o, r))
videos = sorted(by_video)
print(f"{len(pairs)} held-out pairs on {len(videos)} own videos; {len(own_shows_opposite)} own videos also show the "
      f"opposite (labels); {len(unseen)} pairs whose own video the pilot never showed")

summary = {}
for d in run_dirs:
    tag = d.name
    g, fw, bw = (read(d / f"{n}.jsonl") for n in ("charades-heldout", "charades-heldout-yesno", "charades-heldout-yesno-bwd"))
    keys = {k for p in pairs for k in p}
    assert len(g) == len(meta) == 1551 and set(g) == set(meta), f"{tag}: grounding rows {len(g)}"
    assert len(fw) == len(bw) == 590 and set(fw) == set(bw) == keys, f"{tag}: yes/no rows {len(fw)}, {len(bw)}"
    off = [k for k in keys if fw[k]["frames_tchw"] != g[k]["frames_tchw"] or bw[k]["frames_tchw"] != g[k]["frames_tchw"]]
    assert not off, f"{tag}: {len(off)} yes/no rows differ from the grounding run's frames, e.g. {off[:3]}"
    assert all(math.isfinite(margin(x[k])) for x in (fw, bw) for k in keys), f"{tag}: a score is not a number"
    assert max(abs(margin(bw[k]) - margin(fw[k])) for k in keys) > 1e-3, f"{tag}: backwards equals forwards"
    score = {"ABS": {k: -margin(fw[k]) for k in keys}, "FLIP": {k: margin(bw[k]) - margin(fw[k]) for k in keys}}

    out = {}
    for rule_name, wording in (("pre-registered", False), ("wording", True)):
        if wording and tag not in WORDING:
            continue
        classes = {k: classify(g[k]["output"], mixed_by_wording=wording)[0] for k in keys}
        declined = {k: classes[k] in DECLINED for k in keys}
        unread = Counter(meta[k]["tier"] for k in keys if classes[k] == "no answer")
        t = {n: dev[tag][rule_name]["B5"][n]["threshold"] for n in RULES}
        base_own = 100 * sum(declined[o] for o, _ in pairs) / len(pairs)
        base_rev = 100 * sum(declined[r] for _, r in pairs) / len(pairs)
        print(f"\n=== {tag} ({rule_name} decline rule): grounder alone declines {base_own:.1f}% of own and "
              f"{base_rev:.1f}% of reverse videos; unreadable answers: own {unread['pos']}, reverse {unread['reverse']}")
        res = {"base_own": base_own, "base_rev": base_rev, "unread": dict(unread), "thresholds": t}

        rng, draws = random.Random(0), []
        for _ in range(DRAWS):
            ps = [p for v in (rng.choice(videos) for _ in videos) for p in by_video[v]]
            x = {(n, "frozen"): frozen(ps, score[n], declined, t[n]) for n in RULES}
            x.update({(n, b): best_gain(ps, score[n], declined, b)[0] for n in RULES for b in BUDGETS})
            draws.append(x)

        print("  A. frozen development thresholds: own videos newly declined (cost), reverse newly declined (gain)")
        for n in RULES:
            cost, gain = frozen(pairs, score[n], declined, t[n])
            c_lo, c_hi = interval([x[(n, "frozen")][0] for x in draws])
            g_lo, g_hi = interval([x[(n, "frozen")][1] for x in draws])
            res[f"frozen_{n}"] = {"cost": [cost, c_lo, c_hi], "gain": [gain, g_lo, g_hi]}
            print(f"    {n:4s} cost {cost:5.1f} [{c_lo:5.1f}, {c_hi:5.1f}]  gain {gain:+5.1f} [{g_lo:+5.1f}, {g_hi:+5.1f}]")
        diff = [x[("FLIP", "frozen")][1] - x[("ABS", "frozen")][1] for x in draws]
        res["frozen_gain_FLIP-ABS"] = [res["frozen_FLIP"]["gain"][0] - res["frozen_ABS"]["gain"][0], *interval(diff)]
        print(f"    FLIP minus ABS gain {res['frozen_gain_FLIP-ABS'][0]:+5.1f} "
              f"[{res['frozen_gain_FLIP-ABS'][1]:+5.1f}, {res['frozen_gain_FLIP-ABS'][2]:+5.1f}]")

        print("  B. thresholds chosen on these rows: reverse declines gained at matched own-video cost")
        for b in BUDGETS:
            gb = {n: best_gain(pairs, score[n], declined, b)[0] for n in RULES}
            lo, hi = interval([x[("FLIP", b)] - x[("ABS", b)] for x in draws])
            res[f"B{b:.0f}"] = {**gb, "FLIP-ABS": [gb["FLIP"] - gb["ABS"], lo, hi]}
            print(f"    cost <= {b:.0f}: ABS {gb['ABS']:+5.1f}, FLIP {gb['FLIP']:+5.1f}, "
                  f"FLIP minus ABS {gb['FLIP'] - gb['ABS']:+5.1f} [{lo:+5.1f}, {hi:+5.1f}]")

        replicates = all(res[f"B{b:.0f}"]["FLIP-ABS"][1] > 0 for b in BUDGETS)
        transfers = res["frozen_FLIP"]["cost"][0] <= MAX_COST and res["frozen_FLIP"]["gain"][1] > 0
        res.update(replicates=replicates, transfers=transfers, confirmed=replicates and transfers)
        both = [o for o, _ in pairs if o in own_shows_opposite]
        hit = sum(1 for o in both if declined[o] or score["FLIP"][o] > t["FLIP"])
        res["own_shows_opposite_declined"] = 100 * hit / len(both)
        print(f"  beside: own videos that also show the opposite, declined with FLIP at its frozen threshold: "
              f"{100 * hit / len(both):.1f}% of {len(both)}")
        cost_u, gain_u = frozen(unseen, score["FLIP"], declined, t["FLIP"])
        res["unseen_frozen_FLIP"] = {"n": len(unseen), "cost": cost_u, "gain": gain_u}
        print(f"  beside: pairs with an own video the pilot never showed ({len(unseen)}): FLIP cost {cost_u:.1f}, "
              f"gain {gain_u:+.1f}")
        print(f"  verdict: FLIP {'CONFIRMED' if res['confirmed'] else 'not confirmed'} "
              f"(beats ABS at matched cost: {replicates}; frozen threshold transfers: {transfers})")
        out[rule_name] = res
    summary[tag] = out

pre = {t: s["pre-registered"] for t, s in summary.items()}
n_conf = sum(s["confirmed"] for s in pre.values())
n_fail = sum(not s["replicates"] for s in pre.values())
verdict = "method candidate" if n_conf >= 3 else "rejected as a method" if n_fail >= 2 else "inconclusive"
print(f"\nrule fixed before the run: FLIP confirmed for {n_conf} of {len(pre)} models; does not beat ABS at matched cost "
      f"for {n_fail} -> {verdict}")
dest = run_dirs[0].parent / "heldout_flip_summary.json"
dest.write_text(json.dumps({"models": summary, "confirmed": n_conf, "verdict": verdict}, indent=1), encoding="utf-8")
print(f"wrote {dest}")
