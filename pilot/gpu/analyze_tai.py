import json
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))  # decline_rule.py sits next to this file
from decline_rule import DECLINED, classify  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
heldout, dev_runs, ho_runs, dev_summary = (Path(a) for a in sys.argv[1:5])
tags = sys.argv[5:]
BUDGETS, DRAWS = (5.0, 10.0), 2000
WORDING = {"Time-R1-7B"}  # reported beside the pre-registered rule, as in rounds 2 to 8
HOLDING = {"297:2", "299:2", "307:2", "314:2", "327:2", "349:2", "359:2", "377:2", "379:2", "389:2", "395:2", "396:2",
           "404:2", "445:2"}  # D-030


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
    own = sorted((score[o] for o, _ in pairs if not declined[o]), reverse=True)
    allowed = int(budget / 100 * len(pairs) + 1e-9)
    t = own[allowed] if allowed < len(own) else float("-inf")
    return 100 * sum(1 for _, r in pairs if not declined[r] and score[r] > t) / len(pairs), t


def frozen(pairs, rule, declined):
    cost = sum(1 for o, _ in pairs if not declined[o] and rule(o))
    gain = sum(1 for _, r in pairs if not declined[r] and rule(r))
    return 100 * cost / len(pairs), 100 * gain / len(pairs)


def interval(values):
    s = sorted(values)
    return s[int(0.025 * len(s))], s[int(0.975 * len(s)) - 1]


def pairs_of(keys):
    return sorted((r.split(":")[0] + ":0", r) for r in keys if not r.endswith(":0"))


ho_anno = json.loads((heldout / "vneg_anno.json").read_text(encoding="utf-8"))
ho_meta = json.loads((heldout / "vneg_meta.json").read_text(encoding="utf-8"))
dev_thr = json.loads(dev_summary.read_text(encoding="utf-8"))["models"]
by_query = defaultdict(dict)
for k, m in ho_meta.items():
    by_query[int(k.split(":")[0])][m["tier"]] = k
ho_pairs = sorted((d["pos"], d["reverse"]) for d in by_query.values() if "reverse" in d)
paired_q = sorted(q for q, d in by_query.items() if "reverse" in d)
kinds = {"own": [o for o, _ in ho_pairs], "random": sorted(d["random"] for d in by_query.values()),
         "same_object": sorted(d["same_object"] for d in by_query.values() if "same_object" in d and d["same_object"] not in HOLDING),
         "reverse": [r for _, r in ho_pairs]}
assert len(ho_pairs) == 295 and len(kinds["random"]) == 450 and len(kinds["same_object"]) == 342, {k: len(v) for k, v in kinds.items()}
ho_videos = defaultdict(list)
for q in by_query:
    ho_videos[ho_anno[q]["video"]].append(q)
ho_video_ids = sorted(ho_videos)
print(f"held-out: {len(ho_pairs)} pairs, kinds {dict((k, len(v)) for k, v in kinds.items())}")

summary = {}
for tag in tags:
    D, H = dev_runs / tag, ho_runs / tag
    beta = json.loads((H / "tai-beta-choice.json").read_text(encoding="utf-8"))["chosen_beta"]  # select_tai_beta.py
    g_dev = read(D / "charades-vneg.jsonl")
    a_dev = read(D / f"charades-vneg-tai-yesno-b{beta:g}.jsonl")
    g = read(H / "charades-heldout.jsonl")
    g_tai = read(H / "charades-heldout-tai.jsonl")
    fw = {**read(H / "charades-heldout-yesno.jsonl"), **read(H / "charades-heldout-other-yesno.jsonl")}
    bw = {**read(H / "charades-heldout-yesno-bwd.jsonl"), **read(H / "charades-heldout-other-yesno-bwd.jsonl")}
    a_ho = {**read(H / "charades-heldout-tai-yesno.jsonl"), **read(H / "charades-heldout-other-tai-yesno.jsonl")}
    assert {r["tai_beta"] for x in (a_dev, a_ho, g_tai) for r in x.values()} == {beta}, f"{tag}: rows use another strength"
    assert len({r["tai_profile_sha256"] for x in (a_dev, a_ho, g_tai) for r in x.values()}) == 1, f"{tag}: more than one profile"
    dev_pairs = pairs_of(a_dev)
    all_keys = [k for v in kinds.values() for k in v]
    assert len(a_dev) == 900 and len(dev_pairs) == 450, f"{tag}: development TAI rows {len(a_dev)}"
    assert len(g_tai) == len(g) == 1551 and set(g_tai) == set(g), f"{tag}: TAI grounding rows {len(g_tai)}"
    assert set(all_keys) <= set(a_ho) and set(all_keys) <= set(fw) and set(all_keys) <= set(bw), f"{tag}: yes/no rows missing"
    off = [k for k in all_keys if a_ho[k]["frames_tchw"] != g[k]["frames_tchw"] or g_tai[k]["frames_tchw"] != g[k]["frames_tchw"]]
    assert not off, f"{tag}: {len(off)} TAI rows differ from the plain run's frames, e.g. {off[:3]}"
    tau = [a_ho[k]["tai_tau_rel"] for k in all_keys] + [g_tai[k]["tai_tau_rel"] for k in g_tai]
    assert all(t is not None and math.isfinite(t) and t > 0 for t in tau), f"{tag}: tau missing, zero or not finite"
    assert all(math.isfinite(margin(x[k])) for x in (fw, bw, a_ho) for k in all_keys), f"{tag}: a score is not a number"

    out = {}
    for rule_name, wording in (("pre-registered", False), ("wording", True)):
        if wording and tag not in WORDING:
            continue
        cls = {k: classify(v["output"], mixed_by_wording=wording)[0] for k, v in g.items()}
        cls_tai = {k: classify(v["output"], mixed_by_wording=wording)[0] for k, v in g_tai.items()}
        dec = {k: c in DECLINED for k, c in cls.items()}
        dec_dev = {k: classify(g_dev[k]["output"], mixed_by_wording=wording)[0] in DECLINED for k in a_dev}
        t_tai = best_gain(dev_pairs, {k: -margin(a_dev[k]) for k in a_dev}, dec_dev, 5.0)[1]
        t_abs, t_flip = (dev_thr[tag][rule_name]["B5"][n]["threshold"] for n in ("ABS", "FLIP"))
        score = {"ABS": {k: -margin(fw[k]) for k in all_keys}, "FLIP": {k: margin(bw[k]) - margin(fw[k]) for k in all_keys},
                 "TAI-A": {k: -margin(a_ho[k]) for k in all_keys}}
        rules = {"alone": lambda k: False, "ABS": lambda k: score["ABS"][k] > t_abs,
                 "FLIP": lambda k: score["FLIP"][k] > t_flip, "TAI-A": lambda k: score["TAI-A"][k] > t_tai,
                 "TAI-A own answer": lambda k: margin(a_ho[k]) < 0}
        declined = {n: {k: dec[k] or r(k) for k in all_keys} for n, r in rules.items()}
        declined["TAI-B"] = {k: cls_tai[k] in DECLINED for k in all_keys}

        def rate(n, ks):
            return 100 * sum(declined[n][k] for k in ks) / len(ks)

        def gap(n, qs):
            return rate(n, [by_query[q]["random"] for q in qs]) - rate(n, [by_query[q]["reverse"] for q in qs])

        rng, draws = random.Random(0), []
        for _ in range(DRAWS):
            qs = [q for v in (rng.choice(ho_video_ids) for _ in ho_video_ids) for q in ho_videos[v] if q in set(paired_q)]
            ps = [(by_query[q]["pos"], by_query[q]["reverse"]) for q in qs]
            x = {("gap", n): gap(n, qs) for n in declined}
            x.update({("frozen", n): frozen(ps, rules[n], dec) for n in ("ABS", "FLIP", "TAI-A", "TAI-A own answer")})
            x.update({("matched", n, b): best_gain(ps, score[n], dec, b)[0] for n in ("FLIP", "TAI-A") for b in BUDGETS})
            x["B cost"] = rate("TAI-B", [o for o, _ in ps]) - rate("alone", [o for o, _ in ps])
            x["B gain"] = rate("TAI-B", [r for _, r in ps]) - rate("alone", [r for _, r in ps])
            draws.append(x)

        unread = Counter((ho_meta[k]["tier"], "TAI" if cls_tai[k] == "no answer" else "plain") for k in all_keys
                         if cls_tai[k] == "no answer" or cls[k] == "no answer")
        print(f"\n=== {tag} ({rule_name} decline rule); thresholds ABS {t_abs:.3f}, FLIP {t_flip:.3f}, TAI-A {t_tai:.3f} "
              f"(development); unreadable answers {dict(unread)}")
        print(f"  declined %             {'own':>6s} {'random':>7s} {'same_obj':>9s} {'reverse':>8s}")
        res = {"beta": beta, "thresholds": {"ABS": t_abs, "FLIP": t_flip, "TAI-A": t_tai},
               "unread": {f"{a}|{b}": c for (a, b), c in unread.items()}}
        for n in declined:
            res[f"declined {n}"] = {kind: rate(n, ks) for kind, ks in kinds.items()}
            r = res[f"declined {n}"]
            print(f"  {n:20s} {r['own']:6.1f} {r['random']:7.1f} {r['same_object']:9.1f} {r['reverse']:8.1f}")
        print("  A, frozen development thresholds, extra declines on the 295 pairs: own (cost), reverse (gain)")
        for n in ("ABS", "FLIP", "TAI-A", "TAI-A own answer"):
            c, gn = frozen(ho_pairs, rules[n], dec)
            ci, gi = interval([x[("frozen", n)][0] for x in draws]), interval([x[("frozen", n)][1] for x in draws])
            res[f"frozen {n}"] = {"cost": [c, *ci], "gain": [gn, *gi]}
            print(f"    {n:17s} cost {c:5.1f} [{ci[0]:5.1f}, {ci[1]:5.1f}]  gain {gn:+5.1f} [{gi[0]:+5.1f}, {gi[1]:+5.1f}]")
        print("  A, matched own-video cost on held-out thresholds: FLIP minus TAI-A")
        beats = True
        for b in BUDGETS:
            d0 = best_gain(ho_pairs, score["FLIP"], dec, b)[0] - best_gain(ho_pairs, score["TAI-A"], dec, b)[0]
            lo, hi = interval([x[("matched", "FLIP", b)] - x[("matched", "TAI-A", b)] for x in draws])
            res[f"FLIP-TAI-A B{b:.0f}"] = [d0, lo, hi]
            beats &= lo > 0
            print(f"    cost <= {b:.0f}: {d0:+5.1f} [{lo:+5.1f}, {hi:+5.1f}]")
        res["FLIP beats TAI-A"] = beats
        print(f"    statement fixed before the run: FLIP {'BEATS' if beats else 'does not beat'} TAI-A at both budgets")
        bc, bg = (rate("TAI-B", [o for o, _ in ho_pairs]) - rate("alone", [o for o, _ in ho_pairs]),
                  rate("TAI-B", [r for _, r in ho_pairs]) - rate("alone", [r for _, r in ho_pairs]))
        res["B"] = {"cost": [bc, *interval([x["B cost"] for x in draws])], "gain": [bg, *interval([x["B gain"] for x in draws])]}
        print(f"  B, grounder with TAI against alone on the 295 pairs: own {bc:+.1f} [{res['B']['cost'][1]:+.1f}, "
              f"{res['B']['cost'][2]:+.1f}], reverse {bg:+.1f} [{res['B']['gain'][1]:+.1f}, {res['B']['gain'][2]:+.1f}]")
        print("  random minus reverse declined on the paired queries")
        for n in declined:
            lo, hi = interval([x[("gap", n)] for x in draws])
            res[f"gap {n}"] = [gap(n, paired_q), lo, hi]
            print(f"    {n:20s} {gap(n, paired_q):+5.1f} [{lo:+5.1f}, {hi:+5.1f}]")
        out[rule_name] = res
    summary[tag] = out

dest = ho_runs / "tai_summary.json"
dest.write_text(json.dumps({"models": summary}, indent=1), encoding="utf-8")
print(f"\nwrote {dest}")
