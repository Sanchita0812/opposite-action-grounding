import csv
import json
import math
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))  # decline_rule.py sits next to this file
from decline_rule import DECLINED, REFUSAL_WORDING, SPAN_RE, classify, iou  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
runs, heldout, ego, spot_key, spot_answers, out = (Path(a) for a in sys.argv[1:7])
QWEN3, BASE = "Qwen3-VL-8B-Instruct", "Qwen2.5-VL-7B-Instruct"
TUNES = ("ArrowGEV-7B", "Time-R1-7B", "RA-RFT-Qwen2.5-VL-7B")
KINDS = ("pos", "random", "same_object", "reverse")
HOLDING = {"297:2", "299:2", "307:2", "314:2", "327:2", "349:2", "359:2", "377:2", "379:2", "389:2", "395:2", "396:2",
           "404:2", "445:2"}  # D-030, held-out only
NOT_PRESENT = re.compile(r"\bnot present\b", re.IGNORECASE)
DRAWS, RERUN = 2000, 104


def read(path):
    rows, lines = {}, 0
    with open(path, encoding="utf-8") as f:
        for l in f:
            if l.strip():
                lines += 1
                rows.update(json.loads(l))
    assert lines == len(rows), f"{path}: {lines} lines, {len(rows)} keys"
    return rows


def margin(r):
    return r["logit_yes"] - r["logit_no"]


def parse_plain(text):  # the short prompt's parser, as analyze_groupb.py
    spans = SPAN_RE.findall(text)
    out_ = bool(NOT_PRESENT.search(text) or REFUSAL_WORDING.search(text))
    if spans:
        return ("mixed" if out_ else "answered"), [float(spans[0][0]), float(spans[0][1])]
    return ("declined" if out_ else "no answer"), None


def four_way(row, plain=False):  # as analyze_fourway.py; the short prompt's rows parsed by parse_plain
    call, span = parse_plain(row["output"]) if plain else classify(row["output"])
    if call in DECLINED:
        return "declined", None
    if call == "no answer":
        return "unparseable", None
    shown = row["frames_tchw"][0] / row["sample_fps"]
    if span[0] >= span[1] or span[0] < 0 or span[1] > shown + 1.0:
        return "degenerate", span
    return "answered", span


def wilson(k, n, z=1.96):
    if not n:
        return float("nan"), float("nan")
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * (c - h), 100 * (c + h)


def interval(vals):
    vals = sorted(vals)
    return vals[int(0.025 * len(vals))], vals[int(0.975 * len(vals)) - 1]


def queries(meta, holding):
    by = defaultdict(dict)
    for k, m in meta.items():
        if not (holding and k in HOLDING):
            by[int(k.split(":")[0])][m["tier"]] = k
    return by


def gap_boot(dec, by_query, video_of, seed=0):
    qs = sorted(q for q, d in by_query.items() if "reverse" in d and "random" in d)
    vids = defaultdict(list)
    for q in qs:
        vids[video_of[q]].append(q)
    ids = sorted(vids)

    def gap(sel):
        return 100 * (np.mean([dec[by_query[q]["random"]] for q in sel]) - np.mean([dec[by_query[q]["reverse"]] for q in sel]))

    rng = random.Random(seed)
    draws = [gap([q for v in (rng.choice(ids) for _ in ids) for q in vids[v]]) for _ in range(DRAWS)]
    return gap(qs), *interval(draws), len(qs)


ho_meta = json.loads((heldout / "vneg_meta.json").read_text(encoding="utf-8"))
ho_anno = json.loads((heldout / "vneg_anno.json").read_text(encoding="utf-8"))
ego_meta = json.loads((ego / "vneg_meta.json").read_text(encoding="utf-8"))
ego_anno = json.loads((ego / "vneg_anno.json").read_text(encoding="utf-8"))
SETS = {"held-out": (ho_meta, queries(ho_meta, True), {i: a["video"] for i, a in enumerate(ho_anno)}),
        "Charades-Ego": (ego_meta, queries(ego_meta, False), {i: a["video"] for i, a in enumerate(ego_anno)})}
summary = {}

print("=== 1. Qwen3-VL-8B grounding with the short prompt (rule fixed 2026-11-13); RA-RFT's prompt beside")
res1 = summary["short_prompt"] = {}
for set_name, file_short, file_old in (("held-out", "charades-heldout-shortprompt", "charades-heldout"),
                                       ("Charades-Ego", "ego-shortprompt", "ego-charades")):
    meta, by_query, video_of = SETS[set_name]
    keys = sorted(k for d in by_query.values() for k in d.values())
    new, old = read(runs / QWEN3 / f"{file_short}.jsonl"), read(runs / QWEN3 / f"{file_old}.jsonl")
    assert set(new) == set(old) and set(keys) <= set(new), f"{set_name}: short-prompt rows cover other items"
    assert all(new[k]["frames_tchw"] == old[k]["frames_tchw"] and new[k]["shown"] == old[k]["shown"]
               and new[k]["query"] == old[k]["query"] for k in new), f"{set_name}: other frames, videos or queries"
    r_set = res1[set_name] = {"token_limit_hits": {"short": sum(r["hit_max_tokens"] for r in new.values()),
                                                   "RA-RFT": sum(r["hit_max_tokens"] for r in old.values())}}
    print(f"  {set_name}: answers cut at the token limit, short prompt {r_set['token_limit_hits']['short']}, "
          f"RA-RFT prompt {r_set['token_limit_hits']['RA-RFT']}")
    for prompt, rows, plain in (("short", new, True), ("RA-RFT", old, False)):
        cls = {k: four_way(rows[k], plain) for k in keys}
        r_p = r_set[prompt] = {"counts": {}, "gaps": {}}
        print(f"  {set_name}, {prompt} prompt")
        for kind in KINDS:
            ks = [k for k in keys if meta[k]["tier"] == kind]
            c = Counter(cls[k][0] for k in ks)
            r_p["counts"][kind] = dict(c) | {"n": len(ks)}
            print(f"    {kind:11s} n {len(ks):4d}: " + ", ".join(f"{x} {c[x]}" for x in ("answered", "declined", "degenerate", "unparseable")))
        for rule, as_decline in (("R1", ("declined",)), ("R2", ("declined", "degenerate"))):
            dec = {k: cls[k][0] in as_decline for k in keys}
            g, lo, hi, n = gap_boot(dec, by_query, video_of)
            rates = {kind: 100 * np.mean([dec[k] for k in keys if meta[k]["tier"] == kind]) for kind in KINDS}
            r_p["gaps"][rule] = {"gap": [g, lo, hi], "n_queries": n, "declined": rates}
            print(f"    {rule}: declined own {rates['pos']:.1f}, random {rates['random']:.1f}, same_object "
                  f"{rates['same_object']:.1f}, reverse {rates['reverse']:.1f}; random minus reverse {g:+.1f} [{lo:+.1f}, {hi:+.1f}] ({n} queries)")
        own = [k for k in keys if meta[k]["tier"] == "pos"]
        own_answers = [k for k in own if cls[k][0] in ("answered", "degenerate")]
        deg = sum(cls[k][0] == "degenerate" for k in own_answers) / max(len(own_answers), 1)
        good = sum(cls[k][0] == "answered" and iou(sorted(cls[k][1]), rows[k]["gt_timestamp"]) >= 0.3 for k in own) / len(own)
        r_p["own"] = {"degenerate_share_of_answers": deg, "iou_0.3_share": good}
        print(f"    own videos: degenerate {100 * deg:.1f}% of answers, IoU >= 0.3 on {100 * good:.1f}%")
short_ho = res1["held-out"]["short"]
t5 = all(short_ho["gaps"][r]["gap"][0] >= 10 and short_ho["gaps"][r]["gap"][1] > 0 for r in ("R1", "R2"))
main_table = short_ho["own"]["degenerate_share_of_answers"] <= 0.05 and short_ho["own"]["iou_0.3_share"] >= 0.40
res1["T5_heldout_holds"], res1["main_table"] = t5, main_table
print(f"  held-out statement (random minus reverse >= 10, lower bound above 0, R1 and R2): {'HOLDS' if t5 else 'DOES NOT HOLD'}")
print(f"  main-table rule (degenerate <= 5% of own answers, IoU >= 0.3 on >= 40% of own videos, held-out): "
      f"{'MET: the short-prompt row is the main-table row' if main_table else 'not met: supplementary development row only'}")
spot = {x["item"]: x for x in json.loads(spot_key.read_text(encoding="utf-8"))}
seen = {r["item"]: r["answer"] for r in csv.DictReader(open(spot_answers, encoding="utf-8"))}
new = read(runs / QWEN3 / "ego-shortprompt.jsonl")
print("  Charades-Ego spot-check items (one viewer), short prompt, declined:")
for label, sel in (("reverse, viewer no", lambda x, a: x["group"] == "reverse" and a == "no"),
                   ("reverse, viewer yes", lambda x, a: x["group"] == "reverse" and a == "yes"),
                   ("own, viewer yes", lambda x, a: x["group"] == "pos" and a == "yes"),
                   ("random, viewer no", lambda x, a: x["group"] == "random" and a == "no")):
    ks = [spot[i]["key"] for i in spot if sel(spot[i], seen[i])]
    k = sum(four_way(new[q], True)[0] == "declined" for q in ks)
    lo, hi = wilson(k, len(ks))
    print(f"    {label:20s} {k} of {len(ks)} [{lo:.0f}, {hi:.0f}]")

print("\n=== 2. Qwen3-VL-8B TAI-A at the five-strength choice (rule fixed 2026-11-13); 0.8 recomputed beside")


def best_gain(pairs, score, declined, budget):  # as analyze_tai.py
    own = sorted((score[o] for o, _ in pairs if not declined[o]), reverse=True)
    allowed = int(budget / 100 * len(pairs) + 1e-9)
    t = own[allowed] if allowed < len(own) else float("-inf")
    return 100 * sum(1 for _, r in pairs if not declined[r] and score[r] > t) / len(pairs), t


def frozen(pairs, rule, declined):
    return (100 * sum(1 for o, _ in pairs if not declined[o] and rule(o)) / len(pairs),
            100 * sum(1 for _, r in pairs if not declined[r] and rule(r)) / len(pairs))


ho_q = SETS["held-out"][1]
ho_pairs = sorted((d["pos"], d["reverse"]) for d in ho_q.values() if "reverse" in d)
paired_q = sorted(q for q, d in ho_q.items() if "reverse" in d)
assert len(ho_pairs) == 295
vids = defaultdict(list)
for q in paired_q:
    vids[ho_anno[q]["video"]].append(q)
D = runs / QWEN3
g_dev, g = read(D / "charades-vneg.jsonl"), read(D / "charades-heldout.jsonl")
fw = {**read(D / "charades-heldout-yesno.jsonl"), **read(D / "charades-heldout-other-yesno.jsonl")}
bw = {**read(D / "charades-heldout-yesno-bwd.jsonl"), **read(D / "charades-heldout-other-yesno-bwd.jsonl")}
dec = {k: classify(v["output"])[0] in DECLINED for k, v in g.items()}
res2 = summary["tai"] = {}
for beta, ho_files in ((1.6, ("charades-heldout-tai-yesno-b1.6", "charades-heldout-other-tai-yesno-b1.6")),
                       (0.8, ("charades-heldout-tai-yesno", "charades-heldout-other-tai-yesno"))):
    a_dev = read(D / f"charades-vneg-tai-yesno-b{beta:g}.jsonl")
    a_ho = {k: v for f in ho_files for k, v in read(D / f"{f}.jsonl").items()}
    assert {r["tai_beta"] for x in (a_dev, a_ho) for r in x.values()} == {beta}, f"rows at another strength than {beta}"
    assert all(a_ho[k]["frames_tchw"] == fw[k]["frames_tchw"] for k in a_ho), "TAI rows saw other frames"
    dev_pairs = sorted((r.split(":")[0] + ":0", r) for r in a_dev if not r.endswith(":0"))
    dec_dev = {k: classify(g_dev[k]["output"])[0] in DECLINED for k in a_dev}
    t = best_gain(dev_pairs, {k: -margin(a_dev[k]) for k in a_dev}, dec_dev, 5.0)[1]
    score = {"TAI-A": {k: -margin(a_ho[k]) for k in a_ho}, "FLIP": {k: margin(bw[k]) - margin(fw[k]) for k in fw}}
    cost, gain = frozen(ho_pairs, lambda k: score["TAI-A"][k] > t, dec)
    rng, draws = random.Random(0), []
    for _ in range(DRAWS):
        qs = [q for v in (rng.choice(sorted(vids)) for _ in vids) for q in vids[v]]
        ps = [(ho_q[q]["pos"], ho_q[q]["reverse"]) for q in qs]
        x = {"frozen": frozen(ps, lambda k: score["TAI-A"][k] > t, dec)}
        for b in (5.0, 10.0):
            x[b] = best_gain(ps, score["FLIP"], dec, b)[0] - best_gain(ps, score["TAI-A"], dec, b)[0]
        dec_t = {k: dec[k] or score["TAI-A"][k] > t for k in a_ho}
        x["gap"] = 100 * (np.mean([dec_t[ho_q[q]["random"]] for q in qs]) - np.mean([dec_t[ho_q[q]["reverse"]] for q in qs]))
        draws.append(x)
    dec_t = {k: dec[k] or score["TAI-A"][k] > t for k in a_ho}
    gap = 100 * (np.mean([dec_t[ho_q[q]["random"]] for q in paired_q]) - np.mean([dec_t[ho_q[q]["reverse"]] for q in paired_q]))
    r = res2[str(beta)] = {"threshold": t, "cost": [cost, *interval([x["frozen"][0] for x in draws])],
                           "gain": [gain, *interval([x["frozen"][1] for x in draws])],
                           "gap": [gap, *interval([x["gap"] for x in draws])]}
    for b in (5.0, 10.0):
        r[f"FLIP-TAI-A B{b:.0f}"] = [best_gain(ho_pairs, score["FLIP"], dec, b)[0] - best_gain(ho_pairs, score["TAI-A"], dec, b)[0],
                                     *interval([x[b] for x in draws])]
    print(f"  beta {beta:g}: development threshold {t:.3f}; held-out frozen cost {cost:.1f} [{r['cost'][1]:.1f}, {r['cost'][2]:.1f}], "
          f"gain {gain:+.1f} [{r['gain'][1]:+.1f}, {r['gain'][2]:+.1f}]; FLIP minus TAI-A at 5 points "
          f"{r['FLIP-TAI-A B5'][0]:+.1f} [{r['FLIP-TAI-A B5'][1]:+.1f}, {r['FLIP-TAI-A B5'][2]:+.1f}], at 10 "
          f"{r['FLIP-TAI-A B10'][0]:+.1f} [{r['FLIP-TAI-A B10'][1]:+.1f}, {r['FLIP-TAI-A B10'][2]:+.1f}]; random minus reverse "
          f"{gap:+.1f} [{r['gap'][1]:+.1f}, {r['gap'][2]:+.1f}]")
print("  (0.8 must reproduce the 2026-11-11 readout: cost 5.4, gain +9.5)")

print("\n=== 3. The base Qwen2.5-VL-7B-Instruct against its three fine-tunes (rule fixed 2026-11-13)")
res3 = summary["base"] = {"agreement": {}}
YN = {"development": (("charades-vneg-yesno-fwd",), ("charades-vneg-own-yesno", "charades-vneg-reverse-yesno")),
      "held-out": (("charades-heldout-yesno", "charades-heldout-other-yesno"),) * 2,
      "Charades-Ego": (("ego-yesno", "ego-other-yesno"),) * 2}
s1 = True
yes = {}
for set_name, (base_files, tune_files) in YN.items():
    base = {k: v for f in base_files for k, v in read(runs / BASE / f"{f}.jsonl").items()}
    yes[(set_name, BASE)] = {k: margin(v) >= 0 for k, v in base.items()}
    for tag in TUNES:
        tune = {k: v for f in tune_files for k, v in read(runs / tag / f"{f}.jsonl").items()}
        assert set(tune) == set(base), f"{set_name} {tag}: other items than the base"
        assert all(tune[k]["frames_tchw"] == base[k]["frames_tchw"] for k in base), f"{set_name} {tag}: other frames"
        yes[(set_name, tag)] = {k: margin(v) >= 0 for k, v in tune.items()}
        ks = sorted(base)
        same = float(np.mean([(margin(base[k]) >= 0) == (margin(tune[k]) >= 0) for k in ks]))
        corr = float(np.corrcoef([margin(base[k]) for k in ks], [margin(tune[k]) for k in ks])[0, 1])
        ok = same >= 0.95 and corr >= 0.98
        s1 &= ok
        res3["agreement"][f"{set_name}|{tag}"] = {"same_choice": same, "corr": corr, "ok": ok}
        print(f"  {set_name:12s} base against {tag:22s} same yes/no {100 * same:5.1f}%, margin correlation {corr:.4f}: {'ok' if ok else 'NO'}")
    by_tier = Counter(v["tier"] for v in base.values())
    say = {t: 100 * np.mean([margin(v) >= 0 for v in base.values() if v["tier"] == t]) for t in by_tier}
    print(f"  {set_name:12s} base says yes: " + ", ".join(f"{t} {v:.1f}%" for t, v in sorted(say.items())))
res3["S1_holds"] = s1
print(f"  S1 (all nine pairs: same yes/no >= 95% and correlation >= 0.98): {'HOLDS' if s1 else 'DOES NOT HOLD'}")
gb = read(runs / BASE / "charades-vneg.jsonl")
cls = {k: four_way(v) for k, v in gb.items()}
unparse = sum(c[0] == "unparseable" for c in cls.values()) / len(cls)
res3["grounding_unparseable"] = unparse
print(f"  base grounding, development, RA-RFT's prompt: unparseable {100 * unparse:.1f}% "
      f"({'one sentence only' if unparse > 0.10 else 'reported in full'})")
for kind in KINDS:
    c = Counter(cls[k][0] for k, v in gb.items() if v["difficulty"] == kind)
    print(f"    {kind:11s} " + ", ".join(f"{x} {c[x]}" for x in ("answered", "declined", "degenerate", "unparseable")))
rev = [k for k, v in yes[("development", BASE)].items() if k.split(":")[1] != "0" and not v
       and not any(yes[("development", t)][k] for t in TUNES)]
answered = {t: read(runs / t / "charades-vneg.jsonl") for t in (BASE, *TUNES)}
res3["all_say_no"] = {t: float(np.mean([classify(rows[k]["output"])[0] not in DECLINED for k in rev])) for t, rows in answered.items()}
print(f"  development reverse videos where all four Qwen2.5-VL models say no ({len(rev)}): answered with a span by "
      + ", ".join(f"{t} {100 * v:.1f}%" for t, v in res3["all_say_no"].items()))

print("\n=== 4. Run-to-run check, first 104 Charades-Ego items (rule fixed 2026-11-13)")
res4 = summary["rerun"] = {}
caveat = 0.0
for tag in ("ArrowGEV-7B", QWEN3):
    y = {n: read(runs / tag / f"ego-yesno{n}.jsonl") for n in ("-rerun1", "-rerun2", "")}
    gr = {n: read(runs / tag / f"ego-charades{n}.jsonl") for n in ("-rerun1", "-rerun2", "")}
    yk, gk = sorted(y["-rerun1"]), sorted(gr["-rerun1"])
    assert len(yk) == len(gk) == RERUN and set(yk) == set(y["-rerun2"]) and set(gk) == set(gr["-rerun2"])
    assert yk == sorted(y[""])[:RERUN], f"{tag}: the yes/no rerun covers other items than the first 104"
    assert set(gk) <= set(gr[""]), f"{tag}: the grounding rerun covers items the original run does not have"
    for a, b, label in (("-rerun1", "-rerun2", "within this session"), ("-rerun1", "", "across sessions")):
        assert all(y[a][k]["frames_tchw"] == y[b][k]["frames_tchw"] for k in yk)
        d = np.array([abs(margin(y[a][k]) - margin(y[b][k])) for k in yk])
        flip_yn = float(np.mean([(margin(y[a][k]) >= 0) != (margin(y[b][k]) >= 0) for k in yk]))
        same_text = float(np.mean([gr[a][k]["output"] == gr[b][k]["output"] for k in gk]))
        flip_cls = float(np.mean([four_way(gr[a][k])[0] != four_way(gr[b][k])[0] for k in gk]))
        res4[f"{tag}|{label}"] = {"yesno_identical": int((d == 0).sum()), "yesno_max": float(d.max()),
                                  "yesno_median": float(np.median(d)), "yesno_choice_differs": flip_yn,
                                  "ground_same_text": same_text, "ground_class_differs": flip_cls}
        if label == "across sessions":
            caveat = max(caveat, flip_yn, flip_cls)
        print(f"  {tag:22s} {label:19s} yes/no: identical margins {int((d == 0).sum())} of {RERUN}, largest difference "
              f"{d.max():.3f}, median {np.median(d):.3f}, choice differs on {100 * flip_yn:.1f}% | grounding: same text on "
              f"{100 * same_text:.1f}%, class differs on {100 * flip_cls:.1f}%")
res4["caveat_share"] = caveat
print(f"  statement: across sessions the largest share of changed decisions is {100 * caveat:.1f}% -> "
      + ("every rate carries a run-to-run caveat with this share" if caveat > 0.02 else "no run-to-run caveat needed (at most 2%)"))
out.write_text(json.dumps(summary, indent=1, default=float), encoding="utf-8")
print(f"\nwrote {out}")
