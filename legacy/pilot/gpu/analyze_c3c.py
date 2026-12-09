import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline, make_union

sys.path.insert(0, str(Path(__file__).parent))  # decline_rule.py sits next to this file
from decline_rule import DECLINED, REFUSAL_WORDING, SPAN_RE, classify, iou  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
runs, heldout, dev, tflip, hi_train, out = (Path(a) for a in sys.argv[1:7])
BASE, TIMER1, RARFT, ARROW = "Qwen2.5-VL-7B-Instruct", "Time-R1-7B", "RA-RFT-Qwen2.5-VL-7B", "ArrowGEV-7B"
QWEN3, PLM = "Qwen3-VL-8B-Instruct", "Perception-LM-8B"
GROUNDERS = (BASE, TIMER1, RARFT, ARROW, QWEN3)
HOLDING = {"297:2", "299:2", "307:2", "314:2", "327:2", "349:2", "359:2", "377:2", "379:2", "389:2", "395:2", "396:2",
           "404:2", "445:2"}  # D-030, held-out only
NOT_PRESENT = re.compile(r"\bnot present\b", re.IGNORECASE)
DRAWS = 2000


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


def parse_plain(text):  # the short prompt's parser, as analyze_c3.py
    spans = SPAN_RE.findall(text)
    out_ = bool(NOT_PRESENT.search(text) or REFUSAL_WORDING.search(text))
    if spans:
        return ("mixed" if out_ else "answered"), [float(spans[0][0]), float(spans[0][1])]
    return ("declined" if out_ else "no answer"), None


def declined(row, short):
    return (parse_plain(row["output"])[0] == "declined") if short else (classify(row["output"])[0] in DECLINED)


def interval(vals):
    vals = sorted(v for v in vals if v == v)
    return vals[int(0.025 * len(vals))], vals[int(0.975 * len(vals)) - 1]


def boot(clusters, stat, seed=0):
    ids, rng = sorted(clusters), random.Random(seed)
    return interval([stat([x for v in (rng.choice(ids) for _ in ids) for x in clusters[v]]) for _ in range(DRAWS)])


def fmt(g, lo, hi):
    return f"{g:+.1f} [{lo:+.1f}, {hi:+.1f}]"


summary = {}
keyed = json.loads((tflip / "tflip_keys.json").read_text(encoding="utf-8"))
run_keys = json.loads((tflip / "tflip_run_keys.json").read_text(encoding="utf-8"))
SETS = {"held-out": (heldout, "charades-heldout", True), "development": (dev, "charades-vneg", False)}
meta = {s: json.loads((f / "vneg_meta.json").read_text(encoding="utf-8")) for s, (f, _, _) in SETS.items()}
kind_key = {}  # (set, query, kind) -> benchmark item key, for the video-side items of the same query
for s, m in meta.items():
    for k, v in m.items():
        if not (SETS[s][2] and k in HOLDING):
            kind_key[(s, int(k.split(":")[0]), v["tier"])] = k
T = {(keyed[k]["set"], keyed[k]["set_query"], keyed[k]["kind"]): k for k in run_keys}
video = {(s, q): meta[s][f"{q}:0"]["shown"] for s, q, _ in T}


def rows_of(tag):
    short = tag == QWEN3
    t = read(runs / tag / ("tflip-shortprompt.jsonl" if short else "tflip.jsonl"))
    assert set(t) == set(run_keys), f"{tag}: tflip rows cover other items"
    v = {s: read(runs / tag / f"{name}{'-shortprompt' if short else ''}.jsonl") for s, (_, name, _) in SETS.items()}
    tdec = {x: declined(t[k], short) for x, k in T.items()}
    vdec = {(s, q, kind): declined(v[s][k], short) for (s, q, kind), k in kind_key.items() if k in v[s]}
    return t, tdec, vdec


print("=== F1. The same mismatch on two sides: flipped sentence on its own video against the true sentence on the "
      "opposite-action video (rule fixed 2026-11-15)")
res1 = summary["F1"] = {}
count = 0
data = {tag: rows_of(tag) for tag in GROUNDERS}
for tag in GROUNDERS:
    _, tdec, vdec = data[tag]
    pairs = [(s, q) for (s, q, kind) in T if kind == "t_reverse" and (s, q, "reverse") in vdec]
    clusters = defaultdict(list)
    for p in pairs:
        clusters[video[p]].append(p)

    def stat(sel, tdec=tdec, vdec=vdec):
        return 100 * (np.mean([tdec[(s, q, "t_reverse")] for s, q in sel]) - np.mean([vdec[(s, q, "reverse")] for s, q in sel]))

    g, (lo, hi) = stat(pairs), boot(clusters, stat)
    ok = g >= 10 and lo > 0
    count += ok
    parts = []
    for s in SETS:
        sub = [p for p in pairs if p[0] == s]
        sc = defaultdict(list)
        for p in sub:
            sc[video[p]].append(p)
        parts.append(f"{s} {fmt(stat(sub), *boot(sc, stat))} (n {len(sub)})")
    rates = (100 * np.mean([tdec[(s, q, "t_reverse")] for s, q in pairs]), 100 * np.mean([vdec[(s, q, "reverse")] for s, q in pairs]))
    vpairs = [(s, q) for (s, q, kind) in T if kind == "t_verb" and (s, q, "same_object") in vdec]
    vcl = defaultdict(list)
    for p in vpairs:
        vcl[video[p]].append(p)

    def vstat(sel, tdec=tdec, vdec=vdec):
        return 100 * (np.mean([tdec[(s, q, "t_verb")] for s, q in sel]) - np.mean([vdec[(s, q, "same_object")] for s, q in sel]))

    vg = vstat(vpairs), *boot(vcl, vstat)
    res1[tag] = {"t_reverse_minus_reverse": [g, lo, hi], "declined": rates, "n": len(pairs), "holds": ok,
                 "t_verb_minus_same_object": list(vg), "n_verb": len(vpairs)}
    print(f"  {tag:24s} declined flipped sentence {rates[0]:5.1f}, opposite-action video {rates[1]:5.1f}; difference "
          f"{fmt(g, lo, hi)} (n {len(pairs)}) -> {'yes' if ok else 'no'}; by set: " + "; ".join(parts))
    print(f"  {'':24s} other verb in the sentence minus same-object video (held-out): {fmt(*vg)} (n {len(vpairs)})")
res1["holds"] = count >= 3
print(f"  F1 (at least +10, lower bound above 0, for at least 3 of 5): {count} of 5 -> {'HOLDS' if count >= 3 else 'DOES NOT HOLD'}")

print("\n=== F2. What refusal training changed: RA-RFT minus a baseline on the rule-made edits (rule fixed 2026-11-15)")
res2 = summary["F2"] = {}
items_by_kind = {kind: [x for x in T if x[2] == kind] for kind in ("t_object", "t_verb", "t_reverse")}
for other in (BASE, TIMER1):
    a, b = data[RARFT][1], data[other][1]

    def gain(sel, kind, a=a, b=b):
        sel = [x for x in sel if x[2] == kind]
        return 100 * (np.mean([a[x] for x in sel]) - np.mean([b[x] for x in sel]))

    allx = [x for k in items_by_kind.values() for x in k]
    clusters = defaultdict(list)
    for x in allx:
        clusters[video[x[:2]]].append(x)
    r = res2[other] = {}
    for kind in items_by_kind:
        r[kind] = [gain(allx, kind), *boot(clusters, lambda sel, kind=kind: gain(sel, kind))]
    diff = [gain(allx, "t_object") - gain(allx, "t_reverse"),
            *boot(clusters, lambda sel: gain(sel, "t_object") - gain(sel, "t_reverse"))]
    r["object_minus_reverse"] = diff
    print(f"  RA-RFT minus {other}: " + "; ".join(f"{k} {fmt(*v)} (n {len(items_by_kind[k])})" for k, v in r.items()
                                                  if k in items_by_kind) + f"; t_object minus t_reverse {fmt(*diff)}")
rb = res2[BASE]
reading_b = rb["object_minus_reverse"][0] >= 10 and rb["object_minus_reverse"][1] > 0
reading_a = all(rb[k][2] < 10 for k in items_by_kind)
res2["reading"] = "b" if reading_b and not reading_a else "a" if reading_a and not reading_b else "unresolved"
print(f"  reading (b) objects rather than actions: {'met' if reading_b else 'not met'}; reading (a) cues of LLM edits: "
      f"{'met' if reading_a else 'not met'} -> {res2['reading'].upper()}")
for tag in GROUNDERS:
    tdec = data[tag][1]
    print(f"  declined by {tag:24s} " + ", ".join(f"{k} {100 * np.mean([tdec[x] for x in v]):.1f}" for k, v in items_by_kind.items()))

print("\n=== F3. FLIP against shuffled frames, held-out, matched 5 points of own-video cost (rule fixed 2026-11-15)")
ho_meta, ho_anno = meta["held-out"], json.loads((heldout / "vneg_anno.json").read_text(encoding="utf-8"))
hq = defaultdict(dict)
for k, v in ho_meta.items():
    if k not in HOLDING:
        hq[int(k.split(":")[0])][v["tier"]] = k
paired = sorted(q for q, d in hq.items() if "reverse" in d)
assert len(paired) == 295
pcl = defaultdict(list)
for q in paired:
    pcl[ho_anno[q]["video"]].append(q)


def at_budget(sel, score, dec, budget=5.0):
    own = sorted((score[hq[q]["pos"]] for q in sel if not dec[hq[q]["pos"]]), reverse=True)
    allowed = int(budget / 100 * len(sel) + 1e-9)
    t = own[allowed] if allowed < len(own) else float("-inf")
    out_ = {kind: 100 * np.mean([not dec[hq[q][kind]] and score[hq[q][kind]] > t for q in sel if kind in hq[q]])
            for kind in ("reverse", "random", "same_object")}
    out_["macro"] = float(np.mean(list(out_.values())))
    return out_


def auroc(pos, neg):
    pos, neg = np.asarray(pos)[:, None], np.asarray(neg)[None, :]
    return float(((pos > neg) + 0.5 * (pos == neg)).mean())


res3 = summary["F3"] = {}
count = 0
for tag in (ARROW, TIMER1, RARFT, QWEN3):
    fw = {**read(runs / tag / "charades-heldout-yesno.jsonl"), **read(runs / tag / "charades-heldout-other-yesno.jsonl")}
    bw = {**read(runs / tag / "charades-heldout-yesno-bwd.jsonl"), **read(runs / tag / "charades-heldout-other-yesno-bwd.jsonl")}
    sh = {**read(runs / tag / "charades-heldout-yesno-shuf.jsonl"), **read(runs / tag / "charades-heldout-other-yesno-shuf.jsonl")}
    assert set(sh) == set(fw) == set(bw) and all(sh[k]["frames_tchw"] == fw[k]["frames_tchw"] for k in sh), f"{tag}: shuffled rows"
    g = read(runs / tag / "charades-heldout.jsonl")
    dec = {k: classify(v["output"])[0] in DECLINED for k, v in g.items()}
    score = {"plain": {k: -margin(fw[k]) for k in fw}, "FLIP": {k: margin(bw[k]) - margin(fw[k]) for k in fw},
             "SHUF": {k: margin(sh[k]) - margin(fw[k]) for k in fw}}
    pt = {n: at_budget(paired, s, dec) for n, s in score.items()}
    d = pt["FLIP"]["reverse"] - pt["SHUF"]["reverse"]
    lo, hi = boot(pcl, lambda sel: at_budget(sel, score["FLIP"], dec)["reverse"] - at_budget(sel, score["SHUF"], dec)["reverse"])
    ok = d >= 10 and lo > 0
    count += ok
    au = {n: auroc([s[hq[q]["pos"]] for q in paired], [s[hq[q]["reverse"]] for q in paired]) for n, s in score.items()}
    res3[tag] = {"at_5": pt, "FLIP_minus_SHUF_reverse": [d, lo, hi], "holds": ok,
                 "auroc_reverse_over_own": {n: 1 - v for n, v in au.items()}}
    print(f"  {tag:24s} reverse declines added: plain {pt['plain']['reverse']:+.1f}, FLIP {pt['FLIP']['reverse']:+.1f}, "
          f"SHUF {pt['SHUF']['reverse']:+.1f}; FLIP minus SHUF {fmt(d, lo, hi)} -> {'yes' if ok else 'no'}; macro plain "
          f"{pt['plain']['macro']:+.1f}, FLIP {pt['FLIP']['macro']:+.1f}, SHUF {pt['SHUF']['macro']:+.1f}; AUROC reverse over own: "
          + ", ".join(f"{n} {1 - v:.3f}" for n, v in au.items()))
res3["holds"] = count >= 3
print(f"  F3 (FLIP minus SHUF at least +10, lower bound above 0, for at least 3 of 4): {count} of 4 -> "
      f"{'HOLDS' if count >= 3 else 'DOES NOT HOLD'}")

print("\n=== F4. Text-only control: can the sentence alone tell an edit from the original? (reported)")
res4 = summary["F4"] = {}
anno = json.loads((tflip / "tflip_anno.json").read_text(encoding="utf-8"))
originals = {(smp["set"], smp["set_query"]): smp["query_text"] for smp in anno}
for kind, xs in items_by_kind.items():
    texts = [originals[x[:2]] for x in xs] + [keyed[T[x]]["query"] for x in xs]
    y = np.array([0] * len(xs) + [1] * len(xs))
    groups = [f"{x[0]}:{x[1]}" for x in xs] * 2
    pred = np.zeros(len(y))
    for tr, te in GroupKFold(n_splits=5).split(texts, y, groups):
        vec = CountVectorizer(ngram_range=(1, 2), lowercase=True).fit([texts[i] for i in tr])
        clf = LogisticRegression(max_iter=2000).fit(vec.transform([texts[i] for i in tr]), y[tr])
        pred[te] = clf.predict_proba(vec.transform([texts[i] for i in te]))[:, 1]
    res4[kind] = float(roc_auc_score(y, pred))
    print(f"  {kind:9s} n {len(xs)}: AUROC {res4[kind]:.3f} (0.5 = the text gives nothing away)")
# The cue RA-RFT could have learned: the text-only classifier of 2026-10-09 (text_only_hivtg.py), trained on its own
# training queries, scoring our originals against our edits; and whether RA-RFT's gain over the base follows it.
train = [(g["q"], int(not g["r"])) for smp in json.loads(hi_train.read_text(encoding="utf-8")) for g in smp["GRPO"]]
cue = make_pipeline(make_union(TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
                               TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=3, sublinear_tf=True)),
                    LogisticRegression(max_iter=2000, C=4.0)).fit([q for q, _ in train], [e for _, e in train])
res4["from_RA-RFT_training_queries"] = {}
for kind, xs in items_by_kind.items():
    orig_s = cue.predict_proba([originals[x[:2]] for x in xs])[:, 1]
    edit_s = cue.predict_proba([keyed[T[x]]["query"] for x in xs])[:, 1]
    a = float(roc_auc_score([0] * len(xs) + [1] * len(xs), np.concatenate([orig_s, edit_s])))
    third = np.digitize(edit_s, np.quantile(edit_s, [1 / 3, 2 / 3]))
    gains = [100 * (np.mean([data[RARFT][1][x] for x, t in zip(xs, third) if t == i])
                    - np.mean([data[BASE][1][x] for x, t in zip(xs, third) if t == i])) for i in range(3)]
    res4["from_RA-RFT_training_queries"][kind] = {"auroc": a, "gain_by_third": gains}
    print(f"  {kind:9s} classifier trained on RA-RFT's training queries: AUROC {a:.3f}; RA-RFT minus base by third of "
          f"its edit score (least to most edit-like): " + ", ".join(f"{g:+.1f}" for g in gains))

print("\n=== PerceptionLM-8B gate (rules of 2026-11-11, unchanged)")
res5 = summary["PLM_gate"] = {}
A = read(runs / PLM / "charades-vneg-plmpilot-ground-rarft.jsonl")
C = read(runs / PLM / "charades-vneg-plmpilot-ground-plain.jsonl")
Y = read(runs / PLM / "charades-vneg-plmpilot-yesno.jsonl")
assert len(A) == len(C) == len(Y) == 20 and set(A) == set(C), "the pilot has 20 items per run"


def parsed(row, short):
    call, span = parse_plain(row["output"]) if short else classify(row["output"])
    return call, span


for name, rows_, short in (("A (RA-RFT's prompt)", A, False), ("C (short prompt)", C, True)):
    own = [k for k, r in rows_.items() if r["relevant"]]
    calls = {k: parsed(rows_[k], short) for k in rows_}
    g1 = sum(calls[k][0] != "no answer" for k in own)
    g2 = sum(calls[k][0] in ("answered",) and iou(sorted(calls[k][1]), rows_[k]["gt_timestamp"]) >= 0.3 for k in own)
    dec_rev = sum(calls[k][0] in ("declined", "mixed, declined") for k in rows_ if not rows_[k]["relevant"])
    res5[name] = {"G1_parseable_own": g1, "G2_iou03_own": g2, "declined_reverse": dec_rev, "n_own": len(own)}
    print(f"  {name}: G1 parseable own {g1} of {len(own)} (need 9); G2 IoU >= 0.3 own {g2} of {len(own)} (need 4); "
          f"declined reverse {dec_rev} of {len(rows_) - len(own)}; calls {dict(Counter(c[0] for c in calls.values()))}")
g3 = sum(r["yes_no_mass"] > 0.5 for r in Y.values())
res5["G3_yes_no_mass"] = g3
passes = [n for n in res5 if isinstance(res5[n], dict) and res5[n]["G1_parseable_own"] >= 9 and res5[n]["G2_iou03_own"] >= 4]
res5["passes_under"] = passes
print(f"  G3 yes/no mass above 0.5: {g3} of 20 (need 18); passes G1 and G2 under: {passes or 'neither'} -> "
      f"{'GATE PASSED' if passes and g3 >= 18 else 'GATE FAILED'} (G4: every row below, reviewed by hand)")
for name, rows_ in (("A", A), ("C", C)):
    for k, r in rows_.items():
        print(f"    {name} {k:6s} {r['difficulty']:8s} gt {r['gt_timestamp']} len {r['shown_length']:.1f} | {r['query'][:50]:50s} | "
              f"{' '.join(r['output'].split())[-160:]}")
for k, r in Y.items():
    print(f"    yes/no {k:6s} {r['tier']:12s} {r['action'][:40]:40s} -> {r['choice']} (mass {r['yes_no_mass']:.2f}, top {r['top_token']!r})")
out.write_text(json.dumps(summary, indent=1, default=float), encoding="utf-8")
print(f"\nwrote {out}")
