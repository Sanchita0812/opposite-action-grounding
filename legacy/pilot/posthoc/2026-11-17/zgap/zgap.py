import csv
import json
import random
import sys
from collections import defaultdict
from pathlib import Path
from statistics import NormalDist

import numpy as np

sys.path.insert(0, sys.argv[1])  # pilot/gpu
from analyze_plm2 import NOT_PRESENT, parse as plm_parse  # noqa: E402
from decline_rule import DECLINED, REFUSAL_WORDING, SPAN_RE, classify  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
runs16, runs17, heldout, ratsg, flag_csv, out = (Path(a) for a in sys.argv[2:8])
Z = NormalDist().inv_cdf
DRAWS = 2000
HOLDING = {"297:2", "299:2", "307:2", "314:2", "327:2", "349:2", "359:2", "377:2", "379:2", "389:2", "395:2", "396:2",
           "404:2", "445:2"}


def read(path):
    with open(path, encoding="utf-8") as f:
        lines = [json.loads(l) for l in f if l.strip()]
    rows = {k: v for l in lines for k, v in l.items()}
    assert len(rows) == len(lines), f"{path}: {len(lines)} lines, {len(rows)} keys"
    return rows


def declined(row, short):  # as make_fig_data.py
    if short:
        return not SPAN_RE.findall(row["output"]) and bool(NOT_PRESENT.search(row["output"]) or REFUSAL_WORDING.search(row["output"]))
    return classify(row["output"])[0] in DECLINED


def four_way(row):  # as analyze_fourway.py and groupb_post2.py
    call, span = classify(row["output"])
    if call in DECLINED:
        return "declined"
    if call == "no answer":
        return "unparseable"
    shown_length = row["frames_tchw"][0] / row["sample_fps"]
    if span[0] >= span[1] or span[0] < 0 or span[1] > shown_length + 1.0:
        return "degenerate"
    return "answered"


meta = json.loads((heldout / "vneg_meta.json").read_text(encoding="utf-8"))
anno = json.loads((heldout / "vneg_anno.json").read_text(encoding="utf-8"))
by_q = defaultdict(dict)
for k, m in meta.items():
    if k not in HOLDING:
        by_q[int(k.split(":")[0])][m["tier"]] = k
paired = sorted(q for q, d in by_q.items() if "random" in d and "reverse" in d)
assert len(paired) == 295, len(paired)
need = {k for d in by_q.values() for k in d.values()}

FLAGS = {}
for tag, short, label in (("Qwen2.5-VL-7B-Instruct", False, "Qwen2.5-VL"), ("Time-R1-7B", False, "Time-R1"),
                          ("RA-RFT-Qwen2.5-VL-7B", False, "RA-RFT"), ("ArrowGEV-7B", False, "ArrowGEV"),
                          ("Qwen3-VL-8B-Instruct", True, "Qwen3-VL")):
    rows = read(runs16 / tag / f"charades-heldout{'-shortprompt' if short else ''}.jsonl")
    FLAGS[label] = {k: declined(r, short) for k, r in rows.items()}
FLAGS["RaTSG"] = {k: v["flagged"] for k, v in read(ratsg / "charades-heldout.jsonl").items() if k not in HOLDING}
FLAGS["PerceptionLM"] = {k: plm_parse(r)[0] == "declined" for k, r in read(runs16 / "Perception-LM-8B" / "charades-heldout-plm_does.jsonl").items()}
FLAGS["PerceptionLM, plm_when"] = {k: plm_parse(r)[0] == "declined" for k, r in read(runs17 / "Perception-LM-8B" / "charades-heldout-plm_when.jsonl").items()}
q3 = read(runs16 / "Qwen3-VL-8B-Instruct" / "charades-heldout.jsonl")
fw = {k: four_way(r) for k, r in q3.items()}
FLAGS["Qwen3-VL, RA-RFT prompt"] = {k: classify(r["output"])[0] in DECLINED for k, r in q3.items()}
FLAGS["Qwen3-VL, RA-RFT prompt, empty as decline"] = {k: fw[k] in ("declined", "degenerate") for k in q3}
for n, f in FLAGS.items():
    assert need <= set(f), f"{n}: {len(need - set(f))} test items have no row"
print("rows: every test item has a flag for all", len(FLAGS), "readings")
print("Qwen3-VL under RA-RFT's prompt, four-way counts on test items:",
      dict(sorted(defaultdict(int, {c: sum(fw[k] == c for k in need) for c in set(fw.values())}).items())))


def clusters_of(pool):
    c = defaultdict(list)
    for q in pool:
        c[anno[q]["video"]].append(q)
    return c


def boot(stat, pool):  # gap_ci's draws: sorted video ids, Random(0), 2,000 draws, indices 50 and 1949
    c = clusters_of(pool)
    ids, rng = sorted(c), random.Random(0)
    vals = sorted(stat([q for v in (rng.choice(ids) for _ in ids) for q in c[v]]) for _ in range(DRAWS))
    return vals[50], vals[1949]


def rate(flag, kind, qs):
    return float(np.mean([flag[by_q[q][kind]] for q in qs]))


def zr(flag, kind, qs):
    n = len(qs)
    return Z(min(max(rate(flag, kind, qs), 0.5 / n), 1 - 0.5 / n))


def pts(flag, a, b):
    return lambda qs: 100 * (rate(flag, a, qs) - rate(flag, b, qs))


def zg(flag, a, b):
    return lambda qs: zr(flag, a, qs) - zr(flag, b, qs)


csv_rows = {r["grounder"]: r for r in csv.DictReader(open(flag_csv, encoding="utf-8"))}
print("\n=== check: rate-point gaps and intervals against flag_rates.csv (Table 1)")
bad = []
for n, r in csv_rows.items():
    g = pts(FLAGS[n], "random", "reverse")
    got, (lo, hi) = g(paired), boot(g, paired)
    want = [float(r[c]) for c in ("gap", "gap_lo", "gap_hi")]
    ok = all(abs(x - y) < 0.051 for x, y in zip((got, lo, hi), want))
    bad += [] if ok else [n]
    print(f"  {n:13s} {got:+.1f} [{lo:+.1f}, {hi:+.1f}] against {want[0]:+.1f} [{want[1]:+.1f}, {want[2]:+.1f}] {'equal' if ok else 'DIFFERENT'}")
assert not bad, f"gaps differ from Table 1 for {bad}"

with_so = [q for q in paired if "same_object" in by_q[q]]
pool_rs = sorted(q for q, d in by_q.items() if "random" in d and "same_object" in d)
print(f"\n=== Z1: gaps in z units, test set (paired queries {len(paired)}; random and same_object {len(pool_rs)}; "
      f"same_object and reverse {len(with_so)}); 95% intervals over own videos")
summary = {}
order = ("Qwen2.5-VL", "Qwen3-VL", "Time-R1", "ArrowGEV", "PerceptionLM", "PerceptionLM, plm_when", "RA-RFT", "RaTSG",
         "Qwen3-VL, RA-RFT prompt", "Qwen3-VL, RA-RFT prompt, empty as decline")
for n in order:
    f = FLAGS[n]
    res = {}
    for a, b, pool in (("random", "reverse", paired), ("random", "same_object", pool_rs), ("same_object", "reverse", with_so)):
        p, z = pts(f, a, b), zg(f, a, b)
        res[f"{a}-{b}"] = {"points": [p(pool), *boot(p, pool)], "z": [z(pool), *boot(z, pool)]}
    summary[n] = res
    m, s1, s2 = res["random-reverse"], res["random-same_object"], res["same_object-reverse"]
    print(f"  {n:42s} random-reverse {m['points'][0]:+5.1f} points, z {m['z'][0]:.2f} [{m['z'][1]:.2f}, {m['z'][2]:.2f}] | "
          f"random-same_object z {s1['z'][0]:.2f} [{s1['z'][1]:.2f}, {s1['z'][2]:.2f}] | same_object-reverse z "
          f"{s2['z'][0]:.2f} [{s2['z'][1]:.2f}, {s2['z'][2]:.2f}]")
main7 = ("Qwen2.5-VL", "Qwen3-VL", "Time-R1", "ArrowGEV", "PerceptionLM", "RA-RFT", "RaTSG")
zs = [summary[n]["random-reverse"]["z"][0] for n in main7]
ps = [summary[n]["random-reverse"]["points"][0] for n in main7]
print(f"  Table 1's seven rows: z {min(zs):.2f} to {max(zs):.2f} (spread {max(zs) - min(zs):.2f}, coefficient of variation "
      f"{np.std(zs) / np.mean(zs):.2f}); points {min(ps):.1f} to {max(ps):.1f} (coefficient of variation {np.std(ps) / np.mean(ps):.2f})")
print("  flag rates on the paired queries, random / reverse:")
for n in order:
    print(f"    {n:42s} {100 * rate(FLAGS[n], 'random', paired):5.1f} / {100 * rate(FLAGS[n], 'reverse', paired):5.1f}")

print("\n=== Z2: Qwen3-VL, same test items, short prompt minus RA-RFT's prompt (paired over own videos)")
for other in ("Qwen3-VL, RA-RFT prompt", "Qwen3-VL, RA-RFT prompt, empty as decline"):
    fs, fo = FLAGS["Qwen3-VL"], FLAGS[other]
    dp = lambda qs: pts(fs, "random", "reverse")(qs) - pts(fo, "random", "reverse")(qs)
    dz = lambda qs: zg(fs, "random", "reverse")(qs) - zg(fo, "random", "reverse")(qs)

    def slope(qs):
        den = zr(fs, "random", qs) - zr(fo, "random", qs)
        return (zr(fs, "reverse", qs) - zr(fo, "reverse", qs)) / den if abs(den) > 1e-9 else float("nan")

    lo_p, hi_p = boot(dp, paired)
    lo_z, hi_z = boot(dz, paired)
    lo_s, hi_s = boot(slope, paired)
    verdict = "consistent with a moved threshold" if lo_z <= 0 <= hi_z else "AGAINST a pure threshold shift"
    summary[f"Z2 against {other}"] = {"points": [dp(paired), lo_p, hi_p], "z": [dz(paired), lo_z, hi_z], "slope": [slope(paired), lo_s, hi_s]}
    print(f"  against {other:40s}: points {dp(paired):+.1f} [{lo_p:+.1f}, {hi_p:+.1f}]; z {dz(paired):+.2f} [{lo_z:+.2f}, {hi_z:+.2f}] "
          f"({verdict}); slope {slope(paired):.2f} [{lo_s:.2f}, {hi_s:.2f}]")
    print(f"     z(random), z(reverse): short {zr(fs, 'random', paired):+.2f}, {zr(fs, 'reverse', paired):+.2f}; "
          f"{other} {zr(fo, 'random', paired):+.2f}, {zr(fo, 'reverse', paired):+.2f}")
out.write_text(json.dumps(summary, indent=1), encoding="utf-8")
print("wrote", out)
