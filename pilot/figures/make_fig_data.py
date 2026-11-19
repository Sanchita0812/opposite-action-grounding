import json
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, sys.argv[1])  # pilot/gpu, for decline_rule.py
from decline_rule import DECLINED, REFUSAL_WORDING, SPAN_RE, classify  # noqa: E402

runs, heldout, ratsg, out = (Path(a) for a in sys.argv[2:6])
c3b, c3c = (json.loads(Path(a).read_text(encoding="utf-8")) for a in sys.argv[6:8])
out.mkdir(parents=True, exist_ok=True)
BASE, TIMER1, RARFT, ARROW, QWEN3 = ("Qwen2.5-VL-7B-Instruct", "Time-R1-7B", "RA-RFT-Qwen2.5-VL-7B", "ArrowGEV-7B",
                                    "Qwen3-VL-8B-Instruct")
HOLDING = {"297:2", "299:2", "307:2", "314:2", "327:2", "349:2", "359:2", "377:2", "379:2", "389:2", "395:2", "396:2",
           "404:2", "445:2"}
NOT_PRESENT = re.compile(r"\bnot present\b", re.IGNORECASE)
KINDS = ("pos", "random", "same_object", "reverse")
BS = chr(92)  # a backslash, for the TeX macro names written below
THR_SHORT = 3.2499  # reversal check for Qwen3-VL (two-sentence prompt): development, 5 points (paper_numbers.py)


def read(path):
    with open(path, encoding="utf-8") as f:
        return {k: v for l in f if l.strip() for k, v in json.loads(l).items()}


def declined(row, short):
    if short:
        return not SPAN_RE.findall(row["output"]) and bool(NOT_PRESENT.search(row["output"]) or REFUSAL_WORDING.search(row["output"]))
    return classify(row["output"])[0] in DECLINED


def margin(r):
    return r["logit_yes"] - r["logit_no"]


meta = json.loads((heldout / "vneg_meta.json").read_text(encoding="utf-8"))
anno = json.loads((heldout / "vneg_anno.json").read_text(encoding="utf-8"))
by_q = defaultdict(dict)
for k, m in meta.items():
    if k not in HOLDING:
        by_q[int(k.split(":")[0])][m["tier"]] = k
paired = sorted(q for q, d in by_q.items() if "random" in d and "reverse" in d)
clusters = defaultdict(list)
for q in paired:
    clusters[anno[q]["video"]].append(q)


def gap_ci(flag):
    g = lambda qs: 100 * (np.mean([flag[by_q[q]["random"]] for q in qs]) - np.mean([flag[by_q[q]["reverse"]] for q in qs]))
    ids, rng = sorted(clusters), random.Random(0)
    draws = sorted(g([q for v in (rng.choice(ids) for _ in ids) for q in clusters[v]]) for _ in range(2000))
    return g(paired), draws[50], draws[1949]


# Flag rate per kind of video on the test set, and the paired random-minus-opposite gap with its 95% video interval.
FLAGS = {}
for tag, short, label in ((BASE, False, "Qwen2.5-VL"), (TIMER1, False, "Time-R1"), (RARFT, False, "RA-RFT"),
                          (ARROW, False, "ArrowGEV"), (QWEN3, True, "Qwen3-VL")):
    rows = read(runs / tag / f"charades-heldout{'-shortprompt' if short else ''}.jsonl")
    FLAGS[label] = {k: declined(r, short) for k, r in rows.items()}
FLAGS["RaTSG"] = {k: v["flagged"] for k, v in read(ratsg / "charades-heldout.jsonl").items() if k not in HOLDING}
# PerceptionLM-8B with the prompt chosen on development (log 2026-11-16 and 2026-11-17), read by analyze_plm2.py's reader
from analyze_plm2 import parse as plm_parse  # noqa: E402
FLAGS["PerceptionLM"] = {k: plm_parse(r)[0] == "declined"
                         for k, r in read(runs / "Perception-LM-8B" / "charades-heldout-plm_does.jsonl").items()}
lines, table = [], ["training,grounder,own,unrelated,same_object,opposite,gap,gap_lo,gap_hi"]
for group, names in (("no task training", ("Qwen2.5-VL", "Qwen3-VL")), ("grounding training", ("Time-R1", "ArrowGEV", "PerceptionLM")),
                     ("refusal training", ("RA-RFT", "RaTSG"))):
    lines.append(f"{BS}kindgroup{{{group}}}")
    for n in names:
        rate = [100 * np.mean([FLAGS[n][x[k]] for x in by_q.values() if k in x]) for k in KINDS]
        g, lo, hi = gap_ci(FLAGS[n])
        lines.append(f"{BS}kindrow{{{n}}}" + "".join(f"{{{x:.1f}}}" for x in rate) + f"{{{g:.0f}}}{{{lo:.0f}}}{{{hi:.0f}}}")
        table.append(f"{group},{n}," + ",".join(f"{x:.1f}" for x in rate) + f",{g:.1f},{lo:.1f},{hi:.1f}")
(out / "flag_rates.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
(out / "flag_rates.csv").write_text("\n".join(table) + "\n", encoding="utf-8")
# For the diagrams: the lowest and highest flag rate over the seven grounders per kind, and how many test items each kind has.
spread = {k: [float(row.split(",")[2 + i]) for row in table[1:]] for i, k in enumerate(KINDS)}
(out / "flag_ranges.tex").write_text(
    "".join(f"{BS}kindrange{{{k.replace('_', '')}}}{{{min(v):.1f}}}{{{max(v):.1f}}}\n" for k, v in spread.items())
    + "".join(f"{BS}kindcount{{{k.replace('_', '')}}}{{{sum(k in x for x in by_q.values())}}}\n" for k in KINDS), encoding="utf-8")

# Opposite-action videos caught against false alarms on own videos, for each check used alone (295 paired queries).
rev_q = sorted(q for q, d in by_q.items() if "reverse" in d)
readers = [(runs, ARROW, "qwen25"), (runs, QWEN3, "qwen3")]
if len(sys.argv) > 8:  # the run folder holding PerceptionLM's forward, reversed and shuffled yes/no rows (log 2026-11-17)
    readers.append((Path(sys.argv[8]), "Perception-LM-8B", "plm"))
for where, tag, name in readers:
    fw, bw, sh = (read(where / tag / f"charades-heldout-yesno{s}.jsonl") for s in ("", "-bwd", "-shuf"))
    score = {"yesno": {k: -margin(fw[k]) for k in fw}, "shuffled": {k: margin(sh[k]) - margin(fw[k]) for k in fw},
             "reversal": {k: margin(bw[k]) - margin(fw[k]) for k in fw}}
    own, rev = [by_q[q]["pos"] for q in rev_q], [by_q[q]["reverse"] for q in rev_q]
    with open(out / f"curves_{name}.dat", "w") as f:
        f.write("fa yesno shuffled reversal\n")
        for fa in np.arange(0, 30.5, 1.0):
            cells = []
            for s in ("yesno", "shuffled", "reversal"):
                o = np.sort([score[s][k] for k in own])[::-1]
                n_allowed = int(round(fa / 100 * len(o)))
                thr = o[n_allowed] if n_allowed < len(o) else -np.inf
                cells.append(100 * np.mean([score[s][k] > thr for k in rev]))
            f.write(f"{fa:.0f} " + " ".join(f"{c:.1f}" for c in cells) + "\n")

# RA-RFT minus its untrained base, per kind of test item (points, 95% interval): c3b and c3c summaries.
b1, b2, f2 = c3b["B1"]["minus_base"], c3b["B2"]["minus"], c3c["F2"]["Qwen2.5-VL-7B-Instruct"]
pre = "RA-RFT-Qwen2.5-VL-7B - base | "
training = [("llmedits", b2[pre + "edit"]), ("ruleobject", f2["t_object"]), ("ruleverb", f2["t_verb"]),
            ("ruleopposite", f2["t_reverse"]), ("realrandom", b1[pre + "random"]),
            ("realsame", b1[pre + "same_object"]), ("realopposite", b1[pre + "reverse"])]
(out / "training.tex").write_text(
    "".join(f"{BS}trainrow{{{n}}}{{{g:.1f}}}{{{lo:.1f}}}{{{hi:.1f}}}\n" for n, (g, lo, hi) in training), encoding="utf-8")
(out / "training.csv").write_text(
    "item,gain,lo,hi\n" + "".join(f"{n},{g:.1f},{lo:.1f},{hi:.1f}\n" for n, (g, lo, hi) in training), encoding="utf-8")

# Qwen3-VL (two-sentence prompt) with the reversal check at its frozen development threshold: share flagged per kind of
# video before and after, on the 295 paired queries; and both readers' scores per video for the distribution plot.
fw, bw = ({**read(runs / QWEN3 / f"charades-heldout-yesno{s}.jsonl"), **read(runs / QWEN3 / f"charades-heldout-other-yesno{s}.jsonl")}
          for s in ("", "-bwd"))
contrast = {k: margin(bw[k]) - margin(fw[k]) for k in fw}
alone = FLAGS["Qwen3-VL"]
checked = {k: alone[k] or contrast[k] > THR_SHORT for k in contrast}
effect = []
for kind in KINDS:
    keys = [by_q[q][kind] for q in rev_q if kind in by_q[q]]
    effect.append((kind, len(keys), 100 * np.mean([alone[k] for k in keys]), 100 * np.mean([checked[k] for k in keys])))
(out / "check_effect.csv").write_text(
    "kind,n,alone,checked\n" + "".join(f"{k},{n},{a:.1f},{c:.1f}\n" for k, n, a, c in effect), encoding="utf-8")
(out / "check_effect.tex").write_text(
    "".join(f"{BS}checkeffect{{{k.replace('_', '')}}}{{{a:.1f}}}{{{c:.1f}}}\n" for k, n, a, c in effect), encoding="utf-8")
with open(out / "scores.csv", "w", encoding="utf-8") as f:
    f.write("reader,video,yes_minus_no,backwards_minus_forwards\n")
    for tag, reader in ((ARROW, "Qwen2.5-VL"), (QWEN3, "Qwen3-VL")):
        yf, yb = (read(runs / tag / f"charades-heldout-yesno{s}.jsonl") for s in ("", "-bwd"))
        for q in rev_q:
            for kind, video in (("pos", "own"), ("reverse", "opposite")):
                k = by_q[q][kind]
                f.write(f"{reader},{video},{margin(yf[k]):.4f},{margin(yb[k]) - margin(yf[k]):.4f}\n")
print((out / "flag_rates.tex").read_text())
print((out / "training.tex").read_text())
print((out / "check_effect.csv").read_text())
