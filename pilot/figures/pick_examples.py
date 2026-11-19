import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, sys.argv[1])  # pilot/gpu, for decline_rule.py
from decline_rule import DECLINED, REFUSAL_WORDING, SPAN_RE, classify  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
runs, heldout, labels = Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4])
QWEN3, ARROW, TIMER1, RARFT, BASE = ("Qwen3-VL-8B-Instruct", "ArrowGEV-7B", "Time-R1-7B", "RA-RFT-Qwen2.5-VL-7B",
                                    "Qwen2.5-VL-7B-Instruct")
NOT_PRESENT = re.compile(r"\bnot present\b", re.IGNORECASE)
THR = 3.2499  # Qwen3-VL short-prompt grounder, development 5-point threshold (paper_numbers.py)


def read(path):
    with open(path, encoding="utf-8") as f:
        return {k: v for l in f if l.strip() for k, v in json.loads(l).items()}


def short(row):
    spans = SPAN_RE.findall(row["output"])
    out = bool(NOT_PRESENT.search(row["output"]) or REFUSAL_WORDING.search(row["output"]))
    return (None if spans else "flag") if out and not spans else ([float(spans[0][0]), float(spans[0][1])] if spans else "?")


def rarft(row):
    call, span = classify(row["output"])
    return "flag" if call in DECLINED else (span if span else "?")


def iou(a, b):
    inter = max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
    return inter / (max(a[1], b[1]) - min(a[0], b[0]))


meta = json.loads((heldout / "vneg_meta.json").read_text(encoding="utf-8"))
anno = json.loads((heldout / "vneg_anno.json").read_text(encoding="utf-8"))
acts = {}
with open(labels / "Charades_v1_test.csv", encoding="utf-8") as f:
    for r in csv.DictReader(f):
        acts[r["id"]] = [(a.split()[0], float(a.split()[1]), float(a.split()[2])) for a in r["actions"].split(";") if a]
G = {QWEN3: {k: short(r) for k, r in read(runs / QWEN3 / "charades-heldout-shortprompt.jsonl").items()}}
for t in (ARROW, TIMER1, RARFT, BASE):
    G[t] = {k: rarft(r) for k, r in read(runs / t / "charades-heldout.jsonl").items()}
fw = {**read(runs / QWEN3 / "charades-heldout-yesno.jsonl"), **read(runs / QWEN3 / "charades-heldout-other-yesno.jsonl")}
bw = {**read(runs / QWEN3 / "charades-heldout-yesno-bwd.jsonl"), **read(runs / QWEN3 / "charades-heldout-other-yesno-bwd.jsonl")}
m = lambda r: r["logit_yes"] - r["logit_no"]
by_q = defaultdict(dict)
for k, v in meta.items():
    by_q[int(k.split(":")[0])][v["tier"]] = k
rows = []
for q, d in by_q.items():
    if not all(t in d for t in ("pos", "random", "same_object", "reverse")):
        continue
    own, rnd, same, rev = (d[t] for t in ("pos", "random", "same_object", "reverse"))
    g = G[QWEN3]
    if not (isinstance(g[own], list) and isinstance(g[rev], list) and g[rnd] == "flag"):
        continue
    gt = anno[q]["timestamp"]
    i = iou(g[own], gt)
    flip_own, flip_rev = m(bw[own]) - m(fw[own]), m(bw[rev]) - m(fw[rev])
    if i < 0.5 or not (flip_rev > THR and flip_own <= THR):
        continue
    rv = meta[rev]["shown"]
    opp = [(s, e) for c, s, e in acts[rv] if c == meta[rev]["reverse_class"]]
    others = sum(isinstance(G[t][rev], list) for t in (ARROW, TIMER1, RARFT, BASE))
    rows.append({"q": q, "query": anno[q]["query_text"], "target": meta[own]["target_name"], "own": meta[own]["shown"],
                 "random": meta[rnd]["shown"], "same_object": meta[same]["shown"], "reverse": rv, "gt": gt,
                 "own_len": meta[own]["shown_length"], "rev_len": meta[rev]["shown_length"],
                 "span_own": g[own], "iou": round(i, 2), "span_rev": g[rev], "same": g[same] if g[same] == "flag" else "span",
                 "opp_label": opp, "others_answer_rev": others,
                 "yn_own": round(m(fw[own]), 2), "yn_rev": round(m(fw[rev]), 2), "yn_rnd": round(m(fw[rnd]), 2),
                 "flip_own": round(flip_own, 2), "flip_rev": round(flip_rev, 2),
                 "others_own_ok": sum(isinstance(G[t][own], list) and iou(sorted(G[t][own]), gt) >= 0.3 for t in (ARROW, TIMER1, RARFT, BASE))})
rows.sort(key=lambda r: (-r["others_answer_rev"], -r["others_own_ok"], len(r["query"].split()), -r["iou"]))
print(len(rows), "candidates")
for r in rows[:40]:
    print(json.dumps(r))
Path(sys.argv[5]).write_text(json.dumps(rows, indent=1), encoding="utf-8")
