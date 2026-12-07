import csv
import json
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, sys.argv[1])  # pilot/gpu, for decline_rule.py
from decline_rule import REFUSAL_WORDING, SPAN_RE  # noqa: E402

runs, heldout, labels, videos, fig_dir, spec_path = (Path(a) for a in sys.argv[2:8])
spec = json.loads(spec_path.read_text(encoding="utf-8"))
QWEN3 = "Qwen3-VL-8B-Instruct"
NOT_PRESENT = re.compile(r"\bnot present\b", re.IGNORECASE)
W, H = spec.get("size", [480, 270])


def read(path):
    with open(path, encoding="utf-8") as f:
        return {k: v for l in f if l.strip() for k, v in json.loads(l).items()}


def margin(r):
    return r["logit_yes"] - r["logit_no"]


def pack(intervals):
    """Rows for a label sheet: each (role, start, end) goes on the first row where it does not overlap what is there."""
    rows, placed = [], []
    for role, s, e in sorted(intervals, key=lambda x: ("qosx".index(x[0]), x[1])):
        row = next((i for i, end in enumerate(rows) if s >= end + 0.4), len(rows))
        rows[row:row + 1] = [e]
        placed.append((row, s, e, role))
    return placed


meta = json.loads((heldout / "vneg_meta.json").read_text(encoding="utf-8"))
anno = json.loads((heldout / "vneg_anno.json").read_text(encoding="utf-8"))
obj_of = dict(l.split()[:2] for l in (labels / "Charades_v1_mapping.txt").read_text(encoding="utf-8").splitlines())
acts = {}
with open(labels / "Charades_v1_test.csv", encoding="utf-8") as f:
    for r in csv.DictReader(f):
        acts[r["id"]] = [(a.split()[0], float(a.split()[1]), float(a.split()[2])) for a in r["actions"].split(";") if a]
ground = read(runs / QWEN3 / "charades-heldout-shortprompt.jsonl")
fw = {**read(runs / QWEN3 / "charades-heldout-yesno.jsonl"), **read(runs / QWEN3 / "charades-heldout-other-yesno.jsonl")}
bw = {**read(runs / QWEN3 / "charades-heldout-yesno-bwd.jsonl"), **read(runs / QWEN3 / "charades-heldout-other-yesno-bwd.jsonl")}
by_q = defaultdict(dict)
for k, v in meta.items():
    by_q[int(k.split(":")[0])][v["tier"]] = k

name, q = spec["name"], spec["q"]
lines = [f"% {name}: test-set query {q}, grounder {QWEN3} (two-sentence prompt). Written by make_example.py.",
         f"/ex/{name}/query/.initial={{{anno[q]['query_text']}}},"]
(fig_dir / "frames").mkdir(parents=True, exist_ok=True)
for kind in spec.get("kinds", ["pos", "random", "same_object", "reverse"]):
    key = by_q[q][kind]
    m, row = meta[key], ground[key]
    vid, dur = m["shown"], float(m["shown_length"])
    times = spec["times"][kind]
    assert all(0 <= t <= dur for t in times), (kind, times, dur)
    up = spec.get("crop", {}).get(kind, 0.5)  # where the crop window sits: 0 = top or left edge, 1 = bottom or right edge
    box = spec.get("box", {}).get(kind)  # or an explicit window in source pixels: width, height, left, top
    view = (f"crop={box[0]}:{box[1]}:{box[2]}:{box[3]},scale={W}:{H}" if box else
            f"scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H}:(iw-{W})*{up}:(ih-{H})*{up}")
    for i, t in enumerate(times):
        dst = fig_dir / "frames" / f"{name}_{kind}_{i}.jpg"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{t:.2f}", "-i", str(videos / f"{vid}.mp4"), "-frames:v", "1",
                        "-vf", view, "-q:v", "2", str(dst)], check=True)
        assert dst.stat().st_size > 2000, dst
    spans = SPAN_RE.findall(row["output"])
    flagged = not spans and bool(NOT_PRESENT.search(row["output"]) or REFUSAL_WORDING.search(row["output"]))
    assert spans or flagged, row["output"]
    target, opposite_class = m["target"], m["reverse_class"]
    queried = [anno[q]["timestamp"]] if kind == "pos" else []
    opposite = [(s, min(e, dur)) for c, s, e in acts[vid] if c == opposite_class]
    assert kind == "pos" or not any(c == target for c, _, _ in acts[vid]), (kind, vid, "holds the queried class")
    role = lambda c: "q" if c == target else "o" if c == opposite_class else "s" if obj_of[c] == obj_of[target] else "x"
    sheet = pack([(role(c), s, min(e, dur)) for c, s, e in acts[vid]])
    p = f"/ex/{name}/{kind}"
    shown = spec.get("window", [0, dur])  # the stretch of the video the strip stands for
    assert all(shown[0] <= t <= shown[1] for t in times), (kind, times, shown)
    lines += [f"{p}/video/.initial={vid},", f"{p}/dur/.initial={dur:.2f},", f"{p}/frames/.initial={len(times)},",
              f"{p}/from/.initial={shown[0]:.2f},", f"{p}/to/.initial={min(shown[1], dur):.2f},",
              f"{p}/queried/.initial={{{','.join(f'{s:.1f}/{e:.1f}' for s, e in queried)}}},",
              f"{p}/opposite/.initial={{{','.join(f'{s:.1f}/{e:.1f}' for s, e in opposite)}}},",
              f"{p}/answer/.initial={{{'flag' if flagged else f'{float(spans[0][0]):.1f}/{float(spans[0][1]):.1f}'}}},",
              f"{p}/sheet/.initial={{{','.join(f'{r}/{s:.1f}/{e:.1f}/{c}' for r, s, e, c in sheet)}}},",
              f"{p}/sheetrows/.initial={1 + max(r for r, _, _, _ in sheet)},",
              f"{p}/yesfwd/.initial={margin(fw[key]):.2f},", f"{p}/yesbwd/.initial={margin(bw[key]):.2f},"]
    print(kind, vid, f"{dur:.1f}s", "queried", queried, "opposite", opposite, "answer", "flag" if flagged else spans[0],
          "yes/no fwd", round(margin(fw[key]), 2), "bwd", round(margin(bw[key]), 2), "| sheet rows",
          1 + max(r for r, _, _, _ in sheet), "|", row["output"][:60])
(fig_dir / "data" / f"example_{name}.tex").write_text("\\pgfkeys{\n" + "\n".join(lines) + "\n}\n", encoding="utf-8")
print("class", meta[by_q[q]["pos"]]["target_name"], "| opposite class", meta[by_q[q]["pos"]]["reverse_class"])
