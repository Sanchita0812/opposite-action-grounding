import json
import re
import sys
from pathlib import Path

sys.path.insert(0, sys.argv[1])
from decline_rule import iou  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
runs = Path(sys.argv[2])
BR = re.compile(r"\[\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*\]")  # the bracket form of PLM's own RTLoc task (lmms-eval rtloc_utils.py)


def read(p):
    with open(p, encoding="utf-8") as f:
        return {k: v for l in f if l.strip() for k, v in json.loads(l).items()}


C = read(runs / "Perception-LM-8B" / "charades-vneg-plmpilot-ground-plain.jsonl")
print("Post hoc reading, NOT the gate: prompt C answers parsed as [start, end]; as seconds, and as frame numbers 0..31 turned into seconds")
n_sec = n_frm = n_own = n_br = dec_rev = 0
for k, r in C.items():
    m = BR.search(r["output"])
    n_br += bool(m)
    if not r["relevant"]:
        dec_rev += "not present" in r["output"].lower()
        continue
    n_own += 1
    a, b = float(m.group(1)), float(m.group(2))
    as_frames = [a / 31 * r["shown_length"], b / 31 * r["shown_length"]]
    i_sec, i_frm = iou([a, b], r["gt_timestamp"]), iou(as_frames, r["gt_timestamp"])
    n_sec += i_sec >= 0.3
    n_frm += i_frm >= 0.3
    print(f"  {k:6s} length {r['shown_length']:5.1f} s, truth {r['gt_timestamp']}, answer [{a:g}, {b:g}]: IoU as seconds {i_sec:.2f}, "
          f"as frame numbers {i_frm:.2f} ({as_frames[0]:.1f} to {as_frames[1]:.1f} s){'  <- past the video end as seconds' if b > r['shown_length'] + 1 else ''}")
print(f"bracket answers {n_br} of 20; own videos with IoU >= 0.3: as seconds {n_sec} of {n_own}, as frame numbers {n_frm} of {n_own}; "
      f"reverse videos answered 'not present' {dec_rev} of 10; largest number written {max(float(x) for r in C.values() for x in BR.findall(r['output'])[0:1] for x in x):g}")
Y = read(runs / "Perception-LM-8B" / "charades-vneg-plmpilot-yesno.jsonl")
print("yes/no: own videos yes", sum(r["choice"] == "yes" for r in Y.values() if r["tier"] == "own_video"), "of 10; reverse videos yes",
      sum(r["choice"] == "yes" for r in Y.values() if r["tier"] != "own_video"), "of 10")
