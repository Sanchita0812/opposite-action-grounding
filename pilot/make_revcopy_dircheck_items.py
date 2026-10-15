import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "molab"))
from decline_rule import ANSWERED, classify, iou  # noqa: E402

ROUND4_SIZE = "--round4_frame_size" in sys.argv
if ROUND4_SIZE:
    sys.argv.remove("--round4_frame_size")
run, meta_path, charades, out = (Path(a) for a in sys.argv[1:5])
PAD, MIN_LEN, MIN_IOU, SEED = 0.5, 2.0, 0.3, 0

names = dict(l.strip().split(" ", 1) for l in (charades / "Charades_v1_classes.txt").read_text(encoding="utf-8").splitlines())
meta = json.loads(meta_path.read_text(encoding="utf-8"))
own_rows = {}
for line in run.with_name("charades-vneg.jsonl").read_text(encoding="utf-8").splitlines():
    (key, v), = json.loads(line).items()
    own_rows[key] = v

items, n_answered, length_gaps = {}, 0, []
for line in run.read_text(encoding="utf-8").splitlines():
    (key, v), = json.loads(line).items()
    assert v["difficulty"] == "reversed_copy" and own_rows[key]["difficulty"] == "pos", f"{key}: not a round-4 row"
    call, span = classify(v["output"])
    if call not in ANSWERED:
        continue
    n_answered += 1
    s, e = own_rows[key]["gt_timestamp"]
    if iou(span, [v["duration"] - e, v["duration"] - s]) < MIN_IOU:
        continue
    m = meta[key]
    length = m["shown_length"]
    length_gaps.append(abs(length - v["duration"]))
    a, b = sorted(span)
    cs, ce = max(0.0, length - b - PAD), min(length, length - a + PAD)
    if ce - cs < MIN_LEN:
        mid = (cs + ce) / 2
        cs, ce = max(0.0, mid - MIN_LEN / 2), min(length, mid + MIN_LEN / 2)
    assert 0 <= cs < ce <= length, f"{key}: clip {cs}-{ce} outside the video ({length} s)"
    own, rev = names[m["target"]].lower(), names[m["reverse_class"]].lower()
    target_first = random.Random(f"{SEED}:{key}").random() < 0.5
    items[key] = {"shown": f"{m['shown']}.mp4", "tier": "reversed_copy", "clip": [round(cs, 2), round(ce, 2)],
                  "A": own if target_first else rev, "B": rev if target_first else own,
                  "target_letter": "A" if target_first else "B"}
    if ROUND4_SIZE:
        items[key]["resized_height"], items[key]["resized_width"] = v["frames_tchw"][2:]
out.write_text(json.dumps(items, indent=0), encoding="utf-8")
print(f"{len(items)} of {n_answered} answered backwards copies point at the mirrored event -> {out}; "
      f"target listed first in {sum(it['target_letter'] == 'A' for it in items.values())}; "
      f"largest gap between measured and listed video length {max(length_gaps):.2f} s; "
      f"clip lengths {min(it['clip'][1] - it['clip'][0] for it in items.values()):.1f} to "
      f"{max(it['clip'][1] - it['clip'][0] for it in items.values()):.1f} s")
