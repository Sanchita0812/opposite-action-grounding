import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "molab"))
from decline_rule import ANSWERED, classify  # noqa: E402

WORDING = "--mixed_by_wording" in sys.argv
if WORDING:
    sys.argv.remove("--mixed_by_wording")
run, meta_path, charades, out = (Path(a) for a in sys.argv[1:5])
PAD, MIN_LEN, SEED = 0.5, 2.0, 0

names = dict(l.strip().split(" ", 1) for l in (charades / "Charades_v1_classes.txt").read_text(encoding="utf-8").splitlines())
meta = json.loads(meta_path.read_text(encoding="utf-8"))
items, unusable = {}, []
for line in run.read_text(encoding="utf-8").splitlines():
    (key, v), = json.loads(line).items()
    call, span = classify(v["output"], WORDING)
    if call not in ANSWERED:
        continue
    m = meta[key]
    length = m["shown_length"]
    s, e = sorted(span)
    if s >= length:
        unusable.append(key)
        continue
    s, e = max(0.0, s - PAD), min(length, e + PAD)
    if e - s < MIN_LEN:
        mid = (s + e) / 2
        s, e = max(0.0, mid - MIN_LEN / 2), min(length, mid + MIN_LEN / 2)
    own, rev = names[m["target"]].lower(), names[m["reverse_class"]].lower()
    target_first = random.Random(f"{SEED}:{key}").random() < 0.5
    items[key] = {"shown": f"{m['shown']}.mp4", "tier": m["tier"], "clip": [round(s, 2), round(e, 2)],
                  "A": own if target_first else rev, "B": rev if target_first else own,
                  "target_letter": "A" if target_first else "B"}
out.write_text(json.dumps(items, indent=0), encoding="utf-8")
by_tier = {}
for it in items.values():
    by_tier[it["tier"]] = by_tier.get(it["tier"], 0) + 1
print(f"{len(items)} answered items to check {by_tier}; {len(unusable)} unusable (span starts after the video); "
      f"target listed first in {sum(it['target_letter'] == 'A' for it in items.values())} -> {out}")
