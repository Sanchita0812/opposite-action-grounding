import json
import random
import sys
from pathlib import Path

anno_path, meta_path, revcopy_path, charades, out = (Path(a) for a in sys.argv[1:6])
SEED = 0

names = dict(l.strip().split(" ", 1) for l in (charades / "Charades_v1_classes.txt").read_text(encoding="utf-8").splitlines())
anno = json.loads(anno_path.read_text(encoding="utf-8"))
meta = json.loads(meta_path.read_text(encoding="utf-8"))
clean = {str(i) for i, s in enumerate(json.loads(revcopy_path.read_text(encoding="utf-8"))) if s["GRPO"]}
reverse_key = {k.split(":")[0]: k for k, m in meta.items() if m["tier"] == "reverse"}
assert len(anno) == 450 and len(clean) == 237 and set(reverse_key) == {str(i) for i in range(450)}, "unexpected round-2 sets"


def two_way(key, tier):
    m = meta[key]
    own, rev = names[m["target"]].lower(), names[m["reverse_class"]].lower()
    target_first = random.Random(f"{SEED}:{key}").random() < 0.5
    return {"shown": f"{m['shown']}.mp4", "tier": tier, "clip": None, "A": own if target_first else rev,
            "B": rev if target_first else own, "target_letter": "A" if target_first else "B"}


def yes_no(key, tier):
    m = meta[key]
    return {"shown": f"{m['shown']}.mp4", "tier": tier, "clip": None, "action": names[m["target"]].lower()}


lists = {"r8_twoway_own_both": {}, "r8_twoway_reverse_both": {}, "r8_yesno_own": {}, "r8_yesno_reverse": {},
         "r8_yesno_own_clean": {}}
for i, s in enumerate(anno):
    own_key, rev_key = f"{i}:0", reverse_key[str(i)]
    assert meta[own_key]["tier"] == "pos" and f"{meta[own_key]['shown']}.mp4" == s["video"], f"{own_key}: not the own video"
    assert meta[rev_key]["target"] == meta[own_key]["target"], f"{rev_key}: not the same query"
    lists["r8_yesno_own"][own_key] = yes_no(own_key, "own_video")
    lists["r8_yesno_reverse"][rev_key] = yes_no(rev_key, "real_reverse")
    if str(i) in clean:
        lists["r8_yesno_own_clean"][own_key] = yes_no(own_key, "own_video")
    else:
        lists["r8_twoway_own_both"][own_key] = two_way(own_key, "own_video_both")
        lists["r8_twoway_reverse_both"][rev_key] = two_way(rev_key, "real_reverse")
out.mkdir(parents=True, exist_ok=True)
for name, items in lists.items():
    (out / f"{name}.json").write_text(json.dumps(items, indent=0), encoding="utf-8")
    print(f"{name}: {len(items)} items, {len({it['shown'] for it in items.values()})} videos")
