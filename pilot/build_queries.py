import json
import os
import random
import sys
from collections import Counter
from pathlib import Path

DATA = Path(os.environ["TR_DATA"])
PILOT = Path(__file__).parent
VIDEO_DIR = Path(sys.argv[1]) if len(sys.argv) > 1 else DATA / "charades_timelens/videos"
OUT_FILE = sys.argv[2] if len(sys.argv) > 2 else "probe_queries.jsonl"
SEED = 0
EASY_PAIRS = 80
SUSPECT_PAIRS = 30
TIMELENS_QUERIES = 120
OOD_QUERIES = 40


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


paths = {p.stem: str(p) for p in VIDEO_DIR.rglob("*.mp4")}
have = set(paths)
print(f"videos on disk: {len(have)}")
assert have, f"no videos under {VIDEO_DIR}"

pos = {r["qid"]: r for r in read_jsonl(DATA / "navmr/charades_pos_test.jsonl")}
neg = {r["qid"]: r for r in read_jsonl(DATA / "navmr/charades_id_neg_test.jsonl")}
tiers = json.loads((PILOT / "out/navmr_negative_tiers.json").read_text(encoding="utf-8"))
usable = [q for q in pos if pos[q]["vid"] in have and neg[q]["vid"] in have]
print(f"NA-VMR pairs with both videos on disk: {len(usable)} of {len(pos)}")

rng = random.Random(SEED)
by_tier = {}
for q in usable:
    by_tier.setdefault(tiers[q], []).append(q)
print("usable pairs by tier:", {t: len(v) for t, v in by_tier.items()})

hard = by_tier.get("same object", []) + by_tier.get("same object and verb, different action", [])
suspect = rng.sample(by_tier.get("same action", []), min(SUSPECT_PAIRS, len(by_tier.get("same action", []))))
easy_pool = by_tier.get("nothing shared", []) + by_tier.get("same verb", [])
easy = rng.sample(easy_pool, min(EASY_PAIRS, len(easy_pool)))
chosen = sorted(set(hard) | set(suspect) | set(easy), key=lambda q: int(q[4:]))

rows = []
for q in chosen:
    p, n = pos[q], neg[q]
    rows.append({"id": f"{q}_pos", "pair": q, "kind": "pos_legacy", "tier": tiers[q], "vid": p["vid"],
                 "query": p["query"], "duration": p["duration"], "gt": p["relevant_windows"]})
    rows.append({"id": f"{q}_neg", "pair": q, "kind": "neg_in_domain", "tier": tiers[q], "vid": n["vid"],
                 "query": n["query"], "duration": n["duration"], "gt": []})

timelens = json.loads((DATA / "timelens_bench/charades-timelens.json").read_text(encoding="utf-8"))
tl_rows = [{"id": f"tl_{vid}_{i}", "pair": None, "kind": "pos_timelens", "tier": None, "vid": vid,
            "query": text, "duration": item["duration"], "gt": [span]}
           for vid, item in timelens.items() if vid in have
           for i, (text, span) in enumerate(zip(item["queries"], item["spans"]))]
rows += rng.sample(tl_rows, min(TIMELENS_QUERIES, len(tl_rows)))

# The out-of-domain file repeats some (sentence, video) rows; keep one of each.
ood = list({(r["qid"], r["vid"]): r for r in read_jsonl(DATA / "navmr/charades_ood_neg_test.jsonl")
            if r["vid"] in have}.values())
for r in rng.sample(ood, min(OOD_QUERIES, len(ood))):
    rows.append({"id": f"ood_{r['qid']}", "pair": None, "kind": "neg_out_of_domain", "tier": None,
                 "vid": r["vid"], "query": r["query"], "duration": r["duration"], "gt": []})

for r in rows:
    r["path"] = paths[r["vid"]]
    for s, e in r["gt"]:
        assert 0 <= s < e <= r["duration"] + 0.5, f"window outside video: {r['id']} {(s, e)} {r['duration']}"
rows.sort(key=lambda r: r["vid"])
with open(PILOT / "out" / OUT_FILE, "w", encoding="utf-8") as f:
    for r in rows:
        f.write(json.dumps(r) + "\n")
with open(PILOT / "out" / OUT_FILE.replace(".jsonl", "_pairs.jsonl"), "w", encoding="utf-8") as f:
    for r in rows:
        if r["kind"] != "pos_timelens":
            f.write(json.dumps(r) + "\n")
print(f"wrote {len(rows)} queries over {len({r['vid'] for r in rows})} videos")
print("by kind:", dict(Counter(r["kind"] for r in rows)))
print("negatives by tier:", dict(Counter(r["tier"] for r in rows if r["kind"] == "neg_in_domain")))
