import json
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, sys.argv[2])  # pilot/gpu, for decline_rule.py
from decline_rule import classify  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
runs = Path(sys.argv[1])
BASE, Q3, ARROW, RARFT = "Qwen2.5-VL-7B-Instruct", "Qwen3-VL-8B-Instruct", "ArrowGEV-7B", "RA-RFT-Qwen2.5-VL-7B"
CODE = {"run_rarft.py": "9ff8b4963676", "tai_hooks.py": "3c613839615f", "run_env.py": "44a2432e9160"}
REV = {Q3: "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b", BASE: "cc594898137f460bfe9f0759e9844b3ce807cfb5",
       ARROW: "286dbead2b1290c41b82444cde95284b25848666", RARFT: "f2fe32d61812a33cae40ae7f0b9985e6a78431c1"}
KEYS = {"ego": "b442c22b0265", "hi": "4962c26bccde"}
# run, expected rows, reference run whose frames and queries it must share
C3B = [(BASE, "charades-heldout", 1551, (ARROW, "charades-heldout")), (BASE, "ego-charades", 1169, (ARROW, "ego-charades")),
       (BASE, "hi-charades", 2176, (RARFT, "hi-charades")), (ARROW, "ego-charades-batchrerun", 104, (ARROW, "ego-charades")),
       (Q3, "ego-charades-batchrerun", 104, (Q3, "ego-charades")), (RARFT, "hi-charades-batchrerun", 104, (RARFT, "hi-charades"))]


def read(p):
    rows, lines = {}, 0
    with open(p, encoding="utf-8") as f:
        for l in f:
            if l.strip():
                lines += 1
                rows.update(json.loads(l))
    assert lines == len(rows), f"{p}: {lines} lines, {len(rows)} keys"
    return rows


problems = []
print("=== manifests")
for tag, name, n, _ in C3B:
    m = json.loads((runs / tag / f"{name}.manifest.json").read_text(encoding="utf-8"))
    env = m["environment"]
    bad = [k for k, v in m["code_sha256"].items() if k in CODE and CODE[k] != v[:12]]
    if bad or m["model_revision"] != REV[tag] or m["batch_size"] != 8 or m["n_items"] != n or m["prompt"] != "rarft":
        problems.append(f"{tag} {name}: manifest code {bad}, revision, batch, prompt or item count wrong")
    if m["n_done_at_start"] or m["earlier_sessions"]:
        problems.append(f"{tag} {name}: resumed (done at start {m['n_done_at_start']}, earlier sessions {len(m['earlier_sessions'])})")
    if "batchrerun" in name and (m["keys_sha256"] or "")[:12] != KEYS["ego" if "ego" in name else "hi"]:
        problems.append(f"{tag} {name}: key list is not the pinned one")
    print(f"  {tag:24s} {name:24s} started {m['started_utc'][5:16]} driver {env['gpus'][0].split(', ')[-1]} host ...{m['host'][-11:]} "
          f"freeze {env['pip_freeze_sha256'][:8]} torch {env['torch']} n_items {m['n_items']} missing videos {len(m['missing_videos'])}")

print("\n=== rows against their reference runs")
for tag, name, n, (rt, rn) in C3B:
    rows, ref = read(runs / tag / f"{name}.jsonl"), read(runs / rt / f"{rn}.jsonl")
    if len(rows) != n or not set(rows) <= set(ref) or (n == len(ref) and set(rows) != set(ref)):
        problems.append(f"{tag} {name}: {len(rows)} rows or keys differ from {rt} {rn}")
    diff = [k for k, r in rows.items() if r["frames_tchw"] != ref[k]["frames_tchw"] or r["query"] != ref[k]["query"]
            or r["video"] != ref[k]["video"] or r["shown"] != ref[k].get("shown", ref[k]["video"])
            or r["n_visual_tokens"] != ref[k]["n_visual_tokens"] or r["difficulty"] != ref[k]["difficulty"]]
    if diff:
        problems.append(f"{tag} {name}: {len(diff)} rows with other frames, video, query or kind, e.g. {diff[:3]}")
    batches = Counter(tuple(r["batch"]) for r in rows.values())
    sizes = Counter(batches.values())
    sessions = {b[0] for b in batches}
    if len(sessions) != 1:
        problems.append(f"{tag} {name}: rows carry {len(sessions)} session stamps")
    cut = sum(r["hit_max_tokens"] for r in rows.values())
    lens = sorted(r["n_new_tokens"] for r in rows.values())
    raw = Counter(classify(r["output"])[0] for r in rows.values())
    print(f"  {tag:24s} {name:24s} {len(rows):5d} rows in {len(batches)} batches (sizes {dict(sizes)}); token-limit hits {cut}; "
          f"new tokens median {lens[len(lens) // 2]}; raw classes {dict(raw)}")

print("\n=== base outputs read by eye (answer onwards), 6 per run")
rng = random.Random(7)
for name in ("charades-heldout", "ego-charades", "hi-charades"):
    rows = read(runs / BASE / f"{name}.jsonl")
    print(f"  -- {name}")
    for k in rng.sample(sorted(rows), 6):
        r = rows[k]
        i = r["output"].find("<answer>")
        tail = " ".join(r["output"][i:].split())[:200] if i >= 0 else "(no answer tag) " + " ".join(r["output"].split())[-160:]
        print(f"     {k:7s} {r['difficulty']:11s} {r['query'][:48]:48s} gt {r['gt_timestamp']} | {tail}")
    echo = sum("12.54 to 17.83" in (r["output"][r["output"].find("<answer>"):] if "<answer>" in r["output"] else "") for r in rows.values())
    print(f"     answers that copy the prompt's example span: {echo} of {len(rows)}")

print("\nPROBLEMS:" if problems else "\nno problems found")
for p in problems:
    print("  -", p)
