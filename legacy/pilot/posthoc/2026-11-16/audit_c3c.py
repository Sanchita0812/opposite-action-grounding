import json
import sys
from collections import Counter
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
runs, tflip = Path(sys.argv[1]), Path(sys.argv[2])
BASE, TIMER1, RARFT, ARROW = "Qwen2.5-VL-7B-Instruct", "Time-R1-7B", "RA-RFT-Qwen2.5-VL-7B", "ArrowGEV-7B"
Q3, PLM = "Qwen3-VL-8B-Instruct", "Perception-LM-8B"
CODE = {"run_rarft.py": "9ff8b4963676", "run_dircheck.py": "e3237c5328f2", "run_plm.py": "b2407fbbbe2b",
        "tai_hooks.py": "3c613839615f", "run_env.py": "44a2432e9160"}
keyed = json.loads((tflip / "tflip_keys.json").read_text(encoding="utf-8"))
run_keys = json.loads((tflip / "tflip_run_keys.json").read_text(encoding="utf-8"))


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
RUNS = ([(t, "tflip") for t in (BASE, TIMER1, RARFT, ARROW)] + [(Q3, "tflip-shortprompt")]
        + [(t, f"charades-heldout-{o}yesno-shuf") for t in (ARROW, TIMER1, RARFT, Q3) for o in ("", "other-")]
        + [(PLM, f"charades-vneg-plmpilot-{x}") for x in ("ground-rarft", "ground-plain", "yesno")])
for tag, name in RUNS:
    m = json.loads((runs / tag / f"{name}.manifest.json").read_text(encoding="utf-8"))
    env = m["environment"]
    bad = [k for k, v in m["code_sha256"].items() if k in CODE and CODE[k] != v[:12]]
    if bad:
        problems.append(f"{tag} {name}: code {bad}")
    if m.get("n_done_at_start") or m.get("earlier_sessions"):
        problems.append(f"{tag} {name}: resumed")
    extra = {k: m.get(k) for k in ("prompt", "shuffle_frames", "keys_sha256", "attn_implementation") if m.get(k)}
    print(f"  {tag:24s} {name:36s} started {m['started_utc'][5:16]} driver {env['gpus'][0].split(', ')[-1]} host ...{m['host'][-6:]} "
          f"n {m['n_items']} {str(extra)[:150]}")

print("\n=== tflip rows")
for tag, name in RUNS[:5]:
    rows = read(runs / tag / f"{name}.jsonl")
    if set(rows) != set(run_keys):
        problems.append(f"{tag} {name}: keys differ from the run list")
    wrong = [k for k, r in rows.items() if r["query"] != keyed[k]["query"] or r["difficulty"] != keyed[k]["kind"] or r["relevant"]
             or r["shown"] != r["video"]]
    if wrong:
        problems.append(f"{tag} {name}: {len(wrong)} rows with another sentence, kind or video")
    own_name = {"held-out": "charades-heldout", "development": "charades-vneg"}
    suffix = "-shortprompt" if tag == Q3 else ""
    own = {s: read(runs / tag / f"{n}{suffix}.jsonl") for s, n in own_name.items()}
    frames = {(s, r["shown"]): r["frames_tchw"] for s, rs in own.items() for r in rs.values()}
    diff = [k for k, r in rows.items() if frames[(keyed[k]["set"], r["shown"])] != r["frames_tchw"]]
    if diff:
        problems.append(f"{tag} {name}: {len(diff)} rows whose frames differ from the earlier rows of the same video")
    sizes = Counter(Counter(tuple(r["batch"]) for r in rows.values()).values())
    cut = sum(r["hit_max_tokens"] for r in rows.values())
    print(f"  {tag:24s} {name:18s} {len(rows)} rows, batch sizes {dict(sizes)}, token-limit hits {cut}, "
          f"kinds {dict(Counter(r['difficulty'] for r in rows.values()))}")

print("\n=== shuffled yes/no rows")
for tag, name in RUNS[5:13]:
    rows = read(runs / tag / f"{name}.jsonl")
    fw = read(runs / tag / f"{name.replace('-shuf', '')}.jsonl")
    if set(rows) != set(fw):
        problems.append(f"{tag} {name}: keys differ from the forward run")
    bad = [k for k, r in rows.items() if r["frames_tchw"] != fw[k]["frames_tchw"] or r["shown"] != fw[k]["shown"]
           or r["action"] != fw[k]["action"] or sorted(r["frame_order"]) != list(range(r["frames_tchw"][0]))]
    if bad:
        problems.append(f"{tag} {name}: {len(bad)} rows with other frames, video, action or a broken order")
    ident = sum(r["frame_order"] == list(range(len(r["frame_order"]))) for r in rows.values())
    d = [(r["logit_yes"] - r["logit_no"]) - (fw[k]["logit_yes"] - fw[k]["logit_no"]) for k, r in rows.items()]
    moved = sum(abs(x) > 1e-3 for x in d)
    print(f"  {tag:24s} {name:36s} {len(rows)} rows, identity orders {ident}, margins moved {moved}, mean shift {sum(d) / len(d):+.3f}, "
          f"yes forward {sum(fw[k]['logit_yes'] >= fw[k]['logit_no'] for k in rows)} shuffled {sum(r['logit_yes'] >= r['logit_no'] for r in rows.values())}")

print("\n=== short-prompt tflip output forms (Qwen3-VL)")
rows = read(runs / Q3 / "tflip-shortprompt.jsonl")
print("  ", Counter("not present" if r["output"].strip().lower().rstrip(".") == "not present" else "span or other" for r in rows.values()))
odd = [r["output"] for r in rows.values() if r["output"].strip().lower().rstrip(".") != "not present" and " to " not in r["output"]]
print("   neither 'not present' nor a span:", odd[:5])
print("\nPROBLEMS:" if problems else "\nno problems found")
for p in problems:
    print("  -", p)
