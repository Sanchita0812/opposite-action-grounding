import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
runs, heldout, contrast, dev, gate_q = (Path(a) for a in sys.argv[1:6])
PLM = runs / "Perception-LM-8B"
CODE = {"run_plm.py": "85283318b8ab8d98046203bc721671b2ef6bbe08d616090272889463e267069d",
        "run_env.py": "44a2432e91608602dd0042cb1be925e39bd2381dcb19f5473bf050a76bf45b81"}
problems = []


def read(path):
    with open(path, encoding="utf-8") as f:
        lines = [json.loads(l) for l in f if l.strip()]
    rows = {k: v for l in lines for k, v in l.items()}
    if len(rows) != len(lines):
        problems.append(f"{path.name}: {len(lines)} lines, {len(rows)} keys")
    return rows


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


names = ["charades-vneg-plmgate2-ground-plm", "charades-vneg-plmgate2-yesno", "charades-heldout-plm", "charades-heldout-yesno",
         "charades-heldout-yesno-bwd", "charades-heldout-other-yesno", "charades-heldout-other-yesno-bwd"]
print("=== manifests")
for n in names:
    m = json.loads((PLM / f"{n}.manifest.json").read_text())
    print(f"  {n:38s} started {m['started_utc'][5:16]} host {m['host'][-6:]} n {m['n_items']} prompt {m['prompt']} reversed {m['reverse_frames']} "
          f"system {m['system_prompt'][:28]!r} gpu {m['gpu'][:24]} driver {m['environment'].get('nvidia_driver', m['environment'].get('driver'))}")
    if m["model_revision"] != "969497c228e880aacb82693813f3169330bec9c8":
        problems.append(f"{n}: model revision {m['model_revision']}")
    for f, want in CODE.items():
        got = next((v for k, v in m["code_sha256"].items() if k.endswith(f)), None)
        if got != want:
            problems.append(f"{n}: {f} hash {got}")
    if n.endswith("-plm"):
        print("     prompt text:", m["prompt_text"])
        print("     decoding:", m["decoding"], "| frames:", m["frame_loader"][:70])
    for p, h in m["inputs_sha256"].items():
        local = {"vneg_anno.json": dev / "vneg_anno.json", "vneg_map.json": dev / "vneg_map.json", "cx_dev_flip.json": contrast.parent / "contrast_dev" / "cx_flip.json",
                 "heldout_vneg_anno.json": heldout / "vneg_anno.json", "heldout_vneg_map.json": heldout / "vneg_map.json",
                 "cx_heldout_flip.json": contrast / "cx_flip.json", "cx_heldout_flip_other.json": contrast / "cx_flip_other.json",
                 "plm_gate_queries.json": gate_q}[Path(p).name]
        if sha(local) != h:
            problems.append(f"{n}: input {Path(p).name} differs from the laptop copy")

print("\n=== rows")
anno = json.loads((heldout / "vneg_anno.json").read_text(encoding="utf-8"))
vmap = json.loads((heldout / "vneg_map.json").read_text(encoding="utf-8"))
meta = json.loads((heldout / "vneg_meta.json").read_text(encoding="utf-8"))
g = read(PLM / "charades-heldout-plm.jsonl")
want = {f"{i}:{j}": (vmap[f"{i}:{j}"], q["q"], q["difficulty"]) for i, s in enumerate(anno) for j, q in enumerate(s["GRPO"])}
if set(g) != set(want) or any((r["shown"], r["query"], r["difficulty"]) != want[k] for k, r in g.items()):
    problems.append("held-out grounding rows are not the item list")
if any(r["frames_tchw"][0] != 32 or r["n_visual_tokens"] != 8192 or r["prompt"] != "plm" or r["reverse_frames"] for r in g.values()):
    problems.append("held-out grounding: frames, tokens, prompt or reversal flag")
if any(abs(r["shown_length"] - meta[k]["shown_length"]) > 0.5 for k, r in g.items()):
    problems.append("held-out grounding: a video length differs from the item list by over 0.5 s")
print(f"  held-out grounding {len(g)} rows; hit the 32-token limit {sum(r['hit_max_tokens'] for r in g.values())}; new tokens "
      f"{Counter(r['n_new_tokens'] for r in g.values()).most_common(6)}")
form = Counter()
for r in g.values():
    t = r["output"].strip()
    form["bracket only" if re.fullmatch(r"\[\s*\d+\s*,\s*\d+\s*\]\.?", t) else "not present" if re.fullmatch(r"not present\.?", t, re.I)
         else "bracket plus text" if re.search(r"\[\s*\d+\s*,\s*\d+\s*\]", t) else "other"] += 1
print("  output forms, all kinds together:", dict(form))
print("  other forms:", [r["output"][:90] for r in g.values() if not re.search(r"\[\s*\d+\s*,\s*\d+\s*\]", r["output"]) and not re.search(r"not present", r["output"], re.I)][:12])
nums = [int(x) for r in g.values() for m in [re.search(r"\[\s*(\d+)\s*,\s*(\d+)\s*\]", r["output"])] if m for x in m.groups()]
print(f"  numbers written: min {min(nums)}, max {max(nums)}; above 31: {sum(n > 31 for n in nums)}; start after end: "
      f"{sum(int(m.group(1)) > int(m.group(2)) for r in g.values() for m in [re.search(r'\[\s*(\d+)\s*,\s*(\d+)\s*\]', r['output'])] if m)}")
for n, items_path, cnt in (("charades-heldout-yesno", contrast / "cx_flip.json", 590), ("charades-heldout-other-yesno", contrast / "cx_flip_other.json", 792)):
    items = json.loads(items_path.read_text(encoding="utf-8"))
    f, b = read(PLM / f"{n}.jsonl"), read(PLM / f"{n}-bwd.jsonl")
    if set(f) != set(items) or set(b) != set(items) or len(items) != cnt:
        problems.append(f"{n}: keys differ from the item list")
    if any(x[k]["shown"] != items[k]["shown"] or x[k]["action"] != items[k]["action"] or x[k]["frames_tchw"][0] != 32 for x in (f, b) for k in items):
        problems.append(f"{n}: a row's video, action or frame count differs")
    if any(f[k]["reverse_frames"] or not b[k]["reverse_frames"] for k in items):
        problems.append(f"{n}: reversal flags")
    if any(f[k]["shown"] != g[k]["shown"] for k in items):
        problems.append(f"{n}: yes/no and grounding show different videos")
    moved = sum(abs((b[k]["logit_yes"] - b[k]["logit_no"]) - (f[k]["logit_yes"] - f[k]["logit_no"])) > 1e-3 for k in items)
    low = sum(x[k]["yes_no_mass"] <= 0.5 for x in (f, b) for k in items)
    print(f"  {n}: {len(f)} forward and {len(b)} reversed rows; reversal moved {moved} margins; yes/no mass at or below 0.5 on {low} rows; "
          f"top tokens {Counter(x[k]['top_token'] for x in (f, b) for k in items).most_common(4)}")
gq = set(json.loads(gate_q.read_text()))
gg, gy = read(PLM / "charades-vneg-plmgate2-ground-plm.jsonl"), read(PLM / "charades-vneg-plmgate2-yesno.jsonl")
if {int(k.split(":")[0]) for k in gg} != gq or set(gg) != set(gy):
    problems.append("gate rows are not the gate queries")
print("\n=== health trace (first, middle, last)")
for p in sorted((runs / "plm2_health").glob("*.log")):
    ls = p.read_text().splitlines()
    print(f"  {p.name}: {len(ls)} lines")
    for l in (ls[0], ls[len(ls) // 2], ls[-1]):
        print("    ", l[:150])
print("\nproblems:", problems or "none")
