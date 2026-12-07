import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import torch

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
runs, heldout, lists = (Path(a) for a in sys.argv[1:4])
PLM = runs / "Perception-LM-8B"
REV = "969497c228e880aacb82693813f3169330bec9c8"
ENV = "44a2432e91608602dd0042cb1be925e39bd2381dcb19f5473bf050a76bf45b81"
B4 = "b4c063fa42c94a62c19ff065ce64e7ae5bcc11fac13d599df939587e2bbbf5e0"
S7 = "71e963000ed3d3ef74678b7169b7e6e5c051e4a99654b65f56aaea9661f2344a"
problems = []


def read(path):
    with open(path, encoding="utf-8") as f:
        lines = [json.loads(l) for l in f if l.strip()]
    rows = {k: v for l in lines for k, v in l.items()}
    if len(rows) != len(lines):
        problems.append(f"{path.name}: {len(lines)} lines, {len(rows)} keys")
    return rows, [next(iter(l)) for l in lines]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def num(k):
    return tuple(map(int, k.split(":")))


LOCAL = {"heldout_vneg_anno.json": heldout / "vneg_anno.json", "heldout_vneg_map.json": heldout / "vneg_map.json",
         "cx_heldout_flip.json": lists / "cx_heldout_flip.json", "cx_heldout_flip_other.json": lists / "cx_heldout_flip_other.json"}
print("=== manifests")
for n, code in (("charades-heldout-plm_when", B4), ("charades-heldout-yesno-shuf", S7), ("charades-heldout-other-yesno-shuf", S7)):
    m = json.loads((PLM / f"{n}.manifest.json").read_text())
    print(f"  {n:34s} started {m['started_utc'][5:16]} host {m['host'][-6:]} n {m['n_items']} task {m['task']} prompt {m['prompt']} "
          f"reversed {m['reverse_frames']} shuffled {m.get('shuffle_frames')} batch {m['batch_size']} system: {m['system_prompt'][:30]}")
    if m["model_revision"] != REV:
        problems.append(f"{n}: model revision")
    if m["code_sha256"]["run_plm.py"] != code or m["code_sha256"]["run_env.py"] != ENV:
        problems.append(f"{n}: code hash")
    for p, h in m["inputs_sha256"].items():
        if sha(LOCAL[Path(p).name]) != h:
            problems.append(f"{n}: input {Path(p).name} differs from the laptop copy")
old_m = json.loads((PLM / "charades-heldout-plm_does.manifest.json").read_text())
new_m = json.loads((PLM / "charades-heldout-plm_when.manifest.json").read_text())
differ = sorted(k for k in set(old_m) | set(new_m) if old_m.get(k) != new_m.get(k))
print("  plm_when manifest differs from plm_does in:", differ)
for k in ("versions", "frame_loader", "decoding", "dtype", "batch_size", "system_prompt", "gpu"):
    if old_m[k] != new_m[k]:
        problems.append(f"plm_when against plm_does: {k} differs")
for k in ("environment",):
    e0, e1 = old_m[k], new_m[k]
    print("  environment keys that differ:", sorted(x for x in set(e0) | set(e1) if e0.get(x) != e1.get(x)))
yn_old = json.loads((PLM / "charades-heldout-yesno.manifest.json").read_text())
yn_new = json.loads((PLM / "charades-heldout-yesno-shuf.manifest.json").read_text())
for k in ("versions", "frame_loader", "decoding", "scoring", "dtype", "batch_size", "system_prompt", "prompt_text", "gpu"):
    if yn_old[k] != yn_new[k]:
        problems.append(f"shuffled against forward yes/no: {k} differs")

print("=== plm_when rows")
anno = json.loads((heldout / "vneg_anno.json").read_text(encoding="utf-8"))
vmap = json.loads((heldout / "vneg_map.json").read_text(encoding="utf-8"))
want = {f"{i}:{j}": (vmap[f"{i}:{j}"], q["q"], q["difficulty"]) for i, s in enumerate(anno) for j, q in enumerate(s["GRPO"])}
w, order = read(PLM / "charades-heldout-plm_when.jsonl")
d, _ = read(PLM / "charades-heldout-plm_does.jsonl")
if set(w) != set(want) or any((r["shown"], r["query"], r["difficulty"]) != want[k] for k, r in w.items()):
    problems.append("plm_when: rows are not the item list")
if any(r["frames_tchw"][0] != 32 or r["n_visual_tokens"] != 8192 or r["prompt"] != "plm_when" or r["reverse_frames"] for r in w.values()):
    problems.append("plm_when: frames, tokens, prompt or reversal flag")
if order != sorted(order, key=num):
    problems.append("plm_when: rows out of order")
same = sum(w[k]["shown"] == d[k]["shown"] and w[k]["query"] == d[k]["query"] and w[k]["frames_tchw"] == d[k]["frames_tchw"]
           and abs(w[k]["shown_length"] - d[k]["shown_length"]) < 1e-9 and w[k]["gt_timestamp"] == d[k]["gt_timestamp"] for k in w)
print(f"  {len(w)} rows; same video, query, frame shape, length and true span as the plm_does run on {same}; hit the 32-token "
      f"limit {sum(r['hit_max_tokens'] for r in w.values())}; new tokens {Counter(r['n_new_tokens'] for r in w.values()).most_common(5)}")
if same != len(w):
    problems.append("plm_when and plm_does rows differ in inputs")

print("=== shuffled yes/no rows")
for n, lst, fwd in (("charades-heldout-yesno-shuf", "cx_heldout_flip.json", "charades-heldout-yesno"),
                    ("charades-heldout-other-yesno-shuf", "cx_heldout_flip_other.json", "charades-heldout-other-yesno")):
    items = json.loads((lists / lst).read_text(encoding="utf-8"))
    s, order = read(PLM / f"{n}.jsonl")
    f, _ = read(PLM / f"{fwd}.jsonl")
    b, _ = read(PLM / f"{fwd}-bwd.jsonl")
    if set(s) != set(items) or set(f) != set(items) or set(b) != set(items):
        problems.append(f"{n}: keys differ from the list")
    if any(s[k]["shown"] != items[k]["shown"] or s[k]["action"] != items[k]["action"] or s[k]["tier"] != items[k]["tier"] for k in items):
        problems.append(f"{n}: video, action or tier differ from the list")
    if any(s[k]["frames_tchw"] != f[k]["frames_tchw"] or abs(s[k]["shown_length"] - f[k]["shown_length"]) > 1e-9
           or s[k]["n_visual_tokens"] != 8192 or s[k]["reverse_frames"] or not s[k]["shuffle_frames"] for k in items):
        problems.append(f"{n}: frames, length, tokens or flags")
    if order != sorted(order, key=num):
        problems.append(f"{n}: rows out of order")
    bad = 0
    for k in items:
        g = torch.Generator().manual_seed(int(hashlib.sha256(k.encode()).hexdigest()[:8], 16))
        bad += torch.randperm(32, generator=g).tolist() != s[k]["shuffle_order"]
    if bad:
        problems.append(f"{n}: {bad} shuffle orders are not the seeded permutation")

    def mg(r):
        return r["logit_yes"] - r["logit_no"]

    print(f"  {n:34s} {len(s)} rows; orders equal to the seeded permutation on {len(s) - bad}; identity orders "
          f"{sum(s[k]['shuffle_order'] == list(range(32)) for k in s)}; margin differs from forward on "
          f"{sum(abs(mg(s[k]) - mg(f[k])) > 1e-6 for k in s)}, from reversed on {sum(abs(mg(s[k]) - mg(b[k])) > 1e-6 for k in s)}; "
          f"yes/no mass at or below 0.5 on {sum(s[k]['yes_no_mass'] <= 0.5 for k in s)}; lowest mass {min(s[k]['yes_no_mass'] for k in s):.3f}")
    for tier in sorted({v["tier"] for v in items.values()}):
        ks = [k for k in items if items[k]["tier"] == tier]
        print(f"     {tier:12s} n {len(ks)}: says yes forward {100 * sum(f[k]['choice'] == 'yes' for k in ks) / len(ks):.1f}, "
              f"reversed {100 * sum(b[k]['choice'] == 'yes' for k in ks) / len(ks):.1f}, "
              f"shuffled {100 * sum(s[k]['choice'] == 'yes' for k in ks) / len(ks):.1f}")
print("=== sessions (health traces)")
for p in sorted((runs / "plm4_health").glob("*.log")):
    ls = p.read_text().splitlines()
    print(f"  {p.name}: {len(ls)} lines, {ls[0][:12]} to {ls[-1][:12]}")
print("problems:", problems or "none")
