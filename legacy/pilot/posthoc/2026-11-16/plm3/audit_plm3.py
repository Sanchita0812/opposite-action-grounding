import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
runs, heldout, dev, cx_dev, sel_q = (Path(a) for a in sys.argv[1:6])
PLM = runs / "Perception-LM-8B"
CODE = {"run_plm.py": "b4c063fa42c94a62c19ff065ce64e7ae5bcc11fac13d599df939587e2bbbf5e0",
        "run_env.py": "44a2432e91608602dd0042cb1be925e39bd2381dcb19f5473bf050a76bf45b81"}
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


LOCAL = {"vneg_anno.json": dev / "vneg_anno.json", "vneg_map.json": dev / "vneg_map.json", "cx_dev_flip.json": cx_dev,
         "heldout_vneg_anno.json": heldout / "vneg_anno.json", "heldout_vneg_map.json": heldout / "vneg_map.json",
         "plm_select_queries.json": sel_q}
names = ["charades-vneg-plmsel-plm", "charades-vneg-plmsel-plm_when", "charades-vneg-plmsel-plm_does", "charades-heldout-plm_does",
         "charades-vneg-plmdev-plm_does", "charades-vneg-yesno", "charades-vneg-yesno-bwd"]
print("=== manifests (a resumed run's manifest is the last session's)")
for n in names:
    m = json.loads((PLM / f"{n}.manifest.json").read_text())
    print(f"  {n:34s} started {m['started_utc'][5:16]} host {m['host'][-6:]} n {m['n_items']} prompt {m['prompt']} reversed {m['reverse_frames']} gpu {m['gpu'][:26]}")
    if m["model_revision"] != "969497c228e880aacb82693813f3169330bec9c8":
        problems.append(f"{n}: model revision")
    for f, want in CODE.items():
        if next((v for k, v in m["code_sha256"].items() if k.endswith(f)), None) != want:
            problems.append(f"{n}: {f} hash")
    for p, h in m["inputs_sha256"].items():
        if sha(LOCAL[Path(p).name]) != h:
            problems.append(f"{n}: input {Path(p).name} differs from the laptop copy")
    if "plm_does" in n and n.startswith("charades-heldout"):
        print("     prompt text:", m["prompt_text"])

print("\n=== rows")


def want_of(folder, kinds, queries=None):
    anno = json.loads((folder / "vneg_anno.json").read_text(encoding="utf-8"))
    vmap = json.loads((folder / "vneg_map.json").read_text(encoding="utf-8"))
    return {f"{i}:{j}": (vmap[f"{i}:{j}"], q["q"], q["difficulty"]) for i, s in enumerate(anno) for j, q in enumerate(s["GRPO"])
            if q["difficulty"] in kinds and (queries is None or i in queries)}


picked = set(json.loads(sel_q.read_text()))
checks = [(f"charades-vneg-plmsel-{p}", want_of(dev, ("pos", "random"), picked), p) for p in ("plm", "plm_when", "plm_does")]
checks += [("charades-heldout-plm_does", want_of(heldout, ("pos", "random", "same_object", "reverse")), "plm_does"),
           ("charades-vneg-plmdev-plm_does", want_of(dev, ("pos", "reverse")), "plm_does")]
G = {}
for n, want, prompt in checks:
    g, order = read(PLM / f"{n}.jsonl")
    G[n] = g
    if set(g) != set(want) or any((r["shown"], r["query"], r["difficulty"]) != want[k] for k, r in g.items()):
        problems.append(f"{n}: rows are not the item list")
    if any(r["frames_tchw"][0] != 32 or r["n_visual_tokens"] != 8192 or r["prompt"] != prompt or r["reverse_frames"] for r in g.values()):
        problems.append(f"{n}: frames, tokens, prompt or reversal flag")
    if order != sorted(order, key=lambda k: tuple(map(int, k.split(":")))):
        problems.append(f"{n}: rows out of order (a resume wrote them twice or shuffled)")
    print(f"  {n:34s} {len(g)} rows; hit the 32-token limit {sum(r['hit_max_tokens'] for r in g.values())}; "
          f"new tokens {Counter(r['n_new_tokens'] for r in g.values()).most_common(4)}")
items = json.loads(cx_dev.read_text(encoding="utf-8"))
(f, _), (b, _) = read(PLM / "charades-vneg-yesno.jsonl"), read(PLM / "charades-vneg-yesno-bwd.jsonl")
if set(f) != set(items) or set(b) != set(items):
    problems.append("development yes/no keys differ from the item list")
if any(x[k]["shown"] != items[k]["shown"] or x[k]["action"] != items[k]["action"] or x[k]["frames_tchw"][0] != 32 for x in (f, b) for k in items):
    problems.append("development yes/no: video, action or frames differ")
if any(f[k]["reverse_frames"] or not b[k]["reverse_frames"] for k in items):
    problems.append("development yes/no: reversal flags")
dg = G["charades-vneg-plmdev-plm_does"]
if any(f[k]["shown"] != dg[k]["shown"] or abs(f[k]["shown_length"] - dg[k]["shown_length"]) > 1e-6 for k in items):
    problems.append("development yes/no and grounding show different videos")
moved = sum(abs((b[k]["logit_yes"] - b[k]["logit_no"]) - (f[k]["logit_yes"] - f[k]["logit_no"])) > 1e-3 for k in items)
print(f"  development yes/no: {len(f)} forward, {len(b)} reversed; reversal moved {moved} margins; mass at or below 0.5 on "
      f"{sum(x[k]['yes_no_mass'] <= 0.5 for x in (f, b) for k in items)} rows")
old, _ = read(PLM / "charades-heldout-plm.jsonl")
new = G["charades-heldout-plm_does"]
same = sum(old[k]["shown"] == new[k]["shown"] and old[k]["query"] == new[k]["query"] and abs(old[k]["shown_length"] - new[k]["shown_length"]) < 1e-6 for k in new)
print(f"  test set: {same} of {len(new)} rows have the same video, query and length as the first prompt's run of 15 Nov")
sel_plm = G["charades-vneg-plmsel-plm"]
print("  first prompt on the 120 selection items against nothing earlier (new items); its random declines here "
      f"{sum('not present' in r['output'].lower() for r in sel_plm.values() if not r['relevant'])} of 60")
print("\n=== sessions (health traces)")
for p in sorted((runs / "plm3_health").glob("*.log")):
    ls = p.read_text().splitlines()
    print(f"  {p.name}: {len(ls)} lines, {ls[0][:12]} to {ls[-1][:12]}, last: {ls[-1][13:110]}")
print("\nproblems:", problems or "none")
