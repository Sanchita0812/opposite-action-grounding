import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
runs, smoke = Path(sys.argv[1]), Path(sys.argv[2])
Q3, BASE, ARROW = "Qwen3-VL-8B-Instruct", "Qwen2.5-VL-7B-Instruct", "ArrowGEV-7B"
CODE = {"run_dircheck.py": "cce5c72853a1", "tai_hooks.py": "3c613839615f", "run_env.py": "44a2432e9160",
        "decline_rule.py": "351897238d6b", "run_rarft.py": "bca28b13a982"}
REV = {Q3: "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b", BASE: "cc594898137f460bfe9f0759e9844b3ce807cfb5",
       ARROW: "286dbead2b1290c41b82444cde95284b25848666"}
# run, expected rows, reference run whose items, frames and shown videos it must share (model, name)
C3 = [(Q3, "charades-heldout-shortprompt", 1551, (Q3, "charades-heldout")),
      (Q3, "ego-shortprompt", 1169, (Q3, "ego-charades")),
      (Q3, "charades-heldout-tai-yesno-b1.6", 590, (Q3, "charades-heldout-yesno")),
      (Q3, "charades-heldout-other-tai-yesno-b1.6", 792, (Q3, "charades-heldout-other-yesno")),
      (BASE, "charades-vneg-yesno-fwd", 900, (ARROW, "charades-vneg-cx-flip")),
      (BASE, "charades-heldout-yesno", 590, (ARROW, "charades-heldout-yesno")),
      (BASE, "charades-heldout-other-yesno", 792, (ARROW, "charades-heldout-other-yesno")),
      (BASE, "ego-yesno", 600, (ARROW, "ego-yesno")),
      (BASE, "ego-other-yesno", 569, (ARROW, "ego-other-yesno")),
      (BASE, "charades-vneg", 1685, (ARROW, "charades-vneg"))]
C3 += [(t, f"{d}-rerun{n}", 104, (t, d)) for t in (ARROW, Q3) for d in ("ego-yesno", "ego-charades") for n in (1, 2)]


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
print("=== manifests (the last session to touch each run)")
for tag, name, n, _ in C3:
    m = json.loads((runs / tag / f"{name}.manifest.json").read_text(encoding="utf-8"))
    env = m["environment"]
    code = {k: v[:12] for k, v in m["code_sha256"].items()}
    bad = [k for k, v in code.items() if k in CODE and CODE[k] != v]
    if bad or m["model_revision"] != REV[tag] or m["batch_size"] != 8 or m["n_items"] != n:
        problems.append(f"{tag} {name}: manifest code {bad}, revision, batch or item count wrong")
    tai = (m.get("tai") or {})
    print(f"  {tag:24s} {name:40s} started {m['started_utc'][5:16]} driver {env['gpus'][0].split(', ')[-1]} "
          f"host ...{m['host'][-11:]} freeze {env['pip_freeze_sha256'][:8]} torch {env['torch']} "
          f"prompt {m.get('prompt', m.get('question'))} tai_beta {tai.get('beta')} n_items {m['n_items']}")

print("\n=== rows against their reference runs")
for tag, name, n, (rt, rn) in C3:
    rows, ref = read(runs / tag / f"{name}.jsonl"), read(runs / rt / f"{rn}.jsonl")
    if len(rows) != n:
        problems.append(f"{tag} {name}: {len(rows)} rows, expected {n}")
    if not set(rows) <= set(ref) or (n == len(ref) and set(rows) != set(ref)):
        problems.append(f"{tag} {name}: keys differ from {rt} {rn}")
    diff = [k for k, r in rows.items() if r["frames_tchw"] != ref[k]["frames_tchw"] or r["shown"] != ref[k]["shown"]
            or r.get("query") != ref[k].get("query") or r.get("asks") != ref[k].get("asks")
            or r.get("n_visual_tokens") != ref[k].get("n_visual_tokens")]
    if diff:
        problems.append(f"{tag} {name}: {len(diff)} rows with other frames, video, query, class or visual tokens, e.g. {diff[:3]}")
    note = ""
    if "logit_yes" in next(iter(rows.values())):
        if not all(math.isfinite(r["logit_yes"]) and math.isfinite(r["logit_no"]) for r in rows.values()):
            problems.append(f"{tag} {name}: a logit is not a number")
        yes = sum(r["logit_yes"] >= r["logit_no"] for r in rows.values())
        note = f"yes on {yes} ({100 * yes / len(rows):.1f}%)"
        betas = {r.get("tai_beta") for r in rows.values()}
        if "tai" in name:
            moved = sum(abs((r["logit_yes"] - r["logit_no"]) - (ref[k]["logit_yes"] - ref[k]["logit_no"])) > 1e-3 for k, r in rows.items())
            taus = [r["tai_tau_rel"] for r in rows.values()]
            note += f"; strengths {betas}; moved {moved} margins; tau_rel {min(taus):.3f} to {max(taus):.3f}"
    else:
        cut = sum(r["hit_max_tokens"] for r in rows.values())
        lens = sorted(r["n_new_tokens"] for r in rows.values())
        note = f"token-limit hits {cut}; new tokens median {lens[len(lens) // 2]}, max {lens[-1]}"
    print(f"  {tag:24s} {name:40s} {len(rows):5d} rows; {note}")

print("\n=== short-prompt output forms (Qwen3-VL)")
SPAN = re.compile(r"^\s*\d+(\.\d+)?\s*(to|-)\s*\d+(\.\d+)?\s*(seconds|s)?\.?\s*$", re.IGNORECASE)
for name in ("charades-heldout-shortprompt", "ego-shortprompt"):
    rows = read(runs / Q3 / f"{name}.jsonl")
    form = Counter("bare span" if SPAN.match(r["output"]) else "not present" if r["output"].strip().lower().rstrip(".") == "not present"
                   else "other" for r in rows.values())
    print(f"  {name}: {dict(form)}")
    for k, r in list(rows.items()):
        if not SPAN.match(r["output"]) and r["output"].strip().lower().rstrip(".") != "not present":
            print(f"    other: {k} {r['difficulty']} | {r['output'][:160]!r}")

print("\n=== base grounding outputs, development: first 12 by eye, then forms")
gb = read(runs / BASE / "charades-vneg.jsonl")
for k in list(gb)[:12]:
    r = gb[k]
    print(f"  {k:6s} {r['difficulty']:11s} {r['query'][:50]:50s} | {' '.join(r['output'].split())[:230]}")
print("  with <answer> tag:", sum("<answer>" in r["output"] for r in gb.values()), "of", len(gb),
      "; with a 'x to y' span:", sum(bool(re.search(r"\d+(\.\d+)?\s*(to|and|-)\s*\d+(\.\d+)?", r["output"])) for r in gb.values()),
      "; token-limit hits:", sum(r["hit_max_tokens"] for r in gb.values()))

print("\n=== smoke rows (made in the first session, another machine pool) against the final rows, same first 8 items")
for tag, name in ((Q3, "ego-shortprompt"), (BASE, "ego-yesno"), (BASE, "charades-vneg")):
    files = sorted((smoke / tag).glob(f"{name}-smoke-*.jsonl"))
    if not files:
        print(f"  {tag} {name}: no smoke file fetched")
        continue
    s, full = read(files[0]), read(runs / tag / f"{name}.jsonl")
    sm = json.loads(files[0].with_suffix("").with_suffix(".manifest.json").read_text(encoding="utf-8"))
    drv = sm["environment"]["gpus"][0].split(", ")[-1]
    if "logit_yes" in next(iter(s.values())):
        d = [abs((s[k]["logit_yes"] - s[k]["logit_no"]) - (full[k]["logit_yes"] - full[k]["logit_no"])) for k in s]
        print(f"  {tag} {name}: smoke driver {drv}, started {sm['started_utc'][:16]}; {len(s)} items, largest margin difference {max(d):.4f}, "
              f"identical {sum(x == 0 for x in d)}")
    else:
        same = sum(s[k]["output"] == full[k]["output"] for k in s)
        print(f"  {tag} {name}: smoke driver {drv}, started {sm['started_utc'][:16]}; same output text on {same} of {len(s)}")

print("\nPROBLEMS:" if problems else "\nno problems found")
for p in problems:
    print("  -", p)
