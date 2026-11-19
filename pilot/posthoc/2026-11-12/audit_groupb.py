import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
runs = Path(sys.argv[1])
QWEN = {"ArrowGEV-7B": ("286dbead2b1290c41b82444cde95284b25848666", (0.175, 0.35, 0.7, 1.4, 2.8), (0.35, 2.8)),
        "Time-R1-7B": ("9cdff40f6253b306e7dc59af12ba1701ebce479a", (0.175, 0.35, 0.7, 1.4, 2.8), (0.35, 1.4, 2.8)),
        "RA-RFT-Qwen2.5-VL-7B": ("f2fe32d61812a33cae40ae7f0b9985e6a78431c1", (0.175, 0.35, 0.7, 1.4, 2.8), (0.35, 1.4, 2.8)),
        "Qwen3-VL-8B-Instruct": ("0c351dd01ed87e9c1b53cbc748cba10e6187ff3b", (0.1, 0.2, 0.4, 0.8, 1.6), (0.2, 0.8, 1.6))}
NEW_DEV = {"ArrowGEV-7B": (0.175, 2.8), "Time-R1-7B": (0.175, 2.8), "RA-RFT-Qwen2.5-VL-7B": (0.175, 2.8),
           "Qwen3-VL-8B-Instruct": (0.1, 1.6)}
CODE = {"run_dircheck.py": "cce5c728", "tai_hooks.py": "3c613839", "run_env.py": "44a2432e", "run_molmo2.py": "ff4b98b2",
        "run_rarft.py": "bca28b13"}
PROFILE = {"ArrowGEV-7B": "e7197a75", "Time-R1-7B": "c27dd6d1", "RA-RFT-Qwen2.5-VL-7B": "3179274d",
           "Qwen3-VL-8B-Instruct": "acabf4b1"}
SPAN_ONLY = re.compile(r"^\d+(\.\d+)? to \d+(\.\d+)?$")


def read(path):
    rows, lines = {}, 0
    with open(path, encoding="utf-8") as f:
        for l in f:
            if l.strip():
                lines += 1
                rows.update(json.loads(l))
    assert lines == len(rows), f"{path}: {lines} lines but {len(rows)} keys"
    return rows


def manifest(path):
    return json.loads(Path(str(path).replace(".jsonl", ".manifest.json")).read_text(encoding="utf-8"))


def margin(r):
    return r["logit_yes"] - r["logit_no"]


def check_manifest(m, rev, n):
    assert m["model_revision"] == rev and m["n_items"] == n, m["run"]
    for name, h in m["code_sha256"].items():
        assert name not in CODE or h.startswith(CODE[name]), f"{m['run']}: {name} is {h[:8]}"
    return m["host"], m["batch_size"]


hosts, batches = set(), Counter()
print("\n=== 1. TAI rows: manifests, keys, strengths, profiles, frames against the plain rows")
plain_dev, tai_dev, tai_ego, plain_ego = {}, defaultdict(dict), defaultdict(dict), {}
for tag, (rev, dev_betas, ego_betas) in QWEN.items():
    D = runs / tag
    fl = read(D / "charades-vneg-cx-flip.jsonl")
    plain_dev[tag] = {**read(D / "charades-vneg-own-yesno.jsonl"), **read(D / "charades-vneg-reverse-yesno.jsonl")}
    for b in dev_betas:
        p = D / f"charades-vneg-tai-yesno-b{b:g}.jsonl"
        rows, m = read(p), manifest(p)
        h, bs = check_manifest(m, rev, 900)
        if b in NEW_DEV[tag]:
            hosts.add(h)
            batches[bs] += 1
        assert len(rows) == 900 and set(rows) == set(fl), p
        assert m["tai"]["beta"] == b and m["tai"]["profile_sha256"].startswith(PROFILE[tag]), p
        assert {r["tai_beta"] for r in rows.values()} == {b}
        assert {r["tai_profile_sha256"][:8] for r in rows.values()} == {PROFILE[tag]}
        assert all(rows[k]["frames_tchw"] == fl[k]["frames_tchw"] and rows[k]["shown"] == fl[k]["shown"] for k in rows), p
        tai_dev[tag][b] = rows
    efw = {"ego": read(D / "ego-yesno.jsonl"), "ego-other": read(D / "ego-other-yesno.jsonl")}
    plain_ego[tag] = {**efw["ego"], **efw["ego-other"]}
    for b in ego_betas:
        both = {}
        for part in ("ego", "ego-other"):
            p = D / f"{part}-tai-yesno-b{b:g}.jsonl"
            rows, m = read(p), manifest(p)
            h, bs = check_manifest(m, rev, len(efw[part]))
            hosts.add(h)
            batches[bs] += 1
            assert set(rows) == set(efw[part]), p
            assert m["tai"]["beta"] == b and m["tai"]["profile_sha256"].startswith(PROFILE[tag]), p
            assert {r["tai_beta"] for r in rows.values()} == {b}
            assert all(rows[k]["frames_tchw"] == efw[part][k]["frames_tchw"] and rows[k]["shown"] == efw[part][k]["shown"]
                       and rows[k]["asks"] == efw[part][k]["asks"] for k in rows), p
            both.update(rows)
        tai_ego[tag][b] = both
    src = manifest(D / f"ego-tai-yesno-b{ego_betas[0]:g}.jsonl")["tai"]
    print(f"  {tag:22s} development strengths {dev_betas}, Charades-Ego {ego_betas}: all checks pass; "
          f"source layer {src['src_layer']}, injected {src['injected_layers'][0]} to {src['injected_layers'][-1]}")
print(f"  hosts of the new runs: {len(hosts)}; batch sizes: {dict(batches)}")

print("\n=== 2. Are the three Qwen2.5-VL fine-tunes really three models? Plain and TAI margins compared, Charades-Ego")
names = list(QWEN)[:3]
for i in range(3):
    for j in range(i + 1, 3):
        a, b = names[i], names[j]
        ks = sorted(plain_ego[a])
        pa, pb = (np.array([margin(plain_ego[t][k]) for k in ks]) for t in (a, b))
        ta, tb = (np.array([margin(tai_ego[t][0.35][k]) for k in ks]) for t in (a, b))
        print(f"  {a} against {b}: plain corr {np.corrcoef(pa, pb)[0, 1]:.4f}, identical rows {int((pa == pb).sum())} of "
              f"{len(ks)}, mean |diff| {np.abs(pa - pb).mean():.2f}; TAI 0.35 corr {np.corrcoef(ta, tb)[0, 1]:.4f}, "
              f"identical {int((ta == tb).sum())}; choice differs on {int(((pa >= 0) != (pb >= 0)).sum())} items")

print("\n=== 3. What TAI does to the margin, by strength (Charades-Ego)")
for tag, (_, _, ego_betas) in QWEN.items():
    ks = sorted(plain_ego[tag])
    p = np.array([margin(plain_ego[tag][k]) for k in ks])
    parts = []
    for b in ego_betas:
        t = np.array([margin(tai_ego[tag][b][k]) for k in ks])
        tau = np.array([tai_ego[tag][b][k]["tai_tau_rel"] for k in ks])
        assert np.isfinite(t).all() and np.isfinite(tau).all() and (tau > 0).all()
        parts.append(f"beta {b:g}: moved {100 * np.mean(t != p):.0f}%, mean shift {np.mean(t - p):+.2f}, sd {np.std(t - p):.2f}, "
                     f"yes {100 * np.mean(t >= 0):.0f}% (plain {100 * np.mean(p >= 0):.0f}%), tau_rel {tau.mean():.3f}")
    print(f"  {tag:22s} " + " | ".join(parts))

print("\n=== 4. Qwen3-VL-8B short prompt: what the outputs look like")
p = runs / "Qwen3-VL-8B-Instruct" / "charades-vneg-shortprompt.jsonl"
q, m = read(p), manifest(p)
old = read(runs / "Qwen3-VL-8B-Instruct" / "charades-vneg.jsonl")
check_manifest(m, QWEN["Qwen3-VL-8B-Instruct"][0], 1685)
assert set(q) == set(old) and m["prompt"] == "plain"
assert all(q[k]["frames_tchw"] == old[k]["frames_tchw"] and q[k]["shown"] == old[k]["shown"] and q[k]["query"] == old[k]["query"]
           for k in q), "short-prompt rows saw other frames, videos or queries than the RA-RFT-prompt rows"
shape = Counter("span only" if SPAN_ONLY.match(v["output"].strip()) else "not present" if v["output"].strip().lower().rstrip(".") == "not present"
                else "other" for v in q.values())
print(f"  output shapes: {dict(shape)}; token-limit hits {sum(v['hit_max_tokens'] for v in q.values())}; "
      f"same frames, videos and queries as the RA-RFT-prompt rows: yes")
for v in [v for v in q.values() if not SPAN_ONLY.match(v["output"].strip()) and v["output"].strip().lower().rstrip(".") != "not present"][:8]:
    print(f"    other: {v['difficulty']:11s} {v['output'][:90]!r}")
for d in ("pos", "random", "same_object", "reverse"):
    spans = [[float(x) for x in v["output"].strip().split(" to ")] for v in q.values()
             if v["difficulty"] == d and SPAN_ONLY.match(v["output"].strip())]
    s = np.array(spans)
    print(f"  {d:11s} spans {len(s):3d}: start at 0.0 on {100 * np.mean(s[:, 0] == 0):.0f}%, median length {np.median(s[:, 1] - s[:, 0]):.1f} s, "
          f"median start {np.median(s[:, 0]):.1f} s")
own = [v for v in q.values() if v["difficulty"] == "pos" and SPAN_ONLY.match(v["output"].strip())]
ious = []
for v in own:
    s, e = (float(x) for x in v["output"].strip().split(" to "))
    g0, g1 = v["gt_timestamp"]
    inter = max(0.0, min(e, g1) - max(s, g0))
    ious.append(inter / (max(e, g1) - min(s, g0)))
ious = np.array(ious)
n_own = sum(v["difficulty"] == "pos" for v in q.values())
print(f"  own videos: {len(own)} of {n_own} answered; of all {n_own}, IoU >= 0.3 on {100 * (ious >= 0.3).sum() / n_own:.1f}%, "
      f">= 0.5 on {100 * (ious >= 0.5).sum() / n_own:.1f}%, >= 0.7 on {100 * (ious >= 0.7).sum() / n_own:.1f}%; mean IoU {ious.sum() / n_own:.3f}")
rng = random.Random(7)
print("  rows by eye, 12 drawn with seed 7:")
for k in rng.sample(sorted(q), 12):
    v = q[k]
    print(f"    {k:6s} {v['difficulty']:11s} gt {v['gt_timestamp'] if v['difficulty'] == 'pos' else '-'} | {v['query'][:55]!r} -> short {v['output']!r} | "
          f"RA-RFT prompt {old[k]['output'][:60]!r}")

print("\n=== 5. Molmo2-O-7B yes/no rows")
M = runs / "Molmo2-O-7B"
mol = {c: read(M / f"charades-vneg-molmo2-yesno-{c}.jsonl") for c in ("forward", "reverse_frames", "reverse_positions")}
ref = read(runs / "ArrowGEV-7B" / "charades-vneg-cx-flip.jsonl")
for c, rows in mol.items():
    mm = manifest(M / f"charades-vneg-molmo2-yesno-{c}.jsonl")
    check_manifest(mm, "784410650d12be9bc086118fdefa32d2c3bced86", 900)
    assert set(rows) == set(ref) and mm["condition"] == c and {r["condition"] for r in rows.values()} == {c}
    assert all(rows[k]["shown"] == ref[k]["shown"] and rows[k]["asks"] == ref[k]["asks"] for k in rows)
    assert all(rows[k]["frames_tchw"][0] == ref[k]["frames_tchw"][0] for k in rows), "Molmo2 saw another number of frames"
    mass = np.array([r["yes_no_mass"] for r in rows.values()])
    yes = {t: 100 * np.mean([margin(r) >= 0 for r in rows.values() if r["tier"] == t]) for t in ("own_video", "real_reverse")}
    print(f"  {c:18s} yes/no mass min {mass.min():.3f}, below 0.9 on {int((mass < 0.9).sum())}; top tokens "
          f"{dict(Counter(r['top_token'] for r in rows.values()).most_common(3))}; says yes on own {yes['own_video']:.1f}%, reverse {yes['real_reverse']:.1f}%")
same = sum(margin(mol["forward"][k]) == margin(mol["reverse_frames"][k]) for k in ref)
same_p = sum(margin(mol["forward"][k]) == margin(mol["reverse_positions"][k]) for k in ref)
print(f"  forward margin identical to reversed-frames margin on {same} items, to reversed-positions margin on {same_p} (0 expected)")
print("\naudit finished")
