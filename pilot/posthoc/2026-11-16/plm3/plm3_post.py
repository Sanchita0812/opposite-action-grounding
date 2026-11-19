import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, sys.argv[1])  # pilot/gpu
import analyze_plm2 as a  # noqa: E402
from decline_rule import wilson  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
runs, heldout = Path(sys.argv[2]), Path(sys.argv[3])
P = runs / a.PLM
tier, _ = a.kinds(heldout, a.HOLDING)
anno = json.loads((heldout / "vneg_anno.json").read_text(encoding="utf-8"))
new = {k: r for k, r in a.read(P / "charades-heldout-plm_does.jsonl").items() if k in tier}
old = {k: r for k, r in a.read(P / "charades-heldout-plm.jsonl").items() if k in tier}
KINDS = ("pos", "random", "same_object", "reverse")
qs = sorted({int(k.split(":")[0]) for k, t in tier.items() if t == "reverse"})
key = {(int(k.split(":")[0]), t): k for k, t in tier.items()}
cl = defaultdict(list)
for q in qs:
    cl[anno[q]["video"]].append(q)


def boot(stat):
    ids, rng = sorted(cl), random.Random(0)
    return a.interval([stat([q for v in (rng.choice(ids) for _ in ids) for q in cl[v]]) for _ in range(a.DRAWS)])


call = {k: a.parse(r)[0] for k, r in new.items()}
print("=== A. The answers that are neither a span nor a decline (test set, prompt plm_does)")
forms = Counter((tier[k], " ".join(new[k]["output"].split())[:40]) for k in new if call[k] in ("no answer", "invalid"))
for (t, f), n in sorted(forms.items(), key=lambda x: -x[1])[:14]:
    print(f"  {t:11s} {n:3d} x {f!r}")
is_n = {k: new[k]["output"].strip().lower() in ("n", "n.") for k in new}
print("  bare 'n' by kind:", {t: sum(is_n[k] for k in new if tier[k] == t) for t in KINDS})

print("\n=== B. P1b under three readings of the bare 'n' (pre-registered: its own row, not a decline)")
for name, dec in (("as fixed: 'n' is not a decline", {k: call[k] == "declined" for k in new}),
                  ("'n' counted as a decline", {k: call[k] == "declined" or is_n[k] for k in new}),
                  ("items answered 'n' left out", None)):
    if dec is None:
        d0 = {k: call[k] == "declined" for k in new}
        sel = [q for q in qs if not any(is_n[key[(q, t)]] for t in ("random", "reverse"))]
        rates = {t: 100 * sum(d0[k] for k in new if tier[k] == t and not is_n[k]) / sum(1 for k in new if tier[k] == t and not is_n[k]) for t in KINDS}
        stat = lambda s, d0=d0, sel=set(sel): (lambda u: 100 * sum(d0[key[(q, "random")]] - d0[key[(q, "reverse")]] for q in u) / max(1, len(u)))([q for q in s if q in sel])  # noqa: E731
        n = len(sel)
    else:
        rates = {t: 100 * sum(dec[k] for k in new if tier[k] == t) / sum(1 for k in new if tier[k] == t) for t in KINDS}
        stat = lambda s, dec=dec: 100 * sum(dec[key[(q, "random")]] - dec[key[(q, "reverse")]] for q in s) / len(s)  # noqa: E731
        n = len(qs)
    g, (lo, hi) = stat(qs), boot(stat)
    print(f"  {name:32s} declined own / random / same_object / reverse {rates['pos']:.1f} / {rates['random']:.1f} / {rates['same_object']:.1f} / "
          f"{rates['reverse']:.1f}; random minus reverse {a.fmt(g, lo, hi)} (n {n})")

dec = {k: call[k] == "declined" for k in new}
print("\n=== C. Same model, same items, one sentence of the question changed (first prompt -> chosen prompt)")
dold = {k: a.parse(r)[0] == "declined" for k, r in old.items()}
for t in KINDS:
    ks = [k for k in new if tier[k] == t]
    print(f"  {t:11s} declined {100 * sum(dold[k] for k in ks) / len(ks):5.1f} -> {100 * sum(dec[k] for k in ks) / len(ks):5.1f}; "
          f"declined under the first prompt and not under the chosen one: {sum(dold[k] and not dec[k] for k in ks)} of {sum(dold[k] for k in ks)}")
own = [k for k in new if tier[k] == "pos"]
same_span = sum(a.parse(new[k])[1] == a.parse(old[k])[1] for k in own if a.parse(new[k])[1] and a.parse(old[k])[1])
print(f"  own videos: identical span under both prompts on {same_span} of {len(own)}")
samesub = [q for q in qs if (q, "same_object") in key]
st = lambda s: 100 * sum(dec[key[(q, "same_object")]] - dec[key[(q, "reverse")]] for q in s if (q, "same_object") in key) / max(1, sum((q, "same_object") in key for q in s))  # noqa: E731
print(f"  same_object minus reverse, paired (n {len(samesub)}): {a.fmt(st(qs), *boot(st))}")

print("\n=== D. What its yes/no says against what the grounder does, chosen prompt (the 295 paired queries)")
fw = {**a.read(P / "charades-heldout-yesno.jsonl"), **a.read(P / "charades-heldout-other-yesno.jsonl")}
bw = {**a.read(P / "charades-heldout-yesno-bwd.jsonl"), **a.read(P / "charades-heldout-other-yesno-bwd.jsonl")}
for t in KINDS:
    ks = [key[(q, t)] for q in qs if (q, t) in key]
    no = [k for k in ks if a.margin(fw[k]) <= 0]
    yes = [k for k in ks if a.margin(fw[k]) > 0]
    print(f"  {t:11s} yes/no says no on {100 * len(no) / len(ks):5.1f}%; grounder declines {100 * sum(dec[k] for k in ks) / len(ks):5.1f}%; "
          f"gives a span on {100 * sum(call[k] in ('answered', 'mixed') for k in no) / max(1, len(no)):5.1f}% of those its yes/no calls absent "
          f"and declines {100 * sum(dec[k] for k in yes) / max(1, len(yes)):5.1f}% of those it calls present")
rev = [key[(q, "reverse")] for q in qs]


def auroc(pos, neg):
    return sum((p > n) + 0.5 * (p == n) for p in pos for n in neg) / (len(pos) * len(neg))


for name, s in (("plain yes/no", {k: -a.margin(fw[k]) for k in rev}), ("reversal contrast", {k: a.margin(bw[k]) - a.margin(fw[k]) for k in rev})):
    print(f"  the grounder's decline on reverse videos follows the {name}: AUROC {auroc([s[k] for k in rev if dec[k]], [s[k] for k in rev if not dec[k]]):.3f}")

print("\n=== E. By sentence length (6 words or fewer against more), chosen prompt")
words = {k: len(new[k]["query"].split()) for k in new}
for name, f in (("6 words or fewer", lambda k: words[k] <= 6), ("longer", lambda k: words[k] > 6)):
    r = [100 * sum(dec[k] for k in new if tier[k] == t and f(k)) / sum(1 for k in new if tier[k] == t and f(k)) for t in KINDS]
    sub = [q for q in qs if f(key[(q, "pos")])]
    scl = defaultdict(list)
    for q in sub:
        scl[anno[q]["video"]].append(q)
    g = 100 * sum(dec[key[(q, "random")]] - dec[key[(q, "reverse")]] for q in sub) / len(sub)
    print(f"  {name:16s} declined own / random / same_object / reverse " + " / ".join(f"{x:.1f}" for x in r) + f"; random minus reverse {g:+.1f} (n {len(sub)})")

print("\n=== F. Rows read by eye: 10 per kind at random")
rng = random.Random(3)
for t in KINDS:
    for k in rng.sample(sorted(k for k in new if tier[k] == t), 10):
        r = new[k]
        print(f"  {k:6s} {t:11s} len {r['shown_length']:5.1f} gt {r['gt_timestamp']} | {r['query'][:44]:44s} | {' '.join(r['output'].split())[:28]!r} -> {call[k]}")
lo, hi = wilson(sum(dec[k] for k in own), len(own))
print(f"\nown-video declines {sum(dec[k] for k in own)} of {len(own)} (Wilson {lo:.1f} to {hi:.1f}%)")
