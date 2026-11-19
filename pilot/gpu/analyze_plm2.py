import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))  # decline_rule.py sits next to this file
from decline_rule import REFUSAL_WORDING, iou  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
PLM = "Perception-LM-8B"
PROMPTS = ("plm", "plm_when", "plm_does")  # the order breaks ties (log 2026-11-16)
N_FRAMES, DRAWS, BUDGETS = 32, 2000, (5.0, 10.0)
BRACKET = re.compile(r"\[\s*([0-9]+(?:\.[0-9]+)?)\s*,\s*([0-9]+(?:\.[0-9]+)?)\s*\]")  # lmms-eval rtloc_utils, spaces allowed
NOT_PRESENT = re.compile(r"\bnot present\b", re.IGNORECASE)
# two decline forms added 2026-11-16 for question-style prompts; they change no call in the earlier PLM rows
NOT_HAPPEN = re.compile(r"\b(?:does|did|do) not (?:happen|occur)\b|\bdoesn't (?:happen|occur)\b|^\s*no\s*\.?\s*$", re.IGNORECASE)
HOLDING = {"297:2", "299:2", "307:2", "314:2", "327:2", "349:2", "359:2", "377:2", "379:2", "389:2", "395:2", "396:2",
           "404:2", "445:2"}  # D-030, held-out only


def read(path):
    rows, lines = {}, 0
    with open(path, encoding="utf-8") as f:
        for l in f:
            if l.strip():
                lines += 1
                rows.update(json.loads(l))
    assert lines == len(rows), f"{path}: {lines} lines, {len(rows)} keys"
    return rows


def parse(row):
    """Call and span in seconds: frames a..b -> [a / 32 L, (b + 1) / 32 L], as analyze_plm.py."""
    text, length = row["output"], row["shown_length"]
    m = BRACKET.search(text)
    out_ = bool(NOT_PRESENT.search(text) or REFUSAL_WORDING.search(text) or NOT_HAPPEN.search(text))
    if not m:
        return ("declined" if out_ else "no answer"), None
    a, b = sorted((float(m.group(1)), float(m.group(2))))
    if not 0 <= a <= b <= N_FRAMES - 1:
        return "invalid", None
    return ("mixed" if out_ else "answered"), [a / N_FRAMES * length, (b + 1) / N_FRAMES * length]


def margin(r):
    return r["logit_yes"] - r["logit_no"]


def interval(vals):
    vals = sorted(v for v in vals if v == v)
    return vals[int(0.025 * len(vals))], vals[int(0.975 * len(vals)) - 1]


def fmt(g, lo, hi):
    return f"{g:+.1f} [{lo:+.1f}, {hi:+.1f}]"


def best_gain(pairs, score, declined, budget):  # as analyze_contrast.py and analyze_heldout_flip.py
    own = sorted((score[o] for o, _ in pairs if not declined[o]), reverse=True)
    allowed = int(budget / 100 * len(pairs) + 1e-9)
    t = own[allowed] if allowed < len(own) else float("-inf")
    return 100 * sum(1 for _, r in pairs if not declined[r] and score[r] > t) / len(pairs), t


def frozen(pairs, score, declined, t):  # as analyze_heldout_flip.py
    cost = sum(1 for o, _ in pairs if not declined[o] and score[o] > t)
    gain = sum(1 for _, r in pairs if not declined[r] and score[r] > t)
    return 100 * cost / len(pairs), 100 * gain / len(pairs)


def kinds(folder, drop=frozenset()):
    meta = json.loads((folder / "vneg_meta.json").read_text(encoding="utf-8"))
    return {k: m["tier"] for k, m in meta.items() if k not in drop}, meta


def select(runs, dev, queries, out):
    picked = set(json.loads(queries.read_text(encoding="utf-8")))
    tier, _ = kinds(dev)
    want = {k for k, t in tier.items() if t in ("pos", "random") and int(k.split(":")[0]) in picked}
    assert len(want) == 120, len(want)
    table = {}
    print("=== Stage 1: choosing PerceptionLM's prompt on 60 development queries, own and random videos (rule of 2026-11-16)")
    for p in PROMPTS:
        rows = read(runs / PLM / f"charades-vneg-plmsel-{p}.jsonl")
        assert set(rows) == want, f"{p}: rows are not the 120 selection items"
        assert all(r["prompt"] == p and r["frames_tchw"][0] == N_FRAMES for r in rows.values()), f"{p}: prompt or frames"
        calls = {k: parse(r) for k, r in rows.items()}
        own = [k for k in rows if tier[k] == "pos"]
        rnd = [k for k in rows if tier[k] == "random"]
        o = 100 * sum(calls[k][0] == "declined" for k in own) / len(own)
        rd = 100 * sum(calls[k][0] == "declined" for k in rnd) / len(rnd)
        g = 100 * sum(calls[k][1] is not None and iou(calls[k][1], rows[k]["gt_timestamp"]) >= 0.3 for k in own) / len(own)
        u = 100 * sum(c[0] in ("no answer", "invalid") for c in calls.values()) / len(calls)
        ok = o <= 20 and g >= 40 and u <= 5
        table[p] = {"own_declined": o, "random_declined": rd, "own_iou03": g, "unread": u, "eligible": ok,
                    "calls": dict(Counter(c[0] for c in calls.values()))}
        print(f"  {p:9s} own declined {o:5.1f} (<= 20), own IoU >= 0.3 {g:5.1f} (>= 40), no answer or invalid {u:4.1f} (<= 5) "
              f"-> {'eligible' if ok else 'not eligible'}; random declined {rd:5.1f}; calls {table[p]['calls']}")
        for k in sorted(own, key=lambda k: int(k.split(":")[0]))[:4] + sorted(rnd, key=lambda k: int(k.split(":")[0]))[:4]:
            print(f"      {k:6s} {tier[k]:6s} {rows[k]['query'][:46]:46s} | {' '.join(rows[k]['output'].split())[:60]!r} -> {calls[k][0]}")
    eligible = [p for p in PROMPTS if table[p]["eligible"]]
    choice = min(eligible, key=lambda p: (-table[p]["random_declined"], table[p]["own_declined"], PROMPTS.index(p))) if eligible else None
    new_run = choice not in (None, "plm") and table[choice]["random_declined"] >= 30
    stage3 = choice if new_run else "plm"
    print(f"\n  chosen: {choice or 'none eligible'}; new test-set grounding run: {'yes' if new_run else 'no'}; "
          f"prompt for stage 3: {stage3}")
    out.write_text(json.dumps({"table": table, "choice": choice, "new_run": new_run, "stage3_prompt": stage3}, indent=1),
                   encoding="utf-8")


def readout(runs, heldout, dev, sel, out):
    s = json.loads(sel.read_text(encoding="utf-8"))
    summary = {"selection": s}
    tier, _ = kinds(heldout, HOLDING)
    anno = json.loads((heldout / "vneg_anno.json").read_text(encoding="utf-8"))
    qs = sorted({int(k.split(":")[0]) for k, t in tier.items() if t == "reverse"})
    key = {(int(k.split(":")[0]), t): k for k, t in tier.items()}
    video = {q: anno[q]["video"] for q in range(len(anno))}
    cl = defaultdict(list)
    for q in qs:
        cl[video[q]].append(q)

    def boot(stat, seed=0):
        ids, rng = sorted(cl), random.Random(seed)
        return [stat([q for v in (rng.choice(ids) for _ in ids) for q in cl[v]]) for _ in range(DRAWS)]

    p3 = s["stage3_prompt"]
    g = read(runs / PLM / f"charades-heldout-{p3}.jsonl")
    assert len(g) == 1551 and all(r["prompt"] == p3 and r["frames_tchw"][0] == N_FRAMES for r in g.values()), "test-set grounding rows"
    calls = {k: parse(r) for k, r in g.items() if k in tier}
    dec = {k: c[0] == "declined" for k, c in calls.items()}
    print(f"=== Test set, prompt {p3!r}")
    rates = {}
    for t in ("pos", "random", "same_object", "reverse"):
        ks = [k for k in calls if tier[k] == t]
        rates[t] = 100 * sum(dec[k] for k in ks) / len(ks)
        print(f"  {t:11s} n {len(ks):3d}: declined {rates[t]:5.1f}%; calls {dict(Counter(calls[k][0] for k in ks))}")
    own = [k for k in calls if tier[k] == "pos"]
    io = 100 * sum(calls[k][1] is not None and iou(calls[k][1], g[k]["gt_timestamp"]) >= 0.3 for k in own) / len(own)
    print(f"  own videos at IoU >= 0.3: {io:.1f}%")

    def gap(sel_):
        return 100 * sum(dec[key[(q, "random")]] - dec[key[(q, "reverse")]] for q in sel_) / len(sel_)

    gp, (lo, hi) = gap(qs), interval(boot(gap))
    summary["test"] = {"prompt": p3, "rates": rates, "own_iou03": io, "gap": [gp, lo, hi]}
    if s["new_run"]:
        holds = gp >= 10 and lo > 0
        readable = rates["pos"] <= 40 and rates["random"] >= 30
        summary["P1b"] = {"holds": holds, "read_as_grounder": readable}
        print(f"  P1b random minus reverse (n {len(qs)}): {fmt(gp, lo, hi)} -> {'HOLDS' if holds else 'DOES NOT HOLD'}; "
              + ("read as a grounder result" if readable else
                 "not read as a grounder result: " + ("declines most own videos" if rates["pos"] > 40 else "declines too few random videos")))
    else:
        print(f"  no new prompt was chosen, so P1b is not tested; random minus reverse under {p3!r} {fmt(gp, lo, hi)} (P1, already read)")

    print("\n=== Stage 3: the reversal contrast with thresholds frozen on development (D-031's rule, F-PLM)")
    dtier, _ = kinds(dev)
    dg = read(runs / PLM / f"charades-vneg-plmdev-{p3}.jsonl")
    dfw, dbw = read(runs / PLM / "charades-vneg-yesno.jsonl"), read(runs / PLM / "charades-vneg-yesno-bwd.jsonl")
    dpairs = sorted((f"{q}:0", k) for k, t in dtier.items() if t == "reverse" for q in [int(k.split(":")[0])])
    dkeys = {k for p in dpairs for k in p}
    assert len(dpairs) == 450 and set(dg) == set(dfw) == set(dbw) == dkeys, "development rows are not the 450 pairs"
    assert all(dg[k]["prompt"] == p3 for k in dg) and all(dbw[k]["reverse_frames"] and not dfw[k]["reverse_frames"] for k in dfw)
    assert all(dfw[k]["shown"] == dg[k]["shown"] for k in dfw), "development yes/no and grounding show different videos"
    ddec = {k: parse(dg[k])[0] == "declined" for k in dg}
    dscore = {"ABS": {k: -margin(dfw[k]) for k in dfw}, "FLIP": {k: margin(dbw[k]) - margin(dfw[k]) for k in dfw}}
    t = {n: best_gain(dpairs, dscore[n], ddec, 5.0)[1] for n in dscore}
    print(f"  development: grounder declines own {100 * sum(ddec[o] for o, _ in dpairs) / 450:.1f}%, reverse "
          f"{100 * sum(ddec[r] for _, r in dpairs) / 450:.1f}%; thresholds at 5 points: ABS {t['ABS']:.3f}, FLIP {t['FLIP']:.3f}")
    fw = {**read(runs / PLM / "charades-heldout-yesno.jsonl"), **read(runs / PLM / "charades-heldout-other-yesno.jsonl")}
    bw = {**read(runs / PLM / "charades-heldout-yesno-bwd.jsonl"), **read(runs / PLM / "charades-heldout-other-yesno-bwd.jsonl")}
    score = {"ABS": {k: -margin(fw[k]) for k in fw}, "FLIP": {k: margin(bw[k]) - margin(fw[k]) for k in fw}}
    pairs = [(key[(q, "pos")], key[(q, "reverse")]) for q in qs]
    assert len(pairs) == 295 and all(o in fw and r in fw for o, r in pairs)
    pair_of = {q: (key[(q, "pos")], key[(q, "reverse")]) for q in qs}

    def ps(sel_):
        return [pair_of[q] for q in sel_]

    res = {"thresholds": t}
    for n in dscore:
        cost, gain = frozen(pairs, score[n], dec, t[n])
        draws = boot(lambda sel_, n=n: frozen(ps(sel_), score[n], dec, t[n]))
        res[f"frozen_{n}"] = {"cost": [cost, *interval([d[0] for d in draws])], "gain": [gain, *interval([d[1] for d in draws])]}
        print(f"  frozen {n:4s}: own videos newly declined {fmt(cost, *res[f'frozen_{n}']['cost'][1:])}, reverse newly declined "
              f"{fmt(gain, *res[f'frozen_{n}']['gain'][1:])}")
    for b in BUDGETS:
        gb = {n: best_gain(pairs, score[n], dec, b)[0] for n in dscore}
        lo_, hi_ = interval(boot(lambda sel_, b=b: best_gain(ps(sel_), score["FLIP"], dec, b)[0] - best_gain(ps(sel_), score["ABS"], dec, b)[0]))
        res[f"B{b:.0f}"] = {**gb, "FLIP-ABS": [gb["FLIP"] - gb["ABS"], lo_, hi_]}
        print(f"  thresholds on the test rows, cost <= {b:.0f}: ABS {gb['ABS']:+.1f}, FLIP {gb['FLIP']:+.1f}, FLIP minus ABS {fmt(gb['FLIP'] - gb['ABS'], lo_, hi_)}")
    replicates = all(res[f"B{b:.0f}"]["FLIP-ABS"][1] > 0 for b in BUDGETS)
    transfers = res["frozen_FLIP"]["cost"][0] <= 10 and res["frozen_FLIP"]["gain"][1] > 0
    res.update(replicates=replicates, transfers=transfers, confirmed=replicates and transfers)
    print(f"  F-PLM: FLIP {'CONFIRMED' if replicates and transfers else 'not confirmed'} (beats ABS at matched cost: {replicates}; "
          f"frozen threshold transfers: {transfers})")

    def gap_after(sel_):
        flag = lambda k: dec[k] or score["FLIP"][k] > t["FLIP"]  # noqa: E731
        return 100 * sum(flag(key[(q, "random")]) - flag(key[(q, "reverse")]) for q in sel_) / len(sel_)

    ga, (glo, ghi) = gap_after(qs), interval(boot(gap_after))
    res["gap_after_flip"] = [ga, glo, ghi]
    print(f"  beside: random minus reverse with FLIP at its frozen threshold {fmt(ga, glo, ghi)} (grounder alone {fmt(gp, lo, hi)})")
    summary["F_PLM"] = res
    out.write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    mode, *a = sys.argv[1:]
    if mode == "select":
        select(*map(Path, a))
    elif mode == "readout":
        readout(*map(Path, a))
    else:
        raise SystemExit(f"unknown mode {mode!r}: select or readout")
