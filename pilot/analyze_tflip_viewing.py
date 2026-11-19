import csv
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "gpu"))  # decline_rule.py
from decline_rule import DECLINED, REFUSAL_WORDING, SPAN_RE, classify, wilson  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
key_path, answers_path, runs, tflip, heldout, dev = (Path(a) for a in sys.argv[1:7])
GROUNDERS = ("Qwen2.5-VL-7B-Instruct", "Time-R1-7B", "RA-RFT-Qwen2.5-VL-7B", "ArrowGEV-7B", "Qwen3-VL-8B-Instruct")
SHORT = "Qwen3-VL-8B-Instruct"  # its main row is the short prompt, read by the short prompt's parser
NOT_PRESENT = re.compile(r"\bnot present\b", re.IGNORECASE)
SETS = {"held-out": (heldout, "charades-heldout"), "development": (dev, "charades-vneg")}


def read(path):
    rows, lines = {}, 0
    with open(path, encoding="utf-8") as f:
        for l in f:
            if l.strip():
                lines += 1
                rows.update(json.loads(l))
    assert lines == len(rows), f"{path}: {lines} lines, {len(rows)} keys"
    return rows


def declined(row, short):  # as analyze_c3c.py
    if short:
        text = row["output"]
        return not SPAN_RE.findall(text) and bool(NOT_PRESENT.search(text) or REFUSAL_WORDING.search(text))
    return classify(row["output"])[0] in DECLINED


def pair_of(name):  # as posthoc/c3c_post.py
    if re.match(r"(Opening|Closing)", name):
        return "open/close"
    if re.match(r"(Taking|Putting)", name):
        return "take/put"
    return "sit/stand" if "sitting" in name or "standing" in name else "other"


key = json.loads(key_path.read_text(encoding="utf-8"))
with open(answers_path, encoding="utf-8") as f:
    answers = {r["item"]: r for r in csv.DictReader(f)}
assert len(key) == 50 and set(answers) == {x["item"] for x in key}, f"answers cover {len(answers)} of {len(key)} items"
assert all(r["answer"] in ("yes", "no", "cant_tell") for r in answers.values()), Counter(r["answer"] for r in answers.values())
print(f"viewer(s) named in the file: {dict(Counter(r['viewer'] for r in answers.values()))}")
summary = {"by_group": {}}
for g in ("t_reverse", "pos", "t_object"):
    c = Counter(answers[x["item"]]["answer"] for x in key if x["group"] == g)
    summary["by_group"][g] = dict(c)
    print(f"{g:9s} n {sum(c.values()):2d}: yes {c['yes']:2d}, no {c['no']:2d}, can't tell {c['cant_tell']:2d}")

rev = [x for x in key if x["group"] == "t_reverse"]
decided = [x for x in rev if answers[x["item"]]["answer"] in ("yes", "no")]
k_yes = sum(answers[x["item"]]["answer"] == "yes" for x in decided)
lo, hi = (b / 100 for b in wilson(k_yes, len(decided)))  # decline_rule.wilson gives percent
summary["R"] = {"yes": k_yes, "decided": len(decided), "share": k_yes / len(decided), "wilson": [lo, hi]}
print(f"\nR, flipped sentences whose action the viewer saw in the video: {k_yes} of {len(decided)} = "
      f"{100 * k_yes / len(decided):.1f}% (Wilson {100 * lo:.1f} to {100 * hi:.1f}%)")
v1 = k_yes / len(decided) <= 0.10
summary["V1_rates_quotable"] = v1
print(f"V1 (R <= 10%): flipped-sentence rates {'may be quoted' if v1 else 'are NOT quoted'}")
by_pair = defaultdict(Counter)
for x in decided:
    by_pair[pair_of(x["target_name"])][answers[x["item"]]["answer"]] += 1
print("R by action pair: " + ", ".join(f"{p} {c['yes']} of {sum(c.values())}" for p, c in sorted(by_pair.items())))

# The 222 flipped sentences of C3c and the opposite-action video of the same query, as F1 in analyze_c3c.py
keyed = json.loads((tflip / "tflip_keys.json").read_text(encoding="utf-8"))
run_keys = json.loads((tflip / "tflip_run_keys.json").read_text(encoding="utf-8"))
meta = {s: json.loads((f / "vneg_meta.json").read_text(encoding="utf-8")) for s, (f, _) in SETS.items()}
rev_key = {(s, int(k.split(":")[0])): k for s, m in meta.items() for k, v in m.items() if v["tier"] == "reverse"}
flips = {(keyed[k]["set"], keyed[k]["set_query"]): k for k in run_keys if keyed[k]["kind"] == "t_reverse"}
assert len(flips) == 222 and all(p in rev_key for p in flips)
assert all(flips[(x["set"], x["set_query"])] == x["key"] for x in rev), "a viewed item is not its query's flipped sentence"
clean = [(x["set"], x["set_query"]) for x in decided if answers[x["item"]]["answer"] == "no"]
words = {(x["set"], x["set_query"]): x["original_words"] for x in rev}
calls = {}

print(f"\nV2, F1's sign against missed labels: upper bound on the clean flipped-sentence decline rate, "
      f"declined / (1 - u), u = {100 * hi:.1f}%, against the opposite-action video (n 222)")
holds, summary["models"] = 0, {}
for tag in GROUNDERS:
    short = tag == SHORT
    t = read(runs / tag / ("tflip-shortprompt.jsonl" if short else "tflip.jsonl"))
    v = {s: read(runs / tag / f"{name}{'-shortprompt' if short else ''}.jsonl") for s, (_, name) in SETS.items()}
    tdec = {p: declined(t[k], short) for p, k in flips.items()}
    vdec = {p: declined(v[p[0]][rev_key[p]], short) for p in flips}
    calls[tag] = tdec
    r_t, r_v = (100 * sum(d.values()) / len(d) for d in (tdec, vdec))
    bound = r_t / (1 - hi)
    ok = bound < r_v
    holds += ok
    c_t, c_v = (100 * sum(d[p] for p in clean) / len(clean) for d in (tdec, vdec))
    summary["models"][tag] = {"flipped": r_t, "video": r_v, "bound": bound, "holds": ok,
                              "viewed_clean": {"n": len(clean), "flipped": c_t, "video": c_v}}
    print(f"  {tag:24s} flipped sentence {r_t:5.1f}, bound {bound:5.1f}; opposite-action video {r_v:5.1f} -> "
          f"{'holds' if ok else 'does not hold'}; on the {len(clean)} viewed clean items: flipped {c_t:5.1f}, video {c_v:5.1f}")
    for name, sel in (("6 words or fewer", [p for p in clean if words[p] <= 6]), ("longer", [p for p in clean if words[p] > 6])):
        if sel:
            print(f"  {'':24s}   viewed clean, {name} (n {len(sel)}): flipped {100 * sum(tdec[p] for p in sel) / len(sel):5.1f}, "
                  f"video {100 * sum(vdec[p] for p in sel) / len(sel):5.1f}")
summary["V2_holds"] = holds >= 3
print(f"V2 (bound below the video side for >= 3 of 5): {'HOLDS' if holds >= 3 else 'DOES NOT HOLD'} ({holds} of 5)")
print("\ncontrols: own videos with the true sentence answered yes "
      f"{summary['by_group']['pos'].get('yes', 0)} of 5; object swaps answered yes {summary['by_group']['t_object'].get('yes', 0)} of 5")
print("\nevery flipped sentence the viewer saw happen, with each grounder's call (D declined, A answered):")
for x in decided:
    if answers[x["item"]]["answer"] == "yes":
        a, p = answers[x["item"]], (x["set"], x["set_query"])
        print(f"  {x['item']:4s} {x['sentence']!r} viewer {a['start']} to {a['end']} s, labelled opposite {x['labelled_span']}; "
              f"calls {' '.join('D' if calls[t][p] else 'A' for t in GROUNDERS)}; reason: {a['reason']!r}")
out = answers_path.with_name("tflip_check_summary.json")
out.write_text(json.dumps(summary, indent=1), encoding="utf-8")
print(f"wrote {out}")
