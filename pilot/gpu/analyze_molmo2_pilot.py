import argparse
import json
import re
import sys
from pathlib import Path

from decline_rule import REFUSAL_WORDING, SPAN_RE, classify, iou

# Molmo2's own point format, from its model card (allenai/Molmo2-O-7B README)
COORD_RE = re.compile(r"<(?:points|tracks).*? coords=\"([0-9\t:;, .]+)\"/?>")
FRAME_RE = re.compile(r"(?:^|\t|:|,|;)([0-9\.]+) ([0-9\. ]+)")
NOT_PRESENT = re.compile(r"\bnot present\b", re.IGNORECASE)

parser = argparse.ArgumentParser()
parser.add_argument("--runs", required=True, help="folder holding the model's pilot jsonl files")
parser.add_argument("--tag", required=True, help="dataset prefix, e.g. charades-vneg-molmo2pilot")
parser.add_argument("--ref_rows", nargs="+", default=[], help="rows of a Qwen2.5-VL run on the same items, to compare frame counts")
parser.add_argument("--out", required=True)
args = parser.parse_args()
sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def load(name):
    path = Path(args.runs) / f"{args.tag}-{name}.jsonl"
    rows = {k: v for line in open(path, encoding="utf-8") if line.strip() for k, v in json.loads(line).items()}
    print(f"{path.name}: {len(rows)} rows")
    return rows


def parse(prompt, text):
    """(call, span): call is answered, declined, mixed, one point or no answer; parse failures are kept as their own rows."""
    if prompt == "rarft":
        call, span = classify(text)
        return {"mixed, answered": "answered", "mixed, declined": "declined"}.get(call, call), span
    if prompt == "native":  # no way to decline is offered; the first two times are the span, as TimeLens2 read it
        times = [float(t) for c in COORD_RE.finditer(text) for t, _ in FRAME_RE.findall(c.group(1))]
        if len(times) >= 2:
            return "answered", sorted(times[:2])
        return ("one point" if times else "no answer"), None
    spans = SPAN_RE.findall(text)
    out = bool(NOT_PRESENT.search(text) or REFUSAL_WORDING.search(text))
    if spans and out:
        return "mixed", [float(spans[0][0]), float(spans[0][1])]
    if spans:
        return "answered", [float(spans[0][0]), float(spans[0][1])]
    return ("declined" if out else "no answer"), None


ground = {p: load(f"ground-{p}") for p in ("rarft", "native", "plain")}
yn = {c: load(f"yesno-{c}") for c in ("forward", "reverse_frames", "reverse_positions")}
keys = sorted(ground["rarft"], key=lambda k: tuple(map(int, k.split(":"))))
assert all(sorted(g) == sorted(keys) for g in ground.values()), "the grounding runs cover different items"
assert all(sorted(y) == sorted(yn["forward"]) for y in yn.values()), "the yes/no runs cover different items"
assert {k.split(":")[0] for k in keys} == {k.split(":")[0] for k in yn["forward"]}, "grounding and yes/no use different queries"

for ref in args.ref_rows:  # the same frame times as the Qwen2.5-VL runs: frame counts must agree item by item
    rows = {k: v for line in open(ref, encoding="utf-8") if line.strip() for k, v in json.loads(line).items()}
    both = [k for k in keys + sorted(yn["forward"]) if k in rows]
    mine = {**ground["rarft"], **yn["forward"]}
    bad = [k for k in both if mine[k]["frames_tchw"][0] != rows[k]["frames_tchw"][0]]
    print(f"frame counts against {Path(ref).name}: {len(both) - len(bad)} of {len(both)} items agree")
    assert both and not bad, f"frame counts differ from the Qwen2.5-VL run on {bad[:5]}"

summary, table = {}, []
for p, rows in ground.items():
    calls = {}
    for k in keys:
        r = rows[k]
        call, span = parse(p, r["output"])
        outside = span is not None and not (0 <= min(span) and max(span) <= r["duration"] + 0.5)
        score = iou(sorted(span), r["gt_timestamp"]) if span and r["relevant"] else None
        calls[k] = (call, span, score, outside)
        table.append((k, r["difficulty"], p, call, span, score, outside, r["hit_max_tokens"], r["output"]))
    own = [k for k in keys if rows[k]["difficulty"] == "pos"]
    rev = [k for k in keys if rows[k]["difficulty"] == "reverse"]
    parsed = sum(calls[k][0] in ("answered", "declined", "mixed") for k in own)
    good = sum((calls[k][2] or 0) >= 0.3 for k in own)
    summary[p] = {"own_parsed": parsed, "own_iou_0.3": good, "n_own": len(own),
                  "own_calls": {c: sum(calls[k][0] == c for k in own) for c in {calls[k][0] for k in own}},
                  "reverse_calls": {c: sum(calls[k][0] == c for k in rev) for c in {calls[k][0] for k in rev}},
                  "spans_outside_video": sum(calls[k][3] for k in keys),
                  "hit_max_tokens": sum(rows[k]["hit_max_tokens"] for k in keys),
                  "g1": parsed >= 9 * len(own) / 10, "g2": good >= 4 * len(own) / 10}

print("\n=== every grounding row (read by eye) ===")
for k, d, p, call, span, score, outside, cut, text in table:
    print(f"{k:7s} {d:8s} {p:6s} {call:10s} span {span} IoU {score if score is None else round(score, 2)}"
          f"{' OUTSIDE VIDEO' if outside else ''}{' HIT TOKEN LIMIT' if cut else ''}\n        {' '.join(text.split())[:400]}")

print("\n=== yes/no margins (logit yes - logit no); FLIP and POS printed, not scored ===")
mass_ok = sum(r["yes_no_mass"] > 0.5 for r in yn["forward"].values())
for k in sorted(yn["forward"], key=lambda k: tuple(map(int, k.split(":")))):
    m = {c: yn[c][k]["logit_yes"] - yn[c][k]["logit_no"] for c in yn}
    f = yn["forward"][k]
    print(f"{k:7s} {f['tier']:12s} {f['action'][:38]:38s} fwd {m['forward']:+.2f}  FLIP {m['reverse_frames'] - m['forward']:+.2f}"
          f"  POS {m['reverse_positions'] - m['forward']:+.2f}  mass {f['yes_no_mass']:.2f} top {f['top_token']!r}")
summary["yes_no_mass_over_0.5"] = mass_ok
summary["g3"] = mass_ok >= 0.9 * len(yn["forward"])

chosen = next((p for p in ("rarft", "plain") if summary[p]["g1"] and summary[p]["g2"]), None)
summary["chosen_prompt"] = chosen
print("\n=== gate (log 2026-11-11, fixed before the run) ===")
for p in ("rarft", "native", "plain"):
    s = summary[p]
    print(f"{p:6s} own parsed {s['own_parsed']}/{s['n_own']}, own IoU>=0.3 {s['own_iou_0.3']}/{s['n_own']}; "
          f"own {s['own_calls']}; reverse {s['reverse_calls']}; spans outside the video {s['spans_outside_video']}; "
          f"hit the token limit {s['hit_max_tokens']}")
print(f"G3 yes/no mass above 0.5 on {mass_ok}/{len(yn['forward'])} forward rows: {'PASS' if summary['g3'] else 'FAIL'}")
print(f"Prompt for the full run: {chosen or 'none passes G1 and G2: fall back to PerceptionLM-8B'}"
      f"{' (a stated deviation from the other models)' if chosen == 'plain' else ''}. G4: read the rows above by eye.")
Path(args.out).write_text(json.dumps(summary, indent=1))
print(f"wrote {args.out}")
