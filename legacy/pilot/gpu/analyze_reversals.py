import json
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
N_BOOT, SEED, MAX_TRUE_IOU, MIN_WORD_JACCARD = 2000, 0, 0.5, 0.5

# Each pair: (forms of one direction, forms of the other). A phrase like "pick up" matches with up
# to two words between the verb and the particle ("picks the book up").
# "put on/take off" was dropped after reading every match: it mixed wearing with placing ("puts the
# shoes on the bed" against "takes off his shoes").
PAIRS = {
    "open/close": ([r"(?<!\ban )(?<!\bthe )open(s|ed|ing)?"], [r"clos(e|es|ed|ing)", r"shut(s|ting)?"]),
    "pick up/put down": ([r"(pick(s|ed|ing)?)( \w+){0,2} up"], [r"(put(s|ting)?|set(s|ting)?|plac(e|es|ed|ing))( \w+){0,2} down"]),
    "take out/put away": ([r"(tak(e|es|ing)|took)( \w+){0,2} out"], [r"(put(s|ting)?)( \w+){0,2} (away|back)"]),
    "turn on/turn off": ([r"(turn(s|ed|ing)?|switch(es|ed|ing)?)( \w+){0,2} on"], [r"(turn(s|ed|ing)?|switch(es|ed|ing)?)( \w+){0,2} off"]),
    "sit/stand": ([r"sit(s|ting)?", r"sat"], [r"stand(s|ing)?", r"stood", r"(get(s|ting)?|got) up"]),
    "enter/leave": ([r"enter(s|ed|ing)?", r"(walk(s|ed|ing)?|come(s)?|came|coming) (in|into)"],
                    [r"leav(e|es|ing)", r"left the", r"exit(s|ed|ing)?", r"(walk(s|ed|ing)?|go(es)?|went|going) out"]),
}
COMPILED = {p: tuple(re.compile(r"\b(" + "|".join(forms) + r")\b") for forms in sides) for p, sides in PAIRS.items()}
STOP = set("""a an the of to in into on onto off out up down away back at by for from with and or then
is are was were be been being it its their his her they them he she him person persons man woman
someone somebody people one another other some while as this that there over around through""".split())
# Matches read by eye (2026-10-09) that are not one action and its reverse on the same object.
NOT_REVERSE = {("SLHDI", "A person opens the refrigerator door", "A person closes the door next to the refrigerator"),
               ("CLB72", "A person takes a pillow out of the box",
                "A person is holding a pillow while putting the box back on the shelf")}
VERB = re.compile(r"(open|clos|shut|pick|put|set|plac|tak|took|turn|switch|sit|sat|stand|stood|get|got|"
                  r"enter|walk|come|came|leav|left|exit|go|went)[a-z]*")


def parse_query(query):  # TimeLens's timelens_data.parse_query
    return re.sub(r"\s+", " ", query).strip().strip(".").strip()


def words(q):
    return re.findall(r"[a-z]+", q.lower())


def sides(q):
    text = " ".join(words(q))
    out = {}
    for p, (a, b) in COMPILED.items():
        ha, hb = bool(a.search(text)), bool(b.search(text))
        if ha != hb:  # a query naming both directions is ambiguous and skipped for this pair
            out[p] = "a" if ha else "b"
    return out


def content(q):
    return {w for w in words(q) if w not in STOP and not VERB.fullmatch(w) and len(w) > 2}


def jaccard(a, b):
    return len(a & b) / len(a | b) if a | b else 0.0


def iou(a, b):
    inter = max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
    union = max(a[1], b[1]) - min(a[0], b[0])
    return inter / union if union > 0 else 0.0


def boot(pairs, stat):
    by_vid = defaultdict(list)
    for x in pairs:
        by_vid[x["vid"]].append(x)
    vids = list(by_vid)
    rng = random.Random(SEED)
    vals = sorted(stat([x for v in rng.choices(vids, k=len(vids)) for x in by_vid[v]]) for _ in range(N_BOOT))
    return vals[int(0.025 * N_BOOT)], vals[int(0.975 * N_BOOT)]


annos = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
reverse, control = [], []
for vid, a in annos.items():
    qs = [(parse_query(q), s) for q, s in zip(a["queries"], a["spans"])]
    for i in range(len(qs)):
        for j in range(i + 1, len(qs)):
            (q1, s1), (q2, s2) = qs[i], qs[j]
            if iou(s1, s2) >= MAX_TRUE_IOU or jaccard(content(q1), content(q2)) < MIN_WORD_JACCARD:
                continue
            d1, d2 = sides(q1), sides(q2)
            rev = [p for p in d1 if p in d2 and d1[p] != d2[p]]
            if rev and ((vid, q1, q2) in NOT_REVERSE or (vid, q2, q1) in NOT_REVERSE):
                continue
            row = {"vid": vid, "q1": q1, "s1": s1, "q2": q2, "s2": s2, "pair": rev[0] if rev else None}
            (reverse if rev else control).append(row)
print(f"reverse pairs: {len(reverse)} in {len({x['vid'] for x in reverse})} videos; "
      f"control pairs: {len(control)} in {len({x['vid'] for x in control})} videos")
by_pair = defaultdict(int)
for x in reverse:
    by_pair[x["pair"]] += 1
print("reverse pairs by kind:", dict(by_pair))
for x in reverse[:12]:
    print(f"  {x['vid']}: {x['q1']!r} {x['s1']}  <->  {x['q2']!r} {x['s2']}")

for run in sys.argv[2:]:
    tag = Path(run).parent.name
    pred = {}
    with open(run, encoding="utf-8") as f:
        for line in f:
            (k, v), = json.loads(line).items()
            pred[k] = v["timestamps"][0]

    def p(vid, q, s):
        return pred[f"{vid}.mp4>>>{q}>>>{s}"]

    print(f"\n=== {tag} ===")
    for name, rows in (("reverse", reverse), ("control", control)):
        for x in rows:
            x["p1"], x["p2"] = p(x["vid"], x["q1"], x["s1"]), p(x["vid"], x["q2"], x["s2"])
        own = lambda r: sum(iou(x["p1"], x["s1"]) + iou(x["p2"], x["s2"]) for x in r) / (2 * len(r))
        cross = lambda r: sum(iou(x["p1"], x["s2"]) + iou(x["p2"], x["s1"]) for x in r) / (2 * len(r))
        swap = lambda r: sum((iou(x["p1"], x["s2"]) > iou(x["p1"], x["s1"])) + (iou(x["p2"], x["s1"]) > iou(x["p2"], x["s2"]))
                             for x in r) / (2 * len(r))
        same = lambda r: sum(iou(x["p1"], x["p2"]) for x in r) / len(r)
        true_same = sum(iou(x["s1"], x["s2"]) for x in rows) / len(rows)
        ordered = [x for x in rows if x["s1"][1] <= x["s2"][0] or x["s2"][1] <= x["s1"][0]]
        def order_ok(r):
            ok = [((x["s1"][0] < x["s2"][0]) == (sum(x["p1"]) < sum(x["p2"]))) for x in r if sum(x["p1"]) != sum(x["p2"])]
            return sum(ok) / max(len(ok), 1)
        ties = sum(sum(x["p1"]) == sum(x["p2"]) for x in ordered)
        lo, hi = boot(rows, lambda r: own(r) - cross(r))
        print(f"{name:8s} n={len(rows):4d}  IoU with own truth {own(rows):.3f}, with the other query's truth "
              f"{cross(rows):.3f} (own minus other {own(rows) - cross(rows):+.3f}, {lo:+.3f} to {hi:+.3f}); "
              f"prediction closer to the other truth {100 * swap(rows):.1f}%")
        lo2, hi2 = boot(rows, same)
        print(f"{'':8s} IoU between the two predictions {same(rows):.3f} ({lo2:.3f} to {hi2:.3f}) against "
              f"{true_same:.3f} between the two truths; true order kept on {100 * order_ok(ordered):.1f}% of "
              f"{len(ordered)} disjoint pairs ({ties} identical predictions)")
