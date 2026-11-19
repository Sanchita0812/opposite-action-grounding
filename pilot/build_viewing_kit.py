import csv
import hashlib
import json
import shutil
import sys
import zipfile
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sample, practice_key, practice_answers, page_dir, out = (Path(a) for a in sys.argv[1:6])
key = json.loads((sample / "key.json").read_text(encoding="utf-8"))
practice = sorted(json.loads(practice_key.read_text(encoding="utf-8")), key=lambda x: int(x["item"][1:]))
assert len(practice) == 8 and not {x["key"] for x in practice} & {x["key"] for x in key}, "practice items in the sample"
viewers = sorted({v for x in key for v in x["viewers"]})
out.mkdir(parents=True, exist_ok=False)


def shown_sentence(s):  # as in build_viewing_sample.py; the dry-run key predates its "shown" field
    s = s.strip().rstrip(".").strip()
    return s[0].upper() + s[1:]


# The practice call needs what the labels say and what the dry run answered; it never goes into a viewer's kit.
answers = {r["item"]: r for r in csv.DictReader(open(practice_answers, encoding="utf-8"))}
with open(out / "practice_call_key.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["item", "sentence", "group", "labels_say", "dry_run_answer", "dry_run_reason", "charades_labels"])
    for n, x in enumerate(practice, 1):
        a = answers[x["item"]]
        w.writerow([f"P{n}", shown_sentence(x["sentence"]), x["group"], x["labels_say"], a["answer"], a["reason"],
                    "; ".join(x["video_labels"])])

for v in viewers:
    d = out / v
    d.mkdir()
    for name in ("viewer.html", "instructions.md"):
        shutil.copy(page_dir / name, d / name)
    shutil.copy(sample / f"items_{v}.csv", d / f"items_{v}.csv")
    with open(d / "practice_items.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["item", "video", "sentence"])
        for n, x in enumerate(practice, 1):
            w.writerow([f"P{n}", f"{x['video']}.mp4", shown_sentence(x["sentence"])])
    mine = (sample / f"videos_{v}.txt").read_text(encoding="utf-8").split()
    both = sorted(set(mine) | {f"charades/{x['video']}.mp4" for x in practice})
    (d / f"videos_{v}.txt").write_text("".join(p + "\n" for p in both), encoding="utf-8", newline="\n")
    zpath = out / f"viewing_kit_{v}.zip"
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(d.iterdir()):
            z.write(p, f"viewing_kit_{v}/{p.name}")
    n_items = sum(v in x["viewers"] for x in key)
    print(f"{v}: {n_items} items, {len(both)} videos to extract ({len(both) - len(mine)} for practice only), "
          f"zip sha256 {hashlib.sha256(zpath.read_bytes()).hexdigest()[:12]}")
