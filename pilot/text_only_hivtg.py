import csv
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline, make_union

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
OUT = Path(os.environ["TR_DATA"]) / "pilot_outputs/2026-10-09/text_only_scores.json"


def items(path):
    rows = []
    for i, s in enumerate(json.loads(Path(path).read_text(encoding="utf-8"))):
        for j, q in enumerate(s["GRPO"]):
            rows.append({"key": f"{i}:{j}", "video": Path(s["video"]).stem, "q": q["q"], "edit": int(not q["r"]),
                         "level": q.get("difficulty") or ""})
    return rows


def model():
    return make_pipeline(
        make_union(TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
                   TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=3, sublinear_tf=True)),
        LogisticRegression(max_iter=2000, C=4.0))


def report(name, rows, score):
    y = np.array([r["edit"] for r in rows])
    print(f"{name}: AUROC {roc_auc_score(y, score):.3f} on {len(rows)} queries ({y.sum()} edits)")
    for level in ("hard", "medium", "easy"):
        keep = [k for k, r in enumerate(rows) if not r["edit"] or r["level"] == level]
        yk = y[keep]
        print(f"    originals against {level} edits: AUROC {roc_auc_score(yk, score[keep]):.3f} ({yk.sum()} edits)")


train, test = items(sys.argv[1]), items(sys.argv[2])
print(f"train {len(train)} queries ({sum(r['edit'] for r in train)} edits); "
      f"HI-Charades {len(test)} ({sum(r['edit'] for r in test)} edits)")

m = model().fit([r["q"] for r in train], [r["edit"] for r in train])
s1 = m.predict_proba([r["q"] for r in test])[:, 1]
report("1. trained on RA-RFT's training queries", test, s1)

s2 = np.zeros(len(test))
for tr, te in GroupKFold(n_splits=5).split(test, groups=[r["video"] for r in test]):
    mk = model().fit([test[k]["q"] for k in tr], [test[k]["edit"] for k in tr])
    s2[te] = mk.predict_proba([test[k]["q"] for k in te])[:, 1]
report("2. trained inside HI-Charades, 5 folds by video", test, s2)

with open(sys.argv[3], encoding="utf-8") as f:
    vocab = {w for row in csv.DictReader(f) for w in re.findall(r"[a-z]+", (row["descriptions"] + " " + row["script"]).lower())}
oov = np.array([np.mean([w not in vocab for w in re.findall(r"[a-z]+", r["q"].lower())] or [0.0]) for r in test])
print(f"Charades training vocabulary: {len(vocab)} words")
report("3. share of words never used in Charades training descriptions", test, oov)

OUT.write_text(json.dumps({r["key"]: {"edit": r["edit"], "level": r["level"], "from_train": float(a),
                                      "in_domain": float(b), "oov": float(c)}
                           for r, a, b, c in zip(test, s1, s2, oov)}, indent=0))
print(f"wrote {OUT}")
