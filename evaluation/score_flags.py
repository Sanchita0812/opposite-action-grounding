"""Score held-out Charades flag decisions using the Table 1 protocol."""

import argparse
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path


HELDOUT_SHA256 = "09724ffea237bf90d2f28bd90aa18df00847d35ec7033a7ea8069f3d8c8d2224"
HOLDING = {
    "297:2", "299:2", "307:2", "314:2", "327:2", "349:2", "359:2",
    "377:2", "379:2", "389:2", "395:2", "396:2", "404:2", "445:2",
}
TIERS = {
    "pos": "original",
    "random": "unrelated",
    "same_object": "same_object",
    "reverse": "opposite_action",
}


def load_queries(split):
    # The archived digest was computed with CRLF line endings.
    text = (split / "vneg_anno.json").read_text(encoding="utf-8")
    archived_bytes = text.replace("\n", "\r\n").encode("utf-8")
    if hashlib.sha256(archived_bytes).hexdigest() != HELDOUT_SHA256:
        raise ValueError("vneg_anno.json does not match the paper's held-out split")
    return json.loads(text)


def load_predictions(path, required):
    flags = {}
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except ValueError as error:
                raise ValueError(f"{path}:{line_number}: invalid JSON ({error})") from error
            if (not isinstance(row, dict) or not isinstance(row.get("key"), str)
                    or not isinstance(row.get("flagged"), bool)):
                raise ValueError(f"{path}:{line_number}: expected a string key and a boolean flagged")
            key = row["key"]
            if key in flags:
                raise ValueError(f"{path}:{line_number}: duplicate key {key!r}")
            if key not in required and key not in HOLDING:
                raise ValueError(f"{path}:{line_number}: unknown key {key!r}")
            flags[key] = row["flagged"]
    missing = required - flags.keys()
    if missing:
        examples = ", ".join(sorted(missing)[:5])
        raise ValueError(f"{path}: missing predictions for {len(missing)} scored items (e.g. {examples})")
    return flags


def item_keys(queries):
    by_query = []
    for i, query in enumerate(queries):
        keys = {}
        for j, item in enumerate(query["GRPO"]):
            key = f"{i}:{j}"
            if key not in HOLDING:
                keys[item["difficulty"]] = key
        by_query.append(keys)
    return by_query


def score(queries, by_query, flags):
    rates = {}
    for tier, label in TIERS.items():
        decisions = [flags[keys[tier]] for keys in by_query if tier in keys]
        flagged = sum(decisions)
        rates[label] = {
            "flagged": flagged,
            "items": len(decisions),
            "percent": round(100 * (flagged / len(decisions)), 1),
        }

    # enumerate retains the numeric query order in the original annotation list.
    paired = [q for q, keys in enumerate(by_query) if "random" in keys and "reverse" in keys]
    clusters = defaultdict(list)
    for q in paired:
        clusters[queries[q]["video"]].append(q)

    def gap(query_ids):
        unrelated = sum(flags[by_query[q]["random"]] for q in query_ids) / len(query_ids)
        opposite = sum(flags[by_query[q]["reverse"]] for q in query_ids) / len(query_ids)
        return 100 * (unrelated - opposite)

    videos = sorted(clusters)
    rng = random.Random(0)
    draws = []
    for _ in range(2000):
        resample = [q for _ in videos for q in clusters[rng.choice(videos)]]
        draws.append(gap(resample))
    draws.sort()
    return {
        "flag_rates": rates,
        "unrelated_minus_opposite": {
            "paired_queries": len(paired),
            "original_videos": len(videos),
            "percentage_points": round(gap(paired), 1),
            "ci95_points": [round(draws[50], 1), round(draws[1949], 1)],
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", type=Path, required=True, help="held-out split directory")
    parser.add_argument("--predictions", type=Path, required=True, help="one {key, flagged} object per line")
    args = parser.parse_args()
    try:
        queries = load_queries(args.split)
        by_query = item_keys(queries)
        flags = load_predictions(args.predictions, {k for keys in by_query for k in keys.values()})
    except (OSError, ValueError) as error:
        parser.exit(2, f"error: {error}\n")
    print(json.dumps(score(queries, by_query, flags), indent=2))


if __name__ == "__main__":
    main()
