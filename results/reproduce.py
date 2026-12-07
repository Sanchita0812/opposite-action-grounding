"""Recompute Charades score AUROCs and optionally draw the reported paired gaps."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path


DATA = Path(__file__).resolve().parent / "data"


def auroc(original, opposite):
    """Probability an opposite-action video outscores an original, counting ties as half."""
    if not original or not opposite:
        raise ValueError("AUROC requires both original and opposite-action videos")
    wins = sum(
        (opposite_score > original_score) + 0.5 * (opposite_score == original_score)
        for opposite_score in opposite
        for original_score in original
    )
    return wins / (len(original) * len(opposite))


def print_score_table():
    by_reader = defaultdict(lambda: {"own": [], "opposite": []})
    with (DATA / "scores.csv").open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            by_reader[row["reader"]][row["video"]].append(row)

    print("| Reader | Original | Opposite action | Yes/no AUROC | Reversed AUROC |")
    print("| --- | ---: | ---: | ---: | ---: |")
    for reader, groups in by_reader.items():
        original, opposite = groups["own"], groups["opposite"]
        forward = auroc(
            [-float(row["yes_minus_no"]) for row in original],
            [-float(row["yes_minus_no"]) for row in opposite],
        )
        reversed_frames = auroc(
            [float(row["backwards_minus_forwards"]) for row in original],
            [float(row["backwards_minus_forwards"]) for row in opposite],
        )
        print(f"| {reader} | {len(original)} | {len(opposite)} | {forward:.3f} | {reversed_frames:.3f} |")


def plot_gaps(path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with (DATA / "charades_test.csv").open(encoding="utf-8", newline="") as f:
        rows = [row for row in csv.DictReader(f) if row["role"] != "alternate"]

    fig, ax = plt.subplots(figsize=(7.35, 3.55), layout="constrained")
    for y, row in enumerate(rows):
        estimate = float(row["paired_gap_pp"])
        low, high = float(row["ci_low_pp"]), float(row["ci_high_pp"])
        descriptive = row["role"] == "descriptive"
        color = "#52616a" if descriptive else "#126586"
        ax.errorbar(
            estimate, y, xerr=[[estimate - low], [high - estimate]], fmt="o",
            color=color, markerfacecolor="white" if descriptive else color,
            markersize=5.5, capsize=3, elinewidth=1.4,
        )
        ax.text(high + 1.0, y, f"{estimate:.1f}", va="center", fontsize=9, color=color)

    ax.set_yticks(range(len(rows)), [row["grounder"] for row in rows])
    ax.set_ylim(len(rows) - 0.4, -0.6)
    ax.set_xlim(0, 56)
    ax.set_xlabel("Difference in detection rate (percentage points)", labelpad=7)
    ax.set_title("Unrelated minus opposite-action detection rate", loc="left", weight="bold", pad=9)
    ax.grid(axis="x", color="#dadfe3", linewidth=0.7)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#adb7be")
    ax.tick_params(axis="both", length=0, pad=5)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot", type=Path, metavar="PATH", help="render the paired gaps with Matplotlib")
    args = parser.parse_args()
    print_score_table()
    if args.plot:
        plot_gaps(args.plot)
