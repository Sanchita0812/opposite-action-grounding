"""Render the three numerical plots in the camera-ready paper (Figures 3–5)."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

DATA = Path(__file__).resolve().parent / "data"

# Same colours as style.tex: green = the queried action, blue = nearness to the query, vermilion = the model's answer.
INK, MUTE, RULE = "#1F2328", "#6B7178", "#C9CDD2"
TRU, OPP, ANS = "#1E8E5A", "#1F6FB2", "#D4572A"
COLUMN = 3.3  # inches, one AAAI column

sns.set_theme(context="paper", style="ticks", font="sans-serif", rc={
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 6.5, "axes.labelsize": 6.5, "axes.titlesize": 6.5, "xtick.labelsize": 6, "ytick.labelsize": 6.5,
    "legend.fontsize": 6, "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": RULE, "axes.linewidth": 0.4,
    "xtick.color": MUTE, "ytick.color": INK, "xtick.major.width": 0.4, "ytick.major.width": 0.4,
    "xtick.major.size": 2, "ytick.major.size": 2, "grid.color": RULE, "grid.linewidth": 0.3,
    "pdf.fonttype": 42})


def save(fig, out, name):
    fig.savefig(out / f"{name}.pdf")
    fig.savefig(out / f"{name}.png", dpi=300)
    plt.close(fig)
    print(out / f"{name}.png")


def group_header(ax, x, y, text):
    ax.text(x, y, text.upper(), transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=5.3, color=MUTE)


def plot_checks(out):
    curves = pd.concat(
        pd.read_csv(DATA / f"curves_{key}.dat", sep=" ").assign(reader=reader)
        for key, reader in (("qwen25", "Qwen2.5-VL reader"), ("qwen3", "Qwen3-VL reader")))
    long = curves[curves.fa <= 20].melt(id_vars=["reader", "fa"], var_name="check", value_name="caught")
    grid = sns.relplot(data=long, kind="line", x="fa", y="caught", col="reader", hue="check", style="check", size="check",
                       palette={"yesno": MUTE, "shuffled": MUTE, "reversal": INK},
                       dashes={"yesno": "", "shuffled": (2.2, 1.6), "reversal": ""},
                       sizes={"yesno": 0.9, "shuffled": 0.9, "reversal": 1.6}, legend=False,
                       height=1.75, aspect=COLUMN * 0.43 / 1.75)
    grid.set_titles("{col_name}")
    grid.set(xlim=(0, 20), ylim=(0, 75), xticks=[0, 5, 10, 15, 20], yticks=[0, 25, 50, 75])
    grid.set_axis_labels("", "opposite-action videos caught (%)")
    for ax in grid.axes.flat:
        ax.axvline(5, color=RULE, lw=0.6, ls=(0, (1, 1.5)), zorder=0)
        ax.yaxis.grid(True)
        ax.tick_params(colors=MUTE)
    last = long[(long.reader == "Qwen3-VL reader") & (long.fa == 20)].set_index("check").caught
    right = grid.axes.flat[-1]
    for check, text, shift in (("reversal", "forwards vs.\nbackwards", 5), ("shuffled", "shuffled", 1), ("yesno", "yes/no", -6)):
        right.annotate(text, (20, last[check]), xytext=(4, shift), textcoords="offset points", va="center", fontsize=6,
                       color=INK if check == "reversal" else MUTE, linespacing=0.95, annotation_clip=False)
    grid.figure.set_size_inches(COLUMN, 1.8)
    grid.figure.subplots_adjust(left=0.115, right=0.80, top=0.90, bottom=0.205, wspace=0.12)
    grid.figure.supxlabel("false alarms on the query's own video (%)", fontsize=6.5, x=0.4575, y=0.01)
    save(grid.figure, out, "plot_checks")


def plot_training(out):
    gains = pd.read_csv(DATA / "training.csv").set_index("item")
    rows = {"llmedits": (1, "queries edited by a language model"), "ruleobject": (2.75, "object swapped"),
            "ruleverb": (3.75, "verb swapped"), "ruleopposite": (4.75, "action flipped"),
            "realrandom": (6.5, "unrelated"), "realsame": (7.5, "same object"), "realopposite": (8.5, "opposite action")}
    assert set(rows) == set(gains.index), gains.index
    gains["row"] = [rows[i][0] for i in gains.index]
    fig, ax = plt.subplots(figsize=(COLUMN, 2.0))
    ax.axvline(0, color=MUTE, lw=0.5, zorder=0)
    ax.hlines(gains.row, gains.lo, gains.hi, color=INK, lw=0.7, capstyle="round", zorder=1)
    sns.scatterplot(data=gains.drop("llmedits"), x="gain", y="row", ax=ax, zorder=3, s=14, facecolor="white",
                    edgecolor=INK, linewidth=0.6)
    sns.scatterplot(data=gains.loc[["llmedits"]], x="gain", y="row", ax=ax, zorder=3, s=22, color=ANS, edgecolor="white",
                    linewidth=0.5)
    for y, header in ((0.2, "its own benchmark"), (1.95, "our rule-made edits"), (5.7, "real videos, query fixed")):
        group_header(ax, -1.07, y, header)
    ax.set(xlim=(-14, 20), ylim=(9.1, -0.25), xticks=[-10, 0, 10, 20], yticks=gains.row, ylabel="")
    ax.set_xlabel("change in flag rate after refusal training (points)", loc="right")
    ax.set_xticklabels(["−10", "0", "+10", "+20"])
    ax.set_yticklabels([rows[i][1] for i in gains.index])
    ax.tick_params(axis="y", length=0, pad=3)
    ax.xaxis.grid(True)
    sns.despine(ax=ax, left=True, bottom=True)
    fig.subplots_adjust(left=0.51, right=0.975, top=0.985, bottom=0.165)
    save(fig, out, "plot_training")


def plot_scores(out):
    scores = pd.read_csv(DATA / "scores.csv")
    scores["yes/no alone"] = -scores.yes_minus_no
    scores["forwards vs. backwards"] = scores.backwards_minus_forwards
    long = scores.melt(id_vars=["reader", "video"], value_vars=["yes/no alone", "forwards vs. backwards"],
                       var_name="check", value_name="score")
    grid = sns.displot(data=long, kind="kde", x="score", hue="video", row="reader", col="check", fill=True, alpha=0.35,
                       linewidth=0.9, common_norm=False, bw_adjust=0.8, palette={"own": TRU, "opposite": OPP},
                       hue_order=["own", "opposite"], height=1.05, aspect=COLUMN * 0.47 / 1.05, legend=False,
                       facet_kws={"sharex": "col", "sharey": False, "margin_titles": True})
    grid.set_titles(col_template="{col_name}", row_template="{row_name}")
    grid.set_axis_labels("", "")
    for (reader, check), ax in grid.axes_dict.items():
        cell = long[(long.reader == reader) & (long.check == check)]
        own, opposite = (cell[cell.video == v].score.to_numpy() for v in ("own", "opposite"))
        threshold = np.sort(own)[::-1][int(round(0.05 * len(own)))]
        caught = 100 * np.mean(opposite > threshold)
        ax.axvline(threshold, color=INK, lw=0.6, ls=(0, (1, 1.5)))
        ax.text(0.97, 0.82, f"{caught:.0f}%", transform=ax.transAxes, ha="right", fontsize=7, color=INK)
        ax.text(0.97, 0.66, "caught", transform=ax.transAxes, ha="right", fontsize=5.5, color=MUTE)
        ax.set_yticks([])
        ax.tick_params(colors=MUTE)
    sns.despine(fig=grid.figure, left=True)
    grid.figure.set_size_inches(COLUMN, 2.2)
    grid.figure.subplots_adjust(left=0.02, right=0.93, top=0.84, bottom=0.17, wspace=0.08, hspace=0.3)
    grid.figure.supxlabel("score: right of the dotted line = flagged (5 false alarms per 100)", fontsize=6.5, x=0.475, y=0.01)
    handles = [plt.Line2D([], [], color=c, lw=3, alpha=0.6) for c in (TRU, OPP)]
    grid.figure.legend(handles, ["own video", "opposite-action video"], ncol=2, frameon=False, loc="lower center",
                       bbox_to_anchor=(0.475, 0.93), handlelength=1.2, columnspacing=1.5, borderpad=0)
    save(grid.figure, out, "plot_scores")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path, help="directory for the PDF and PNG figures")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    plot_training(args.output_dir)
    plot_scores(args.output_dir)
    plot_checks(args.output_dir)
