# Charades test results

## Recompute the score AUROCs

Run from the repository root with Python 3. This calculation uses the standard library and reads the scores included here.

```sh
python results/reproduce.py
```

| Reader | Original videos | Opposite-action videos | Yes/no AUROC | Reversed AUROC |
| --- | ---: | ---: | ---: | ---: |
| Qwen2.5-VL | 295 | 295 | 0.764 | 0.839 |
| Qwen3-VL | 295 | 295 | 0.747 | 0.842 |

These are the Qwen entries in the yes/no and reversed columns of Table 2. Both checks ask about the Charades action class. The yes/no score for a missing event is the negative of the forward yes-minus-no margin. The reversal score is the reversed margin minus the forward margin. AUROC is the fraction of original/opposite-action comparisons in which the opposite-action score is higher, counting ties as one half.

[scores.csv](data/scores.csv) comes from the camera-ready figure data. Each row records one reader's two scores on one video–query item. It contains 295 originals and their 295 opposite-action counterparts for each reader.

## Draw the paired detection gaps

[charades_test.csv](data/charades_test.csv) transcribes all nine rows of Table 1, including both alternate prompts and the descriptive RaTSG result. Percentages cover 450 originals, 450 unrelated videos, 342 same-object videos and 295 opposite-action videos. The paired gap compares unrelated and opposite-action flag rates within the 295 queries that have both. The paper estimated its 95% intervals with 2,000 bootstrap samples clustered by original video. The final four columns give the viewing analysis where the paper reports one. Blank fields correspond to dashes in the table.

The Qwen2.5-VL base comparison was post hoc. The primary Qwen3-VL row uses the two-sentence prompt. The PerceptionLM prompt was selected on development, and its 123 bare `n` outputs count as unreadable. RaTSG uses pre-extracted video features and was trained on longer spans (about 7 seconds versus 2–3 seconds in this test).

To draw the seven grounders with their reported intervals, install Matplotlib in your Python environment and run from the repository root.

```sh
python -m pip install matplotlib==3.10.8
python results/reproduce.py --plot build/figures/paired-gap.png
```

![Paired detection gaps in percentage points. Across the six vision-language grounders the estimates range from 26.8 to 43.4. RaTSG's descriptive estimate is 37.6.](paired-gap.png)

## Redraw Figures 3–5

Run these commands from the repository root in a Python 3.12 environment. The plotting functions come from the camera-ready figure source. Each produces a PDF and a 300 dpi PNG in the output directory you specify.

```sh
python -m pip install -r results/requirements-figures.txt
python results/paper_figures.py build/figures
```

| Figure | Output stem | Numerical input |
| --- | --- | --- |
| 3 · Change in flag rate after refusal training | `plot_training` | [Point estimates and 95% intervals](data/training.csv) |
| 4 · Forward and reversal score distributions | `plot_scores` | [Per-item scores](data/scores.csv) |
| 5 · Detection versus false alarms for three checks | `plot_checks` | [Qwen2.5-VL curve](data/curves_qwen25.dat), [Qwen3-VL curve](data/curves_qwen3.dat), [PerceptionLM curve](data/curves_plm.dat) |

Figure 3 compares RA-RFT to Qwen2.5-VL-7B. The flag rate rises 14.5 percentage points on language-model edits and 0.7 points on real opposite-action videos. Figure 4 estimates score densities and calculates the percentage above the plotted threshold. Figure 5 draws the supplied test-matched curves for budgets from 0 to 20 false alarms per 100 originals.

Figure 2c uses a threshold set on development. For Qwen3-VL with the two-sentence prompt, adding the reversal check raises opposite-action detection from 39.7% to 71.9% and false alarms on the paired originals from 4.1% to 8.5%. The `alone` and `checked` columns give the rates before and after adding the check. [Figure 2c data](data/check_effect.csv)
