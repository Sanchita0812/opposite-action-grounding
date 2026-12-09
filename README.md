# Detecting Missing Expected Events in Temporal Grounding with Opposite-Action Videos

[Bibhor Puhan](https://github.com/XBastille), [Sanchita Kiran](https://github.com/Sanchita0812), [Satwik Sai Prakash Sahoo](https://github.com/satwiksps) and [Shubhankar Mahanta](https://github.com/sp4ss)

4th Workshop on Automated Spatial and Temporal Anomaly Detection (ASTAD @ AAAI-27) · [Paper (arXiv:2611.38002)](https://arxiv.org/abs/2611.38002)

If a video shows someone opening a door, will a model still give a timestamp for closing it? We pair each Charades query with its original video and up to three others showing unrelated activity, a different action on the same object or the opposite action. Across 295 paired test queries, six grounders flagged missing events **26.8–43.4 percentage points** more often on unrelated videos than on opposite-action videos. [Table 1 results](results/data/charades_test.csv)

![Overview of the opposite-action benchmark, detection rates of seven grounders on Charades and the reversed-frames check](results/fig_main.png)

*(a) One fixed query on its original video and three absent-event tiers, with Qwen3-VL's answers. (b) Detection rates across seven temporal grounders on the held-out test set. (c) Effect of the reversed-frames check on Qwen3-VL at a development-fixed false-alarm budget.*

## Quick start

From the repository root, run the following command to recompute four Table 2 AUROCs from the [included scores](results/data/scores.csv). It runs offline with Python’s standard library.

```bash
python results/reproduce.py
```

## Data, evaluation and experiments

| Task | Resources |
| --- | --- |
| Build the development and held-out splits | [Data sources, command and split counts](docs/reproduction.md) · [Split builder](scripts/build_splits.py) |
| Score a model on the 1,537 held-out items | [Prediction format and scoring protocol](evaluation/) · [Evaluator](evaluation/score_flags.py) |
| Reproduce the reported results | [Table 2 and Figures 3–5](results/) · [Numerical data](results/data/) |
| Rerun the original experiments | [Environment and checkpoints](legacy/REPRODUCE.md) · [Experiment commands](legacy/) · [Human label-audit instructions](legacy/pilot/viewing_kit/) |

## Citation

If you use this work, please cite it using the metadata in [CITATION.cff](CITATION.cff).

## License

This repository is released under [CC BY-NC 4.0](LICENSE) (Attribution-NonCommercial 4.0 International). Underlying third-party datasets and annotations (including Charades and TimeLens-Bench) remain subject to their original licenses.
