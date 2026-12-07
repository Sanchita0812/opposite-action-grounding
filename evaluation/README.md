# Score a grounder's flag decisions

This command computes the four flag-rate columns and the paired gap in Table 1 on the held-out Charades split. It runs on a CPU using only the Python standard library. To score your own grounder, first build the split from the repository root.

```sh
python scripts/build_splits.py --output build
```

For each trial, give the model only the sentence (`query_text` in `build/heldout/vneg_anno.json`) and the video assigned to its key in `build/heldout/vneg_map.json`. The key is `i:j`, where `i` is the zero-based index of the query and `j` indexes its `GRPO` list. A query can have fewer than four videos. The `GRPO` fields `difficulty` (video category) and `r` (event present) are reference labels for evaluation.

Write one JSON object per line in `predictions.jsonl`. For example, these two lines represent a span on the first query's original video and a flag on its unrelated video.

```jsonl
{"key":"0:0","flagged":false}
{"key":"0:1","flagged":true}
```

Set `flagged` to `true` when the grounder flags the event as absent. Apply the same output parser throughout the run. Under the paper's scoring rule, unreadable answers receive `false` and count in the denominator. The [archived figure script](../legacy/pilot/figures/make_fig_data.py) shows how the authors parsed each model and prompt, including PerceptionLM's bare `n` responses.

```sh
python evaluation/score_flags.py --split build/heldout --predictions predictions.jsonl
```

The scorer checks the annotation file's SHA-256 against the archived run. Supply a decision for each of the 1,537 scored items. You may also supply decisions for the 14 excluded same-object trials in the 1,551-item build. Those trials involve holding an object while another action implies holding it. Unknown keys, duplicate keys and missing scored trials produce an error.

The JSON output reports the numerator, denominator and percent flagged on the 450 original, 450 unrelated, 342 same-object and 295 opposite-action videos. An original-video flag is a false alarm. The paired gap uses the 295 sentences that have both unrelated and opposite-action trials. It subtracts the opposite-action flag rate from the unrelated rate on those sentences, in percentage points.

For the 95% interval, the scorer resamples original video IDs with replacement, keeping all paired sentences from each selected video together. It repeats this 2,000 times with seed 0 and takes the 51st and 1,950th sorted gaps, matching the archived analysis. The span-IoU and human-viewing columns in Table 1 require additional inputs.
