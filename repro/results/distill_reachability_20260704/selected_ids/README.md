# Selected few-shot IDs

These CSVs make the few-shot training sample selection reproducible without
needing the internal training checkpoints the selections were originally read from.
The qwen and random selections are split into separate long tables to avoid
duplicating rows in Git.

## Files

```text
qwen_selected_ids.csv      # teacher=qwen, selection=tree_margin
random_selected_ids.csv    # selection=random, including qwen_random and no_teacher_random where present
selected_ids_summary.csv   # one row per checkpoint/run with count and list hashes
```

`labeled_row` is the row index in `artifacts/results/morphology_vqa_teacher/store/{survey}.npz`
(the legacy `artifacts/results/ensemble_transfer/store/{survey}.npz` path is still read as a
fallback by `src/morphology_vqa_teacher/store.py` for older local builds).
`object_id` is the stable galaxy identifier and can be joined to the flat image
cache as `<object_id>.jpg` or `<object_id>.png`.

The selector families are:

```text
qwen_select    teacher=qwen, selection=tree_margin
random_select  selection=random
```

Both reachability and no-reachability variants are included. Use
`variant`, `survey`, `budget`, `seed`, and `method_id` columns to filter the run.
