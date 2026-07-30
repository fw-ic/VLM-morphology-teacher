# Selected Few-Shot IDs

The `selected_ids/` subdirectory tracks the exact few-shot training IDs extracted
from the original runs. These are reproduction inputs, not metric-result tables:

```text
selected_ids/qwen_selected_ids.csv
selected_ids/random_selected_ids.csv
selected_ids/selected_ids_summary.csv
```

Use `qwen_selected_ids.csv` for teacher-Qwen tree-margin selection and
`random_selected_ids.csv` for random few-shot selections across seeds. The
`labeled_row` column is the aligned store row; `object_id` is the stable identifier
to join against the full dataset or flat image cache.

The sole released metric-result table is `../table4_main_accuracy.csv`. Per-seed
metric ledgers and the old reachability summary tables are intentionally not
distributed.
