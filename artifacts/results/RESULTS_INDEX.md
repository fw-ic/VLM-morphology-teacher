# Results index — canonical aggregate and reproduction inputs

The repository stores one metric-result table. Per-seed metric ledgers and obsolete
intermediate summaries are intentionally omitted. Seeds, exact selected IDs, logits,
and dataset rebuild manifests remain available so the aggregate can be reproduced.

## Canonical result

| Paper result | Canonical aggregate | Regenerate |
|---|---|---|
| **Main comparison (Table 4)**: Overall / Balanced / Weak, budgets 512/2048/8192 | `../../repro/results/table4_main_accuracy.csv` | `python scripts/train_main_method.py --survey {cosmic_dawn,euclid} --method {no_distill_random,simple_distill_qwen,ours_random,ours_qwen} --budget {512,2048,8192} --seed {0,1,2}` |

## Reproduction inputs

- Fixed seeds and training schedule: `../../repro/seeds.yaml`
- Exact per-seed sample selections:
  `../../repro/results/distill_reachability_20260704/selected_ids/`
- Teacher and benchmark logits: `vqa_option_scoring/`
- Dataset rebuild IDs: `../../repro/dataset_setup/ids/`
- Required training store: run `python scripts/build_qwen_stores.py` after rebuilding
  the tree-balanced dataset and before launching `train_main_method.py`.

Teacher and benchmark logits are not included in this branch and will be released
after Futurewei internal review. The metric JSON files remain as records of the reported runs.
