<!--
=============================================================================


Copyright (c) 2026 Futurewei Technologies, Inc.

All rights reserved.
Licensed under the MIT License (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at
https://opensource.org/licenses/MIT

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A 
PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT 
HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION 
OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE 
SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
=============================================================================
-->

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
