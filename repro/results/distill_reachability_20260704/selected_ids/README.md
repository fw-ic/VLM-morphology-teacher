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
