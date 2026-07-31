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
