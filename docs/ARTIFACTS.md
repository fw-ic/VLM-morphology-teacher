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

# Artifact & reproducibility guide

This repository is organized to release the canonical Table 4 aggregate together
with the seeds and exact selected IDs needed to audit it.

## What is (and isn't) distributed

This release ships code, configurations, aggregate metrics, seeds, and exact selected
IDs. Teacher and benchmark logits ship as `logits-v1.0.tar.gz` on the repository's Releases
page; unpack at the repository root. Trained student checkpoints and model weights are not included.
Derived inputs (the teacher `store/*.npz`, the flat image cache) are rebuilt locally.

| Tier | What | Where |
|---|---|---|
| **1 — in Git** | code, ID manifests, seeds, exact selected IDs, and the canonical aggregate Table 4 | this repository |
| **2 — generated/rebuilt locally** | teacher logits, teacher `store/*.npz`, tree-balanced test set, flat image cache | produced by the inference, store-building, and dataset-rebuild scripts |
| **3 — official releases** | raw Galaxy Zoo Cosmic Dawn + Euclid Q1 catalogues and cutouts | original data DOIs (Zenodo); rebuilt from tracked IDs |

**No model weights or checkpoints are part of any tier.**

Tier-3 rebuild steps are in
[`repro/dataset_setup/README.md`](../repro/dataset_setup/README.md).

## Producing and scoring logits

```bash
python scripts/run_qwen_inference.py \
  --input /path/to/vqa_input.parquet \
  --output outputs/qwen_v0/samples.parquet \
  --local-model-dir /path/to/Qwen3.5-9B \
  --prompt-mode oracle_history --prompt-variant v0_baseline
python scripts/score_vqa_logits.py --input outputs/qwen_v0/samples.parquet
```

The full-method Table 4 trains the student on a GPU after generating the logits and
rebuilding the store and images locally — see
[`RESULTS_INDEX.md`](../artifacts/results/RESULTS_INDEX.md) and the main
[README](../README.md#data).
