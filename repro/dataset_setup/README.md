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

# Dataset Setup

This directory records how to rebuild the paper VQA row sets from official Galaxy Zoo Cosmic Dawn and Euclid Q1 releases.

Git tracks code, ID manifests, configurations, and reported metrics. Teacher and
benchmark logits are not included in this branch and will be released after Futurewei
internal review. Official catalogues and images are downloaded from their public
releases and processed locally; no model weights or student checkpoints are distributed.

## What Is Tracked Here

```text
repro/dataset_setup/official_sources.json
repro/dataset_setup/ids/treebal_testset_ids_20260701.csv
repro/dataset_setup/ids/euclid_q1_random_cdsize_20260609_ids.csv
repro/dataset_setup/ids/finetune_train_ids_20260624.csv
repro/dataset_setup/ids/ids_manifest.json
```

The ID CSV files define row membership and row order:

- `treebal_testset_ids_20260701.csv`: the tree-balanced test set used by the paper tables.
- `euclid_q1_random_cdsize_20260609_ids.csv`: the Euclid Q1 random CD-size universe used for the Euclid main-table logits.
- `finetune_train_ids_20260624.csv`: current `B=2048 seed=0` VLM fine-tune train rows for `random` and `qwen_selected`, for both Cosmic Dawn and Euclid.

The fine-tune train ID file intentionally does not store Qwen option logits or selection-score columns — those live in the Qwen logit files under `artifacts/results/vqa_option_scoring/`. Rebuilding from IDs recovers the training row membership from official data.

## 1. Download Official Payloads

The required official records are listed in `official_sources.json`.

Create Zenodo URL lists:

```bash
python scripts/download_zenodo_record.py \
  --record-id 17200992 \
  --output-dir artifacts/downloads/gz_cosmic_dawn \
  --required-file gzcd_volunteer_classifications_zoostyle.parquet \
  --required-file gzcd_metadata_with_tags.parquet \
  --required-file gzcd_subjectSet1_15745_pngs.zip \
  --required-file gzcd_subjectSet2_29997_jpgs.zip

python scripts/download_zenodo_record.py \
  --record-id 15106473 \
  --output-dir artifacts/downloads/gz_euclid_q1 \
  --required-file morphology_catalogue.parquet \
  --required-file cutouts_jpg_gz_arcsinh_vis_y.tar
```

Then download the files with a resumable downloader:

```bash
aria2c -c -x 8 -s 8 --dir artifacts/downloads/gz_cosmic_dawn \
  --input-file artifacts/downloads/gz_cosmic_dawn/aria2_urls.txt

aria2c -c -x 8 -s 8 --dir artifacts/downloads/gz_euclid_q1 \
  --input-file artifacts/downloads/gz_euclid_q1/aria2_urls.txt
```

Expected repo-relative layout:

```text
artifacts/downloads/gz_cosmic_dawn/gzcd_volunteer_classifications_zoostyle.parquet
artifacts/downloads/gz_cosmic_dawn/gzcd_metadata_with_tags.parquet
artifacts/downloads/gz_cosmic_dawn/gzcd_subjectSet1_15745_pngs.zip
artifacts/downloads/gz_cosmic_dawn/gzcd_subjectSet2_29997_jpgs.zip
artifacts/downloads/gz_euclid_q1/morphology_catalogue.parquet
artifacts/downloads/gz_euclid_q1/cutouts_jpg_gz_arcsinh_vis_y.tar
```

## 2. Build Canonical Official-Data Pools

Build the full Cosmic Dawn pool and split Euclid Q1 pool. This command writes metadata parquet files and can skip image extraction at this stage:

```bash
python scripts/prepare_gz_vqa_full_split.py \
  --cache-euclid-parts none \
  --skip-cd-cache
```

Outputs:

```text
artifacts/processed/vqa_zero_shot/cd_full_20260606.parquet
artifacts/processed/vqa_zero_shot/euclid_full_part1_20260606.parquet
artifacts/processed/vqa_zero_shot/euclid_full_part2_20260606.parquet
```

## 3. Rebuild Our Row Sets From Saved IDs

Rebuild the Euclid random-CD-size universe, tree-balanced test set, and current fine-tune train sets:

```bash
python scripts/rebuild_vqa_datasets_from_ids.py
```

To also extract the images needed by those rebuilt datasets:

```bash
python scripts/rebuild_vqa_datasets_from_ids.py --cache-images
```

For Cosmic Dawn, `--cache-images` extracts the **entire** 45,226-galaxy `cd_full`
pool (not just the tree-balanced test set and finetune-budget rows) because it
is also the label-free distillation train pool used by `train_main_method.py`.
Euclid's train pool is the separate, already-selected `euclid_q1_random_cdsize`
subset, so only that subset plus the tree-balanced/finetune rows are extracted
for Euclid. Expect this step to extract on the order of 45k Cosmic Dawn images
(several GB, minutes) even though only a few thousand are used per training
run below a given human-label budget.

Outputs:

```text
artifacts/processed/vqa_zero_shot/euclid_q1_random_cdsize_20260609.parquet
artifacts/processed/vqa_zero_shot/cd_euclid_tree_balanced_t64_max2048.parquet
artifacts/processed/qwen_finetune_ablation_20260624/cosmic_dawn_B2048_seed0_random.parquet
artifacts/processed/qwen_finetune_ablation_20260624/cosmic_dawn_B2048_seed0_qwen_selected.parquet
artifacts/processed/qwen_finetune_ablation_20260624/euclid_B2048_seed0_random.parquet
artifacts/processed/qwen_finetune_ablation_20260624/euclid_B2048_seed0_qwen_selected.parquet
outputs/dataset_setup/rebuild_report.json
```

`rebuild_vqa_datasets_from_ids.py` is strict by default: if any saved ID is absent from the official-data pool, it fails. Use `--allow-missing` only for diagnosis.

## Export IDs Again

Only run this when intentionally updating the canonical row sets:

```bash
python scripts/export_dataset_rebuild_ids.py
```

Review `repro/dataset_setup/ids/ids_manifest.json` and the CSV diffs before committing.
