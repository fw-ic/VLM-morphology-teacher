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

# Paper Table Scope

This repository stores one metric-result table: Table 4 of the paper.

## Canonical Table 4

The canonical aggregate is `repro/results/table4_main_accuracy.csv`. It contains the
Overall, Balanced, and Weak-branch accuracy values printed in the PDF. Student-model
methods report mean and standard deviation over seeds `0,1,2`; the Finetune-VLM
baseline is the paper's single reported run.

Per-seed metric ledgers, obsolete `finetune_epochs=20` summaries, beta-sweep result
tables, and reachability result tables are not distributed. Reproduction inputs are
retained: seeds, configs, teacher logits, dataset IDs, and exact per-seed selected IDs.

## Required Data Universe

This scope does not require complete Euclid Q1. Distillation and selection draw only
on the cached Qwen option-scoring runs used by the paper as the unlabeled training
pool:

- Cosmic Dawn: `option_scoring_allq_logits_20260609_qwen35_9b_cd_full_all_questions_plain`
- Euclid: `option_scoring_allq_logits_20260609_qwen35_9b_euclid_q1_random_cdsize_all_questions_plain`

The `tree_balanced` test set is defined by `artifacts/processed/vqa_zero_shot/cd_euclid_tree_balanced_t64_max2048.parquet`, filtered by `dataset == cosmic_dawn` or `dataset == euclid`. The PDF reports 1,066 Cosmic Dawn galaxies and 1,168 Euclid galaxies. Metrics score question instances on the deterministic majority-vote Galaxy Zoo tree path for each test galaxy.

`cd_full` is the entire Cosmic Dawn survey, so it already contains all 1,066 CD test
galaxies. `euclid_q1_random_cdsize` is a CD-size random subsample of Euclid Q1 drawn
independently of the tree-balanced sampling, so it only contains ~12% (141/1,168) of
the Euclid test galaxies. `Store.build_store` (`src/morphology_vqa_teacher/store.py`)
fills that gap by merging in the missing 1,027 Euclid test galaxies' Qwen logits and
human labels from the treebal-specific zero-shot run,
`artifacts/results/vqa_option_scoring/qwen35med_treebal_v0_qwen35_9b_treebal_t64_all_oracle_history/samples.parquet`
(see `merge_treebal_supplement`), so the Euclid store still evaluates all 1,168 test
galaxies. This does not change training-pool membership: the supplement rows are, by
construction, exactly the test galaxies absent from `euclid_q1_random_cdsize`, and
`train_eval_rows` continues to exclude every tree-balanced test row from the
distillation/selection pool regardless of which source file it came from.

Training-from-scratch additionally needs images for the same object IDs used by the Qwen logit files. Runtime image input is a flat directory containing `<object_id>.jpg` or `<object_id>.png`.

## Checkpoints and Weights

Model weights and student checkpoints are not part of this release. Teacher and
benchmark logits are not included in this branch and will be released after Futurewei
internal review. The pipeline can train locally from user-generated Qwen logits and
the official images.
