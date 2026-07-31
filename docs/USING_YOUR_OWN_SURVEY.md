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

# Using the VLM teacher on your own survey

This guide takes a **new set of galaxy images** all the way through the pipeline:

1. [Lay out your images](#1-lay-out-images)
2. [Build an input table](#2-build-the-input-table)
3. [Run the VLM teacher (option-scoring inference)](#3-run-the-vlm-teacher)
4. [Score the teacher's zero-shot accuracy](#4-score-zero-shot-accuracy)
5. [Add few-shot human labels and train a student](#5-add-few-shot-labels-and-train)

The morphology schema (13 Galaxy Zoo questions and their legal answers) is fixed in
[`src/morphology_vqa_teacher/store.py`](../src/morphology_vqa_teacher/store.py)
(`QUESTIONS`, `OPTIONS`) and the decision tree in
[`gz_morphology_tree.py`](../src/morphology_vqa_teacher/gz_morphology_tree.py).
Your survey must map onto that shared schema.

---

## 1. Lay out images

Put one cutout per galaxy in a **flat directory**, named by object id:

```text
/path/to/my_survey_images/<object_id>.jpg      # or .png
```

RGB or single-band JP/PNG both work; the student resizes to 224×224 and normalizes.
Match the visual style of the surveys you compare against (e.g. an arcsinh-stretched
composite) for best teacher transfer.

## 2. Build the input table

The teacher reads a single parquet with **one row per galaxy**. Required columns:

| Column | Required | Purpose |
|---|---|---|
| `object_id` | yes | identifier; also used to find `<object_id>.jpg` |
| `image_path` | yes | absolute or repo-relative path to the cutout |
| `dataset` | yes | survey tag (e.g. `my_survey`); selects survey prompt context |
| `hard__<question>` | for evaluation | majority reference answer per question, e.g. `hard__smooth-or-featured = "featured-or-disk"` |
| `vote__<question>__<answer>` | for training labels | human vote fractions (sum to 1 within a question) |

`hard__<question>` is only needed if you have reference labels and want to (a) restrict
inference to the reference-reachable tree path (`--prompt-mode oracle_history`) or
(b) measure accuracy. With no labels, use `--prompt-mode all_questions_plain` to score
every question independently.

A minimal builder:

```python
import pandas as pd, glob, os
rows = []
for path in glob.glob("/path/to/my_survey_images/*.jpg"):
    oid = os.path.splitext(os.path.basename(path))[0]
    rows.append({"object_id": oid, "image_path": path, "dataset": "my_survey"})
    # optionally add reference labels:
    #   rows[-1]["hard__smooth-or-featured"] = "featured-or-disk"
    #   rows[-1]["vote__smooth-or-featured__featured-or-disk"] = 0.82
pd.DataFrame(rows).to_parquet("artifacts/processed/my_survey.parquet", index=False)
```

Legal answers for each `<question>` are exactly `OPTIONS[question]` in `store.py`.
See [`repro/dataset_setup/README.md`](../repro/dataset_setup/README.md) for how the
paper surveys are rebuilt from the official Galaxy Zoo Cosmic Dawn / Euclid Q1 releases.

## 3. Run the VLM teacher

Score each legal answer letter with the general-purpose VLM:

```bash
python scripts/run_qwen_inference.py \
  --input  artifacts/processed/my_survey.parquet \
  --output artifacts/results/vqa_option_scoring/my_survey_qwen/samples.parquet \
  --local-model-dir /path/to/Qwen3.5-9B \
  --prompt-mode all_questions_plain \
  --prompt-variant v0_baseline
```

- `--prompt-mode oracle_history` walks the reference tree path (needs `hard__*`); this is
  the paper protocol. `all_questions_plain` scores all 13 questions independently.
- `--prompt-variant v0_baseline … v4_context` selects the controlled prompt designs
  (see the main [README](../README.md#vqa-teacher-prompt-variants)).
- `--shard-index/--num-shards` parallelize across GPUs; `--resume` continues a run.
- Try `--dry-run` first to validate prompts and the output schema with no model loaded.

The output `samples.parquet` keeps your input columns and adds
`option_logit__ / option_logprob__ / option_prob__ <question>__<answer>` plus a
`.trace.jsonl` recording every rendered prompt and prediction.

## 4. Score zero-shot accuracy

If your table has `hard__*` labels, get Overall / Balanced / Weak-branch accuracy
(and Brier / Soft-CE / JS when `vote__*` fractions are present):

```bash
python scripts/score_vqa_logits.py \
  --input artifacts/results/vqa_option_scoring/my_survey_qwen/samples.parquet
```

```text
survey               N   Overall  Balanced    Weak
--------------------------------------------------
my_survey         6106     52.19     42.51   29.82
```

Metric definitions are imported from
[`evaluate.py`](../src/morphology_vqa_teacher/evaluate.py), so they match the
training-time evaluator.

## 5. Add few-shot labels and train

To train a Zoobot student with the teacher, you need, for the galaxies you will label,
the human **vote fractions** (`vote__<question>__<answer>`) — a few hundred to a few
thousand galaxies (the paper uses budgets 512 / 2048 / 8192). Then:

1. **Register the survey.** In [`store.py`](../src/morphology_vqa_teacher/store.py) add
   your survey to `SURVEYS`, `SURVEY_RUN_TESTSET`, and a test set entry in `TESTSETS`; in
   [`training.py`](../src/morphology_vqa_teacher/training.py) add it to `SURVEY_BACKBONE`
   (choose `zoobot_v1` = EfficientNet-B0 or `zoobot_v2` = ConvNeXt-Nano).
2. **Build the teacher store** from your logits parquet:
   ```bash
   python scripts/build_qwen_stores.py --surveys my_survey
   ```
   This packs vote fractions, hard labels, and Qwen option probabilities into
   `artifacts/results/morphology_vqa_teacher/store/my_survey.npz`.
3. **Train + evaluate** the full method (label-free distillation → few-shot finetune):
   ```bash
   python scripts/train_main_method.py \
     --survey my_survey --method ours_qwen --budget 2048 --seed 0 \
     --image-dir /path/to/my_survey_images \
     --checkpoint-dir outputs/my_survey/checkpoints \
     --ledger outputs/my_survey/ledger.csv
   ```
   `train_main_method.py` prints Overall / Balanced / Weak / trace accuracy and writes a
   per-run ledger. Swap `--method` among `no_distill_random`, `simple_distill_qwen`,
   `ours_random`, `ours_qwen` to compare the baseline and ablations.

> Tip: run any step with `--synthetic` (training) or `--dry-run` (inference) first to
> exercise the full code path before committing GPU time.
