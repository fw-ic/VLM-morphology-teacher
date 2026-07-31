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

<div align="center">

# A General-Purpose VLM Can Teach an Astronomy Foundation Model to Better Recognize Galaxy Morphology

<p>
  <a href="#citation"><img alt="Paper" src="https://img.shields.io/badge/paper-under%20review-b31b1b.svg"></a>
  <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-yellow.svg"></a>
  <img alt="Python 3.10" src="https://img.shields.io/badge/python-3.10-blue.svg">
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-ee4c2c.svg?logo=pytorch&logoColor=white">
  <img alt="Surveys" src="https://img.shields.io/badge/surveys-Euclid%20Q1%20%7C%20Cosmic%20Dawn-4c9be8.svg">
</p>

**A general-purpose vision–language model (Qwen3.5-VL) is used as a _morphology teacher_ that distils soft Galaxy Zoo answers into an astronomy foundation model (Zoobot) — turning limited human labels much further.**

<img src="assets/pipeline_overview.png" width="95%" alt="Overview of the VLM-teacher framework">

<sub>A general-purpose VLM answers questions over the Galaxy Zoo morphology tree; its soft predictions are distilled into a Zoobot student through a side-tuning adapter with reachability-aware supervision. Teacher tree-probability features and predictive uncertainty guide which galaxies get human labels, then the student is finetuned and its readout is prior-corrected at test time.</sub>

</div>

---

## TL;DR

Training galaxy-morphology classifiers still depends on large human-labeled catalogs that will not scale to next-generation surveys (LSST, Roman). We show that an **off-the-shelf VLM already contains useful morphology priors** and can act as a *teacher* for the astronomy foundation model **Zoobot**. Across two survey regimes and every human-label budget we tested, the VLM teacher **consistently improves** the downstream classifier — by up to **+6 accuracy points** at the smallest budget.

## Highlights

- 🔭 **Survey-oriented Galaxy Zoo VQA benchmark** over two representative regimes — **Cosmic Dawn** (ground-based, LSST-like) and **Euclid Q1** (space-based) — sharing a 13-question morphology schema with survey-specific routing.
- 🤖 **VLM-as-teacher pipeline**: reachability-aware **soft distillation** into a frozen Zoobot via a residual **side-tuning adapter**, **uncertainty-and-diversity** sample selection, and **test-time prior correction** for majority-option bias.
- 📈 **Label-efficient**: the teacher wins in **every** survey × budget × metric block; largest gains where labels are scarcest.
- ♻️ **Reproducible**: one-command training, tracked ID manifests to rebuild datasets from official releases, fixed seeds, exact selected IDs, and one canonical Table 4 aggregate.

## Contents

- [The benchmark](#the-benchmark) · [Method](#method) · [Results](#results)
- [Installation](#installation) · [Data](#data) · [Quickstart: train](#quickstart-train) · [Evaluation](#evaluation)
- [Reproducing the paper](#reproducing-the-paper) · [Use it on your own survey](#use-it-on-your-own-survey) · [VQA teacher prompts](#vqa-teacher-prompt-variants)
- [Artifacts & reproducibility](#artifacts--reproducibility) · [Repository layout](#repository-layout) · [Citation](#citation) · [License](#license)

---

## The benchmark

The two surveys share a common **13-question Galaxy Zoo morphology schema**, but their catalogue routing is not identical: in particular, the parent conditions for *merging* and *clumps* differ between Cosmic Dawn and Euclid. We retain the full **vote-fraction** vectors as a measure of human-label uncertainty. 
<div align="center">
<img src="assets/benchmark_tree_examples.png" width="62%" alt="Unified schematic of Euclid and Cosmic Dawn examples in the shared morphology schema">
<br>
<sub>Unified schematic of the shared question-and-answer schema. It does not imply identical catalogue routing: the parent conditions for <em>merging</em> and <em>clumps</em> are survey-specific.</sub>
</div>

| | Cosmic Dawn | Euclid Q1 |
|---|---|---|
| Regime | Ground-based (LSST-like) | Space-based (Euclid/Roman-like) |
| Galaxies (approx.) | ~45k | ~45k |
| Cutout size | 224 px | 224 px |
| Tree-balanced test set | 1,066 galaxies / 44 strata | 1,168 galaxies / 43 strata |

## Method

1. **Reachability-aware distillation (Stage 1).** A frozen, off-the-shelf general-purpose VLM (Qwen3.5-VL) scores each legal answer letter to produce a soft distribution per question. These targets are distilled into a **frozen Zoobot encoder** through a zero-initialized residual **side adapter** plus question-specific heads. Survey-specific teacher reachability probabilities weight the loss so that questions off a galaxy's reachable path are down-weighted.
2. **Uncertainty-and-diversity selection.** The teacher's self-reported uncertainty is combined with tree-probability features to pick which galaxies should receive scarce human labels (KMeans++-style diverse, tree-margin selection).
3. **Human-label finetuning (Stage 2).** The full student is finetuned on the selected labels using vote-fraction cross-entropy, with human targets gated by GT tree path.
4. **Test-time prior correction.** A readout-β adjustment mitigates majority-option bias at inference.

The student is instantiated from **Zoobot v1** (EfficientNet-B0) for Cosmic Dawn and **Zoobot v2** (ConvNeXt-Nano) for Euclid. **The proposed method uses frozen, off-the-shelf Qwen logits. LoRA is used only for the Finetune-VLM baseline and the post-finetune-teacher ablation.** All experiments run on a single NVIDIA H100.

## Results

**Main result — the VLM teacher improves Zoobot at every budget.** Overall accuracy (%) on the tree-balanced test set; mean over 3 seeds. *Baseline* = Zoobot finetuned on human labels only; *Ours* = full VLM-teacher pipeline with teacher-guided selection.

| Survey | Budget | Zoobot (human labels only) | **Ours (VLM teacher)** | Δ |
|---|--:|--:|--:|--:|
| Cosmic Dawn | 512  | 60.30 | **66.31** | **+6.01** |
| Cosmic Dawn | 2048 | 65.21 | **69.97** | **+4.76** |
| Cosmic Dawn | 8192 | 66.48 | **70.71** | **+4.23** |
| Euclid | 512  | 81.19 | **85.48** | **+4.29** |
| Euclid | 2048 | 88.73 | **90.23** | **+1.50** |
| Euclid | 8192 | 91.30 | **93.06** | **+1.76** |

*Ours is the top method in all 18 survey × budget × metric (Overall / Balanced / Weak-branch) accuracy blocks. The complete canonical result is [`repro/results/table4_main_accuracy.csv`](repro/results/table4_main_accuracy.csv).*

**Zero-shot VLM benchmark.** No open VLM is a reliable stand-alone annotator, but the best (Qwen3.5-9B) carries real morphology signal — motivating its use as a *teacher* rather than a replacement.

| Survey | Qwen3.5-9B | InternVL3.5-8B | Llama3.2-11B-V | Random | Human |
|---|--:|--:|--:|--:|--:|
| Cosmic Dawn | **52.19** | 46.90 | 33.64 | 34.95 | 73.17 |
| Euclid | **57.36** | 52.30 | 40.23 | 33.71 | 68.96 |

**Ablations** (paired Δ percentage points vs. the full method, averaged over surveys and seeds — negative = removing the component hurts):

| Removed component | B=512 | B=2048 | B=8192 |
|---|--:|--:|--:|
| w/o reachability weighting | −1.76 | −0.80 | −0.56 |
| w/o side-tuning adapter | −1.03 | −1.84 | −2.04 |

<div align="center">
<img src="assets/selection_tsne.png" height="230" alt="t-SNE of teacher-guided sample selection">
&nbsp;&nbsp;
<img src="assets/calibration.png" height="230" alt="Confidence calibration of the VLM teacher">
</div>

---

## Installation

```bash
git clone https://github.com/fw-ic/VLM-morphology-teacher.git
cd VLM-morphology-teacher

python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt      # torch, timm, transformers, peft, accelerate, ...

python -c "import torch; assert torch.cuda.is_available(), 'CUDA not available -- see Troubleshooting below'"
```

A CUDA GPU is recommended. Lower `--bs`, `--eval-bs`, and `--workers` if memory or dataloading is constrained. A conda spec is provided in [`environment.yml`](environment.yml).

**Troubleshooting: `torch.cuda.is_available()` is `False` on a machine with a GPU.**
`pip` resolves the newest wheel satisfying `requirements.txt`'s torch/torchvision range;
if that wheel's CUDA build is newer than your NVIDIA driver supports, `torch` imports
fine and `torch.cuda.device_count()` still reports your GPUs, but `cuda.is_available()`
is `False` and CUDA ops silently fail (training then runs on CPU, far slower, with no
error). Check your driver's supported CUDA version with `nvidia-smi` (top-right of the
header) and reinstall torch from the matching
[PyTorch index](https://pytorch.org/get-started/locally/), e.g. for a driver
supporting up to CUDA 12.6:

```bash
pip install --force-reinstall --index-url https://download.pytorch.org/whl/cu126 torch torchvision
```

## Data

The benchmark is rebuilt from the **official** Galaxy Zoo: Cosmic Dawn and Euclid Q1
releases (we do not redistribute the raw catalogues/images). Download them, build the
survey pools, then reconstruct our exact row sets from tracked ID manifests:

```bash
# 1. Fetch official Zenodo records (writes aria2 URL lists), then download
python scripts/download_zenodo_record.py --record-id 17200992 \
  --output-dir artifacts/downloads/gz_cosmic_dawn --required-file gzcd_metadata_with_tags.parquet
python scripts/download_zenodo_record.py --record-id 15106473 \
  --output-dir artifacts/downloads/gz_euclid_q1 --required-file morphology_catalogue.parquet
aria2c -c -x8 -s8 --dir artifacts/downloads/gz_cosmic_dawn \
  --input-file artifacts/downloads/gz_cosmic_dawn/aria2_urls.txt      # + gz_euclid_q1

# 2. Build canonical pools, then rebuild our row sets (+ extract needed images)
python scripts/prepare_gz_vqa_full_split.py --cache-euclid-parts none --skip-cd-cache
python scripts/rebuild_vqa_datasets_from_ids.py --cache-images

# 3. After producing Qwen logits locally (see Evaluation), pack the logits,
#    labels, and test-set masks into the stores required by the training code
python scripts/build_qwen_stores.py --surveys cosmic_dawn,euclid
```

Full details, exact record contents, and the expected file layout are in
[`repro/dataset_setup/README.md`](repro/dataset_setup/README.md). Teacher and benchmark
logits are published as a downloadable archive on the repository's [Releases](../../releases)
page (`logits-v1.0.tar.gz`); unpack it at the repository root so the files land under
`artifacts/`. They can also be produced locally with the inference command in
[Evaluation](#evaluation).
To use your own images instead, see
[Use it on your own survey](#use-it-on-your-own-survey).
The store-building step writes
`artifacts/results/morphology_vqa_teacher/store/{survey}.npz`; training cannot start
without the store for the requested survey.

## Quickstart: train

Run the full paper method (`ours_qwen` = side-tuning adapter + teacher reachability + Qwen tree-margin selection) for one survey / budget / seed:

```bash
python scripts/train_main_method.py \
  --survey cosmic_dawn \
  --method ours_qwen \
  --build-store \
  --budget 2048 \
  --seed 0 \
  --image-dir /path/to/flat_images \
  --checkpoint-dir outputs/main_method/checkpoints \
  --selected-rows-dir outputs/main_method/selected_rows \
  --ledger outputs/main_method/ledgers/cosmic_dawn_ours_qwen_B2048_seed0.csv
```

`--build-store` builds the requested store on first use and skips it when it already
exists. Run it only after completing the Data steps above so the tree-balanced test-set
mask is available. Swap `--survey cosmic_dawn` for `--survey euclid` (and pick
`zoobot_v2`) to run the other survey.

The clean implementation lives in [`src/morphology_vqa_teacher/`](src/morphology_vqa_teacher):

| Module | Responsibility |
|---|---|
| `store.py` | Qwen parquet packing & store loading |
| `world.py` | hard labels & deterministic tree masks |
| `data.py` | image/cache loading, train/test rows |
| `teacher.py` | Qwen targets & teacher reachability |
| `models.py` | Zoobot heads & residual side network |
| `selection.py` | random & Qwen tree-margin selection |
| `training.py` | distill, few-shot finetune, checkpointing |
| `evaluate.py` | accuracy & distribution metrics |

## Evaluation

**Produce teacher logits (GPU).** Run the VLM option scorer, then score:

```bash
python scripts/run_qwen_inference.py \
  --input  artifacts/processed/vqa_zero_shot/cd_euclid_tree_balanced_t64_max2048.parquet \
  --output outputs/qwen_v0/samples.parquet \
  --local-model-dir /path/to/Qwen3.5-9B --prompt-mode oracle_history --prompt-variant v0_baseline
python scripts/score_vqa_logits.py --input outputs/qwen_v0/samples.parquet
```

The scorer implements the same metric formulas as `src/morphology_vqa_teacher/evaluate.py`.

**Student accuracy** is printed (and written to `--ledger`) by `train_main_method.py`
itself — Overall / Balanced / Weak / trace per run.

## Reproducing the paper

The full method sweep used for Table 4 is recorded in
[`repro/main_method_ours_qwen_config.yaml`](repro/main_method_ours_qwen_config.yaml).
Run one config cell by passing its survey, budget, and seed to `scripts/train_main_method.py --method ours_qwen`.
The sole released metric table is
[`repro/results/table4_main_accuracy.csv`](repro/results/table4_main_accuracy.csv).
Fixed seeds are in [`repro/seeds.yaml`](repro/seeds.yaml), and exact per-seed sample
selections are retained under
[`repro/results/distill_reachability_20260704/selected_ids/`](repro/results/distill_reachability_20260704/selected_ids/).
Per-seed metric ledgers and obsolete pre-Table-4 summaries are intentionally not distributed.

**Logit availability.** The proposed method consumes frozen Qwen3.5-VL-9B
option-scoring logits. Teacher and benchmark logits ship as `logits-v1.0.tar.gz` on the
[Releases](../../releases) page; unpack the archive at the repository root. Trained student
checkpoints and model weights are not included. The logits can also be regenerated locally
with `scripts/run_qwen_inference.py`.

The two derived inputs the training loop needs are rebuilt locally:

```text
artifacts/results/morphology_vqa_teacher/store/{cosmic_dawn,euclid}.npz   # built by scripts/build_qwen_stores.py from locally produced logits
artifacts/processed/vqa_zero_shot/cd_euclid_tree_balanced_t64_max2048.parquet   # rebuilt from tracked IDs + official data (see Data)
```

Pass `--synthetic` for a dependency-light smoke run that exercises the full
pipeline without the image payloads.

## Use it on your own survey

To run the teacher and train a student on **your own galaxy images**, follow the
end-to-end walkthrough in
[`docs/USING_YOUR_OWN_SURVEY.md`](docs/USING_YOUR_OWN_SURVEY.md): image layout → input
table schema → VLM option-scoring → accuracy scoring → few-shot labels → training. It also
lists the small set of code touch-points to register a brand-new survey.

## VQA teacher prompt variants

`scripts/run_qwen_inference.py` produces the cached teacher logits and supports five controlled prompt designs:

| Variant | Prompt design |
|---|---|
| `v0_baseline` | Question + ordinary answer labels |
| `v1_pheno` | + option-specific visible-morphology cards |
| `v2_pheno_phys` | + physical grounding |
| `v3_evidence` | + a generated evidence pass before option scoring |
| `v4_context` | + Euclid / Cosmic Dawn survey context |

```bash
python scripts/run_qwen_inference.py \
  --input  artifacts/processed/vqa_zero_shot/cd_euclid_tree_balanced_t64_max2048.parquet \
  --output outputs/qwen_v0/samples.parquet \
  --local-model-dir /path/to/Qwen3.5-9B \
  --prompt-mode oracle_history --prompt-variant v0_baseline
```

Question-specific cards and survey context are versioned in
[`src/morphology_vqa_teacher/prompt_cards.py`](src/morphology_vqa_teacher/prompt_cards.py); a rendering of all five designs is in [`docs/prompt_variants.tex`](docs/prompt_variants.tex).


## Repository layout

```text
src/morphology_vqa_teacher/   core library (data, teacher, models, selection, training, evaluate)
scripts/                      entry points (train, Qwen inference, dataset prep, store building)
repro/                        reproduction configs, Table 4 aggregate, seeds, selected IDs
docs/                         prompt-variant rendering
assets/                       figures used in this README
tests/                        prompt / contract tests
```

## Citation

If you use this code or benchmark, please cite:

```bibtex
@misc{zhang2026vlmteacher,
  title  = {A General-Purpose VLM Can Teach an Astronomy Foundation Model
            to Better Recognize Galaxy Morphology},
  author = {Zhang, Dichang and Deng, Jiaqi and Shao, Yixuan and Liu, Yuanpeng
            and Cui, Jiali and Lao, Zhiqiang and Yu, Heather and Peng, Liang
            and Birrer, Simon and Samaras, Dimitris},
  year   = {2026},
  note   = {Under review}
}
```

## Acknowledgements

Built on [Zoobot](https://github.com/mwalmsley/zoobot) and the **Galaxy Zoo: Cosmic Dawn** and **Euclid Q1** public data releases, with [Qwen3.5-VL](https://github.com/QwenLM) as the general-purpose teacher. We thank the Galaxy Zoo volunteers whose classifications make this work possible.

## License

The repository's original code is released under the [MIT License](LICENSE).

Released artifacts may contain catalogue-derived vote fractions, hard labels, or
other data governed by their upstream licenses and attribution requirements. In
particular, both [Galaxy Zoo: Cosmic Dawn](https://zenodo.org/records/17200992)
and the [Euclid Q1 morphology catalogue](https://zenodo.org/records/15106473)
are licensed under CC BY 4.0. Those third-party terms remain in effect; see
[`repro/dataset_setup/official_sources.json`](repro/dataset_setup/official_sources.json)
for the official survey sources.
