# Artifact & reproducibility guide

This repository is organized to release the canonical Table 4 aggregate together
with the seeds and exact selected IDs needed to audit it.

## What is (and isn't) distributed

This release ships code, configurations, aggregate metrics, seeds, and exact selected
IDs. Teacher and benchmark logits are not included in this branch and will be released
after Futurewei internal review. Trained student checkpoints and model weights are not included.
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
