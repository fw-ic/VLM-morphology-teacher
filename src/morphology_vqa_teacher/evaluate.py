# =============================================================================
# 
#
# Copyright (c) 2026 Futurewei Technologies, Inc.
#
# All rights reserved.
# Licensed under the MIT License (the "License");
#    you may not use this file except in compliance with the License.
#    You may obtain a copy of the License at
#      https://opensource.org/licenses/MIT
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A 
# PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT 
# HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION 
# OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE 
# SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
# =============================================================================

from __future__ import annotations

import json

import numpy as np

from src.morphology_vqa_teacher.store import OPTIONS, QUESTIONS, Store

EPS = 1e-8
WEAK_QUESTIONS = ["artifact", "spiral-arm-count", "bulge-size", "spiral-winding"]


def evaluate(
    model,
    *,
    store: Store,
    survey: str,
    true_index: dict[str, np.ndarray],
    question_masks: dict[str, np.ndarray],
    dataset,
    test_rows: np.ndarray,
    device,
    betas: tuple[float, ...],
    workers: int,
    batch_size: int,
    return_predictions: bool = False,
):
    import torch
    from torch.utils.data import DataLoader

    model.eval()
    count = store.G
    probabilities = {
        question: np.full((count, len(OPTIONS[question])), np.nan, dtype=np.float32)
        for question in QUESTIONS
    }
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=workers > 0,
        prefetch_factor=2 if workers > 0 else None,
    )
    with torch.no_grad():
        for images, rows in loader:
            outputs = model(images.to(device))
            row_np = rows.numpy()
            for question in QUESTIONS:
                probabilities[question][row_np] = torch.softmax(outputs[question], 1).cpu().numpy()

    test_mask = np.zeros(count, dtype=bool)
    test_mask[test_rows] = True
    per_question = {}
    briers, soft_ces, jss = [], [], []
    for question in QUESTIONS:
        mask = (
            question_masks[question]
            & test_mask
            & (true_index[question] >= 0)
            & ~np.isnan(probabilities[question][:, 0])
        )
        rows = np.flatnonzero(mask)
        if len(rows) == 0:
            continue
        pred = probabilities[question][rows]
        true = true_index[question][rows]
        human = store.F[question][rows]
        per_question[question] = (rows, pred, true)
        midpoint = (pred + human) / 2
        briers.append(((pred - human) ** 2).sum(1))
        soft_ces.append(-(human * np.log(np.clip(pred, 1e-6, 1))).sum(1))
        jss.append(
            0.5
            * (
                np.where(human > 0, human * np.log(human / (midpoint + EPS) + EPS), 0).sum(1)
                + np.where(pred > 0, pred * np.log(pred / (midpoint + EPS) + EPS), 0).sum(1)
            )
        )

    if not briers:
        raise ValueError(
            f"evaluate(): 0 scored question instances for survey={survey!r} over "
            f"{len(test_rows)} test row(s) -- the test set is likely empty or missing "
            "for this survey (see repro/dataset_setup/README.md to rebuild it), not a "
            "metric-computation bug."
        )
    dist = {
        "brier": float(np.concatenate(briers).mean()),
        "soft_ce": float(np.concatenate(soft_ces).mean()),
        "js": float(np.concatenate(jss).mean()),
    }

    results = {}
    prediction_rows = []
    for beta in betas:
        pooled_ok = 0
        pooled_count = 0
        per_q_acc = {}
        per_q_balanced = {}
        all_correct_by_galaxy = np.ones(count, dtype=bool)
        has_any_question = np.zeros(count, dtype=bool)
        for question, (rows, pred, true) in per_question.items():
            prior = np.clip(pred.mean(0), 1e-3, None)
            prior /= prior.sum()
            corrected = pred / prior ** beta if beta > 0 else pred
            answer = corrected.argmax(1)
            correct = answer == true
            pooled_ok += int(correct.sum())
            pooled_count += len(rows)
            per_q_acc[question] = correct.mean()
            per_q_balanced[question] = np.mean(
                [
                    correct[true == option_index].mean()
                    for option_index in range(len(OPTIONS[question]))
                    if (true == option_index).any()
                ]
            )
            all_correct_by_galaxy[rows[~correct]] = False
            has_any_question[rows] = True
            if return_predictions:
                option_names = OPTIONS[question]
                prior_json = json.dumps(
                    {option_names[i]: float(prior[i]) for i in range(len(option_names))},
                    sort_keys=True,
                )
                for row, pred_vec, corr_vec, true_idx, pred_idx, ok in zip(
                    rows, pred, corrected, true, answer, correct
                ):
                    prediction_rows.append(
                        {
                            "survey": survey,
                            "row": int(row),
                            "object_id": str(store.object_id[row]),
                            "question": question,
                            "readout_beta": float(beta),
                            "true_answer": option_names[int(true_idx)],
                            "pred_answer": option_names[int(pred_idx)],
                            "correct": bool(ok),
                            "pred_probability": float(pred_vec[int(pred_idx)]),
                            "true_probability": float(pred_vec[int(true_idx)]),
                            "model_prior": prior_json,
                            "probabilities": json.dumps(
                                {option_names[i]: float(pred_vec[i]) for i in range(len(option_names))},
                                sort_keys=True,
                            ),
                            "corrected_scores": json.dumps(
                                {option_names[i]: float(corr_vec[i]) for i in range(len(option_names))},
                                sort_keys=True,
                            ),
                        }
                    )

        results[beta] = {
            "overall": pooled_ok / max(pooled_count, 1),
            "balanced": float(np.mean(list(per_q_balanced.values()))),
            "weak": float(np.mean([per_q_acc[q] for q in WEAK_QUESTIONS if q in per_q_acc])),
            "trace": float(all_correct_by_galaxy[has_any_question].mean()) if has_any_question.any() else 0.0,
            **dist,
        }

    if return_predictions:
        return results, prediction_rows
    return results
