# Copyright (c) 2026 Futurewei Technologies, Inc.
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License. See LICENSE in the project root for
# license information.

from __future__ import annotations

from src.morphology_vqa_teacher.store import QUESTIONS

EPS = 1e-8


def distill_loss(logits, soft_targets, tree_weight, rows):
    """Tree-weighted soft cross entropy to the Qwen teacher."""

    import torch
    import torch.nn.functional as F

    loss = torch.zeros((), device=rows.device)
    for question in QUESTIONS:
        weights = tree_weight[question][rows].float()
        if torch.any(weights > EPS):
            log_prob = F.log_softmax(logits[question], 1)
            per_row = -(soft_targets[question][rows] * log_prob).sum(1)
            loss = loss + (weights * per_row).sum() / weights.sum().clamp_min(EPS)
    return loss


def finetune_loss(logits, rows, human_soft, human_asked, soft_targets, tree_weight, lam: float):
    """Few-shot human-label CE plus optional teacher KL coverage prior."""

    import torch
    import torch.nn.functional as F

    loss = torch.zeros((), device=rows.device)
    for question in QUESTIONS:
        asked = human_asked[question][rows]
        if asked.any():
            log_prob = F.log_softmax(logits[question][asked], 1)
            target = human_soft[question][rows][asked]
            target = target / target.sum(1, keepdim=True).clamp_min(EPS)
            loss = loss - (target * log_prob).sum(1).mean()
        if lam != 0:
            weights = tree_weight[question][rows].float()
            if torch.any(weights > EPS):
                log_prob_all = F.log_softmax(logits[question], 1)
                target_all = soft_targets[question][rows]
                per_row = (target_all * (torch.log(target_all + EPS) - log_prob_all)).sum(1)
                loss = loss + lam * (weights * per_row).sum() / weights.sum().clamp_min(EPS)
    return loss
