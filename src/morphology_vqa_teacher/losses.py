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
