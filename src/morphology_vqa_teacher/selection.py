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

import numpy as np

from src.morphology_vqa_teacher.store import QUESTIONS

EPS = 1e-8
def random_selection(train_pool: np.ndarray, budget: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).choice(
        train_pool,
        min(int(budget), len(train_pool)),
        replace=False,
    ).astype(np.int64)


def kmeanspp(embedding, budget: int, seed: int) -> np.ndarray:
    """GPU k-means++ initializer used as a light diversity sampler."""

    import torch

    count = int(embedding.shape[0])
    budget = min(int(budget), count)
    if budget <= 0:
        return np.array([], dtype=np.int64)

    device = embedding.device
    generator = torch.Generator(device=device).manual_seed(10000 + int(seed))
    first = int(torch.randint(count, (1,), generator=generator, device=device).item())
    chosen_indices = [first]
    chosen = torch.zeros(count, dtype=torch.bool, device=device)
    chosen[first] = True
    distance_sq = ((embedding - embedding[first]) ** 2).sum(1)

    for _ in range(budget - 1):
        distance_sq = distance_sq.masked_fill(chosen, 0.0)
        total = distance_sq.sum()
        if not torch.isfinite(total) or float(total.item()) <= 0.0:
            remaining = torch.flatnonzero(~chosen)
            pick = torch.randint(len(remaining), (1,), generator=generator, device=device)
            next_index = int(remaining[pick].item())
        else:
            next_index = int(torch.multinomial(
                distance_sq / total.clamp_min(1e-12),
                1,
                generator=generator,
            ).item())
        chosen_indices.append(next_index)
        chosen[next_index] = True
        distance_sq = torch.minimum(distance_sq, ((embedding - embedding[next_index]) ** 2).sum(1))

    return np.asarray(chosen_indices, dtype=np.int64)


def teacher_uncertainty_embedding(
    soft_targets,
    tree_weight,
    rows,
):
    """Tree-margin uncertainty and teacher probability embedding."""

    import torch

    score = torch.zeros(rows.shape[0], device=rows.device)
    emb_parts = []
    for question in QUESTIONS:
        prob = soft_targets[question][rows].float()
        reach = tree_weight[question][rows].float().clamp(0, 1)
        top2 = torch.topk(prob, k=2, dim=1).values
        uncertainty = 1.0 - (top2[:, 0] - top2[:, 1])
        score = score + reach * uncertainty
        emb_parts.append(reach.unsqueeze(1) * prob)
    return score.clamp_min(0.0), torch.cat(emb_parts, 1)


def qwen_tree_margin_selection(
    train_pool: np.ndarray,
    budget: int,
    seed: int,
    soft_targets,
    tree_weight,
    device,
) -> np.ndarray:
    """Qwen tree-margin uncertainty plus teacher-probability diversity."""

    import torch

    rows = torch.tensor(train_pool, dtype=torch.long, device=device)
    score, embedding = teacher_uncertainty_embedding(soft_targets, tree_weight, rows)
    badge_embedding = torch.sqrt(score + EPS).unsqueeze(1) * embedding
    selected_positions = kmeanspp(badge_embedding, budget, seed)
    if str(device).startswith("cuda"):
        torch.cuda.empty_cache()
    return train_pool[selected_positions].astype(np.int64)
