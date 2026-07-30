# Copyright (c) 2026 Futurewei Technologies, Inc.
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License. See LICENSE in the project root for
# license information.

from __future__ import annotations

import numpy as np

from src.morphology_vqa_teacher.store import OPTIONS, QUESTIONS, Store

NO_TEACHER = {"none", "no_teacher", "no-teacher"}
EPS = 1e-8


def teacher_targets(store: Store, teacher: str) -> dict[str, np.ndarray]:
    """Return per-question soft targets aligned to `store` rows.

    The clean public pipeline intentionally supports the two paper-facing
    teacher modes only: `qwen` and `none`.
    """

    if teacher in NO_TEACHER:
        soft = {
            question: np.full(
                (store.G, len(OPTIONS[question])),
                1.0 / len(OPTIONS[question]),
                dtype="float32",
            )
            for question in QUESTIONS
        }
    elif teacher == "qwen":
        soft = {question: store.P[question][:, 0, :].astype("float32") for question in QUESTIONS}
    else:
        raise ValueError(f"unsupported public teacher {teacher!r}; use 'qwen' or 'none'")

    for question in QUESTIONS:
        denom = soft[question].sum(1, keepdims=True)
        soft[question] = np.where(
            denom > 0,
            soft[question] / np.clip(denom, 1e-12, None),
            soft[question],
        )
    return soft


def _prob(soft: dict[str, np.ndarray], question: str, option: str) -> np.ndarray:
    return soft[question][:, OPTIONS[question].index(option)]


def teacher_reachability(survey: str, soft: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Teacher-only soft tree reachability weights rho_q(x).

    This is the paper method's no-oracle replacement for using the human asked
    mask during label-free distillation and teacher-based selection.
    """

    count = soft["smooth-or-featured"].shape[0]
    smooth = _prob(soft, "smooth-or-featured", "smooth")
    featured = _prob(soft, "smooth-or-featured", "featured-or-disk")
    problem = _prob(soft, "smooth-or-featured", "problem")
    edge_yes = _prob(soft, "disk-edge-on", "yes")
    edge_no = _prob(soft, "disk-edge-on", "no")
    spiral_yes = _prob(soft, "has-spiral-arms", "yes")
    artifact = _prob(soft, "problem", "artifact")

    reach = {
        "smooth-or-featured": np.ones(count, dtype="float32"),
        "how-rounded": smooth,
        "disk-edge-on": featured,
        "edge-on-bulge": featured * edge_yes,
        "has-spiral-arms": featured * edge_no,
        "bar": featured * edge_no,
        "bulge-size": featured * edge_no,
        "spiral-winding": featured * edge_no * spiral_yes,
        "spiral-arm-count": featured * edge_no * spiral_yes,
        "problem": problem,
        "artifact": problem * artifact,
    }
    if survey == "cosmic_dawn":
        reach["merging"] = 1.0 - problem
        reach["clumps"] = featured
    else:
        reach["merging"] = np.ones(count, dtype="float32")
        reach["clumps"] = featured * edge_no

    return {
        question: np.clip(reach[question], 0.0, 1.0).astype("float32")
        for question in QUESTIONS
    }


def flat_reachability(store: Store) -> dict[str, np.ndarray]:
    return {question: np.ones(store.G, dtype="float32") for question in QUESTIONS}
