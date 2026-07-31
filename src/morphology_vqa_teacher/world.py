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

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.morphology_vqa_teacher.gz_morphology_tree import GalaxyZooMorphologyTree  # noqa: E402
from .store import (  # noqa: E402
    MODELS,
    OPTIONS,
    PRED_DIR,
    QUESTIONS,
    SUITE,
    SURVEY_RUN_TESTSET,
    SURVEYS,
    Store,
    hard_label_path,
    merge_treebal_supplement,
)


def load_hard_and_sample(survey: str) -> pd.DataFrame:
    """Load hard labels aligned to ``Store.object_id``.

    Prefer the raw cached Qwen option-scoring parquet because it contains both
    logits and labels. If it is not present, fall back to the compact store
    sidecar ``<survey>.hard.parquet``. Rows are merged with the tree-balanced
    supplement the same way `build_store` extends the npz, so this stays
    aligned with `Store.object_id` (see `merge_treebal_supplement`).
    """

    cols = ["object_id", "sample_id"] + [f"hard__{q}" for q in QUESTIONS]
    raw = (
        PRED_DIR
        / f"{SUITE}_{MODELS[0]}_{SURVEY_RUN_TESTSET[survey]}_all_questions_plain"
        / "samples.parquet"
    )
    if raw.exists():
        df = pd.read_parquet(raw)
        df, _ = merge_treebal_supplement(df, survey)
        df = df[cols]
    else:
        df = pd.read_parquet(hard_label_path(survey))
    return df.sort_values("object_id").reset_index(drop=True)


def gt_path_questions(hard: pd.DataFrame) -> list[list[str]]:
    tree = GalaxyZooMorphologyTree(include_extra_questions=True)
    values = {question: hard[f"hard__{question}"].to_numpy() for question in QUESTIONS}
    paths: list[list[str]] = []
    for row in range(len(hard)):
        answers = {
            question: values[question][row]
            for question in QUESTIONS
            if isinstance(values[question][row], str) and values[question][row]
        }
        paths.append([task for task, _answer in tree.deterministic_path_from_answers(answers)])
    return paths


def build_row_masks(stores: dict[str, Store], hards: dict[str, pd.DataFrame]) -> dict:
    """Return ``{survey: {mask_name: {question: bool[G]}}}``."""

    row_masks = {}
    for survey, store in stores.items():
        paths = gt_path_questions(hards[survey])
        on_path = {question: np.zeros(store.G, dtype=bool) for question in QUESTIONS}
        for row, questions in enumerate(paths):
            for question in questions:
                on_path[question][row] = True
        row_masks[survey] = {
            "full_gt_tree": on_path,
            "full_all_questions": {question: store.asked[question] for question in QUESTIONS},
            "random512_oracle_path": {
                question: on_path[question] & store.masks.get("random512", np.zeros(store.G, dtype=bool))
                for question in QUESTIONS
            },
            "treebal_t64_oracle_path": {
                question: on_path[question] & store.masks.get("tree_balanced", np.zeros(store.G, dtype=bool))
                for question in QUESTIONS
            },
        }
    return row_masks


class World:
    """Stores, hard labels, and deterministic tree-path masks for the surveys."""

    def __init__(self, surveys: list[str] | None = None) -> None:
        from .store import store_path

        requested = list(surveys) if surveys is not None else SURVEYS
        present = [s for s in requested if store_path(s).exists()]
        if not present:
            raise FileNotFoundError(
                f"no store .npz found for surveys {requested}; "
                "build one with scripts/build_qwen_stores.py --surveys <survey>"
            )
        self.stores = {survey: Store(survey) for survey in present}
        self.hards = {survey: load_hard_and_sample(survey) for survey in present}
        for survey in present:
            got = self.hards[survey]["object_id"].astype(str).to_numpy()
            expected = self.stores[survey].object_id.astype(str)
            if not np.array_equal(got, expected):
                raise ValueError(f"hard-label object_id order does not match store for {survey}")
        self.qmasks = build_row_masks(self.stores, self.hards)
        self.true_idx = {}
        for survey in present:
            per_question = {}
            for question in QUESTIONS:
                values = self.hards[survey][f"hard__{question}"].to_numpy()
                index = np.full(len(values), -1, dtype=int)
                lookup = {option: i for i, option in enumerate(OPTIONS[question])}
                for row, value in enumerate(values):
                    if isinstance(value, str) and value in lookup:
                        index[row] = lookup[value]
                per_question[question] = index
            self.true_idx[survey] = per_question

    def omega(self, survey: str, question: str) -> np.ndarray:
        return self.stores[survey].omega(question)
