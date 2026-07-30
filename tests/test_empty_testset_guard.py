# Copyright (c) 2026 Futurewei Technologies, Inc.
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License. See LICENSE in the project root for
# license information.

from __future__ import annotations

import unittest
from types import SimpleNamespace

import numpy as np

from src.morphology_vqa_teacher.data import train_eval_rows
from src.morphology_vqa_teacher.store import QUESTIONS


class EmptyTestsetGuardTests(unittest.TestCase):
    def _store(self, tree_balanced_mask: np.ndarray) -> SimpleNamespace:
        G = len(tree_balanced_mask)
        return SimpleNamespace(G=G, masks={"tree_balanced": tree_balanced_mask})

    def test_raises_when_testset_mask_is_all_zero(self) -> None:
        store = self._store(np.zeros(5, dtype=bool))
        question_masks = {q: np.ones(5, dtype=bool) for q in QUESTIONS}
        with self.assertRaisesRegex(ValueError, "has 0 rows in this store"):
            train_eval_rows(store, question_masks, testset="tree_balanced")

    def test_does_not_raise_when_testset_has_rows(self) -> None:
        mask = np.zeros(5, dtype=bool)
        mask[0] = True
        store = self._store(mask)
        question_masks = {q: np.ones(5, dtype=bool) for q in QUESTIONS}
        train_pool, eval_sets = train_eval_rows(store, question_masks, testset="tree_balanced")
        self.assertEqual(list(eval_sets["tree_balanced"]), [0])
        self.assertNotIn(0, train_pool)


if __name__ == "__main__":
    unittest.main()
