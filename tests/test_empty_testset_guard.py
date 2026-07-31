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
