# Copyright (c) 2026 Futurewei Technologies, Inc.
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License. See LICENSE in the project root for
# license information.

from __future__ import annotations

import unittest
from types import SimpleNamespace

import numpy as np

from src.morphology_vqa_teacher.store import QUESTIONS
from src.morphology_vqa_teacher.training import build_finetune_asked


class FinetuneGateTests(unittest.TestCase):
    def setUp(self) -> None:
        asked = np.array([True, True, False])
        self.store = SimpleNamespace(
            asked={question: asked.copy() for question in QUESTIONS}
        )
        path = np.array([True, False, True])
        self.question_masks = {
            question: path.copy() for question in QUESTIONS
        }

    def test_full_gt_tree_removes_off_path_asked_rows(self) -> None:
        masks = build_finetune_asked(
            self.store,
            self.question_masks,
        )
        np.testing.assert_array_equal(
            masks[QUESTIONS[0]],
            np.array([True, False, False]),
        )


if __name__ == "__main__":
    unittest.main()
