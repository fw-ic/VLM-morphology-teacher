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
