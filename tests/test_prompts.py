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

from src.morphology_vqa_teacher.gz_morphology_tree import GalaxyZooMorphologyTree
from src.morphology_vqa_teacher.prompts import (
    DEFAULT_CONTEXT_BASE,
    build_evidence_prompt,
    build_evidence_scoring_prompt,
    build_option_prompt,
    option_map_for_node,
)


class PromptVariantTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tree = GalaxyZooMorphologyTree(include_extra_questions=True)
        self.task_id = "smooth-or-featured"
        self.option_map = option_map_for_node(self.tree, self.task_id)

    def prompt(self, variant: str, dataset: str = "euclid") -> str:
        return build_option_prompt(
            self.tree,
            self.task_id,
            self.option_map,
            history={"merging": "none"},
            prompt_variant=variant,
            dataset=dataset,
        )

    def test_v0_uses_labels_without_cards(self) -> None:
        prompt = self.prompt("v0_baseline")
        self.assertIn("A. Smooth", prompt)
        self.assertNotIn("Rules:", prompt)
        self.assertNotIn("Physical grounding:", prompt)

    def test_v1_adds_visible_morphology_cards(self) -> None:
        prompt = self.prompt("v1_pheno")
        self.assertIn("Rules:", prompt)
        self.assertIn("Brightness rises gradually", prompt)
        self.assertNotIn("Physical grounding:", prompt)

    def test_v2_adds_physics(self) -> None:
        prompt = self.prompt("v2_pheno_phys")
        self.assertIn("Physical grounding:", prompt)
        self.assertIn("Relaxed spheroids", prompt)

    def test_v3_has_evidence_and_scoring_passes(self) -> None:
        evidence_prompt = build_evidence_prompt(
            self.tree,
            self.task_id,
            self.option_map,
            prompt_variant="v3_evidence",
        )
        scoring_prompt = build_evidence_scoring_prompt(
            self.tree,
            self.task_id,
            self.option_map,
            "A: smooth profile. B: none. C: none.",
            prompt_variant="v3_evidence",
        )
        self.assertIn("Do not provide a final answer yet.", evidence_prompt)
        self.assertIn("Observed evidence by option:", scoring_prompt)
        self.assertTrue(scoring_prompt.endswith("Final answer:"))

    def test_v4_defaults_to_v2_cards_and_adds_survey_context(self) -> None:
        self.assertEqual(DEFAULT_CONTEXT_BASE, "v2_pheno_phys")
        euclid = self.prompt("v4_context", "euclid")
        cosmic_dawn = self.prompt("v4_context", "cosmic_dawn")
        self.assertIn("Euclid space telescope", euclid)
        self.assertIn("Physical grounding:", euclid)
        self.assertIn("Hyper Suprime-Cam", cosmic_dawn)

    def test_unknown_variant_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self.prompt("not-a-variant")


if __name__ == "__main__":
    unittest.main()
