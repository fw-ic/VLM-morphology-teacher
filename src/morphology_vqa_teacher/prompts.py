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

"""Prompt variants used for Galaxy Zoo option-scoring inference.

Question text and answer labels come from gz_morphology_tree. Exact
option-specific visual and physical context lives in prompt_cards.
"""

from __future__ import annotations

from typing import Mapping

from .gz_morphology_tree import GalaxyZooMorphologyTree
from .prompt_cards import format_option_cards, survey_context


LETTERS = tuple("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
PROMPT_VARIANTS = (
    "v0_baseline",
    "v1_pheno",
    "v2_pheno_phys",
    "v3_evidence",
    "v4_context",
)
CONTEXT_BASE_VARIANTS = ("v1_pheno", "v2_pheno_phys", "v3_evidence")
PROMPT_MODES = ("plain", "oracle_history", "all_questions_plain")
DEFAULT_CONTEXT_BASE = "v2_pheno_phys"


def option_map_for_node(tree: GalaxyZooMorphologyTree, task_id: str) -> dict[str, str]:
    answer_ids = tree.task_answer_ids(task_id)
    if len(answer_ids) > len(LETTERS):
        raise ValueError(f"Too many answers for {task_id}: {len(answer_ids)}")
    return {LETTERS[index]: answer_id for index, answer_id in enumerate(answer_ids)}


def answer_label(tree: GalaxyZooMorphologyTree, task_id: str, answer_id: str) -> str:
    for answer in tree.get_node(task_id).answers:
        if answer.id == answer_id:
            return answer.label
    return answer_id


def _validate_variant(prompt_variant: str, prompt_context_base: str) -> None:
    if prompt_variant not in PROMPT_VARIANTS:
        raise ValueError(f"Unknown prompt variant {prompt_variant!r}; choose from {PROMPT_VARIANTS}")
    if prompt_context_base not in CONTEXT_BASE_VARIANTS:
        raise ValueError(
            f"Unknown V4 context base {prompt_context_base!r}; "
            f"choose from {CONTEXT_BASE_VARIANTS}"
        )


def effective_prompt_variant(
    prompt_variant: str,
    prompt_context_base: str = DEFAULT_CONTEXT_BASE,
) -> str:
    _validate_variant(prompt_variant, prompt_context_base)
    return prompt_context_base if prompt_variant == "v4_context" else prompt_variant


def variant_uses_cards(
    prompt_variant: str,
    prompt_context_base: str = DEFAULT_CONTEXT_BASE,
) -> bool:
    return effective_prompt_variant(prompt_variant, prompt_context_base) != "v0_baseline"


def variant_uses_physics(
    prompt_variant: str,
    prompt_context_base: str = DEFAULT_CONTEXT_BASE,
) -> bool:
    return effective_prompt_variant(prompt_variant, prompt_context_base) in {
        "v2_pheno_phys",
        "v3_evidence",
    }


def variant_uses_evidence(
    prompt_variant: str,
    prompt_context_base: str = DEFAULT_CONTEXT_BASE,
) -> bool:
    return effective_prompt_variant(prompt_variant, prompt_context_base) == "v3_evidence"


def _history_sentence(
    tree: GalaxyZooMorphologyTree,
    task_id: str,
    answer_id: str,
) -> str:
    label = answer_label(tree, task_id, answer_id)
    templates = {
        ("smooth-or-featured", "smooth"): "The central galaxy is smooth and rounded, with no visible disk features.",
        ("smooth-or-featured", "featured-or-disk"): "The central galaxy has visible features or a disk.",
        ("smooth-or-featured", "problem"): "The subject is likely a star, artifact, or bad zoom rather than a clean galaxy.",
        ("how-rounded", "round"): "The smooth galaxy is round.",
        ("how-rounded", "in-between"): "The smooth galaxy has intermediate roundness.",
        ("how-rounded", "cigar-shaped"): "The smooth galaxy is cigar-shaped or elongated.",
        ("disk-edge-on", "yes"): "The galaxy is a disk viewed edge-on.",
        ("disk-edge-on", "no"): "The galaxy is not viewed edge-on.",
        ("has-spiral-arms", "yes"): "The galaxy has visible spiral arms.",
        ("has-spiral-arms", "no"): "The galaxy does not have visible spiral arms.",
        ("bar", "strong"): "The galaxy has a strong bar through its centre.",
        ("bar", "weak"): "The galaxy has a weak bar through its centre.",
        ("bar", "no"): "The galaxy does not have a bar through its centre.",
        ("bulge-size", "dominant"): "The galaxy has a dominant central bulge.",
        ("bulge-size", "large"): "The galaxy has a large central bulge.",
        ("bulge-size", "moderate"): "The galaxy has a moderate central bulge.",
        ("bulge-size", "small"): "The galaxy has a small central bulge.",
        ("bulge-size", "none"): "The galaxy has no visible central bulge.",
        ("merging", "none"): "The galaxy is not visibly merging or disturbed.",
        ("merging", "minor-disturbance"): "The galaxy shows minor disturbance.",
        ("merging", "major-disturbance"): "The galaxy shows major disturbance.",
        ("merging", "merger"): "The galaxy appears to be in an ongoing merger.",
        ("clumps", "yes"): "The galaxy has visible clumps.",
        ("clumps", "no"): "The galaxy does not have visible clumps.",
    }
    return templates.get((task_id, answer_id), f"For {task_id}, the previous answer is {label}.")


def format_history_facts(
    tree: GalaxyZooMorphologyTree,
    history: Mapping[str, str] | None,
) -> str:
    if not history:
        return ""
    return "\n".join(
        f"- {_history_sentence(tree, task_id, answer_id)}"
        for task_id, answer_id in history.items()
    )


def format_options(
    tree: GalaxyZooMorphologyTree,
    task_id: str,
    option_map: Mapping[str, str],
    *,
    prompt_variant: str,
    prompt_context_base: str = DEFAULT_CONTEXT_BASE,
) -> str:
    if variant_uses_cards(prompt_variant, prompt_context_base):
        return format_option_cards(
            tree,
            task_id,
            option_map,
            include_physics=variant_uses_physics(prompt_variant, prompt_context_base),
        )
    return "\n".join(
        f"{letter}. {answer_label(tree, task_id, answer_id)}"
        for letter, answer_id in option_map.items()
    )


def build_option_prompt(
    tree: GalaxyZooMorphologyTree,
    task_id: str,
    option_map: Mapping[str, str],
    *,
    history: Mapping[str, str] | None = None,
    prompt_variant: str = "v0_baseline",
    prompt_context_base: str = DEFAULT_CONTEXT_BASE,
    dataset: object = None,
) -> str:
    """Build the single-letter scoring prompt for one morphology-tree node."""
    _validate_variant(prompt_variant, prompt_context_base)
    parts = [
        "You are a galaxy morphology expert.",
        "Choose the best Galaxy Zoo answer using only visible morphology in the image.",
    ]
    if variant_uses_cards(prompt_variant, prompt_context_base):
        parts.append(
            "Rules:\n"
            "- Judge only what is visible in this image; do not infer the intrinsic galaxy type beyond visible evidence.\n"
            "- The galaxy of interest is the one at the image center.\n"
            "- If fine structure cannot be resolved, treat the galaxy as smooth or featureless."
        )
    if prompt_variant == "v4_context":
        context = survey_context(dataset)
        if context:
            parts.append(context)

    history_text = format_history_facts(tree, history)
    if history_text:
        parts.append("Known previous answers in the decision tree:\n" + history_text)

    parts.append(f"Question: {tree.get_node(task_id).question}")
    parts.append(
        "Options:\n"
        + format_options(
            tree,
            task_id,
            option_map,
            prompt_variant=prompt_variant,
            prompt_context_base=prompt_context_base,
        )
    )
    parts.append("Return only the single option letter, with no explanation.")
    return "\n\n".join(parts)


def _without_answer_instruction(prompt: str) -> str:
    instruction = "Return only the single option letter, with no explanation."
    return prompt.removesuffix(instruction).rstrip()


def build_evidence_prompt(
    tree: GalaxyZooMorphologyTree,
    task_id: str,
    option_map: Mapping[str, str],
    *,
    history: Mapping[str, str] | None = None,
    prompt_variant: str = "v3_evidence",
    prompt_context_base: str = DEFAULT_CONTEXT_BASE,
    dataset: object = None,
) -> str:
    """Build V3's first-pass image-evidence prompt."""
    if not variant_uses_evidence(prompt_variant, prompt_context_base):
        raise ValueError("Evidence generation is only defined for an evidence-based variant")
    base = _without_answer_instruction(
        build_option_prompt(
            tree,
            task_id,
            option_map,
            history=history,
            prompt_variant=prompt_variant,
            prompt_context_base=prompt_context_base,
            dataset=dataset,
        )
    )
    letters = ", ".join(option_map)
    return "\n\n".join(
        [
            base,
            (
                "Before choosing, write concise visual evidence for each option letter "
                f"({letters}). Use 'none' when an option has no visible support. "
                "Do not provide a final answer yet."
            ),
        ]
    )


def build_evidence_scoring_prompt(
    tree: GalaxyZooMorphologyTree,
    task_id: str,
    option_map: Mapping[str, str],
    evidence: str,
    *,
    history: Mapping[str, str] | None = None,
    prompt_variant: str = "v3_evidence",
    prompt_context_base: str = DEFAULT_CONTEXT_BASE,
    dataset: object = None,
) -> str:
    """Build V3's second-pass option-scoring prompt."""
    if not variant_uses_evidence(prompt_variant, prompt_context_base):
        raise ValueError("Evidence scoring is only defined for an evidence-based variant")
    base = _without_answer_instruction(
        build_option_prompt(
            tree,
            task_id,
            option_map,
            history=history,
            prompt_variant=prompt_variant,
            prompt_context_base=prompt_context_base,
            dataset=dataset,
        )
    )
    return "\n\n".join(
        [
            base,
            "Observed evidence by option:\n" + evidence.strip(),
            "Considering the evidence, return only the single option letter.\nFinal answer:",
        ]
    )
