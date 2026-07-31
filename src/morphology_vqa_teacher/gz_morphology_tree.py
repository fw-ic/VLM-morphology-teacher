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

from dataclasses import dataclass
from typing import Dict, List, Mapping, Tuple

from .gz2_tree import AnswerSpec, TaskNode


@dataclass(frozen=True)
class DatasetColumnSpec:
    fraction_suffix: str
    count_suffix: str | None = None
    total_votes_suffix: str | None = None


class GalaxyZooMorphologyTree:
    """Galaxy Zoo-style morphology tree shared by Euclid Q1 and Cosmic Dawn."""

    def __init__(self, include_extra_questions: bool = True) -> None:
        self.include_extra_questions = include_extra_questions
        self.nodes: Dict[str, TaskNode] = {
            "smooth-or-featured": TaskNode(
                id="smooth-or-featured",
                key="smooth_or_featured",
                question="Is the central galaxy simply smooth and rounded, with no sign of a disk?",
                answers=(
                    AnswerSpec("smooth", "Smooth", "smooth", ("smooth", "rounded", "elliptical")),
                    AnswerSpec("featured-or-disk", "Features or disk", "featured-or-disk", ("features", "feature", "disk", "spiral")),
                    AnswerSpec("problem", "Star, artifact, or bad zoom", "problem", ("problem", "star", "artifact", "bad zoom", "not a galaxy")),
                ),
            ),
            "how-rounded": TaskNode(
                id="how-rounded",
                key="how_rounded",
                question="How rounded is the smooth galaxy?",
                answers=(
                    AnswerSpec("round", "Round", "round", ("round", "completely round")),
                    AnswerSpec("in-between", "In between", "in-between", ("in between", "intermediate")),
                    AnswerSpec("cigar-shaped", "Cigar-shaped", "cigar-shaped", ("cigar", "elongated")),
                ),
            ),
            "disk-edge-on": TaskNode(
                id="disk-edge-on",
                key="disk_edge_on",
                question="Could this be a disk viewed edge-on?",
                answers=(
                    AnswerSpec("yes", "Yes", "yes", ("edge-on", "edge on")),
                    AnswerSpec("no", "No", "no", ("not edge-on", "face-on", "face on")),
                ),
            ),
            "edge-on-bulge": TaskNode(
                id="edge-on-bulge",
                key="edge_on_bulge",
                question="Does the edge-on galaxy have a bulge at its centre? If so, what shape?",
                answers=(
                    AnswerSpec("rounded", "Rounded", "rounded", ("round",)),
                    AnswerSpec("boxy", "Boxy", "boxy", ()),
                    AnswerSpec("none", "No bulge", "none", ("no bulge", "without bulge")),
                ),
            ),
            "has-spiral-arms": TaskNode(
                id="has-spiral-arms",
                key="has_spiral_arms",
                question="Is there any sign of a spiral arm pattern?",
                answers=(
                    AnswerSpec("yes", "Yes", "yes", ("spiral", "arms", "arm pattern")),
                    AnswerSpec("no", "No", "no", ("no spiral", "no arms")),
                ),
            ),
            "bar": TaskNode(
                id="bar",
                key="bar",
                question="Is there a bar feature through the centre of the galaxy?",
                answers=(
                    AnswerSpec("strong", "Strong bar", "strong", ("strong bar", "barred")),
                    AnswerSpec("weak", "Weak bar", "weak", ("weak bar",)),
                    AnswerSpec("no", "No bar", "no", ("unbarred", "none")),
                ),
            ),
            "bulge-size": TaskNode(
                id="bulge-size",
                key="bulge_size",
                question="How prominent is the central bulge, compared with the rest of the galaxy?",
                answers=(
                    AnswerSpec("dominant", "Dominant", "dominant", ("very large",)),
                    AnswerSpec("large", "Large", "large", ()),
                    AnswerSpec("moderate", "Moderate", "moderate", ("medium", "obvious")),
                    AnswerSpec("small", "Small", "small", ("just noticeable",)),
                    AnswerSpec("none", "No bulge", "none", ("no bulge",)),
                ),
            ),
            "spiral-winding": TaskNode(
                id="spiral-winding",
                key="spiral_winding",
                question="How tightly wound do the spiral arms appear?",
                answers=(
                    AnswerSpec("tight", "Tight", "tight", ()),
                    AnswerSpec("medium", "Medium", "medium", ("moderate",)),
                    AnswerSpec("loose", "Loose", "loose", ()),
                ),
            ),
            "spiral-arm-count": TaskNode(
                id="spiral-arm-count",
                key="spiral_arm_count",
                question="How many spiral arms are visible?",
                answers=(
                    AnswerSpec("1", "1", "1", ("one",)),
                    AnswerSpec("2", "2", "2", ("two",)),
                    AnswerSpec("3", "3", "3", ("three",)),
                    AnswerSpec("4", "4", "4", ("four",)),
                    AnswerSpec("more-than-4", "More than 4", "more-than-4", ("5", "5+", "many")),
                    AnswerSpec("cant-tell", "Can't tell", "cant-tell", ("can't tell", "unclear", "unknown")),
                ),
            ),
            "problem": TaskNode(
                id="problem",
                key="problem",
                question="What is the main problem with this subject?",
                answers=(
                    AnswerSpec("star", "Star", "star", ("foreground star",)),
                    AnswerSpec("zoom", "Bad zoom", "zoom", ("bad zoom", "too small", "too large")),
                    AnswerSpec("artifact", "Artifact", "artifact", ("image artifact",)),
                ),
            ),
            "artifact": TaskNode(
                id="artifact",
                key="artifact",
                question="What type of artifact is most responsible?",
                answers=(
                    AnswerSpec("satellite", "Satellite trail", "satellite", ("satellite",)),
                    AnswerSpec("scattered", "Scattered light", "scattered", ("scattered light",)),
                    AnswerSpec("diffraction", "Diffraction spike", "diffraction", ("diffraction", "spike")),
                    AnswerSpec("ray", "Cosmic ray", "ray", ("cosmic ray",)),
                    AnswerSpec("saturation", "Saturation", "saturation", ("saturated",)),
                    AnswerSpec("other", "Other artifact", "other", ()),
                    AnswerSpec("ghost", "Ghost", "ghost", ("dichroic ghost",)),
                ),
            ),
            "merging": TaskNode(
                id="merging",
                key="merging",
                question="Is the galaxy merging or disturbed?",
                answers=(
                    AnswerSpec("none", "None", "none", ("no", "not merging")),
                    AnswerSpec("minor-disturbance", "Minor disturbance", "minor-disturbance", ("minor",)),
                    AnswerSpec("major-disturbance", "Major disturbance", "major-disturbance", ("major", "tidal")),
                    AnswerSpec("merger", "Merger", "merger", ("interacting", "ongoing merger")),
                ),
            ),
            "clumps": TaskNode(
                id="clumps",
                key="clumps",
                question="Does the galaxy have visible clumps?",
                answers=(
                    AnswerSpec("yes", "Yes", "yes", ("clumpy", "clumps")),
                    AnswerSpec("no", "No", "no", ("not clumpy", "no clumps")),
                ),
            ),
        }

    def all_tasks(self) -> List[str]:
        base = [
            "smooth-or-featured",
            "how-rounded",
            "disk-edge-on",
            "edge-on-bulge",
            "has-spiral-arms",
            "bar",
            "bulge-size",
            "spiral-winding",
            "spiral-arm-count",
            "problem",
            "artifact",
        ]
        if self.include_extra_questions:
            base.extend(["merging", "clumps"])
        return base

    def get_node(self, task_id: str) -> TaskNode:
        return self.nodes[task_id]

    def task_answer_ids(self, task_id: str) -> List[str]:
        return [answer.id for answer in self.nodes[task_id].answers]

    def _main_branch_done(self, state: Mapping[str, str]) -> bool:
        root = state.get("smooth-or-featured")
        if root == "smooth":
            return "how-rounded" in state
        if root == "problem":
            if "problem" not in state:
                return False
            return state.get("problem") != "artifact" or "artifact" in state
        if root == "featured-or-disk":
            edge = state.get("disk-edge-on")
            if edge is None:
                return False
            if edge == "yes":
                return "edge-on-bulge" in state
            if edge == "no":
                needed = {"has-spiral-arms", "bar", "bulge-size"}
                if not needed.issubset(state):
                    return False
                if state.get("has-spiral-arms") == "yes":
                    return {"spiral-winding", "spiral-arm-count"}.issubset(state)
                return True
        return False

    def valid_next_questions(self, state: Mapping[str, str]) -> List[str]:
        if "smooth-or-featured" not in state:
            return ["smooth-or-featured"]

        root = state.get("smooth-or-featured")
        eligible: List[str] = []

        if root == "smooth":
            eligible.append("how-rounded")
        elif root == "featured-or-disk":
            eligible.append("disk-edge-on")
            edge = state.get("disk-edge-on")
            if edge == "yes":
                eligible.append("edge-on-bulge")
            elif edge == "no":
                eligible.extend(["has-spiral-arms", "bar", "bulge-size"])
                if state.get("has-spiral-arms") == "yes":
                    eligible.extend(["spiral-winding", "spiral-arm-count"])
        elif root == "problem":
            eligible.append("problem")
            if state.get("problem") == "artifact":
                eligible.append("artifact")

        if self.include_extra_questions and root in {"smooth", "featured-or-disk"} and self._main_branch_done(state):
            eligible.extend(["merging", "clumps"])

        return [task_id for task_id in eligible if task_id not in state]

    def deterministic_path_from_answers(self, answers: Mapping[str, str]) -> List[Tuple[str, str]]:
        state: Dict[str, str] = {}
        path: List[Tuple[str, str]] = []
        while True:
            next_tasks = self.valid_next_questions(state)
            if not next_tasks:
                break
            task_id = next_tasks[0]
            answer = answers.get(task_id)
            if answer is None or answer not in self.task_answer_ids(task_id):
                break
            state[task_id] = answer
            path.append((task_id, answer))
        return path

    def state_signature(self, answers: Mapping[str, str]) -> str:
        return "/".join(
            f"{task_id}:{answer}" for task_id, answer in self.deterministic_path_from_answers(answers)
        )


def fraction_column(dataset: str, task_id: str, answer_id: str) -> str:
    if dataset == "cosmic_dawn":
        return f"{task_id}-cd_{answer_id}_fraction"
    if dataset == "euclid":
        return f"{task_id}_{answer_id}_fraction"
    raise ValueError(f"Unsupported dataset: {dataset}")


def count_column(dataset: str, task_id: str, answer_id: str) -> str:
    if dataset == "cosmic_dawn":
        return f"{task_id}-cd_{answer_id}"
    raise ValueError(f"Counts are not available for dataset: {dataset}")


def total_votes_column(dataset: str, task_id: str) -> str:
    if dataset == "cosmic_dawn":
        return f"{task_id}-cd_total-votes"
    raise ValueError(f"Total votes are not available for dataset: {dataset}")


def hard_label_column(task_id: str) -> str:
    return f"hard__{task_id}"


def vote_fraction_column(task_id: str, answer_id: str) -> str:
    return f"vote__{task_id}__{answer_id}"
