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
from typing import Dict, List, Mapping, Sequence, Tuple


@dataclass(frozen=True)
class AnswerSpec:
    id: str
    label: str
    column_stem: str
    aliases: Tuple[str, ...] = ()


@dataclass(frozen=True)
class TaskNode:
    id: str
    key: str
    question: str
    answers: Tuple[AnswerSpec, ...]


class GalaxyZoo2Tree:
    """Hard-coded Galaxy Zoo 2 question tree with deterministic traversal rules."""

    def __init__(self) -> None:
        self.nodes: Dict[str, TaskNode] = {
            "t01": TaskNode(
                id="t01",
                key="smooth_or_features",
                question="Is the galaxy smooth and rounded, with no sign of a disk?",
                answers=(
                    AnswerSpec(
                        id="smooth",
                        label="Smooth",
                        column_stem="t01_smooth_or_features_a01_smooth",
                        aliases=("smooth", "rounded", "elliptical"),
                    ),
                    AnswerSpec(
                        id="features_or_disk",
                        label="Features or disk",
                        column_stem="t01_smooth_or_features_a02_features_or_disk",
                        aliases=("disk", "features", "spiral", "feature"),
                    ),
                    AnswerSpec(
                        id="star_or_artifact",
                        label="Star or artifact",
                        column_stem="t01_smooth_or_features_a03_star_or_artifact",
                        aliases=("star", "artifact", "invalid", "not a galaxy"),
                    ),
                ),
            ),
            "t02": TaskNode(
                id="t02",
                key="edge_on",
                question="Could this be a disk viewed edge-on?",
                answers=(
                    AnswerSpec(
                        id="yes",
                        label="Yes",
                        column_stem="t02_edgeon_a04_yes",
                        aliases=("yes", "edge-on", "edge on"),
                    ),
                    AnswerSpec(
                        id="no",
                        label="No",
                        column_stem="t02_edgeon_a05_no",
                        aliases=("no", "not edge-on", "face-on", "face on"),
                    ),
                ),
            ),
            "t03": TaskNode(
                id="t03",
                key="bar",
                question="Is there a bar feature through the center of the galaxy?",
                answers=(
                    AnswerSpec(
                        id="bar",
                        label="Bar",
                        column_stem="t03_bar_a06_bar",
                        aliases=("bar", "barred"),
                    ),
                    AnswerSpec(
                        id="no_bar",
                        label="No bar",
                        column_stem="t03_bar_a07_no_bar",
                        aliases=("no bar", "unbarred", "none"),
                    ),
                ),
            ),
            "t04": TaskNode(
                id="t04",
                key="spiral",
                question="Are there any signs of spiral arm structure?",
                answers=(
                    AnswerSpec(
                        id="spiral",
                        label="Spiral",
                        column_stem="t04_spiral_a08_spiral",
                        aliases=("spiral", "arms", "arm"),
                    ),
                    AnswerSpec(
                        id="no_spiral",
                        label="No spiral",
                        column_stem="t04_spiral_a09_no_spiral",
                        aliases=("no spiral", "none", "not spiral"),
                    ),
                ),
            ),
            "t05": TaskNode(
                id="t05",
                key="bulge_prominence",
                question="How prominent is the central bulge compared with the rest of the galaxy?",
                answers=(
                    AnswerSpec(
                        id="no_bulge",
                        label="No bulge",
                        column_stem="t05_bulge_prominence_a10_no_bulge",
                        aliases=("no bulge", "none"),
                    ),
                    AnswerSpec(
                        id="just_noticeable",
                        label="Just noticeable",
                        column_stem="t05_bulge_prominence_a11_just_noticeable",
                        aliases=("just noticeable", "small"),
                    ),
                    AnswerSpec(
                        id="obvious",
                        label="Obvious",
                        column_stem="t05_bulge_prominence_a12_obvious",
                        aliases=("obvious", "medium"),
                    ),
                    AnswerSpec(
                        id="dominant",
                        label="Dominant",
                        column_stem="t05_bulge_prominence_a13_dominant",
                        aliases=("dominant", "large", "very prominent"),
                    ),
                ),
            ),
            "t06": TaskNode(
                id="t06",
                key="anything_odd",
                question="Is there anything odd or unusual about the galaxy?",
                answers=(
                    AnswerSpec(
                        id="yes",
                        label="Yes",
                        column_stem="t06_odd_a14_yes",
                        aliases=("yes", "odd", "unusual"),
                    ),
                    AnswerSpec(
                        id="no",
                        label="No",
                        column_stem="t06_odd_a15_no",
                        aliases=("no", "normal", "not odd"),
                    ),
                ),
            ),
            "t07": TaskNode(
                id="t07",
                key="rounded",
                question="How rounded is the galaxy?",
                answers=(
                    AnswerSpec(
                        id="completely_round",
                        label="Completely round",
                        column_stem="t07_rounded_a16_completely_round",
                        aliases=("completely round", "round"),
                    ),
                    AnswerSpec(
                        id="in_between",
                        label="In between",
                        column_stem="t07_rounded_a17_in_between",
                        aliases=("in between", "intermediate"),
                    ),
                    AnswerSpec(
                        id="cigar_shaped",
                        label="Cigar-shaped",
                        column_stem="t07_rounded_a18_cigar_shaped",
                        aliases=("cigar", "elongated", "cigar-shaped"),
                    ),
                ),
            ),
            "t08": TaskNode(
                id="t08",
                key="odd_feature",
                question="What is the odd feature that stands out the most?",
                answers=(
                    AnswerSpec(
                        id="ring",
                        label="Ring",
                        column_stem="t08_odd_feature_a19_ring",
                        aliases=("ring",),
                    ),
                    AnswerSpec(
                        id="lens_or_arc",
                        label="Lens or arc",
                        column_stem="t08_odd_feature_a20_lens_or_arc",
                        aliases=("lens", "arc"),
                    ),
                    AnswerSpec(
                        id="disturbed",
                        label="Disturbed",
                        column_stem="t08_odd_feature_a21_disturbed",
                        aliases=("disturbed",),
                    ),
                    AnswerSpec(
                        id="irregular",
                        label="Irregular",
                        column_stem="t08_odd_feature_a22_irregular",
                        aliases=("irregular",),
                    ),
                    AnswerSpec(
                        id="other",
                        label="Other",
                        column_stem="t08_odd_feature_a23_other",
                        aliases=("other",),
                    ),
                    AnswerSpec(
                        id="merger",
                        label="Merger",
                        column_stem="t08_odd_feature_a24_merger",
                        aliases=("merger", "interacting"),
                    ),
                    AnswerSpec(
                        id="dust_lane",
                        label="Dust lane",
                        column_stem="t08_odd_feature_a38_dust_lane",
                        aliases=("dust lane", "dust"),
                    ),
                ),
            ),
            "t09": TaskNode(
                id="t09",
                key="bulge_shape",
                question="What is the shape of the bulge in the edge-on disk?",
                answers=(
                    AnswerSpec(
                        id="rounded",
                        label="Rounded",
                        column_stem="t09_bulge_shape_a25_rounded",
                        aliases=("rounded", "round"),
                    ),
                    AnswerSpec(
                        id="boxy",
                        label="Boxy",
                        column_stem="t09_bulge_shape_a26_boxy",
                        aliases=("boxy",),
                    ),
                    AnswerSpec(
                        id="no_bulge",
                        label="No bulge",
                        column_stem="t09_bulge_shape_a27_no_bulge",
                        aliases=("no bulge", "none"),
                    ),
                ),
            ),
            "t10": TaskNode(
                id="t10",
                key="arms_winding",
                question="How tightly wound are the spiral arms?",
                answers=(
                    AnswerSpec(
                        id="tight",
                        label="Tight",
                        column_stem="t10_arms_winding_a28_tight",
                        aliases=("tight",),
                    ),
                    AnswerSpec(
                        id="medium",
                        label="Medium",
                        column_stem="t10_arms_winding_a29_medium",
                        aliases=("medium", "moderate"),
                    ),
                    AnswerSpec(
                        id="loose",
                        label="Loose",
                        column_stem="t10_arms_winding_a30_loose",
                        aliases=("loose",),
                    ),
                ),
            ),
            "t11": TaskNode(
                id="t11",
                key="arms_number",
                question="How many spiral arms are visible?",
                answers=(
                    AnswerSpec(
                        id="1",
                        label="1",
                        column_stem="t11_arms_number_a31_1",
                        aliases=("1", "one"),
                    ),
                    AnswerSpec(
                        id="2",
                        label="2",
                        column_stem="t11_arms_number_a32_2",
                        aliases=("2", "two"),
                    ),
                    AnswerSpec(
                        id="3",
                        label="3",
                        column_stem="t11_arms_number_a33_3",
                        aliases=("3", "three"),
                    ),
                    AnswerSpec(
                        id="4",
                        label="4",
                        column_stem="t11_arms_number_a34_4",
                        aliases=("4", "four"),
                    ),
                    AnswerSpec(
                        id="more_than_4",
                        label="More than 4",
                        column_stem="t11_arms_number_a36_more_than_4",
                        aliases=("more than 4", "5+", "many"),
                    ),
                    AnswerSpec(
                        id="cant_tell",
                        label="Can't tell",
                        column_stem="t11_arms_number_a37_cant_tell",
                        aliases=("cant tell", "can't tell", "unclear"),
                    ),
                ),
            ),
        }

    @property
    def root(self) -> str:
        return "t01"

    def all_tasks(self) -> List[str]:
        return list(self.nodes.keys())

    def get_node(self, task_id: str) -> TaskNode:
        return self.nodes[task_id]

    def task_answer_ids(self, task_id: str) -> List[str]:
        return [ans.id for ans in self.nodes[task_id].answers]

    def _ready_for_t06(self, state: Mapping[str, str]) -> bool:
        t01 = state.get("t01")
        if t01 == "smooth":
            return "t07" in state
        if t01 == "features_or_disk":
            if "t02" not in state:
                return False
            if state["t02"] == "yes":
                return "t09" in state
            if state["t02"] == "no":
                base_required = {"t03", "t04", "t05"}
                if not base_required.issubset(state.keys()):
                    return False
                if state.get("t04") == "spiral":
                    return {"t10", "t11"}.issubset(state.keys())
                return True
        return False

    def valid_next_questions(self, state: Mapping[str, str]) -> List[str]:
        """Return valid next tasks for the current partial state in deterministic order."""
        if "t01" not in state:
            return ["t01"]

        t01 = state.get("t01")
        if t01 == "star_or_artifact":
            return []

        eligible: List[str] = []

        if t01 == "smooth":
            eligible.append("t07")

        if t01 == "features_or_disk":
            eligible.append("t02")
            t02 = state.get("t02")
            if t02 == "yes":
                eligible.append("t09")
            elif t02 == "no":
                eligible.extend(["t03", "t04", "t05"])
                if state.get("t04") == "spiral":
                    eligible.extend(["t10", "t11"])

        if self._ready_for_t06(state):
            eligible.append("t06")

        if state.get("t06") == "yes":
            eligible.append("t08")

        return [task_id for task_id in eligible if task_id not in state]

    def deterministic_path_from_answers(self, hard_answers: Mapping[str, str]) -> List[Tuple[str, str]]:
        """Generate traversal path using deterministic node order and provided hard answers."""
        state: Dict[str, str] = {}
        path: List[Tuple[str, str]] = []

        while True:
            next_tasks = self.valid_next_questions(state)
            if not next_tasks:
                break

            task_id = next_tasks[0]
            answer_id = hard_answers.get(task_id)
            if answer_id is None:
                break

            if answer_id not in self.task_answer_ids(task_id):
                break

            state[task_id] = answer_id
            path.append((task_id, answer_id))

        return path

    def state_signature(self, state: Mapping[str, str]) -> str:
        path = self.deterministic_path_from_answers(state)
        return "/".join(f"{task}:{answer}" for task, answer in path)


def vote_column(task_id: str, answer_id: str) -> str:
    return f"vote__{task_id}__{answer_id}"


def count_column(task_id: str, answer_id: str) -> str:
    return f"count__{task_id}__{answer_id}"


def hard_label_column(task_id: str) -> str:
    return f"hard__{task_id}"


def all_vote_columns(tree: GalaxyZoo2Tree) -> List[str]:
    cols: List[str] = []
    for task_id in tree.all_tasks():
        for answer_id in tree.task_answer_ids(task_id):
            cols.append(vote_column(task_id, answer_id))
    return cols
