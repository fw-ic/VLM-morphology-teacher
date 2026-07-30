# Copyright (c) 2026 Futurewei Technologies, Inc.
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License. See LICENSE in the project root for
# license information.

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd

from src.morphology_vqa_teacher import store as store_mod
from src.morphology_vqa_teacher.store import merge_treebal_supplement

SURVEY = "euclid"


class MergeTreebalSupplementTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.treebal_path = root / "treebal.parquet"
        self.supplement_path = root / "supplement.parquet"
        pd.DataFrame(
            {"dataset": [SURVEY] * 3, "object_id": ["a", "b", "c"]}
        ).to_parquet(self.treebal_path)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _patched(self):
        return mock.patch.dict(
            store_mod.TESTSETS, {"tree_balanced": self.treebal_path}
        ), mock.patch.dict(
            store_mod.TREEBAL_SUPPLEMENT, {SURVEY: self.supplement_path}
        )

    def test_noop_when_no_gap(self) -> None:
        df = pd.DataFrame({"object_id": ["a", "b", "c"], "dataset": [SURVEY] * 3, "x": [1, 2, 3]})
        p1, p2 = self._patched()
        with p1, p2:
            out, info = merge_treebal_supplement(df, SURVEY)
        self.assertFalse(info["supplement_used"])
        self.assertEqual(len(out), 3)

    def test_fills_missing_rows_with_column_and_dtype_alignment(self) -> None:
        df = pd.DataFrame({"object_id": ["a"], "dataset": [SURVEY], "x": [1]})
        self.supplement_path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(
            {
                "object_id": ["b", "c"],
                "dataset": [SURVEY, SURVEY],
                "x": [2.0, 3.0],  # dtype differs from primary's int64 `x`
                "extra_col_not_in_primary": ["ignored", "ignored"],
            }
        ).to_parquet(self.supplement_path)
        p1, p2 = self._patched()
        with p1, p2:
            out, info = merge_treebal_supplement(df, SURVEY)
        self.assertTrue(info["supplement_used"])
        self.assertEqual(info["rows_added"], 2)
        self.assertEqual(sorted(out["object_id"]), ["a", "b", "c"])
        self.assertEqual(list(out.columns), ["object_id", "dataset", "x"])
        self.assertEqual(str(out["x"].dtype), "int64")

    def test_raises_if_gap_absent_from_supplement_too(self) -> None:
        df = pd.DataFrame({"object_id": ["a"], "dataset": [SURVEY], "x": [1]})
        pd.DataFrame({"object_id": ["b"], "dataset": [SURVEY], "x": [2]}).to_parquet(
            self.supplement_path
        )
        p1, p2 = self._patched()
        with p1, p2:
            with self.assertRaises(ValueError):
                merge_treebal_supplement(df, SURVEY)

    def test_noop_with_multiple_models(self) -> None:
        df = pd.DataFrame({"object_id": ["a"], "dataset": [SURVEY], "x": [1]})
        pd.DataFrame({"object_id": ["b", "c"], "dataset": [SURVEY, SURVEY], "x": [2, 3]}).to_parquet(
            self.supplement_path
        )
        p1, p2 = self._patched()
        with p1, p2, mock.patch.object(store_mod, "MODELS", ["qwen35_9b", "internvl35_8b_flash"]):
            out, info = merge_treebal_supplement(df, SURVEY)
        self.assertFalse(info["supplement_used"])
        self.assertEqual(len(out), 1)


if __name__ == "__main__":
    unittest.main()
