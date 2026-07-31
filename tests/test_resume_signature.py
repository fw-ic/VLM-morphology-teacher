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
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import run_qwen_inference as rqi


class ResumeSignatureTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.input_path = root / "input.parquet"
        self.output_path = root / "out.parquet"
        pd.DataFrame(
            [
                {
                    "object_id": str(i),
                    "dataset": "cosmic_dawn",
                    "image_path": str(root / f"{i}.jpg"),
                    "hard__smooth-or-featured": "featured-or-disk",
                    "hard__disk-edge-on": "yes",
                    "hard__edge-on-bulge": "boxy",
                    "hard__merging": "none",
                    "hard__clumps": "no",
                }
                for i in range(4)
            ]
        ).to_parquet(self.input_path)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _run(self, extra_argv: list[str]) -> int:
        argv = [
            "run_qwen_inference.py",
            "--input", str(self.input_path),
            "--output", str(self.output_path),
            "--dry-run",
        ] + extra_argv
        with mock.patch.object(sys, "argv", argv):
            return rqi.main()

    def test_resume_with_matching_args_succeeds(self) -> None:
        self._run(["--prompt-variant", "v0_baseline"])
        self._run(["--prompt-variant", "v0_baseline"])
        df = pd.read_parquet(self.output_path)
        self.assertEqual(len(df), 4)
        self.assertEqual(set(df["prompt_variant"].unique()), {"v0_baseline"})

    def test_resume_with_mismatched_variant_refuses(self) -> None:
        self._run(["--prompt-variant", "v0_baseline", "--max-samples", "2"])
        with self.assertRaisesRegex(ValueError, "different invocation"):
            self._run(["--prompt-variant", "v2_pheno_phys"])

    def test_force_resume_overrides_mismatch_check(self) -> None:
        self._run(["--prompt-variant", "v0_baseline", "--max-samples", "2"])
        # Should not raise, even though the variant differs.
        self._run(["--prompt-variant", "v2_pheno_phys", "--force-resume"])

    def test_missing_signature_refuses_resume_by_default(self) -> None:
        self._run(["--prompt-variant", "v0_baseline", "--max-samples", "2"])
        rqi.signature_path(self.output_path).unlink()
        with self.assertRaisesRegex(ValueError, "is missing"):
            self._run(["--prompt-variant", "v0_baseline", "--max-samples", "2"])


if __name__ == "__main__":
    unittest.main()
