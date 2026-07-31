#!/usr/bin/env python3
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

"""Create a CD-sized random Euclid Q1 sample for all-question VQA reruns."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.morphology_vqa_teacher.gz_morphology_tree import GalaxyZooMorphologyTree, hard_label_column  # noqa: E402


DEFAULT_OUTPUT = (
    ROOT
    / "artifacts"
    / "processed"
    / "vqa_zero_shot"
    / "euclid_q1_random_cdsize_20260609.parquet"
)
DEFAULT_REPORT = DEFAULT_OUTPUT.with_suffix(".report.json")
EUCLID_PARTS = (
    ROOT / "artifacts" / "processed" / "vqa_zero_shot" / "euclid_full_part1_20260606.parquet",
    ROOT / "artifacts" / "processed" / "vqa_zero_shot" / "euclid_full_part2_20260606.parquet",
)
CD_FULL = ROOT / "artifacts" / "processed" / "vqa_zero_shot" / "cd_full_20260606.parquet"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--target-size", type=int, default=None)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    return parser.parse_args()


def load_existing_images(path: Path) -> pd.DataFrame:
    df = pd.read_parquet(path)
    if "image_exists" in df.columns:
        df = df[df["image_exists"]].copy()
    return df.reset_index(drop=True)


def value_counts_dict(series: pd.Series) -> dict[str, int]:
    counts = series.value_counts(dropna=False).sort_index()
    return {str(key): int(value) for key, value in counts.items()}


def duplicate_count(df: pd.DataFrame, col: str) -> int | None:
    if col not in df.columns:
        return None
    values = df[col].dropna()
    return int(values.duplicated().sum())


def per_question_non_null(df: pd.DataFrame, tree: GalaxyZooMorphologyTree) -> dict[str, int]:
    out: dict[str, int] = {}
    for task_id in tree.all_tasks():
        col = hard_label_column(task_id)
        out[task_id] = int(df[col].notna().sum()) if col in df.columns else 0
    return out


def json_default(value: Any) -> str:
    return str(value)


def main() -> int:
    args = parse_args()
    tree = GalaxyZooMorphologyTree(include_extra_questions=True)

    cd = load_existing_images(CD_FULL)
    target_size = int(args.target_size or len(cd))

    euclid_parts = [load_existing_images(path) for path in EUCLID_PARTS]
    euclid = pd.concat(euclid_parts, ignore_index=True)
    if target_size > len(euclid):
        raise ValueError(f"target_size={target_size} exceeds Euclid rows={len(euclid)}")

    sample = euclid.sample(n=target_size, replace=False, random_state=args.seed).reset_index(drop=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.output.with_name(f".{args.output.name}.tmp")
    sample.to_parquet(tmp, index=False)
    tmp.replace(args.output)

    report = {
        "name": "euclid_q1_random_cdsize_20260609",
        "sampling": "random_without_replacement",
        "seed": args.seed,
        "target_size": target_size,
        "output": str(args.output),
        "source": {
            "cd_full": {
                "path": str(CD_FULL),
                "image_exists_rows": int(len(cd)),
            },
            "euclid_parts": [
                {"path": str(path), "image_exists_rows": int(len(part))}
                for path, part in zip(EUCLID_PARTS, euclid_parts)
            ],
            "euclid_total_image_exists_rows": int(len(euclid)),
        },
        "sample": {
            "rows": int(len(sample)),
            "image_exists_rows": int(sample["image_exists"].sum()) if "image_exists" in sample.columns else None,
            "duplicate_object_id_count": duplicate_count(sample, "object_id"),
            "duplicate_image_path_count": duplicate_count(sample, "image_path"),
            "root_answer_counts": value_counts_dict(sample[hard_label_column("smooth-or-featured")]),
            "per_question_non_null": per_question_non_null(sample, tree),
        },
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, sort_keys=True, default=json_default), encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True, default=json_default))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
