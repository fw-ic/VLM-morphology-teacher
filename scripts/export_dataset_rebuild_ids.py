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

"""Export small ID manifests used to rebuild paper train/test datasets."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
TRAIN_RE = re.compile(
    r"(?P<dataset>cosmic_dawn|euclid)_B(?P<budget>\d+)_seed(?P<seed>\d+)_(?P<selection>.+)\.parquet$"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--treebal-parquet",
        type=Path,
        default=ROOT
        / "artifacts"
        / "processed"
        / "vqa_zero_shot"
        / "cd_euclid_tree_balanced_t64_max2048.parquet",
    )
    parser.add_argument(
        "--euclid-cdsize-parquet",
        type=Path,
        default=ROOT
        / "artifacts"
        / "processed"
        / "vqa_zero_shot"
        / "euclid_q1_random_cdsize_20260609.parquet",
    )
    parser.add_argument(
        "--train-root",
        type=Path,
        default=ROOT / "artifacts" / "processed" / "qwen_finetune_ablation_20260624",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "repro" / "dataset_setup" / "ids",
    )
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_ids(path: Path, rows: list[dict[str, Any]]) -> dict[str, Any]:
    frame = pd.DataFrame(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    return {
        "path": str(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path),
        "rows": int(len(frame)),
        "sha256": sha256_file(path),
        "size_bytes": int(path.stat().st_size),
    }


def portable_source(path: Path, default_relative: str) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return default_relative


def simple_id_rows(df: pd.DataFrame) -> list[dict[str, Any]]:
    required = {"dataset", "object_id"}
    missing = required - set(df.columns)
    if missing:
        raise KeyError(f"Missing required columns: {sorted(missing)}")
    return [
        {
            "row_order": int(row_order),
            "dataset": str(row["dataset"]),
            "object_id": str(row["object_id"]),
        }
        for row_order, (_, row) in enumerate(df.iterrows())
    ]


def train_rows(train_root: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in sorted(train_root.glob("*.parquet")):
        match = TRAIN_RE.match(path.name)
        if not match:
            continue
        meta = match.groupdict()
        df = pd.read_parquet(path, columns=["dataset", "object_id"])
        for row_order, (_, row) in enumerate(df.iterrows()):
            rows.append(
                {
                    "row_order": int(row_order),
                    "dataset": str(meta["dataset"]),
                    "selection": str(meta["selection"]),
                    "budget": int(meta["budget"]),
                    "seed": int(meta["seed"]),
                    "object_id": str(row["object_id"]),
                }
            )
    if not rows:
        raise FileNotFoundError(f"No train parquets matching {TRAIN_RE.pattern} under {train_root}")
    return rows


def main() -> int:
    args = parse_args()
    manifest = {
        "description": "Small ID manifests for rebuilding paper train and tree-balanced test datasets from official Galaxy Zoo CD/Euclid data.",
        "outputs": {},
        "sources": {
            "treebal_parquet": portable_source(
                args.treebal_parquet,
                "artifacts/processed/vqa_zero_shot/cd_euclid_tree_balanced_t64_max2048.parquet",
            ),
            "euclid_cdsize_parquet": portable_source(
                args.euclid_cdsize_parquet,
                "artifacts/processed/vqa_zero_shot/euclid_q1_random_cdsize_20260609.parquet",
            ),
            "train_root": portable_source(
                args.train_root,
                "artifacts/processed/qwen_finetune_ablation_20260624",
            ),
        },
    }

    treebal = pd.read_parquet(args.treebal_parquet, columns=["dataset", "object_id"])
    manifest["outputs"]["treebal_testset_ids"] = write_ids(
        args.output_dir / "treebal_testset_ids_20260701.csv",
        simple_id_rows(treebal),
    )

    euclid_cdsize = pd.read_parquet(args.euclid_cdsize_parquet, columns=["dataset", "object_id"])
    manifest["outputs"]["euclid_q1_random_cdsize_ids"] = write_ids(
        args.output_dir / "euclid_q1_random_cdsize_20260609_ids.csv",
        simple_id_rows(euclid_cdsize),
    )

    manifest["outputs"]["finetune_train_ids"] = write_ids(
        args.output_dir / "finetune_train_ids_20260624.csv",
        train_rows(args.train_root),
    )

    manifest_path = args.output_dir / "ids_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
