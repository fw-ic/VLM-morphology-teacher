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

"""Rebuild VQA train/test parquet datasets from official-data pools and saved IDs."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.prepare_gz_vqa_full_split import cache_euclid_images_fast  # noqa: E402
from scripts.prepare_gz_vqa_zero_shot import assign_image_paths, cache_cosmic_dawn_images  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--processed-root",
        type=Path,
        default=ROOT / "artifacts" / "processed" / "vqa_zero_shot",
        help="Directory containing cd_full_20260606.parquet and euclid_full_part*_20260606.parquet.",
    )
    parser.add_argument(
        "--id-root",
        type=Path,
        default=ROOT / "repro" / "dataset_setup" / "ids",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=ROOT / "artifacts" / "processed",
    )
    parser.add_argument(
        "--image-cache",
        type=Path,
        default=ROOT / "artifacts" / "processed" / "vqa_zero_shot" / "images",
    )
    parser.add_argument("--cache-images", action="store_true", help="Extract only selected images from official archives.")
    parser.add_argument("--force-images", action="store_true")
    parser.add_argument(
        "--surveys",
        default="cosmic_dawn,euclid",
        help="Comma-separated surveys to rebuild (e.g. 'cosmic_dawn' to skip Euclid pools).",
    )
    parser.add_argument("--skip-euclid-cdsize", action="store_true")
    parser.add_argument("--skip-treebal", action="store_true")
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--allow-missing", action="store_true")
    parser.add_argument(
        "--report",
        type=Path,
        default=ROOT / "outputs" / "dataset_setup" / "rebuild_report.json",
    )
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_parquet_atomic(df: pd.DataFrame, path: Path) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    df.to_parquet(tmp, index=False)
    tmp.replace(path)
    return {
        "path": str(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path),
        "rows": int(len(df)),
        "sha256": sha256_file(path),
        "size_bytes": int(path.stat().st_size),
    }


def read_ids(path: Path) -> pd.DataFrame:
    ids = pd.read_csv(path, dtype={"dataset": str, "object_id": str})
    required = {"dataset", "object_id", "row_order"}
    missing = required - set(ids.columns)
    if missing:
        raise KeyError(f"{path} missing required columns: {sorted(missing)}")
    return ids.sort_values("row_order", kind="stable").reset_index(drop=True)


def prepare_index(df: pd.DataFrame) -> pd.DataFrame:
    required = {"dataset", "object_id"}
    missing = required - set(df.columns)
    if missing:
        raise KeyError(f"Source frame missing required columns: {sorted(missing)}")
    out = df.copy()
    out["_dataset_key"] = out["dataset"].astype(str)
    out["_object_id_key"] = out["object_id"].astype(str)
    duplicated = out.duplicated(["_dataset_key", "_object_id_key"])
    if duplicated.any():
        examples = out.loc[duplicated, ["_dataset_key", "_object_id_key"]].head(5).to_dict("records")
        raise ValueError(f"Duplicate source IDs, examples: {examples}")
    return out.set_index(["_dataset_key", "_object_id_key"], drop=False)


def filter_by_ids(source: pd.DataFrame, ids: pd.DataFrame, label: str, allow_missing: bool) -> pd.DataFrame:
    indexed = prepare_index(source)
    keys = list(zip(ids["dataset"].astype(str), ids["object_id"].astype(str)))
    available = set(indexed.index)
    missing = [key for key in keys if key not in available]
    if missing and not allow_missing:
        preview = ", ".join(f"{dataset}:{object_id}" for dataset, object_id in missing[:5])
        raise KeyError(f"{label}: {len(missing)} IDs missing from source pool, e.g. {preview}")
    keys = [key for key in keys if key in available]
    selected = indexed.loc[keys].reset_index(drop=True)
    return selected.drop(columns=["_dataset_key", "_object_id_key"])


def load_cd_full(processed_root: Path) -> pd.DataFrame:
    path = processed_root / "cd_full_20260606.parquet"
    if not path.exists():
        raise FileNotFoundError(path)
    return pd.read_parquet(path)


def load_euclid_full(processed_root: Path) -> pd.DataFrame:
    paths = sorted(processed_root.glob("euclid_full_part*_20260606.parquet"))
    if not paths:
        raise FileNotFoundError(f"No euclid_full_part*_20260606.parquet files under {processed_root}")
    return pd.concat([pd.read_parquet(path) for path in paths], ignore_index=True, sort=False)


def maybe_cache_and_assign_images(
    df: pd.DataFrame,
    image_cache: Path,
    cache_images: bool,
    force_images: bool,
) -> pd.DataFrame:
    if cache_images:
        cd = df[df["dataset"].astype(str) == "cosmic_dawn"].copy()
        euclid = df[df["dataset"].astype(str) == "euclid"].copy()
        if len(cd):
            cache_cosmic_dawn_images(cd, image_cache, force_images)
        if len(euclid):
            cache_euclid_images_fast(euclid, image_cache, force_images)
    return assign_image_paths(df, image_cache)


def main() -> int:
    args = parse_args()
    report: dict[str, Any] = {
        "processed_root": str(args.processed_root),
        "id_root": str(args.id_root),
        "outputs": {},
    }

    surveys = {s.strip() for s in args.surveys.split(",") if s.strip()}
    want_cd = "cosmic_dawn" in surveys
    want_euclid = "euclid" in surveys

    cd_full = None
    euclid_full = None
    euclid_cdsize = None

    if want_cd and (not args.skip_treebal or not args.skip_train):
        cd_full = load_cd_full(args.processed_root)
        if not args.skip_train:
            # cd_full is the entire label-free distillation train pool for
            # Cosmic Dawn (there is no CD-size-matched subset step the way
            # Euclid has `euclid_q1_random_cdsize`), so cache/assign images for
            # every row here -- otherwise only the tree-balanced test set and
            # the small finetune-budget rows end up with cached images, and
            # distillation hits FileNotFoundError partway through the pool.
            cd_full = maybe_cache_and_assign_images(
                cd_full, args.image_cache, args.cache_images, args.force_images
            )
    if want_euclid and (not args.skip_euclid_cdsize or not args.skip_treebal):
        euclid_full = load_euclid_full(args.processed_root)

    if want_euclid and not args.skip_euclid_cdsize:
        ids = read_ids(args.id_root / "euclid_q1_random_cdsize_20260609_ids.csv")
        euclid_cdsize = filter_by_ids(euclid_full, ids, "euclid_q1_random_cdsize", args.allow_missing)
        euclid_cdsize = maybe_cache_and_assign_images(
            euclid_cdsize, args.image_cache, args.cache_images, args.force_images
        )
        report["outputs"]["euclid_q1_random_cdsize"] = write_parquet_atomic(
            euclid_cdsize,
            args.output_root / "vqa_zero_shot" / "euclid_q1_random_cdsize_20260609.parquet",
        )

    if not args.skip_treebal:
        ids = read_ids(args.id_root / "treebal_testset_ids_20260701.csv")
        if hasattr(ids, "columns") and "dataset" in ids.columns:
            ids = ids[ids["dataset"].isin(surveys)].reset_index(drop=True)
        pools = [p for p in (cd_full, euclid_full) if p is not None]
        source = pd.concat(pools, ignore_index=True, sort=False)
        treebal = filter_by_ids(source, ids, "treebal_testset", args.allow_missing)
        treebal = maybe_cache_and_assign_images(treebal, args.image_cache, args.cache_images, args.force_images)
        report["outputs"]["treebal_testset"] = write_parquet_atomic(
            treebal,
            args.output_root / "vqa_zero_shot" / "cd_euclid_tree_balanced_t64_max2048.parquet",
        )

    if not args.skip_train:
        train_ids = pd.read_csv(
            args.id_root / "finetune_train_ids_20260624.csv",
            dtype={"dataset": str, "selection": str, "object_id": str},
        )
        required = {"dataset", "selection", "budget", "seed", "row_order", "object_id"}
        missing = required - set(train_ids.columns)
        if missing:
            raise KeyError(f"finetune_train_ids missing columns: {sorted(missing)}")
        train_ids = train_ids[train_ids["dataset"].isin(surveys)]
        sources = {}
        if want_cd:
            sources["cosmic_dawn"] = cd_full
        if want_euclid:
            if euclid_cdsize is None:
                cdsize_path = args.output_root / "vqa_zero_shot" / "euclid_q1_random_cdsize_20260609.parquet"
                euclid_cdsize = pd.read_parquet(cdsize_path) if cdsize_path.exists() else euclid_full
            sources["euclid"] = euclid_cdsize
        report["outputs"]["finetune_train"] = {}
        group_cols = ["dataset", "selection", "budget", "seed"]
        for (dataset, selection, budget, seed), ids in train_ids.groupby(group_cols, sort=True):
            if str(dataset) not in sources:
                continue
            ids = ids.sort_values("row_order", kind="stable").reset_index(drop=True)
            train = filter_by_ids(sources[str(dataset)], ids, f"train:{dataset}:{selection}", args.allow_missing)
            train = maybe_cache_and_assign_images(train, args.image_cache, args.cache_images, args.force_images)
            name = f"{dataset}_B{int(budget)}_seed{int(seed)}_{selection}.parquet"
            summary = write_parquet_atomic(
                train,
                args.output_root / "qwen_finetune_ablation_20260624" / name,
            )
            report["outputs"]["finetune_train"][name] = summary

    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
