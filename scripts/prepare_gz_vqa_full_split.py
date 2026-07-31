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

"""Prepare full CD and split Euclid manifests for option-scored VQA."""

from __future__ import annotations

import argparse
import io
import json
import os
import sys
import tarfile
from pathlib import Path

import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.prepare_gz_vqa_zero_shot import (  # noqa: E402
    EUCLID_DIR,
    assign_image_paths,
    cache_cosmic_dawn_images,
    euclid_member,
    load_cosmic_dawn,
    load_euclid,
    local_euclid_image_path,
)
from src.morphology_vqa_teacher.gz_morphology_tree import GalaxyZooMorphologyTree  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--surveys",
        default="cosmic_dawn,euclid",
        help="Comma-separated surveys to build (e.g. 'cosmic_dawn' to skip Euclid).",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--euclid-num-parts", type=int, default=2)
    parser.add_argument(
        "--cache-euclid-parts",
        type=str,
        default="0",
        help="Comma-separated zero-based Euclid part indexes to cache, or 'all'/'none'.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "artifacts" / "processed" / "vqa_zero_shot",
    )
    parser.add_argument(
        "--image-cache",
        type=Path,
        default=ROOT / "artifacts" / "processed" / "vqa_zero_shot" / "images",
    )
    parser.add_argument("--force-images", action="store_true")
    parser.add_argument("--skip-cd-cache", action="store_true")
    return parser.parse_args()


def parse_cache_parts(value: str, num_parts: int) -> set[int]:
    value = value.strip().lower()
    if value == "all":
        return set(range(num_parts))
    if value in {"", "none"}:
        return set()
    parts = {int(item.strip()) for item in value.split(",") if item.strip()}
    invalid = [part for part in parts if part < 0 or part >= num_parts]
    if invalid:
        raise ValueError(f"Invalid Euclid cache part indexes {invalid}; num_parts={num_parts}")
    return parts


def split_frame(df: pd.DataFrame, num_parts: int) -> list[pd.DataFrame]:
    if num_parts <= 0:
        raise ValueError("--euclid-num-parts must be positive")
    n = len(df)
    parts = []
    for part_idx in range(num_parts):
        start = part_idx * n // num_parts
        end = (part_idx + 1) * n // num_parts
        parts.append(df.iloc[start:end].reset_index(drop=True).copy())
    return parts


def cache_euclid_images_fast(df: pd.DataFrame, image_cache: Path, force: bool = False) -> None:
    needed = {
        euclid_member(row)
        for _, row in df.iterrows()
        if force or not local_euclid_image_path(image_cache, row).exists()
    }
    if not needed:
        return

    with tarfile.open(EUCLID_DIR / "cutouts_jpg_gz_arcsinh_vis_y.tar") as tar:
        member_by_name = {}
        for member in tar.getmembers():
            normalized = member.name[2:] if member.name.startswith("./") else member.name
            if normalized in needed:
                member_by_name[normalized] = member
        missing = sorted(needed - set(member_by_name))
        if missing:
            preview = ", ".join(missing[:5])
            raise FileNotFoundError(f"Missing {len(missing)} Euclid tar members, e.g. {preview}")

        for idx, (_, row) in enumerate(df.iterrows(), start=1):
            out_path = local_euclid_image_path(image_cache, row)
            if out_path.exists() and not force:
                continue
            out_path.parent.mkdir(parents=True, exist_ok=True)
            member = member_by_name[euclid_member(row)]
            fh = tar.extractfile(member)
            if fh is None:
                raise FileNotFoundError(member.name)
            image = Image.open(io.BytesIO(fh.read())).convert("RGB")
            image.save(out_path, quality=95)
            if idx % 5000 == 0:
                print(f"[cache] euclid cached checked={idx}/{len(df)}", flush=True)


def write_manifest(path: Path, df: pd.DataFrame, image_cache: Path) -> dict[str, int]:
    with_paths = assign_image_paths(df, image_cache)
    tmp_path = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with_paths.to_parquet(tmp_path, index=False)
    tmp_path.replace(path)
    image_exists = int(with_paths["image_exists"].sum()) if "image_exists" in with_paths.columns else 0
    return {"rows": int(len(with_paths)), "image_exists": image_exists}


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.image_cache.mkdir(parents=True, exist_ok=True)

    cache_parts = parse_cache_parts(args.cache_euclid_parts, args.euclid_num_parts)
    tree = GalaxyZooMorphologyTree(include_extra_questions=True)
    surveys = {s.strip() for s in args.surveys.split(",") if s.strip()}

    cd_report = cd_summary = None
    if "cosmic_dawn" in surveys:
        print("[load] cosmic_dawn", flush=True)
        cd, cd_report = load_cosmic_dawn(tree, None, args.seed, "random", 64)
        if not args.skip_cd_cache:
            print(f"[cache] cosmic_dawn images: {len(cd)}", flush=True)
            cache_cosmic_dawn_images(cd, args.image_cache, args.force_images)
        cd_path = args.output_dir / "cd_full_20260606.parquet"
        cd_summary = write_manifest(cd_path, cd, args.image_cache)
        print(f"[ok] wrote {cd_path} {cd_summary}", flush=True)

    euclid_report = None
    part_summaries = {}
    if "euclid" in surveys:
        print("[load] euclid", flush=True)
        euclid, euclid_report = load_euclid(tree, None, args.seed + 100, "random", 64)
        euclid_parts = split_frame(euclid, args.euclid_num_parts)
        for part_idx, part in enumerate(euclid_parts):
            if part_idx in cache_parts:
                print(
                    f"[cache] euclid part {part_idx + 1}/{args.euclid_num_parts} images: {len(part)}",
                    flush=True,
                )
                cache_euclid_images_fast(part, args.image_cache, args.force_images)
            path = args.output_dir / f"euclid_full_part{part_idx + 1}_20260606.parquet"
            summary = write_manifest(path, part, args.image_cache)
            part_summaries[f"part{part_idx + 1}"] = summary
            print(f"[ok] wrote {path} {summary}", flush=True)

    report = {
        "seed": args.seed,
        "surveys": sorted(surveys),
        "euclid_num_parts": args.euclid_num_parts,
        "cache_euclid_parts": sorted(cache_parts),
        "cosmic_dawn": {"sampling": cd_report, "manifest": cd_summary},
        "euclid": {"sampling": euclid_report, "parts": part_summaries},
    }
    report_path = args.output_dir / "cd_euclid_full_split_20260606.report.json"
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    print(f"[ok] wrote {report_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
