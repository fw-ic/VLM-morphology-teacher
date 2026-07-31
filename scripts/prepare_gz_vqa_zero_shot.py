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

"""Prepare Euclid Q1 and Cosmic Dawn images/labels for zero-shot VQA."""

from __future__ import annotations

import argparse
import json
import io
import math
import sys
import tarfile
import zipfile
from collections import Counter
from pathlib import Path

import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.morphology_vqa_teacher.gz_morphology_tree import (
    GalaxyZooMorphologyTree,
    fraction_column,
    hard_label_column,
    total_votes_column,
    vote_fraction_column,
)


EUCLID_DIR = ROOT / "artifacts" / "downloads" / "gz_euclid_q1"
CD_DIR = ROOT / "artifacts" / "downloads" / "gz_cosmic_dawn"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=["cosmic_dawn", "euclid"],
        default=["cosmic_dawn", "euclid"],
    )
    parser.add_argument("--max-per-dataset", type=int, default=42)
    parser.add_argument(
        "--sampling",
        choices=["random", "root_balanced", "tree_balanced"],
        default="random",
        help="random gives an unbiased population subset; root_balanced is for diagnostic class balance.",
    )
    parser.add_argument(
        "--target-per-tree-answer",
        type=int,
        default=64,
        help="For tree_balanced sampling, target this many examples per reachable node-answer stratum.",
    )
    parser.add_argument(
        "--sampling-report",
        type=Path,
        default=None,
        help="Optional JSON report of requested/met tree-balanced strata.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "artifacts" / "processed" / "vqa_zero_shot" / "cd_euclid_qwen3vl_pilot.parquet",
    )
    parser.add_argument(
        "--image-cache",
        type=Path,
        default=ROOT / "artifacts" / "processed" / "vqa_zero_shot" / "images",
    )
    parser.add_argument("--force-images", action="store_true")
    return parser.parse_args()


def euclid_member(row: pd.Series) -> str:
    return str(row["jpg_loc_gz_arcsinh_vis_y"]).split("/gz_arcsinh_vis_y/", 1)[1]


def local_euclid_image_path(image_cache: Path, row: pd.Series) -> Path:
    # Object-id-keyed under a per-survey subdir so a flat --image-dir
    # (<image_cache>/<survey>) resolves training images as <object_id>.<ext>.
    return image_cache / "euclid" / f"{row['object_id']}.jpg"


def local_cd_image_path(image_cache: Path, row: pd.Series) -> Path:
    ext = ".png" if str(row["image"]).lower().endswith(".png") else ".jpg"
    return image_cache / "cosmic_dawn" / f"{row['object_id']}{ext}"


def majority_answer(row: pd.Series, dataset: str, tree: GalaxyZooMorphologyTree, task_id: str) -> str | None:
    if dataset == "cosmic_dawn":
        total_col = total_votes_column(dataset, task_id)
        if total_col in row.index and (pd.isna(row[total_col]) or float(row[total_col]) <= 0):
            return None

    values: list[tuple[str, float]] = []
    for answer_id in tree.task_answer_ids(task_id):
        col = fraction_column(dataset, task_id, answer_id)
        if col not in row.index or pd.isna(row[col]):
            continue
        values.append((answer_id, float(row[col])))
    if not values:
        return None
    if all(value <= 0 for _, value in values):
        return None
    return max(values, key=lambda item: item[1])[0]


def add_tree_label_columns(df: pd.DataFrame, dataset: str, tree: GalaxyZooMorphologyTree) -> pd.DataFrame:
    out = df.copy()
    for task_id in tree.all_tasks():
        fraction_cols = []
        col_to_answer = {}
        for answer_id in tree.task_answer_ids(task_id):
            src = fraction_column(dataset, task_id, answer_id)
            dst = vote_fraction_column(task_id, answer_id)
            out[dst] = out[src] if src in out.columns else math.nan
            if src in out.columns:
                fraction_cols.append(src)
                col_to_answer[src] = answer_id
        if fraction_cols:
            values = out[fraction_cols].fillna(0.0)
            hard = values.idxmax(axis=1).map(col_to_answer)
            hard = hard.where(values.sum(axis=1) > 0, None)
            if dataset == "cosmic_dawn":
                total_col = total_votes_column(dataset, task_id)
                if total_col in out.columns:
                    hard = hard.where(out[total_col].fillna(0.0).astype(float) > 0, None)
            out[hard_label_column(task_id)] = hard
        else:
            out[hard_label_column(task_id)] = None
    return out


def row_tree_strata(row: pd.Series, tree: GalaxyZooMorphologyTree) -> tuple[str, ...]:
    answers = {
        task_id: row.get(hard_label_column(task_id))
        for task_id in tree.all_tasks()
        if pd.notna(row.get(hard_label_column(task_id)))
    }
    return tuple(f"{task_id}={answer}" for task_id, answer in tree.deterministic_path_from_answers(answers))


def tree_balanced_sample(
    df: pd.DataFrame,
    max_rows: int | None,
    seed: int,
    tree: GalaxyZooMorphologyTree,
    target_per_answer: int,
) -> tuple[pd.DataFrame, dict]:
    out = df.copy()
    out["_tree_strata"] = out.apply(lambda row: row_tree_strata(row, tree), axis=1)
    out = out[out["_tree_strata"].map(bool)].copy()
    out["_tree_strata_count"] = out["_tree_strata"].map(len)

    by_stratum: dict[str, list[int]] = {}
    for idx, strata in out["_tree_strata"].items():
        for stratum in strata:
            by_stratum.setdefault(stratum, []).append(idx)

    targets = {key: min(target_per_answer, len(indices)) for key, indices in by_stratum.items()}
    availability = {key: len(indices) for key, indices in by_stratum.items()}
    selected: set[int] = set()
    covered: Counter[str] = Counter()
    rng = pd.Series(out.index).sample(frac=1.0, random_state=seed).tolist()
    rank = {idx: pos for pos, idx in enumerate(rng)}

    def gain(idx: int) -> tuple[float, int]:
        strata = out.at[idx, "_tree_strata"]
        score = 0.0
        for stratum in strata:
            target = targets.get(stratum, 0)
            if target and covered[stratum] < target:
                score += 1.0 / max(1, availability[stratum])
        return score, -rank[idx]

    strata_order = sorted(by_stratum, key=lambda key: (availability[key], key))
    max_allowed = max_rows if max_rows is not None else len(out)

    changed = True
    while changed and len(selected) < max_allowed:
        changed = False
        for stratum in strata_order:
            if len(selected) >= max_allowed:
                break
            need = targets[stratum] - covered[stratum]
            if need <= 0:
                continue
            candidates = [idx for idx in by_stratum[stratum] if idx not in selected]
            if not candidates:
                continue
            candidates.sort(key=gain, reverse=True)
            for idx in candidates[:need]:
                if len(selected) >= max_allowed or covered[stratum] >= targets[stratum]:
                    break
                selected.add(idx)
                for covered_stratum in out.at[idx, "_tree_strata"]:
                    covered[covered_stratum] += 1
                changed = True

    sampled = out.loc[list(selected)].sample(frac=1.0, random_state=seed + 1234).copy()
    report = {
        "sampling": "tree_balanced",
        "target_per_answer": target_per_answer,
        "max_rows": max_rows,
        "selected_rows": int(len(sampled)),
        "num_strata": int(len(targets)),
        "strata": {
            key: {
                "available": int(availability[key]),
                "target": int(targets[key]),
                "selected_cover": int(covered[key]),
                "met": bool(covered[key] >= targets[key]),
            }
            for key in sorted(targets)
        },
    }
    sampled = sampled.drop(columns=["_tree_strata", "_tree_strata_count"])
    return sampled.reset_index(drop=True), report


def sample_rows(
    df: pd.DataFrame,
    max_rows: int | None,
    seed: int,
    sampling: str,
    tree: GalaxyZooMorphologyTree,
    target_per_answer: int,
) -> tuple[pd.DataFrame, dict]:
    if max_rows is None or len(df) <= max_rows:
        sampled = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
        return sampled, {"sampling": sampling, "selected_rows": int(len(sampled))}

    if sampling == "random":
        sampled = df.sample(n=max_rows, random_state=seed).reset_index(drop=True)
        return sampled, {"sampling": "random", "selected_rows": int(len(sampled))}

    if sampling == "tree_balanced":
        return tree_balanced_sample(df, max_rows, seed, tree, target_per_answer)

    root_col = hard_label_column("smooth-or-featured")
    groups = [group for _, group in df.groupby(root_col, dropna=False)]
    per_group = max(1, math.ceil(max_rows / max(1, len(groups))))
    sampled = []
    for idx, group in enumerate(groups):
        n = min(len(group), per_group)
        sampled.append(group.sample(n=n, random_state=seed + idx))
    out = pd.concat(sampled, ignore_index=True)
    if len(out) > max_rows:
        out = out.sample(n=max_rows, random_state=seed + 999)
    sampled = out.sample(frac=1.0, random_state=seed + 1000).reset_index(drop=True)
    return sampled, {"sampling": "root_balanced", "selected_rows": int(len(sampled))}


def load_cosmic_dawn(
    tree: GalaxyZooMorphologyTree,
    max_rows: int | None,
    seed: int,
    sampling: str,
    target_per_answer: int,
) -> tuple[pd.DataFrame, dict]:
    votes = pd.read_parquet(CD_DIR / "gzcd_volunteer_classifications_zoostyle.parquet")
    meta = pd.read_parquet(CD_DIR / "gzcd_metadata_with_tags.parquet").set_index("id")
    df = votes.join(meta[["image", "photo_z", "mag_used", "ra", "dec"]], how="inner")
    df = add_tree_label_columns(df, "cosmic_dawn", tree)
    df["dataset"] = "cosmic_dawn"
    df["sample_id"] = [f"cd_{idx}" for idx in df.index]
    df["object_id"] = df.index.astype(str)
    return sample_rows(df, max_rows, seed, sampling, tree, target_per_answer)


def load_euclid(
    tree: GalaxyZooMorphologyTree,
    max_rows: int | None,
    seed: int,
    sampling: str,
    target_per_answer: int,
) -> tuple[pd.DataFrame, dict]:
    cols = [
        "object_id",
        "right_ascension",
        "declination",
        "tile_index",
        "segmentation_area",
        "mag_segmentation",
        "warning_galaxy_fails_training_cuts",
        "jpg_loc_gz_arcsinh_vis_y",
    ]
    for task_id in tree.all_tasks():
        for answer_id in tree.task_answer_ids(task_id):
            col = fraction_column("euclid", task_id, answer_id)
            if col not in cols:
                cols.append(col)

    df = pd.read_parquet(EUCLID_DIR / "morphology_catalogue.parquet", columns=cols)
    df = add_tree_label_columns(df, "euclid", tree)
    df["dataset"] = "euclid"
    df["sample_id"] = [f"euclid_{object_id}" for object_id in df["object_id"].astype(str)]
    df["ra"] = df["right_ascension"]
    df["dec"] = df["declination"]
    return sample_rows(df, max_rows, seed, sampling, tree, target_per_answer)


def cache_cosmic_dawn_images(df: pd.DataFrame, image_cache: Path, force: bool = False) -> None:
    png_zip = CD_DIR / "gzcd_subjectSet1_15745_pngs.zip"
    jpg_zip = CD_DIR / "gzcd_subjectSet2_29997_jpgs.zip"
    with zipfile.ZipFile(png_zip) as pngs, zipfile.ZipFile(jpg_zip) as jpgs:
        for _, row in df.iterrows():
            out_path = local_cd_image_path(image_cache, row)
            if out_path.exists() and not force:
                continue
            out_path.parent.mkdir(parents=True, exist_ok=True)
            image_name = str(row["image"])
            if image_name.endswith(".png"):
                zf = pngs
                member = f"subjectSet1_15745_pngs/{image_name}"
            else:
                zf = jpgs
                member = f"subjectSet2_29997_jpgs/{image_name}"
            with zf.open(member) as fh:
                image = Image.open(io.BytesIO(fh.read())).convert("RGB")
            image.save(out_path)


def cache_euclid_images(df: pd.DataFrame, image_cache: Path, force: bool = False) -> None:
    with tarfile.open(EUCLID_DIR / "cutouts_jpg_gz_arcsinh_vis_y.tar") as tar:
        for _, row in df.iterrows():
            out_path = local_euclid_image_path(image_cache, row)
            if out_path.exists() and not force:
                continue
            out_path.parent.mkdir(parents=True, exist_ok=True)
            member = euclid_member(row)
            fh = None
            for candidate in (member, f"./{member}"):
                try:
                    fh = tar.extractfile(candidate)
                except KeyError:
                    fh = None
                if fh is not None:
                    break
            if fh is None:
                raise FileNotFoundError(member)
            image = Image.open(fh).convert("RGB")
            image.save(out_path, quality=95)


def assign_image_paths(df: pd.DataFrame, image_cache: Path) -> pd.DataFrame:
    out = df.copy()
    paths = []
    for _, row in out.iterrows():
        if row["dataset"] == "cosmic_dawn":
            paths.append(local_cd_image_path(image_cache, row))
        elif row["dataset"] == "euclid":
            paths.append(local_euclid_image_path(image_cache, row))
        else:
            raise ValueError(row["dataset"])
    out["image_path"] = [str(path) for path in paths]
    out["image_exists"] = [Path(path).exists() for path in paths]
    return out


def main() -> int:
    args = parse_args()
    tree = GalaxyZooMorphologyTree(include_extra_questions=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.image_cache.mkdir(parents=True, exist_ok=True)

    frames = []
    reports = {}
    if "cosmic_dawn" in args.datasets:
        print("[load] cosmic_dawn", flush=True)
        cd, report = load_cosmic_dawn(
            tree, args.max_per_dataset, args.seed, args.sampling, args.target_per_tree_answer
        )
        reports["cosmic_dawn"] = report
        print(f"[cache] cosmic_dawn images: {len(cd)}", flush=True)
        cache_cosmic_dawn_images(cd, args.image_cache, args.force_images)
        frames.append(cd)
    if "euclid" in args.datasets:
        print("[load] euclid", flush=True)
        euclid, report = load_euclid(
            tree, args.max_per_dataset, args.seed + 100, args.sampling, args.target_per_tree_answer
        )
        reports["euclid"] = report
        print(f"[cache] euclid images: {len(euclid)}", flush=True)
        cache_euclid_images(euclid, args.image_cache, args.force_images)
        frames.append(euclid)

    if not frames:
        raise ValueError("No datasets selected")

    combined = pd.concat(frames, ignore_index=True, sort=False)
    combined = assign_image_paths(combined, args.image_cache)
    combined.to_parquet(args.output, index=False)
    report_path = args.sampling_report or args.output.with_suffix(".sampling_report.json")
    report_path.write_text(json.dumps(reports, indent=2, sort_keys=True), encoding="utf-8")
    summary = combined.groupby(["dataset", hard_label_column("smooth-or-featured")], dropna=False).size()
    print(f"[ok] wrote {args.output} rows={len(combined)}", flush=True)
    print(f"[ok] wrote {report_path}", flush=True)
    print(summary.to_string(), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
