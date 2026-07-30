#!/usr/bin/env python3
# Copyright (c) 2026 Futurewei Technologies, Inc.
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License. See LICENSE in the project root for
# license information.

"""Build local normalized 224x224 image memmaps for VQA distillation.

The cache is aligned to Store.object_id row order.  Each survey writes:

  <out>/<survey>.<dtype>.nhwc.memmap
  <out>/<survey>.meta.json

Values are already ImageNet-normalized tensors in NHWC layout.  Training
loads by row index and only transposes to CHW, avoiding per-epoch PIL decode,
resize, and normalize.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image


REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from src.morphology_vqa_teacher.store import store_path as resolve_store_path  # noqa: E402
MEAN = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)


def image_path(image_dir: Path, object_id: str) -> Path:
    jpg = image_dir / f"{object_id}.jpg"
    if jpg.exists():
        return jpg
    png = image_dir / f"{object_id}.png"
    if png.exists():
        return png
    raise FileNotFoundError(f"missing image for object_id={object_id}: {jpg} or {png}")


def build_one(survey: str, image_dir: Path, out_dir: Path, dtype: str, overwrite: bool) -> None:
    store_file = resolve_store_path(survey)
    if not store_file.exists():
        raise FileNotFoundError(store_file)
    with np.load(store_file, allow_pickle=True) as z:
        object_id = z["object_id"].astype(str)

    out_dir.mkdir(parents=True, exist_ok=True)
    np_dtype = np.dtype(dtype)
    data_path = out_dir / f"{survey}.{np_dtype.name}.nhwc.memmap"
    meta_path = out_dir / f"{survey}.meta.json"
    shape = (len(object_id), 224, 224, 3)

    if data_path.exists() and meta_path.exists() and not overwrite:
        meta = json.loads(meta_path.read_text())
        if tuple(meta.get("shape", ())) == shape:
            print(f"[skip] {survey}: {data_path} already exists")
            return
        raise ValueError(f"existing cache shape mismatch for {survey}: {meta.get('shape')} vs {shape}")

    arr = np.memmap(data_path, mode="w+", dtype=np_dtype, shape=shape)
    for i, oid in enumerate(object_id):
        path = image_path(image_dir, oid)
        img = Image.open(path).convert("RGB").resize((224, 224), resample=Image.Resampling.BICUBIC)
        x = np.asarray(img, dtype=np.float32) / 255.0
        x = (x - MEAN) / STD
        arr[i] = x.astype(np_dtype)
        if (i + 1) % 5000 == 0 or i + 1 == len(object_id):
            arr.flush()
            print(f"[{survey}] {i + 1}/{len(object_id)}")
    arr.flush()

    meta = {
        "survey": survey,
        "shape": list(shape),
        "data_file": data_path.name,
        "dtype": np_dtype.name,
        "layout": "NHWC",
        "input_size": [3, 224, 224],
        "resize": "PIL.Image.Resampling.BICUBIC",
        "mean": MEAN.tolist(),
        "std": STD.tolist(),
        "store": str(store_file),
        "image_dir": str(image_dir),
    }
    meta_path.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")
    print(f"[done] {survey}: {data_path}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--surveys", default="cosmic_dawn,euclid")
    parser.add_argument("--image-dir", type=Path, default=Path("/tmp/morphology-vqa-images"))
    parser.add_argument("--out-dir", type=Path, default=Path("local_caches/tensor_cache"))
    parser.add_argument("--dtype", default="float32", choices=["float16", "float32"])
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    for survey in [s.strip() for s in args.surveys.split(",") if s.strip()]:
        build_one(survey, args.image_dir, args.out_dir, args.dtype, args.overwrite)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
