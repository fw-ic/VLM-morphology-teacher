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

import json
from pathlib import Path

import numpy as np

from src.morphology_vqa_teacher.store import QUESTIONS, Store, build_store, store_path

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class GalaxyImageDataset:
    """Object-id keyed Galaxy Zoo image dataset.

    The preferred fast path is a per-survey normalized tensor cache created by
    `scripts/build_normalized_image_cache.py`. If the cache is absent, images
    are read from a flat directory containing `<object_id>.jpg` or `.png`.
    """

    def __init__(
        self,
        rows,
        image_dir: str | Path | None,
        object_id,
        *,
        survey: str,
        tensor_cache_dir: str | Path | None = None,
        augment: bool = False,
        synthetic: bool = False,
    ) -> None:
        self.rows = np.asarray(rows, dtype=np.int64)
        self.image_dir = Path(image_dir) if image_dir else None
        self.object_id = object_id
        self.survey = survey
        self.augment = bool(augment)
        self.synthetic = bool(synthetic or image_dir is None)
        self.cache = None

        if tensor_cache_dir:
            meta_path = Path(tensor_cache_dir) / f"{survey}.meta.json"
            if meta_path.exists():
                meta = json.loads(meta_path.read_text())
                data_path = Path(tensor_cache_dir) / meta.get(
                    "data_file", f"{survey}.float16.nhwc.memmap"
                )
                if data_path.exists():
                    shape = tuple(meta["shape"])
                    dtype = np.dtype(meta.get("dtype", "float16"))
                    self.cache = np.memmap(data_path, mode="r", dtype=dtype, shape=shape)
                    self.synthetic = False

        if self.synthetic and not synthetic:
            raise ValueError(
                f"No real image source for survey={survey!r} "
                f"(image_dir={image_dir!r}, tensor_cache_dir={tensor_cache_dir!r}); "
                "pass --image-dir pointing at <object_id>.jpg/.png files, "
                "--tensor-cache-dir pointing at a cache built by "
                "build_normalized_image_cache.py, or explicit --synthetic to opt "
                "into deterministic synthetic tensors for a dry run."
            )

    def __len__(self) -> int:
        return int(len(self.rows))

    def __getitem__(self, index: int):
        row = int(self.rows[index])
        if self.synthetic:
            import torch

            gen = torch.Generator().manual_seed(row)
            return torch.rand(3, 224, 224, generator=gen), row

        if self.cache is not None:
            import torch

            img_np = np.array(self.cache[row], dtype=np.float32, copy=True).transpose(2, 0, 1)
            img = torch.from_numpy(np.ascontiguousarray(img_np))
            return self._augment(img), row

        if self.image_dir is None:
            raise ValueError("image_dir is required when no tensor cache is available")

        import torch
        from PIL import Image
        import torchvision.transforms.functional as TF

        oid = self.object_id[row]
        path = self.image_dir / f"{oid}.jpg"
        if not path.exists():
            path = self.image_dir / f"{oid}.png"
        img = TF.to_tensor(Image.open(path).convert("RGB").resize((224, 224)))
        img = TF.normalize(img, IMAGENET_MEAN, IMAGENET_STD)
        return self._augment(img), row

    def _augment(self, img):
        if not self.augment:
            return img
        import random
        import torch

        if random.random() < 0.5:
            img = torch.flip(img, [2])
        if random.random() < 0.5:
            img = torch.flip(img, [1])
        return torch.rot90(img, random.randint(0, 3), [1, 2])


def ensure_store(survey: str, *, build_if_missing: bool = False) -> Store:
    path = store_path(survey)
    if build_if_missing and not path.exists():
        build_store(survey)
    return Store(survey)


def on_path_rows(store: Store, question_masks: dict[str, np.ndarray]) -> np.ndarray:
    mask = np.zeros(store.G, dtype=bool)
    for question in QUESTIONS:
        mask |= question_masks[question]
    return np.flatnonzero(mask)


def train_eval_rows(
    store: Store,
    question_masks: dict[str, np.ndarray],
    *,
    testset: str,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    pool = on_path_rows(store, question_masks)
    if testset:
        if testset not in store.masks:
            raise KeyError(f"unknown testset {testset!r}; available={sorted(store.masks)}")
        held = store.masks[testset]
        eval_sets = {testset: np.flatnonzero(held & np.isin(np.arange(store.G), pool))}
        if len(eval_sets[testset]) == 0:
            raise ValueError(
                f"testset {testset!r} has 0 rows in this store (held.sum()={int(held.sum())}). "
                "The test-set parquet is likely missing or empty for this survey -- "
                "build it with `python scripts/rebuild_vqa_datasets_from_ids.py --cache-images` "
                "(see repro/dataset_setup/README.md) before training; training on an empty "
                "test set would otherwise fail later inside evaluate()'s metric aggregation "
                "with a confusing error."
            )
        train_pool = pool[~held[pool]]
        return train_pool.astype(np.int64), eval_sets

    perm = np.random.default_rng(0).permutation(pool)
    n_test = int(0.3 * len(pool))
    return perm[n_test:].astype(np.int64), {"split30": perm[:n_test].astype(np.int64)}


def build_human_soft(store: Store, question_masks: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    out = {}
    for question in QUESTIONS:
        arr = store.F[question].copy().astype("float32")
        arr[~question_masks[question]] = 0.0
        out[question] = arr
    return out
