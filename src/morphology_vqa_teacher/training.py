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

import csv
import random
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.morphology_vqa_teacher.store import QUESTIONS, Store

from .data import GalaxyImageDataset, build_human_soft, train_eval_rows
from .evaluate import evaluate
from .losses import distill_loss, finetune_loss
from .models import build_student, configure_side_network_distill
from .selection import qwen_tree_margin_selection, random_selection
from .teacher import NO_TEACHER, flat_reachability, teacher_reachability, teacher_targets


@dataclass(frozen=True)
class PublicMethod:
    method_id: str
    label: str
    teacher: str
    selection: str
    use_reachability: bool
    use_side_network: bool
    unfreeze_backbone_for_finetune: bool = True

    @property
    def mask_source(self) -> str:
        return "teacher" if self.use_reachability else "flat"

    @property
    def distill_weight_source(self) -> str:
        return "mask" if self.use_reachability else "flat"

    @property
    def retention_type(self) -> str:
        return "adapter" if self.use_side_network else "none"


PUBLIC_METHODS = {
    "no_distill_random": PublicMethod(
        method_id="no_distill_random",
        label="No distil + random selection",
        teacher="none",
        selection="random",
        use_reachability=False,
        use_side_network=False,
    ),
    "simple_distill_qwen": PublicMethod(
        method_id="simple_distill_qwen",
        label="Simple distill + Qwen selection",
        teacher="qwen",
        selection="tree_margin",
        use_reachability=False,
        use_side_network=False,
    ),
    "ours_random": PublicMethod(
        method_id="ours_random",
        label="Ours + random selection",
        teacher="qwen",
        selection="random",
        use_reachability=True,
        use_side_network=True,
    ),
    "ours_qwen": PublicMethod(
        method_id="ours_qwen",
        label="Ours + Qwen selection",
        teacher="qwen",
        selection="tree_margin",
        use_reachability=True,
        use_side_network=True,
    ),
}

SURVEY_BACKBONE = {"cosmic_dawn": "zoobot_v1", "euclid": "zoobot_v2"}
BUDGET_TO_FINETUNE_EPOCHS = {512: 200, 2048: 50, 8192: 13}


@dataclass
class RunConfig:
    survey: str
    method_id: str
    budget: int
    seed: int = 0
    backbone: str | None = None
    image_dir: str | Path | None = None
    tensor_cache_dir: str | Path | None = None
    testset: str = "tree_balanced"
    readout_betas: tuple[float, ...] = (0.3,)
    distill_epochs: int = 3
    finetune_epochs: int | None = None
    batch_size: int = 512
    eval_batch_size: int = 512
    workers: int = 8
    lr: float = 1e-4
    augment: bool = False
    pool_cap: int = 0
    side_network_bottleneck: int = 128
    side_network_scale: float = 1.0
    zoobot_v1_encoder: str = "hf_hub:mwalmsley/zoobot-encoder-efficientnet_b0"
    checkpoint_dir: str | Path | None = None
    selected_rows_dir: str | Path | None = None
    row_predictions_dir: str | Path | None = None
    ledger: str | Path | None = None
    no_log: bool = False
    synthetic: bool = False

    @property
    def method(self) -> PublicMethod:
        if self.method_id not in PUBLIC_METHODS:
            raise KeyError(f"unknown method_id {self.method_id!r}; choices={sorted(PUBLIC_METHODS)}")
        return PUBLIC_METHODS[self.method_id]

    @property
    def resolved_backbone(self) -> str:
        return self.backbone or SURVEY_BACKBONE[self.survey]

    @property
    def resolved_finetune_epochs(self) -> int:
        if self.finetune_epochs is not None:
            return int(self.finetune_epochs)
        return BUDGET_TO_FINETUNE_EPOCHS.get(int(self.budget), 20)


def set_reproducibility_seed(seed: int) -> None:
    import torch

    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def data_loader(dataset, *, batch_size: int, shuffle: bool, workers: int):
    from torch.utils.data import DataLoader

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=workers,
        pin_memory=workers > 0,
        persistent_workers=workers > 0,
        prefetch_factor=2 if workers > 0 else None,
    )


def build_finetune_asked(
    store: Store,
    question_masks: dict[str, np.ndarray],
) -> dict[str, np.ndarray]:
    """Gate Stage-2 human targets with the canonical scoring path."""
    return {
        question: (
            store.asked[question].astype(bool)
            & np.asarray(question_masks[question], dtype=bool)
        )
        for question in QUESTIONS
    }


def to_torch_targets(soft_np, tree_weight_np, human_soft_np, finetune_asked_np, device):
    import torch

    soft = {
        question: torch.tensor(soft_np[question], dtype=torch.float32, device=device)
        for question in QUESTIONS
    }
    tree_weight = {
        question: torch.tensor(tree_weight_np[question], dtype=torch.float32, device=device)
        for question in QUESTIONS
    }
    human_soft = {
        question: torch.tensor(human_soft_np[question], dtype=torch.float32, device=device)
        for question in QUESTIONS
    }
    human_asked = {
        question: torch.tensor(finetune_asked_np[question], dtype=torch.bool, device=device)
        for question in QUESTIONS
    }
    return soft, tree_weight, human_soft, human_asked


def make_optimizer(model, lr: float):
    import torch

    params = [param for param in model.parameters() if param.requires_grad]
    if not params:
        raise RuntimeError("no trainable model parameters")
    return torch.optim.AdamW(params, lr=float(lr))


def select_labeled_rows(
    method: PublicMethod,
    *,
    train_pool: np.ndarray,
    budget: int,
    seed: int,
    soft_targets,
    tree_weight,
    device,
) -> np.ndarray:
    if method.selection == "random":
        return random_selection(train_pool, budget, seed)
    if method.selection == "tree_margin":
        return qwen_tree_margin_selection(
            train_pool,
            budget,
            seed,
            soft_targets,
            tree_weight,
            device,
        )
    raise ValueError(f"unsupported public selection {method.selection!r}")


def write_selected_rows(path: Path, *, store: Store, rows: np.ndarray, cfg: RunConfig) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    method = cfg.method
    with path.open("w", newline="") as handle:
        fieldnames = [
            "survey",
            "method_id",
            "method",
            "budget",
            "seed",
            "row",
            "object_id",
            "selection",
            "teacher",
            "reachability",
            "side_network",
        ]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "survey": cfg.survey,
                    "method_id": method.method_id,
                    "method": method.label,
                    "budget": int(cfg.budget),
                    "seed": int(cfg.seed),
                    "row": int(row),
                    "object_id": str(store.object_id[int(row)]),
                    "selection": method.selection,
                    "teacher": method.teacher,
                    "reachability": bool(method.use_reachability),
                    "side_network": bool(method.use_side_network),
                }
            )


def save_checkpoint(path: Path, *, model, store: Store, labeled_rows: np.ndarray, cfg: RunConfig) -> None:
    import torch

    method = cfg.method
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "metadata": {
                "survey": cfg.survey,
                "method_id": method.method_id,
                "method": method.label,
                "teacher": method.teacher,
                "selection": method.selection,
                "budget": int(cfg.budget),
                "seed": int(cfg.seed),
                "backbone": cfg.resolved_backbone,
                "pretrained": True,
                "finetune": "full",
                "mask_source": method.mask_source,
                "distill_weight_source": method.distill_weight_source,
                "distill_epochs": int(cfg.distill_epochs),
                "finetune_epochs": int(cfg.resolved_finetune_epochs),
                "testset": cfg.testset,
                "readout_betas": ",".join(str(x) for x in cfg.readout_betas),
                "retention_type": method.retention_type,
                "retention_label": (
                    f"side_network_b{cfg.side_network_bottleneck}_scale{cfg.side_network_scale:g}"
                    if method.use_side_network
                    else "none"
                ),
                "side_network": bool(method.use_side_network),
                "side_network_bottleneck": int(cfg.side_network_bottleneck),
                "side_network_scale": float(cfg.side_network_scale),
                "side_network_unfreeze_finetune": bool(method.unfreeze_backbone_for_finetune),
                "image_dir": str(cfg.image_dir) if cfg.image_dir else None,
                "tensor_cache_dir": str(cfg.tensor_cache_dir) if cfg.tensor_cache_dir else None,
            },
            "labeled_rows": np.asarray(labeled_rows, dtype=np.int64).tolist(),
            "object_id": store.object_id[np.asarray(labeled_rows, dtype=np.int64)].astype(str).tolist(),
        },
        path,
    )


def run_main_method(world, cfg: RunConfig) -> dict[str, float]:
    import torch

    method = cfg.method
    store = world.stores[cfg.survey]
    question_masks = world.qmasks[cfg.survey]["full_gt_tree"]
    train_pool, eval_sets = train_eval_rows(store, question_masks, testset=cfg.testset)
    human_soft_np = build_human_soft(store, question_masks)
    finetune_asked_np = build_finetune_asked(store, question_masks)
    soft_np = teacher_targets(store, method.teacher)
    tree_weight_np = (
        teacher_reachability(cfg.survey, soft_np)
        if method.use_reachability
        else flat_reachability(store)
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    set_reproducibility_seed(cfg.seed)
    soft_targets, tree_weight, human_soft, human_asked = to_torch_targets(
        soft_np,
        tree_weight_np,
        human_soft_np,
        finetune_asked_np,
        device,
    )

    model = build_student(
        backbone=cfg.resolved_backbone,
        pretrained=True,
        linear_probe=False,
        side_network_bottleneck=(cfg.side_network_bottleneck if method.use_side_network else 0),
        side_network_scale=cfg.side_network_scale,
        zoobot_v1_encoder=cfg.zoobot_v1_encoder,
    ).to(device)
    if method.use_side_network:
        configure_side_network_distill(model)
    optimizer = make_optimizer(model, cfg.lr)

    # Only `--synthetic` opts into deterministic synthetic tensors. Do NOT
    # infer it from `image_dir is None`: `--tensor-cache-dir` alone is a valid
    # real-image source, and GalaxyImageDataset raises if neither resolves to
    # a real source and synthetic wasn't explicitly requested.
    synthetic = bool(cfg.synthetic)
    if method.teacher in NO_TEACHER or cfg.distill_epochs <= 0:
        print(
            f"[{cfg.survey} {method.method_id} B={cfg.budget} seed={cfg.seed}] "
            "skip label-free distillation",
            flush=True,
        )
    else:
        distill_pool = train_pool
        if cfg.pool_cap and int(cfg.pool_cap) > 0:
            distill_pool = np.random.default_rng(0).choice(
                train_pool,
                min(int(cfg.pool_cap), len(train_pool)),
                replace=False,
            )
        distill_dataset = GalaxyImageDataset(
            distill_pool,
            cfg.image_dir,
            store.object_id,
            survey=cfg.survey,
            tensor_cache_dir=cfg.tensor_cache_dir,
            augment=cfg.augment,
            synthetic=synthetic,
        )
        loader = data_loader(
            distill_dataset,
            batch_size=cfg.batch_size,
            shuffle=True,
            workers=cfg.workers,
        )
        model.train()
        steps_per_epoch = max(1, len(loader))
        total_steps = steps_per_epoch * int(cfg.distill_epochs)
        print(
            f"[{cfg.survey} {method.method_id} B={cfg.budget} seed={cfg.seed}] "
            f"distill {cfg.distill_epochs} epoch(s), {steps_per_epoch} batch(es)/epoch",
            flush=True,
        )
        iterator = iter(loader)
        for step in range(1, total_steps + 1):
            try:
                images, rows = next(iterator)
            except StopIteration:
                iterator = iter(loader)
                images, rows = next(iterator)
            logits = model(images.to(device))
            loss = distill_loss(logits, soft_targets, tree_weight, rows.to(device))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            if step % steps_per_epoch == 0 or step == total_steps:
                print(
                    f"[{cfg.survey} {method.method_id} B={cfg.budget} seed={cfg.seed}] "
                    f"distill step {step}/{total_steps}",
                    flush=True,
                )

    print(
        f"[{cfg.survey} {method.method_id} B={cfg.budget} seed={cfg.seed}] "
        f"select {cfg.budget} rows with {method.selection}",
        flush=True,
    )
    labeled_rows = select_labeled_rows(
        method,
        train_pool=train_pool,
        budget=cfg.budget,
        seed=cfg.seed,
        soft_targets=soft_targets,
        tree_weight=tree_weight,
        device=device,
    )
    if cfg.selected_rows_dir:
        selected_path = (
            Path(cfg.selected_rows_dir)
            / f"selected_{cfg.survey}_{method.method_id}_B{cfg.budget}_seed{cfg.seed}.csv"
        )
        write_selected_rows(selected_path, store=store, rows=labeled_rows, cfg=cfg)
        print(f"selected rows -> {selected_path}", flush=True)

    if method.use_side_network and method.unfreeze_backbone_for_finetune:
        model.unfreeze_backbone()
        optimizer = make_optimizer(model, cfg.lr)
        print(
            f"[{cfg.survey} {method.method_id} B={cfg.budget} seed={cfg.seed}] "
            "unfreeze encoder for human-label finetune",
            flush=True,
        )

    labeled_dataset = GalaxyImageDataset(
        labeled_rows,
        cfg.image_dir,
        store.object_id,
        survey=cfg.survey,
        tensor_cache_dir=cfg.tensor_cache_dir,
        augment=cfg.augment,
        synthetic=synthetic,
    )
    labeled_loader = data_loader(
        labeled_dataset,
        batch_size=min(int(cfg.batch_size), len(labeled_rows)),
        shuffle=True,
        workers=cfg.workers,
    )
    steps_per_epoch = max(1, len(labeled_loader))
    total_steps = steps_per_epoch * int(cfg.resolved_finetune_epochs)
    model.train()
    iterator = iter(labeled_loader)
    print(
        f"[{cfg.survey} {method.method_id} B={cfg.budget} seed={cfg.seed}] "
        f"finetune {cfg.resolved_finetune_epochs} epoch(s), {steps_per_epoch} batch(es)/epoch",
        flush=True,
    )
    for step in range(1, total_steps + 1):
        try:
            images, rows = next(iterator)
        except StopIteration:
            iterator = iter(labeled_loader)
            images, rows = next(iterator)
        logits = model(images.to(device))
        loss = finetune_loss(
            logits,
            rows.to(device),
            human_soft,
            human_asked,
            soft_targets,
            tree_weight,
            lam=0.0,
        )
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step % steps_per_epoch == 0 or step == total_steps:
            print(
                f"[{cfg.survey} {method.method_id} B={cfg.budget} seed={cfg.seed}] "
                f"finetune step {step}/{total_steps}",
                flush=True,
            )

    if cfg.checkpoint_dir:
        checkpoint_path = (
            Path(cfg.checkpoint_dir)
            / f"ckpt_{cfg.survey}_{method.method_id}_B{cfg.budget}_seed{cfg.seed}.pt"
        )
        save_checkpoint(checkpoint_path, model=model, store=store, labeled_rows=labeled_rows, cfg=cfg)
        print(f"checkpoint -> {checkpoint_path}", flush=True)

    betas = tuple(float(beta) for beta in cfg.readout_betas)
    rows_out = []
    prediction_rows = []
    summary = None
    run_id = int(time.time() * 1000) % 10**12
    peak_gb = torch.cuda.max_memory_allocated() / 1e9 if device == "cuda" else 0.0

    for testset_name, test_rows in eval_sets.items():
        eval_dataset = GalaxyImageDataset(
            test_rows,
            cfg.image_dir,
            store.object_id,
            survey=cfg.survey,
            tensor_cache_dir=cfg.tensor_cache_dir,
            augment=False,
            synthetic=synthetic,
        )
        if cfg.row_predictions_dir:
            metrics_by_beta, pred_rows = evaluate(
                model,
                store=store,
                survey=cfg.survey,
                true_index=world.true_idx[cfg.survey],
                question_masks=question_masks,
                dataset=eval_dataset,
                test_rows=test_rows,
                device=device,
                betas=betas,
                workers=cfg.workers,
                batch_size=cfg.eval_batch_size,
                return_predictions=True,
            )
            prediction_rows.extend(pred_rows)
        else:
            metrics_by_beta = evaluate(
                model,
                store=store,
                survey=cfg.survey,
                true_index=world.true_idx[cfg.survey],
                question_masks=question_masks,
                dataset=eval_dataset,
                test_rows=test_rows,
                device=device,
                betas=betas,
                workers=cfg.workers,
                batch_size=cfg.eval_batch_size,
            )
        if summary is None:
            summary = metrics_by_beta[betas[0]]
        for beta, metrics in metrics_by_beta.items():
            rows_out.append(
                {
                    "run_id": f"main_{run_id}",
                    "date": time.strftime("%Y-%m-%d"),
                    "survey": cfg.survey,
                    "method_id": method.method_id,
                    "method": method.label,
                    "teacher": method.teacher,
                    "backbone": cfg.resolved_backbone,
                    "finetune": "full",
                    "selection": method.selection,
                    "budget": int(cfg.budget),
                    "lam": 0.0,
                    "seed": int(cfg.seed),
                    "testset": testset_name,
                    "readout_beta": beta,
                    "distill_epochs": int(cfg.distill_epochs),
                    "finetune_epochs": int(cfg.resolved_finetune_epochs),
                    "mask_source": method.mask_source,
                    "distill_weight_source": method.distill_weight_source,
                    "retention_type": method.retention_type,
                    "retention_label": (
                        f"side_network_b{cfg.side_network_bottleneck}_scale{cfg.side_network_scale:g}"
                        if method.use_side_network
                        else "none"
                    ),
                    "adapter_bottleneck": int(cfg.side_network_bottleneck),
                    "adapter_scale": float(cfg.side_network_scale),
                    "adapter_unfreeze_finetune": bool(method.use_side_network),
                    "side_network": bool(method.use_side_network),
                    "overall": round(metrics["overall"], 4),
                    "balanced": round(metrics["balanced"], 4),
                    "weak": round(metrics["weak"], 4),
                    "trace": round(metrics["trace"], 4),
                    "brier": round(metrics["brier"], 4),
                    "soft_ce": round(metrics["soft_ce"], 4),
                    "js": round(metrics["js"], 4),
                    "peak_vram_gb": round(peak_gb, 3),
                    "synthetic": bool(synthetic),
                    "notes": (
                        f"public_main|method={method.method_id}|"
                        f"reachability={method.use_reachability}|"
                        f"side_network={method.use_side_network}"
                    ),
                }
            )

    if cfg.ledger and not cfg.no_log:
        ledger_path = Path(cfg.ledger)
        ledger_path.parent.mkdir(parents=True, exist_ok=True)
        write_header = not ledger_path.exists() or ledger_path.stat().st_size == 0
        with ledger_path.open("a", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows_out[0].keys()))
            if write_header:
                writer.writeheader()
            writer.writerows(rows_out)
        print(f"ledger -> {ledger_path}", flush=True)

    if cfg.row_predictions_dir and prediction_rows:
        pred_dir = Path(cfg.row_predictions_dir)
        pred_dir.mkdir(parents=True, exist_ok=True)
        pred_path = (
            pred_dir / f"row_predictions_{cfg.survey}_{method.method_id}_B{cfg.budget}_seed{cfg.seed}.csv"
        )
        with pred_path.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(prediction_rows[0].keys()))
            writer.writeheader()
            writer.writerows(prediction_rows)
        print(f"row predictions -> {pred_path}", flush=True)

    print(
        f"[{cfg.survey} {method.method_id} B={cfg.budget} seed={cfg.seed}] "
        f"overall={summary['overall']:.4f} balanced={summary['balanced']:.4f} "
        f"weak={summary['weak']:.4f} trace={summary['trace']:.4f} "
        f"peakVRAM={peak_gb:.2f}GB",
        flush=True,
    )
    return summary
