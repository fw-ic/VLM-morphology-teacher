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

"""Train/evaluate one public main-method run.

Use `--method ours_qwen` for the paper's main side-network + reachability method.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from src.morphology_vqa_teacher.world import World  # noqa: E402
from src.morphology_vqa_teacher.store import STORE_DIR, build_store, store_path as resolve_store_path  # noqa: E402
from src.morphology_vqa_teacher.training import PUBLIC_METHODS, RunConfig, run_main_method  # noqa: E402


def parse_float_csv(text: str) -> tuple[float, ...]:
    return tuple(float(item) for item in str(text).split(",") if item.strip())


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--survey", required=True, choices=["cosmic_dawn", "euclid"])
    parser.add_argument("--method", required=True, choices=sorted(PUBLIC_METHODS))
    parser.add_argument("--budget", required=True, type=int)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--backbone", default=None, choices=["zoobot_v1", "zoobot_v2", "zoobot", "convnext", "vit"])
    parser.add_argument("--image-dir", default=None)
    parser.add_argument("--tensor-cache-dir", default=None)
    parser.add_argument("--testset", default="tree_balanced")
    parser.add_argument("--readout-betas", default="0.3")
    parser.add_argument("--distill-epochs", type=int, default=3)
    parser.add_argument("--finetune-epochs", type=int, default=None)
    parser.add_argument("--bs", type=int, default=512)
    parser.add_argument("--eval-bs", type=int, default=512)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--augment", action="store_true")
    parser.add_argument("--pool-cap", type=int, default=0)
    parser.add_argument("--side-network-bottleneck", type=int, default=128)
    parser.add_argument("--side-network-scale", type=float, default=1.0)
    parser.add_argument("--zoobot-v1-encoder", default="hf_hub:mwalmsley/zoobot-encoder-efficientnet_b0")
    parser.add_argument("--checkpoint-dir", default=None)
    parser.add_argument("--selected-rows-dir", default=None)
    parser.add_argument("--row-predictions-dir", default=None)
    parser.add_argument("--ledger", default=None)
    parser.add_argument("--no-log", action="store_true")
    parser.add_argument("--build-store", action="store_true")
    parser.add_argument("--synthetic", action="store_true", help="use deterministic synthetic tensors")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    existing_store = resolve_store_path(args.survey)
    target_store = STORE_DIR / f"{args.survey}.npz"
    if args.build_store and not existing_store.exists():
        print(f"building store for {args.survey} -> {target_store} ...", flush=True)
        build_store(args.survey)

    print("building World (stores + hard-label tree masks) ...", flush=True)
    world = World(surveys=[args.survey])

    cfg = RunConfig(
        survey=args.survey,
        method_id=args.method,
        budget=args.budget,
        seed=args.seed,
        backbone=args.backbone,
        image_dir=args.image_dir,
        tensor_cache_dir=args.tensor_cache_dir,
        testset=args.testset,
        readout_betas=parse_float_csv(args.readout_betas),
        distill_epochs=args.distill_epochs,
        finetune_epochs=args.finetune_epochs,
        batch_size=args.bs,
        eval_batch_size=args.eval_bs,
        workers=args.workers,
        lr=args.lr,
        augment=args.augment,
        pool_cap=args.pool_cap,
        side_network_bottleneck=args.side_network_bottleneck,
        side_network_scale=args.side_network_scale,
        zoobot_v1_encoder=args.zoobot_v1_encoder,
        checkpoint_dir=args.checkpoint_dir,
        selected_rows_dir=args.selected_rows_dir,
        row_predictions_dir=args.row_predictions_dir,
        ledger=args.ledger,
        no_log=args.no_log,
        synthetic=args.synthetic,
    )
    run_main_method(world, cfg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
