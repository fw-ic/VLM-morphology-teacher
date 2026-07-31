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

"""Score a released VQA option-scoring ``samples.parquet``.

Reads the ``option_prob__<question>__<answer>`` columns produced by
``scripts/run_qwen_inference.py`` and reports, per survey (``dataset`` column),
the Overall / Balanced / Weak-branch accuracy definitions used by the zero-shot VLM
benchmark, plus the Brier / Soft-CE / JS distribution metrics. A released artifact may
come from a different evaluation snapshot and therefore need not reproduce a canonical
paper row exactly.

Metric definitions are imported from the package so this reproduces the numbers
computed during training (`src/morphology_vqa_teacher/evaluate.py`).

Example (scores the released tree-balanced Qwen3.5-9B artifact):

    python scripts/score_vqa_logits.py \
      --input artifacts/results/vqa_option_scoring/\
qwen35med_treebal_v0_qwen35_9b_treebal_t64_all_oracle_history/samples.parquet
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.morphology_vqa_teacher.evaluate import EPS, WEAK_QUESTIONS  # noqa: E402
from src.morphology_vqa_teacher.store import OPTIONS, QUESTIONS  # noqa: E402


def _prob_matrix(frame: pd.DataFrame, question: str) -> np.ndarray | None:
    cols = [f"option_prob__{question}__{ans}" for ans in OPTIONS[question]]
    if not all(c in frame.columns for c in cols):
        return None
    return frame[cols].to_numpy(dtype=np.float64)


def score_frame(frame: pd.DataFrame) -> dict:
    """Overall / Balanced / Weak accuracy + Brier / Soft-CE / JS for one survey."""
    pooled_ok = pooled_count = 0
    per_q_acc: dict[str, float] = {}
    per_q_balanced: dict[str, float] = {}
    briers, soft_ces, jss = [], [], []

    for question in QUESTIONS:
        probs = _prob_matrix(frame, question)
        hard_col = f"hard__{question}"
        if probs is None or hard_col not in frame.columns:
            continue
        options = OPTIONS[question]
        hard = frame[hard_col].to_numpy(dtype=object)

        scored = ~np.isnan(probs[:, 0])                       # question was asked/scored
        truth_idx = np.array(
            [options.index(v) if (isinstance(v, str) and v in options) else -1 for v in hard]
        )
        mask = scored & (truth_idx >= 0)
        if not mask.any():
            continue

        pred = probs[mask]
        true = truth_idx[mask]
        answer = pred.argmax(1)
        correct = answer == true

        pooled_ok += int(correct.sum())
        pooled_count += int(mask.sum())
        per_q_acc[question] = float(correct.mean())
        per_q_balanced[question] = float(
            np.mean(
                [correct[true == c].mean() for c in range(len(options)) if (true == c).any()]
            )
        )

        # distribution metrics vs. the human vote-fraction vector, when present
        vote_cols = [f"vote__{question}__{ans}" for ans in options]
        if all(c in frame.columns for c in vote_cols):
            human = frame.loc[mask, vote_cols].to_numpy(dtype=np.float64)
            row_ok = ~np.isnan(human).any(1) & (human.sum(1) > 0)
            if row_ok.any():
                p, h = pred[row_ok], human[row_ok]
                mid = (p + h) / 2
                briers.append(((p - h) ** 2).sum(1))
                soft_ces.append(-(h * np.log(np.clip(p, 1e-6, 1))).sum(1))
                jss.append(
                    0.5 * (
                        np.where(h > 0, h * np.log(h / (mid + EPS) + EPS), 0).sum(1)
                        + np.where(p > 0, p * np.log(p / (mid + EPS) + EPS), 0).sum(1)
                    )
                )

    result = {
        "overall": 100.0 * pooled_ok / max(pooled_count, 1),
        "balanced": 100.0 * float(np.mean(list(per_q_balanced.values()))),
        "weak": 100.0 * float(np.mean([per_q_acc[q] for q in WEAK_QUESTIONS if q in per_q_acc])),
        "n_scored_question_instances": int(pooled_count),
        "per_question_accuracy": {q: round(100.0 * a, 2) for q, a in per_q_acc.items()},
    }
    if briers:
        result |= {
            "brier": float(np.concatenate(briers).mean()),
            "soft_ce": float(np.concatenate(soft_ces).mean()),
            "js": float(np.concatenate(jss).mean()),
        }
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", type=Path, required=True, help="samples.parquet to score.")
    parser.add_argument("--output", type=Path, default=None, help="Optional metrics.json path.")
    parser.add_argument(
        "--dataset",
        default=None,
        help="Restrict to one survey (cosmic_dawn / euclid); default scores each present.",
    )
    args = parser.parse_args(argv)

    frame = pd.read_parquet(args.input)
    if "dataset" in frame.columns:
        surveys = [args.dataset] if args.dataset else sorted(frame["dataset"].dropna().unique())
    else:
        surveys = [args.dataset or "all"]

    report = {}
    print(f"{'survey':<14}{'N':>8}{'Overall':>10}{'Balanced':>10}{'Weak':>8}")
    print("-" * 50)
    for survey in surveys:
        sub = frame[frame["dataset"] == survey] if "dataset" in frame.columns else frame
        metrics = score_frame(sub.reset_index(drop=True))
        report[survey] = metrics
        print(
            f"{survey:<14}{metrics['n_scored_question_instances']:>8}"
            f"{metrics['overall']:>10.2f}{metrics['balanced']:>10.2f}{metrics['weak']:>8.2f}"
        )

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2))
        print(f"\nmetrics -> {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
