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

"""Run Qwen option-scoring inference with a selectable public prompt variant."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Mapping

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.morphology_vqa_teacher.gz_morphology_tree import (  # noqa: E402
    GalaxyZooMorphologyTree,
    hard_label_column,
)
from src.morphology_vqa_teacher.prompts import (  # noqa: E402
    CONTEXT_BASE_VARIANTS,
    DEFAULT_CONTEXT_BASE,
    PROMPT_MODES,
    PROMPT_VARIANTS,
    build_evidence_prompt,
    build_evidence_scoring_prompt,
    build_option_prompt,
    option_map_for_node,
    variant_uses_evidence,
)
from src.morphology_vqa_teacher.qwen_inference import (  # noqa: E402
    QwenInferenceConfig,
    QwenOptionScorer,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Score Galaxy Zoo answer letters with Qwen next-token logits."
    )
    parser.add_argument("--input", type=Path, required=True, help="Input parquet with image_path.")
    parser.add_argument("--output", type=Path, required=True, help="Output samples.parquet.")
    parser.add_argument(
        "--trace-output",
        type=Path,
        default=None,
        help="Prompt-level JSONL trace; defaults next to --output.",
    )
    parser.add_argument("--model-id", default="Qwen/Qwen3.5-9B")
    parser.add_argument("--local-model-dir", type=Path, default=None)
    parser.add_argument("--adapter-path", type=Path, default=None)
    parser.add_argument(
        "--dtype",
        choices=["auto", "bfloat16", "float16", "float32"],
        default="bfloat16",
    )
    parser.add_argument("--device-map", default="auto")
    parser.add_argument("--attn-implementation", default=None)
    parser.add_argument("--dataset", choices=["all", "cosmic_dawn", "euclid"], default="all")
    parser.add_argument(
        "--prompt-mode",
        choices=PROMPT_MODES,
        default="oracle_history",
        help="The paper protocol uses oracle_history.",
    )
    parser.add_argument(
        "--prompt-variant",
        choices=PROMPT_VARIANTS,
        default="v0_baseline",
    )
    parser.add_argument(
        "--prompt-context-base",
        choices=CONTEXT_BASE_VARIANTS,
        default=DEFAULT_CONTEXT_BASE,
        help="Base cards for v4_context; the controlled paper version uses v2_pheno_phys.",
    )
    parser.add_argument("--evidence-max-new-tokens", type=int, default=192)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--save-every", type=int, default=10)
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--force-resume",
        action="store_true",
        help=(
            "Resume even if the run signature next to --output is missing or "
            "does not match this invocation's arguments. Without this, a "
            "mismatched or absent signature refuses to resume rather than "
            "silently mixing rows produced under different arguments "
            "(e.g. a different --prompt-variant) into one output file."
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Build prompts and output schema without loading Qwen.",
    )
    return parser.parse_args()


def _json_default(value: Any) -> Any:
    if hasattr(value, "item"):
        return value.item()
    if pd.isna(value):
        return None
    return str(value)


def signature_path(output: Path) -> Path:
    return output.with_suffix(".run_signature.json")


def run_signature(args: argparse.Namespace, shard_len: int) -> dict[str, Any]:
    return {
        "input": str(args.input),
        "dataset": args.dataset,
        "num_shards": int(args.num_shards),
        "shard_index": int(args.shard_index),
        "shard_len": int(shard_len),
        "max_samples": args.max_samples,
        "prompt_mode": args.prompt_mode,
        "prompt_variant": args.prompt_variant,
        "prompt_context_base": args.prompt_context_base,
        "model_id": args.model_id,
        "local_model_dir": str(args.local_model_dir) if args.local_model_dir else None,
        "adapter_path": str(args.adapter_path) if args.adapter_path else None,
    }


def write_signature(output: Path, signature: dict[str, Any]) -> None:
    signature_path(output).write_text(json.dumps(signature, indent=2, sort_keys=True))


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, default=_json_default, ensure_ascii=True) + "\n")
    tmp.replace(path)


def write_parquet(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    pd.DataFrame(rows).to_parquet(tmp, index=False)
    tmp.replace(path)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def truth_answers(
    row: Mapping[str, Any],
    tree: GalaxyZooMorphologyTree,
) -> dict[str, str]:
    answers: dict[str, str] = {}
    for task_id in tree.all_tasks():
        value = row.get(hard_label_column(task_id))
        if value is not None and not pd.isna(value):
            answers[task_id] = str(value)
    return answers


def initialize_score_columns(tree: GalaxyZooMorphologyTree) -> dict[str, Any]:
    columns: dict[str, Any] = {}
    for task_id in tree.all_tasks():
        columns[f"pred__{task_id}"] = None
        columns[f"prob__{task_id}"] = None
        for answer_id in tree.task_answer_ids(task_id):
            for metric in ("logit", "logprob", "prob"):
                columns[f"option_{metric}__{task_id}__{answer_id}"] = None
    return columns


def dry_run_scores(
    option_map: Mapping[str, str],
    true_answer: str | None,
) -> dict[str, Any]:
    selected = next(
        (letter for letter, answer_id in option_map.items() if answer_id == true_answer),
        next(iter(option_map)),
    )
    scores = {}
    for letter in option_map:
        probability = 1.0 if letter == selected else 0.0
        scores[letter] = {
            "token_id": -1,
            "logit": 0.0,
            "logprob": 0.0 if probability else -1000.0,
            "prob": probability,
        }
    return {"selected_option": selected, "options": scores}


def tasks_for_row(
    tree: GalaxyZooMorphologyTree,
    prompt_mode: str,
    truth: Mapping[str, str],
) -> list[str] | None:
    if prompt_mode == "all_questions_plain":
        return tree.all_tasks()
    if prompt_mode == "oracle_history":
        return [task_id for task_id, _ in tree.deterministic_path_from_answers(truth)]
    return None


def run_row(
    row: Mapping[str, Any],
    *,
    tree: GalaxyZooMorphologyTree,
    scorer: QwenOptionScorer | None,
    args: argparse.Namespace,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    image_path = Path(str(row["image_path"]))
    if not args.dry_run and not image_path.exists():
        raise FileNotFoundError(f"Image does not exist: {image_path}")

    truth = truth_answers(row, tree)
    scheduled = tasks_for_row(tree, args.prompt_mode, truth)
    routing: dict[str, str] = {}
    predictions: dict[str, str] = {}
    output = dict(row)
    output.update(initialize_score_columns(tree))
    traces: list[dict[str, Any]] = []

    while True:
        if scheduled is not None:
            if not scheduled:
                break
            task_id = scheduled.pop(0)
        else:
            next_tasks = tree.valid_next_questions(routing)
            if not next_tasks:
                break
            task_id = next_tasks[0]

        option_map = option_map_for_node(tree, task_id)
        history = routing if args.prompt_mode == "oracle_history" else {}
        prompt = build_option_prompt(
            tree,
            task_id,
            option_map,
            history=history,
            prompt_variant=args.prompt_variant,
            prompt_context_base=args.prompt_context_base,
            dataset=row.get("dataset"),
        )
        evidence_prompt = None
        evidence = None
        if variant_uses_evidence(args.prompt_variant, args.prompt_context_base):
            evidence_prompt = build_evidence_prompt(
                tree,
                task_id,
                option_map,
                history=history,
                prompt_variant=args.prompt_variant,
                prompt_context_base=args.prompt_context_base,
                dataset=row.get("dataset"),
            )
            evidence = (
                "A: dry-run evidence placeholder."
                if args.dry_run
                else _require_scorer(scorer).generate_evidence(
                    image_path,
                    evidence_prompt,
                    max_new_tokens=args.evidence_max_new_tokens,
                )
            )
            prompt = build_evidence_scoring_prompt(
                tree,
                task_id,
                option_map,
                evidence,
                history=history,
                prompt_variant=args.prompt_variant,
                prompt_context_base=args.prompt_context_base,
                dataset=row.get("dataset"),
            )

        scored = (
            dry_run_scores(option_map, truth.get(task_id))
            if args.dry_run
            else _require_scorer(scorer).score_options(image_path, prompt, list(option_map))
        )
        selected_letter = scored["selected_option"]
        selected_answer = option_map[selected_letter]
        predictions[task_id] = selected_answer
        output[f"pred__{task_id}"] = selected_answer
        output[f"prob__{task_id}"] = scored["options"][selected_letter]["prob"]
        for letter, answer_id in option_map.items():
            values = scored["options"][letter]
            for metric in ("logit", "logprob", "prob"):
                output[f"option_{metric}__{task_id}__{answer_id}"] = values[metric]

        traces.append(
            {
                "dataset": row.get("dataset"),
                "sample_id": row.get("sample_id"),
                "object_id": row.get("object_id"),
                "image_path": str(image_path),
                "prompt_mode": args.prompt_mode,
                "prompt_variant": args.prompt_variant,
                "prompt_context_base": args.prompt_context_base,
                "task_id": task_id,
                "question": tree.get_node(task_id).question,
                "history": dict(history),
                "option_map": dict(option_map),
                "prompt": prompt,
                "evidence_prompt": evidence_prompt,
                "evidence": evidence,
                "selected_letter": selected_letter,
                "pred_answer": selected_answer,
                "true_answer": truth.get(task_id),
                "option_scores": scored["options"],
            }
        )

        if args.prompt_mode == "oracle_history":
            true_answer = truth.get(task_id)
            if true_answer is not None:
                routing[task_id] = true_answer
        elif scheduled is None:
            routing[task_id] = selected_answer

    output["prompt_mode"] = args.prompt_mode
    output["prompt_variant"] = args.prompt_variant
    output["prompt_context_base"] = args.prompt_context_base
    output["truth_path"] = tree.state_signature(truth)
    output["pred_path"] = tree.state_signature(predictions)
    output["path_correct"] = bool(output["truth_path"] == output["pred_path"])
    return output, traces


def _require_scorer(scorer: QwenOptionScorer | None) -> QwenOptionScorer:
    if scorer is None:
        raise RuntimeError("Qwen scorer was not initialized for non-dry-run inference")
    return scorer


def main() -> int:
    args = parse_args()
    if args.num_shards <= 0 or not 0 <= args.shard_index < args.num_shards:
        raise ValueError("Require num_shards > 0 and 0 <= shard_index < num_shards")
    if args.save_every <= 0:
        raise ValueError("--save-every must be positive")

    trace_output = args.trace_output or args.output.with_suffix(".trace.jsonl")
    frame = pd.read_parquet(args.input)
    if args.dataset != "all":
        frame = frame[frame["dataset"] == args.dataset]
    if "image_exists" in frame:
        frame = frame[frame["image_exists"].fillna(False)]
    if args.max_samples is not None:
        frame = frame.head(args.max_samples)
    shard = frame.iloc[args.shard_index :: args.num_shards].reset_index(drop=True)

    signature = run_signature(args, len(shard))
    samples: list[dict[str, Any]] = []
    traces: list[dict[str, Any]] = []
    if args.resume and args.output.exists() and trace_output.exists():
        sig_path = signature_path(args.output)
        if not args.force_resume:
            if not sig_path.exists():
                raise ValueError(
                    f"--resume requested but {sig_path} is missing (output predates the "
                    "run-signature check, or was produced by a different tool); refusing "
                    "to resume rather than risk mixing rows produced under different "
                    "arguments into one file. Pass --force-resume to resume anyway, or "
                    "--no-resume to intentionally overwrite from scratch."
                )
            prior = json.loads(sig_path.read_text())
            mismatched = {
                k: (prior.get(k), signature[k]) for k in signature if prior.get(k) != signature[k]
            }
            if mismatched:
                raise ValueError(
                    f"--resume requested but {args.output} was produced by a different "
                    f"invocation; mismatched fields (prior -> current): {mismatched}. "
                    "Pass --force-resume to resume anyway, or --no-resume / a different "
                    "--output to intentionally start a new run."
                )
        samples = pd.read_parquet(args.output).to_dict("records")
        traces = read_jsonl(trace_output)
        if len(samples) > len(shard):
            raise ValueError("Existing output contains more rows than the requested shard")
        print(f"[resume] {len(samples)}/{len(shard)} rows", flush=True)

    tree = GalaxyZooMorphologyTree(include_extra_questions=True)
    scorer = None
    if not args.dry_run:
        scorer = QwenOptionScorer(
            QwenInferenceConfig(
                model_id=args.model_id,
                local_model_dir=str(args.local_model_dir) if args.local_model_dir else None,
                adapter_path=str(args.adapter_path) if args.adapter_path else None,
                dtype=args.dtype,
                device_map=args.device_map,
                attn_implementation=args.attn_implementation,
            )
        )

    start = len(samples)
    for index in range(start, len(shard)):
        output, row_traces = run_row(
            shard.iloc[index].to_dict(),
            tree=tree,
            scorer=scorer,
            args=args,
        )
        samples.append(output)
        traces.extend(row_traces)
        if (index + 1) % args.save_every == 0 or (index + 1) == len(shard):
            write_parquet(args.output, samples)
            write_jsonl(trace_output, traces)
            write_signature(args.output, signature)
            print(f"[inference] {index + 1}/{len(shard)} rows", flush=True)

    if not shard.empty:
        return 0
    write_parquet(args.output, samples)
    write_jsonl(trace_output, traces)
    write_signature(args.output, signature)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
